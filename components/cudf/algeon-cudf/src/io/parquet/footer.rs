//! Parsed Parquet footers that several reads of one file share.

#[cfg(any(test, feature = "test-hooks"))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    ffi::CString,
    fmt, fs,
    path::{Path, PathBuf},
    ptr::{self, NonNull},
    sync::{Arc, Mutex, OnceLock, PoisonError, mpsc},
    thread,
    time::SystemTime,
};

use parquet::file::{
    FOOTER_SIZE,
    metadata::{ParquetMetaData, ParquetMetaDataWriter},
};

use super::super::{map_path_io_error, path_to_cstring};
use crate::{
    core::error::{self, Error, ErrorCode, Result},
    hash::FastHashMap,
};

/// Host-side lookup of a session's already-parsed Parquet metadata by remote
/// URI (`s3://bucket/key`) and optional known file size.
pub(crate) type SessionParquetMetadataLookup =
    Arc<dyn Fn(&str, Option<u64>) -> Option<Arc<ParquetMetaData>> + Send + Sync>;

/// The cuDF reader's parsed footer of one local Parquet file, page indexes
/// included.
pub(crate) struct ParquetFooter {
    handle: NonNull<cudf_sys::cudf_io_parquet_footer_handle_state>,
}

impl fmt::Debug for ParquetFooter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetFooter").field("handle", &self.handle).finish()
    }
}

// SAFETY: The handle owns an immutable native footer. Reads only copy from
// it, so concurrent reads on several threads may share one footer.
unsafe impl Send for ParquetFooter {}
unsafe impl Sync for ParquetFooter {}

impl ParquetFooter {
    fn read(path: &Path, operation: &'static str) -> Result<Self> {
        let filepath = path_to_cstring(path, operation)?;
        let mut handle = ptr::null_mut();
        // SAFETY: `filepath` is a valid C string for the call and `handle` is
        // a valid output slot.
        let status = unsafe { cudf_sys::cudf_io_read_parquet_footer(filepath.as_ptr(), &mut handle) };
        error::check_status_in_with_details(status, operation, [("path", path.display().to_string())])?;
        Ok(Self { handle: error::require_non_null(handle, operation, "Parquet footer")? })
    }

    fn from_bytes(path_or_uri: &str, footer_bytes: &[u8], operation: &'static str) -> Result<Self> {
        let filepath = CString::new(path_or_uri).map_err(|_| {
            error::interior_null_byte_error(operation, "filepath", "Parquet footer path contains interior null byte")
        })?;
        let mut handle = ptr::null_mut();
        // SAFETY: `filepath` is a valid C string, `footer_bytes` is a valid
        // host byte slice for the duration of the call, and `handle` is a valid
        // output slot.
        let status = unsafe {
            cudf_sys::cudf_io_read_parquet_footer_from_bytes(
                filepath.as_ptr(),
                footer_bytes.as_ptr(),
                footer_bytes.len(),
                &mut handle,
            )
        };
        error::check_status_in_with_details(status, operation, [("path", path_or_uri.to_string())])?;
        Ok(Self { handle: error::require_non_null(handle, operation, "Parquet footer")? })
    }

    /// Borrowed native handle for one read call; `self` must outlive the call.
    pub(crate) fn raw_handle(&self) -> cudf_sys::cudf_io_parquet_footer_handle {
        self.handle.as_ptr()
    }
}

impl Drop for ParquetFooter {
    fn drop(&mut self) {
        release_on_footer_thread(FooterRelease(self.handle));
    }
}

/// A footer handle whose owner has dropped it.
struct FooterRelease(NonNull<cudf_sys::cudf_io_parquet_footer_handle_state>);

// SAFETY: The handle owns host memory only, which any thread may free.
unsafe impl Send for FooterRelease {}

impl FooterRelease {
    fn destroy(self) {
        // The footer is host memory, so a failed release reports nothing about
        // device health; the destroy ABI catches every native exception.
        // SAFETY: The handle came from `cudf_io_read_parquet_footer`, and its
        // only owner gave it up.
        let _ = unsafe { cudf_sys::cudf_io_parquet_footer_destroy(self.0.as_ptr()) };
    }
}

/// Frees `footer` on the process's footer release thread.
///
/// Freeing the footer of a file with thousands of row groups takes about as
/// long as parsing it, and the last owner usually drops it while its query
/// attempt ends. libcudf frees the footers it parses itself on its host worker
/// pool for the same reason. The thread starts on the first release; a
/// footer is freed in place when the thread cannot start.
fn release_on_footer_thread(footer: FooterRelease) {
    static RELEASE: OnceLock<Option<mpsc::Sender<FooterRelease>>> = OnceLock::new();
    let sender = RELEASE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<FooterRelease>();
        thread::Builder::new()
            .name("algeon-parquet-footer-release".to_owned())
            .spawn(move || receiver.into_iter().for_each(FooterRelease::destroy))
            .ok()
            .map(|_| sender)
    });
    match sender {
        Some(sender) => {
            if let Err(mpsc::SendError(footer)) = sender.send(footer) {
                footer.destroy();
            }
        },
        None => footer.destroy(),
    }
}

/// Parsed footers of local Parquet files, for an owner that reads several
/// row-group ranges of the same files.
///
/// Without a cache each read of a file parses that file's whole footer again.
/// A footer is current for the size and modification time the file has on
/// disk when a read looks it up, so a file replaced since the last lookup is
/// parsed again. A rewrite that keeps both the size and the modification time
/// is not detected.
///
/// Retained footers are host memory that no device grant accounts for. They
/// are released when the cache drops, so the owner sets their lifetime.
#[derive(Default)]
pub struct ParquetFooterCache {
    footers: Mutex<FastHashMap<FooterKey, Arc<FooterSlot>>>,
    remote_footers: Mutex<FastHashMap<RemoteFooterKey, Arc<FooterSlot>>>,
    session_metadata: Mutex<Option<SessionParquetMetadataLookup>>,
    #[cfg(any(test, feature = "test-hooks"))]
    parses: AtomicU64,
}

impl fmt::Debug for ParquetFooterCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let has_session_metadata = self.session_metadata.lock().unwrap_or_else(PoisonError::into_inner).is_some();
        f.debug_struct("ParquetFooterCache")
            .field("has_session_metadata", &has_session_metadata)
            .finish_non_exhaustive()
    }
}

/// One file's footer, filled by the first read that needs it. Concurrent
/// reads of the same file wait on the slot instead of parsing it twice.
type FooterSlot = Mutex<Option<Arc<ParquetFooter>>>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FooterKey {
    path: PathBuf,
    size: u64,
    modified: Option<SystemTime>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RemoteFooterKey {
    uri: String,
    size: Option<u64>,
}

impl ParquetFooterCache {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs the planning session's metadata cache lookup so remote reads
    /// and runtime dynamic-filter replanning reuse footers parsed at planning.
    #[doc(hidden)]
    #[expect(clippy::type_complexity, reason = "internal doc-hidden callback avoids adding a public type alias")]
    pub fn set_session_metadata_lookup(
        &self,
        lookup: Arc<dyn Fn(&str, Option<u64>) -> Option<Arc<ParquetMetaData>> + Send + Sync>,
    ) {
        *self.session_metadata.lock().unwrap_or_else(PoisonError::into_inner) = Some(lookup);
    }

    /// Looks up planning-time Parquet metadata for a remote URI in the
    /// installed session cache, if any.
    #[doc(hidden)]
    pub fn session_metadata(&self, uri: &str, expected_size: Option<u64>) -> Option<Arc<ParquetMetaData>> {
        let lookup = self.session_metadata.lock().unwrap_or_else(PoisonError::into_inner).clone()?;
        lookup(uri, expected_size)
    }

    /// Builds or reuses a libcudf [`ParquetFooter`] for remote `uri` from the
    /// session's cached [`ParquetMetaData`], avoiding a remote tail GET.
    /// Returns `Ok(None)` when the session cache has no metadata for `uri`.
    pub(crate) fn remote_footer(
        &self,
        uri: &str,
        known_size: Option<u64>,
        retain: bool,
        operation: &'static str,
    ) -> Result<Option<Arc<ParquetFooter>>> {
        let key = RemoteFooterKey { uri: uri.to_string(), size: known_size };
        let existing = {
            let footers = self.remote_footers.lock().unwrap_or_else(PoisonError::into_inner);
            footers.get(&key).cloned()
        };
        if let Some(slot) = existing {
            let mut footer = slot.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(footer) = footer.as_ref() {
                return Ok(Some(Arc::clone(footer)));
            }
            let Some(metadata) = self.session_metadata(uri, known_size) else {
                return Ok(None);
            };
            let parsed = Arc::new(self.parse_from_metadata(uri, metadata.as_ref(), operation)?);
            *footer = Some(Arc::clone(&parsed));
            return Ok(Some(parsed));
        }
        // Check session metadata before inserting a slot so misses do not
        // accumulate empty entries in `self.remote_footers`.
        let Some(metadata) = self.session_metadata(uri, known_size) else {
            return Ok(None);
        };
        if !retain {
            return self.parse_from_metadata(uri, metadata.as_ref(), operation).map(Arc::new).map(Some);
        }
        let slot = {
            let mut footers = self.remote_footers.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(footers.entry(key).or_default())
        };
        let mut footer = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(footer) = footer.as_ref() {
            return Ok(Some(Arc::clone(footer)));
        }
        let parsed = Arc::new(self.parse_from_metadata(uri, metadata.as_ref(), operation)?);
        *footer = Some(Arc::clone(&parsed));
        Ok(Some(parsed))
    }

    fn parse_from_metadata(
        &self,
        uri: &str,
        metadata: &ParquetMetaData,
        operation: &'static str,
    ) -> Result<ParquetFooter> {
        let thrift_bytes = encode_parquet_metadata_thrift_bytes(metadata, operation)?;
        let footer = ParquetFooter::from_bytes(uri, &thrift_bytes, operation)?;
        #[cfg(any(test, feature = "test-hooks"))]
        self.parses.fetch_add(1, Ordering::Relaxed);
        Ok(footer)
    }

    /// The footer of the local file at `path` as it is on disk now.
    ///
    /// A footer another read already parsed for the same file state is
    /// shared. A newly parsed footer is kept for later reads only when
    /// `retain` is true; a read that covers the whole file passes false, since
    /// no other chunk of that file will ask for it.
    pub(crate) fn footer(&self, path: &Path, retain: bool, operation: &'static str) -> Result<Arc<ParquetFooter>> {
        let metadata = fs::metadata(path)
            .map_err(|source| map_path_io_error(source, path, operation, "failed to access input path"))?;
        let key = FooterKey { path: path.to_path_buf(), size: metadata.len(), modified: metadata.modified().ok() };
        let slot = {
            let mut footers = self.footers.lock().unwrap_or_else(PoisonError::into_inner);
            match footers.get(&key) {
                Some(slot) => Some(Arc::clone(slot)),
                None if retain => Some(Arc::clone(footers.entry(key).or_default())),
                None => None,
            }
        };
        let Some(slot) = slot else {
            return self.parse(path, operation).map(Arc::new);
        };
        let mut footer = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(footer) = footer.as_ref() {
            return Ok(Arc::clone(footer));
        }
        let parsed = Arc::new(self.parse(path, operation)?);
        *footer = Some(Arc::clone(&parsed));
        Ok(parsed)
    }

    fn parse(&self, path: &Path, operation: &'static str) -> Result<ParquetFooter> {
        let footer = ParquetFooter::read(path, operation)?;
        #[cfg(any(test, feature = "test-hooks"))]
        self.parses.fetch_add(1, Ordering::Relaxed);
        Ok(footer)
    }

    /// How many footers this cache has parsed, retained or not.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn parsed_footer_count(&self) -> u64 {
        self.parses.load(Ordering::Relaxed)
    }
}

/// Serializes `ParquetMetaData` into the Thrift-compact-encoded `FileMetaData`
/// payload expected by `cudf_io_read_parquet_footer_from_bytes`.
fn encode_parquet_metadata_thrift_bytes(metadata: &ParquetMetaData, operation: &'static str) -> Result<Vec<u8>> {
    // Strip loaded page indexes and reset page-index locations so libcudf's
    // in-memory `read_parquet_footers` decodes and initializes the schema
    // without attempting to read page indexes from the framed footer buffer.
    let stripped = ParquetMetaData::new(metadata.file_metadata().clone(), metadata.row_groups().to_vec());
    let mut encoded = Vec::new();
    ParquetMetaDataWriter::new(&mut encoded, &stripped).with_preserve_page_index_locations(false).finish().map_err(
        |error| {
            Error::new_with(
                ErrorCode::IoFailure,
                operation,
                format!("failed to serialize cached Parquet footer metadata: {error}"),
            )
        },
    )?;
    if encoded.len() < FOOTER_SIZE {
        return Err(Error::new_with(
            ErrorCode::IoFailure,
            operation,
            "serialized Parquet footer metadata is shorter than the footer trailer",
        ));
    }
    let metadata_len = u32::from_le_bytes(
        encoded[encoded.len() - FOOTER_SIZE..encoded.len() - 4].try_into().expect("footer length slice is 4 bytes"),
    ) as usize;
    let thrift_end = encoded.len() - FOOTER_SIZE;
    if metadata_len == 0 || metadata_len > thrift_end {
        return Err(Error::new_with(
            ErrorCode::IoFailure,
            operation,
            "serialized Parquet footer metadata length is out of bounds",
        ));
    }
    Ok(encoded[thrift_end - metadata_len..thrift_end].to_vec())
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Seek, SeekFrom, Write},
        sync::Arc,
    };

    use arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use parquet::{arrow::ArrowWriter, file::metadata::ParquetMetaDataReader};

    use super::*;

    #[test]
    fn remote_footer_reuses_session_metadata_and_respects_retain_flag() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(vec![1, 2, 3]))]).unwrap();
        let mut bytes = Vec::new();
        {
            let mut writer = ArrowWriter::try_new(&mut bytes, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let size = bytes.len() as u64;
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&bytes).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        let metadata = Arc::new(ParquetMetaDataReader::new().parse_and_finish(&file).unwrap());

        let cache = ParquetFooterCache::new();
        let uri = "s3://bucket/table/part-0.parquet";
        assert!(cache.remote_footer(uri, Some(size), false, "test").unwrap().is_none());

        let stored = Arc::clone(&metadata);
        cache.set_session_metadata_lookup(Arc::new(move |requested_uri, expected_size| {
            (requested_uri == uri && expected_size == Some(size)).then(|| Arc::clone(&stored))
        }));

        // Size mismatch misses cleanly.
        assert!(cache.remote_footer(uri, Some(size + 1), true, "test").unwrap().is_none());

        // Whole-file read (`retain = false`) parses without retaining.
        let one = cache.remote_footer(uri, Some(size), false, "test").unwrap().unwrap();
        let two = cache.remote_footer(uri, Some(size), false, "test").unwrap().unwrap();
        assert!(!Arc::ptr_eq(&one, &two));

        // Partial-file read (`retain = true`) retains and shares the parsed handle.
        let first = cache.remote_footer(uri, Some(size), true, "test").unwrap().unwrap();
        let second = cache.remote_footer(uri, Some(size), true, "test").unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }
}
