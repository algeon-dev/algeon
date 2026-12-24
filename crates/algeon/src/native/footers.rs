//! Parquet footers shared by the source-lowering steps of one planning run.
//!
//! One lowering reads the footer of a scan object from several places (schema
//! mapping, byte-range coalescing, row-group pruning, byte metadata, source
//! diagnostics), and one optimizer run lowers the same plan more than once
//! (whole plan, mixed leaf, GPU relation inputs, graph residency). A
//! [`FooterScope`] entered on the planning thread lets every read in that
//! window share one parse per local file. Reads outside a scope parse
//! independently.
//!
//! A scope entered with the planning session's DataFusion file metadata cache
//! looks up every footer there first. DataFusion fills that cache while it
//! infers a table's schema and statistics, and a local footer parsed here is
//! put back, so later queries of the session reuse it. DataFusion accepts an
//! entry with the size and modification time of the file, which `cp -p`
//! preserves. An entry therefore serves planning only when it also states the
//! [`local_content_identity`] of the file, which DataFusion's own do not: the
//! first planning over a local file parses its footer. Physical optimizer
//! rules run synchronously on the caller's Tokio worker, so planning never
//! reads a remote footer from the store; a remote object missing from that
//! cache has no footer here.
//!
//! Lookups that hold no current object metadata (the Iceberg provider, which
//! skips per-file `HEAD` requests, lakehouse footer pruning and remote cuDF
//! reads) go through [`cached_remote_parquet_footer`] instead. DataFusion keys
//! the session cache by the path inside the store, without the bucket, so a
//! path and size alone do not identify an object. Such a lookup accepts only
//! a footer that [`cache_remote_parquet_footer`] recorded as read from the
//! same store URL and path.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::{File, Metadata},
    io,
    marker::PhantomData,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak},
};

use blake3::Hasher;
use datafusion::{
    datasource::physical_plan::parquet::metadata::CachedParquetMetaData,
    execution::{
        cache::cache_manager::{CachedFileMetadataEntry, FileMetadataCache},
        object_store::ObjectStoreUrl,
    },
    object_store::{ObjectMeta, path::Path as ObjectStorePath},
};
use parquet::{
    errors::Result as ParquetResult,
    file::metadata::{ParquetMetaData, ParquetMetaDataReader},
};
use rustix::fs::fstatfs;

use super::pruning::local_object_path_to_filesystem;

/// Footer bytes one scope retains. Every source step walks all files of a
/// scan, so an unbounded cache would hold the footer of every file in a wide
/// table at once. Past the budget a footer is parsed on each request.
const FOOTER_CACHE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

thread_local! {
    static ACTIVE_CACHE: RefCell<Option<Arc<FooterCache>>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    static THREAD_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Number of footers parsed on this thread, cached or not.
#[cfg(test)]
pub(crate) fn footer_parses_on_this_thread() -> usize {
    THREAD_PARSES.get()
}

/// Footers keyed by the content identity of their file, so a file rewritten
/// during the scope misses the cache and is parsed again.
pub(crate) struct FooterCache {
    state: Mutex<CacheState>,
    budget_bytes: usize,
    /// The planning session's DataFusion file metadata cache. It is the only
    /// source of remote footers and keeps parsed local footers across scopes.
    session: Option<Arc<FileMetadataCache>>,
    #[cfg(test)]
    parses: AtomicUsize,
}

impl std::fmt::Debug for FooterCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FooterCache")
            .field("budget_bytes", &self.budget_bytes)
            .field("session", &self.session.is_some())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct CacheState {
    footers: HashMap<String, Arc<ParquetMetaData>>,
    retained_bytes: usize,
    /// The identity that each local file had when the scope first looked at it.
    planned_identities: HashMap<PathBuf, String>,
}

impl FooterCache {
    /// A cache with the budget every planning scope retains. `session` is the
    /// planning session's file metadata cache; without it, remote objects
    /// have no footer and local footers last only as long as the scope.
    pub(crate) fn for_scope(session: Option<Arc<FileMetadataCache>>) -> Self {
        Self { session, ..Self::new(FOOTER_CACHE_BUDGET_BYTES) }
    }

    fn new(budget_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
            budget_bytes,
            session: None,
            #[cfg(test)]
            parses: AtomicUsize::new(0),
        }
    }

    /// The session cache's footer of `object` from `store_url`. DataFusion
    /// keys the cache by the path inside the store, without the bucket, and
    /// validates an entry by size and modification time; an entry whose e_tag
    /// or version differs from the object's, or whose recorded origin belongs
    /// to another store URL or path, is refused. The version of a local file is
    /// its content identity, and an entry without one is refused.
    fn session_footer(&self, store_url: &ObjectStoreUrl, object: &ObjectMeta) -> Option<Arc<ParquetMetaData>> {
        let entry = self.session.as_ref()?.get(&object.location)?;
        let same_identity = |cached: &Option<String>, current: &Option<String>| match (cached, current) {
            (Some(cached), Some(current)) => cached == current,
            _ => true,
        };
        let is_local = store_url.as_str().starts_with("file://");
        if !entry.is_valid_for(object)
            || is_local && entry.meta.version != object.version
            || !same_identity(&entry.meta.e_tag, &object.e_tag)
            || !same_identity(&entry.meta.version, &object.version)
        {
            return None;
        }
        let footer =
            Arc::clone(entry.file_metadata.as_any().downcast_ref::<CachedParquetMetaData>()?.parquet_metadata());
        let canonical = canonical_store_url(store_url);
        FOOTER_ORIGINS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .matches_if_recorded(&footer, &canonical, &object.location)
            .then_some(footer)
    }

    /// The footer of the local file at `path`, which the store names
    /// `location`. A cached footer is current only for the identity the file
    /// has on disk now, not the one the scan listed, because execution reads the
    /// file as it is now.
    fn footer(&self, location: &ObjectStorePath, path: &Path) -> ParquetResult<Arc<ParquetMetaData>> {
        // A rename between the identity check and the footer read must leave
        // both looking at the same inode.
        let file = File::open(path)?;
        let (identity, file_metadata) = file_identity(path, &file)?;
        self.lock().planned_identities.entry(path.to_path_buf()).or_insert_with(|| identity.clone());
        let on_disk = ObjectMeta {
            location: location.clone(),
            last_modified: file_metadata.modified()?.into(),
            size: file_metadata.len(),
            e_tag: None,
            version: Some(identity.clone()),
        };
        if let Some(footer) = self.session_footer(&ObjectStoreUrl::local_filesystem(), &on_disk) {
            return Ok(footer);
        }
        let mut state = self.lock();
        if let Some(footer) = state.footers.get(&identity) {
            return Ok(Arc::clone(footer));
        }
        let footer = Arc::new(parse_footer(&file)?);
        #[cfg(test)]
        self.parses.fetch_add(1, Ordering::Relaxed);
        let footer_bytes = footer.memory_size();
        if state.retained_bytes.saturating_add(footer_bytes) <= self.budget_bytes {
            state.retained_bytes += footer_bytes;
            state.footers.insert(identity, Arc::clone(&footer));
        }
        // DataFusion rejects an entry larger than its cache limit; the scope
        // map above still shares such a footer within this scope.
        if let Some(session) = &self.session {
            session.put(
                location,
                CachedFileMetadataEntry::new(on_disk, Arc::new(CachedParquetMetaData::new(Arc::clone(&footer)))),
            );
        }
        Ok(footer)
    }

    fn planned_identity(&self, path: &Path) -> io::Result<String> {
        if let Some(identity) = self.lock().planned_identities.get(path) {
            return Ok(identity.clone());
        }
        let identity = local_content_identity(path)?;
        Ok(self.lock().planned_identities.entry(path.to_path_buf()).or_insert(identity).clone())
    }

    fn lock(&self) -> MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    fn parses(&self) -> usize {
        self.parses.load(Ordering::Relaxed)
    }
}

/// Current identity for local Parquet footers, native scans and kNN reads.
///
/// The inode and change time distinguish replacements that preserve the size
/// and modification time. Two stores to one shared writable mapping, however,
/// can leave every timestamp unchanged while the page stays dirty.
pub(super) fn local_content_identity(path: &Path) -> io::Result<String> {
    file_identity(path, &File::open(path)?).map(|(identity, _)| identity)
}

fn file_identity(path: &Path, file: &File) -> io::Result<(String, Metadata)> {
    let metadata = file.metadata()?;
    let mut identity = format!(
        "local:{}:{}:mtime={}.{:09}:ctime={}.{:09}:inode={}",
        path.display(),
        metadata.size(),
        metadata.mtime(),
        metadata.mtime_nsec(),
        metadata.ctime(),
        metadata.ctime_nsec(),
        metadata.ino(),
    );

    // Linux ext4 and XFS writeback write-protects shared mappings. Sample
    // timestamps before writeback so the next write fault after it cannot
    // become part of this snapshot. A clean file needs no data read.
    const EXT4_SUPER_MAGIC: i64 = 0xef53;
    const XFS_SUPER_MAGIC: i64 = 0x5846_5342;
    if matches!(fstatfs(file)?.f_type, EXT4_SUPER_MAGIC | XFS_SUPER_MAGIC) {
        file.sync_data()?;
    } else {
        // In particular, fdatasync on tmpfs leaves dirty pages writable.
        let digest = Hasher::new().update_reader(file)?.finalize();
        identity.push_str(":blake3=");
        identity.push_str(&digest.to_hex());
    }
    Ok((identity, metadata))
}

/// The content identity of the local file at `path` for a scan that is being
/// planned: the one it had before the active scope read its footer for the
/// first time. Row groups and columns that the scope chose from a footer then
/// never carry the identity of a later version of the file.
pub(crate) fn planned_local_identity(path: &Path) -> io::Result<String> {
    match ACTIVE_CACHE.with_borrow(Clone::clone) {
        Some(cache) => cache.planned_identity(path),
        None => local_content_identity(path),
    }
}

fn parse_footer(file: &File) -> ParquetResult<ParquetMetaData> {
    #[cfg(test)]
    THREAD_PARSES.set(THREAD_PARSES.get() + 1);
    ParquetMetaDataReader::new().parse_and_finish(file)
}

/// Shares one [`FooterCache`] across every [`parquet_footer`] call on this
/// thread until the outermost scope drops. Nested scopes join the active cache.
///
/// The guard owns thread-local state, so it must drop on the thread that
/// created it; the raw-pointer marker keeps it `!Send`.
pub(crate) struct FooterScope {
    installed: bool,
    _same_thread: PhantomData<*const ()>,
}

impl FooterScope {
    pub(crate) fn enter() -> Self {
        Self::install_with(|| Arc::new(FooterCache::for_scope(None)))
    }

    /// Installs `cache` unless a scope is already active on this thread, so a
    /// caller that outlives one scope can share its footers with a later one.
    pub(crate) fn join(cache: Arc<FooterCache>) -> Self {
        Self::install_with(|| cache)
    }

    fn install_with(cache: impl FnOnce() -> Arc<FooterCache>) -> Self {
        let installed = ACTIVE_CACHE.with_borrow_mut(|active| {
            let installed = active.is_none();
            if installed {
                *active = Some(cache());
            }
            installed
        });
        Self { installed, _same_thread: PhantomData }
    }

    /// Number of footers parsed by the cache this scope shares.
    #[cfg(test)]
    pub(crate) fn parses(&self) -> usize {
        ACTIVE_CACHE.with_borrow(|active| active.as_ref().map_or(0, |cache| cache.parses()))
    }
}

impl Drop for FooterScope {
    fn drop(&mut self) {
        if self.installed {
            ACTIVE_CACHE.with_borrow_mut(Option::take);
        }
    }
}

/// Why planning has no footer for a scan object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FooterUnavailable {
    /// The local file could not be opened or parsed.
    Local,
    /// The planning session's file metadata cache holds no footer for this
    /// version of the remote object, or the active scope has no such cache.
    RemoteNotCached,
}

/// Returns the footer of the Parquet object `object` in the store at
/// `object_store_url`. Both kinds of object are looked up in the active
/// scope's session cache first. A `file://` object missing there is parsed
/// from the local file, at most once per active [`FooterScope`]; any other
/// object has no footer.
pub(crate) fn object_parquet_footer(
    object_store_url: &ObjectStoreUrl,
    object: &ObjectMeta,
) -> Result<Arc<ParquetMetaData>, FooterUnavailable> {
    let cache = ACTIVE_CACHE.with_borrow(Clone::clone);
    if object_store_url.as_str().starts_with("file://") {
        let path = local_object_path_to_filesystem(object.location.as_ref());
        let footer = match cache {
            Some(cache) => cache.footer(&object.location, &path),
            None => File::open(&path).map_err(Into::into).and_then(|file| parse_footer(&file)).map(Arc::new),
        };
        return footer.map_err(|_error| FooterUnavailable::Local);
    }
    cache.and_then(|cache| cache.session_footer(object_store_url, object)).ok_or(FooterUnavailable::RemoteNotCached)
}

/// Number of origin records kept before dead ones are swept; the sweep then
/// runs whenever the map doubles past the records still live.
const MIN_FOOTER_ORIGIN_SWEEP: usize = 1024;

/// Where each remote footer that Algeon read itself came from, keyed by the
/// address of its `ParquetMetaData` allocation.
///
/// A record holds a `Weak` to that allocation, so a footer evicted from every
/// session cache is freed. While a record stays, its address cannot be reused
/// by another allocation, so an address match means the same footer.
static FOOTER_ORIGINS: LazyLock<Mutex<FooterOrigins>> = LazyLock::new(Mutex::default);

#[derive(Default)]
struct FooterOrigins {
    records: HashMap<usize, FooterOrigin>,
    sweep_at: usize,
}

struct FooterOrigin {
    footer: Weak<ParquetMetaData>,
    store_url: ObjectStoreUrl,
    path: ObjectStorePath,
}

impl FooterOrigins {
    fn record(&mut self, footer: &Arc<ParquetMetaData>, store_url: &ObjectStoreUrl, path: &ObjectStorePath) {
        if self.records.len() >= self.sweep_at.max(MIN_FOOTER_ORIGIN_SWEEP) {
            self.records.retain(|_, origin| origin.footer.strong_count() > 0);
            self.sweep_at = self.records.len().saturating_mul(2);
        }
        self.records.insert(
            footer_address(footer),
            FooterOrigin { footer: Arc::downgrade(footer), store_url: store_url.clone(), path: path.clone() },
        );
    }

    fn read_from(&self, footer: &Arc<ParquetMetaData>, store_url: &ObjectStoreUrl, path: &ObjectStorePath) -> bool {
        self.records
            .get(&footer_address(footer))
            .is_some_and(|origin| origin.store_url == *store_url && origin.path == *path)
    }

    fn matches_if_recorded(
        &self,
        footer: &Arc<ParquetMetaData>,
        store_url: &ObjectStoreUrl,
        path: &ObjectStorePath,
    ) -> bool {
        self.records
            .get(&footer_address(footer))
            .is_none_or(|origin| origin.store_url == *store_url && origin.path == *path)
    }
}

fn canonical_store_url(store_url: &ObjectStoreUrl) -> ObjectStoreUrl {
    let raw = store_url.as_str();
    let normalized = raw
        .strip_prefix("s3a://")
        .or_else(|| raw.strip_prefix("s3n://"))
        .and_then(|rest| ObjectStoreUrl::parse(format!("s3://{rest}")).ok());
    normalized.unwrap_or_else(|| store_url.clone())
}

fn footer_address(footer: &Arc<ParquetMetaData>) -> usize {
    Arc::as_ptr(footer).addr()
}

/// Puts the footer of the remote object `object`, read from the store at
/// `store_url`, into the session file metadata cache `cache`, and records that
/// origin for [`cached_remote_parquet_footer`].
///
/// Call it only for an object whose bytes at that path cannot change, such as
/// an Iceberg data file, or with metadata the read itself returned.
pub fn cache_remote_parquet_footer(
    cache: &FileMetadataCache,
    store_url: &ObjectStoreUrl,
    object: ObjectMeta,
    footer: Arc<ParquetMetaData>,
) {
    let canonical = canonical_store_url(store_url);
    FOOTER_ORIGINS.lock().unwrap_or_else(PoisonError::into_inner).record(&footer, &canonical, &object.location);
    let location = object.location.clone();
    cache.put(&location, CachedFileMetadataEntry::new(object, Arc::new(CachedParquetMetaData::new(footer))));
}

/// The cached footer and object metadata of `path` in the store at
/// `store_url`, without a request to the store.
///
/// The entry must hold a footer that [`cache_remote_parquet_footer`] put for
/// this store URL and path: an entry DataFusion filled, or one read from
/// another bucket under the same path, is refused. With `expected_size`, the
/// cached object size must also match.
pub fn cached_remote_parquet_footer(
    cache: &FileMetadataCache,
    store_url: &ObjectStoreUrl,
    path: &ObjectStorePath,
    expected_size: Option<u64>,
) -> Option<(ObjectMeta, Arc<ParquetMetaData>)> {
    let entry = cache.get(path)?;
    if expected_size.is_some_and(|size| entry.meta.size != size) {
        return None;
    }
    let footer = Arc::clone(entry.file_metadata.as_any().downcast_ref::<CachedParquetMetaData>()?.parquet_metadata());
    let canonical = canonical_store_url(store_url);
    FOOTER_ORIGINS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .read_from(&footer, &canonical, path)
        .then_some((entry.meta, footer))
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(feature = "cuvs")]
    use std::{os::fd::AsRawFd, ptr};

    use arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

    use super::*;

    fn write_parquet(path: &Path, rows: i64) {
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(0..rows))]).unwrap();
        let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn location(path: &Path) -> ObjectStorePath {
        ObjectStorePath::from(path.to_str().unwrap())
    }

    #[test]
    fn rewritten_file_is_parsed_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.parquet");
        write_parquet(&path, 4);
        let cache = FooterCache::new(usize::MAX);

        assert_eq!(cache.footer(&location(&path), &path).unwrap().num_row_groups(), 2);
        let planned = cache.planned_identity(&path).unwrap();
        write_parquet(&path, 8);

        assert_eq!(cache.footer(&location(&path), &path).unwrap().num_row_groups(), 4);
        assert_eq!(cache.parses(), 2);
        // The scope chose row groups from the first footer, so its scans name that version.
        assert_eq!(cache.planned_identity(&path).unwrap(), planned);
        assert_ne!(local_content_identity(&path).unwrap(), planned);
    }

    #[cfg(feature = "cuvs")]
    #[test]
    fn a_second_write_to_the_same_shared_mapping_invalidates_the_footer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mapped.parquet");
        write_parquet(&path, 4);
        let file = File::options().read(true).write(true).open(&path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        // SAFETY: The test owns this file and keeps its length fixed until munmap.
        let mapping = unsafe {
            libc::mmap(ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, file.as_raw_fd(), 0)
        };
        assert_ne!(mapping, libc::MAP_FAILED);
        // SAFETY: The last byte is in the mapping. No references alias it.
        let magic = unsafe { mapping.cast::<u8>().add(len - 1) };
        // Dirty the page before planning without changing the Parquet magic.
        // SAFETY: Both writes are in bounds and ordered with respect to the reads.
        unsafe { magic.write_volatile(b'1') };
        let cache = FooterCache::new(usize::MAX);
        cache.footer(&location(&path), &path).unwrap();
        let planned = cache.planned_identity(&path).unwrap();
        // SAFETY: The mapping remains valid until this final write.
        unsafe { magic.write_volatile(b'0') };
        // SAFETY: This releases exactly the mapping obtained above.
        assert_eq!(unsafe { libc::munmap(mapping, len) }, 0);
        assert_ne!(local_content_identity(&path).unwrap(), planned);
        assert!(cache.footer(&location(&path), &path).is_err());
    }

    #[test]
    fn footers_past_the_byte_budget_are_parsed_on_each_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.parquet");
        write_parquet(&path, 4);
        let retained = FooterCache::new(usize::MAX);
        let unretained = FooterCache::new(0);

        for _ in 0..2 {
            retained.footer(&location(&path), &path).unwrap();
            unretained.footer(&location(&path), &path).unwrap();
        }

        assert_eq!(retained.parses(), 1);
        assert_eq!(unretained.parses(), 2);
    }

    #[tokio::test]
    async fn local_footers_outlive_the_scope_in_the_session_cache_until_the_file_changes() {
        use datafusion::{
            execution::runtime_env::RuntimeEnv,
            object_store::{ObjectStoreExt, local::LocalFileSystem},
        };

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.parquet");
        write_parquet(&path, 4);
        let store = LocalFileSystem::new();
        let local = ObjectStoreUrl::local_filesystem();
        let session_cache = RuntimeEnv::default().cache_manager.get_file_metadata_cache();
        let row_groups_in_new_scope = |object: &ObjectMeta| {
            let scope = FooterScope::join(Arc::new(FooterCache::for_scope(Some(Arc::clone(&session_cache)))));
            (object_parquet_footer(&local, object).unwrap().num_row_groups(), scope.parses())
        };

        let object = store.head(&location(&path)).await.unwrap();
        assert_eq!(row_groups_in_new_scope(&object), (2, 1));
        assert_eq!(row_groups_in_new_scope(&object), (2, 0), "a later scope of the session must not parse again");

        write_parquet(&path, 8);
        let rewritten = store.head(&location(&path)).await.unwrap();
        assert_eq!(row_groups_in_new_scope(&rewritten), (4, 1), "a rewritten file must be parsed again");

        // `cp -p` keeps the modification time, and the replacement can have the same size.
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        fs::write(&path, fs::read(&path).unwrap()).unwrap();
        File::options().write(true).open(&path).unwrap().set_modified(modified).unwrap();
        let replaced = store.head(&location(&path)).await.unwrap();
        assert_eq!((replaced.size, replaced.last_modified), (rewritten.size, rewritten.last_modified));
        assert_eq!(row_groups_in_new_scope(&replaced), (4, 1), "a replaced file must be parsed again");
    }

    #[tokio::test]
    async fn remote_footers_come_from_the_session_cache_for_the_same_object_version() {
        use datafusion::{
            datasource::physical_plan::parquet::metadata::DFParquetMetadata,
            execution::runtime_env::RuntimeEnv,
            object_store::{ObjectStoreExt, memory::InMemory, path::Path as ObjectStorePath},
        };

        let mut bytes = Vec::new();
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(0..4))]).unwrap();
        let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let store = InMemory::new();
        let location = ObjectStorePath::from("table/part-0.parquet");
        store.put(&location, bytes.into()).await.unwrap();
        let object = store.head(&location).await.unwrap();
        let session_cache = RuntimeEnv::default().cache_manager.get_file_metadata_cache();
        DFParquetMetadata::new(&store, &object)
            .with_file_metadata_cache(Some(Arc::clone(&session_cache)))
            .fetch_metadata()
            .await
            .unwrap();
        let s3 = ObjectStoreUrl::parse("s3://bucket").unwrap();
        let rewritten = ObjectMeta { e_tag: Some("rewritten".to_string()), ..object.clone() };

        {
            let _scope = FooterScope::enter();
            assert_eq!(object_parquet_footer(&s3, &object).unwrap_err(), FooterUnavailable::RemoteNotCached);
        }
        let _scope = FooterScope::join(Arc::new(FooterCache::for_scope(Some(session_cache))));
        assert_eq!(object_parquet_footer(&s3, &object).unwrap().num_row_groups(), 2);
        assert_eq!(
            object_parquet_footer(&s3, &rewritten).unwrap_err(),
            FooterUnavailable::RemoteNotCached,
            "an entry cached for another e_tag of the object must not serve its footer"
        );
    }

    #[tokio::test]
    async fn footers_read_without_a_head_are_served_only_for_the_store_that_read_them() {
        use datafusion::{
            datasource::physical_plan::parquet::metadata::DFParquetMetadata,
            execution::runtime_env::RuntimeEnv,
            object_store::{ObjectStoreExt, memory::InMemory, path::Path as ObjectStorePath},
        };

        let parquet = |rows: i64| {
            let mut bytes = Vec::new();
            let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
            let batch =
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(rows..rows + 4))])
                    .unwrap();
            let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
            let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            bytes
        };
        // Two buckets hold different objects with the same path and size.
        let location = ObjectStorePath::from("table/part-0.parquet");
        let (store_a, store_b) = (InMemory::new(), InMemory::new());
        store_a.put(&location, parquet(0).into()).await.unwrap();
        store_b.put(&location, parquet(100).into()).await.unwrap();
        let (object_a, object_b) = (store_a.head(&location).await.unwrap(), store_b.head(&location).await.unwrap());
        assert_eq!(object_a.size, object_b.size);
        let (url_a, url_b) = (ObjectStoreUrl::parse("s3://a").unwrap(), ObjectStoreUrl::parse("s3://b").unwrap());
        let cache = RuntimeEnv::default().cache_manager.get_file_metadata_cache();
        let footer = async |store: &InMemory, object: &ObjectMeta| {
            DFParquetMetadata::new(store, object)
                .with_file_metadata_cache(Some(Arc::clone(&cache)))
                .fetch_metadata()
                .await
                .unwrap()
        };
        let max_value = |footer: &ParquetMetaData| {
            footer.row_group(1).column(0).statistics().and_then(|stats| stats.max_bytes_opt().map(<[u8]>::to_vec))
        };

        // An entry DataFusion filled carries no bucket.
        footer(&store_a, &object_a).await;
        assert!(cached_remote_parquet_footer(cache.as_ref(), &url_a, &location, Some(object_a.size)).is_none());

        let footer_a = footer(&store_a, &object_a).await;
        cache_remote_parquet_footer(cache.as_ref(), &url_a, object_a.clone(), Arc::clone(&footer_a));
        assert!(cached_remote_parquet_footer(cache.as_ref(), &url_a, &location, Some(object_a.size)).is_some());
        assert!(cached_remote_parquet_footer(cache.as_ref(), &url_a, &location, Some(object_a.size + 1)).is_none());
        assert!(
            cached_remote_parquet_footer(cache.as_ref(), &url_b, &location, Some(object_b.size)).is_none(),
            "bucket a's footer must not answer for the same path and size in bucket b"
        );

        let footer_b = DFParquetMetadata::new(&store_b, &object_b).fetch_metadata().await.unwrap();
        cache_remote_parquet_footer(cache.as_ref(), &url_b, object_b.clone(), Arc::clone(&footer_b));
        let (_, served) = cached_remote_parquet_footer(cache.as_ref(), &url_b, &location, None).unwrap();
        assert_eq!(max_value(&served), max_value(&footer_b));
        assert_ne!(max_value(&served), max_value(&footer_a));
        assert!(cached_remote_parquet_footer(cache.as_ref(), &url_a, &location, None).is_none());

        // `s3a://` and `s3n://` normalize to `s3://` for origin matching.
        let url_b_s3a = ObjectStoreUrl::parse("s3a://b").unwrap();
        assert!(cached_remote_parquet_footer(cache.as_ref(), &url_b_s3a, &location, Some(object_b.size)).is_some());

        // `object_parquet_footer` also checks recorded origins so a footer
        // cached for bucket b cannot answer for bucket a even with matching
        // path, size, last_modified and empty e_tag.
        let _scope = FooterScope::join(Arc::new(FooterCache::for_scope(Some(Arc::clone(&cache)))));
        let matching_meta = ObjectMeta { e_tag: None, version: None, ..object_b.clone() };
        assert!(object_parquet_footer(&url_b, &matching_meta).is_ok());
        assert_eq!(
            object_parquet_footer(&url_a, &matching_meta).unwrap_err(),
            FooterUnavailable::RemoteNotCached,
            "object_parquet_footer must refuse a footer recorded for another bucket"
        );
    }
}
