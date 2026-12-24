//! Vector indexes kept on disk between processes.
//!
//! The configured directory can hold other files. The store therefore creates a
//! subdirectory of its own in it, which a marker file identifies, and changes
//! nothing outside. There it counts and removes only its entries and its
//! temporary directories, which it recognizes by name and content.
//!
//! An entry is a directory named by the identity of its key; it contains the
//! files that the index wrote and a manifest with their lengths and checksums.
//! An entry is written to a temporary directory and renamed when it is
//! complete, so a reader never sees a partial one. It is renamed to a temporary
//! directory again before it is removed.
//!
//! A process locks the marker file while it writes an entry. The kernel
//! releases the lock when a process ends, so the holder knows that every
//! temporary directory it finds was abandoned.
//!
//! A reader verifies the identity, the lengths and the checksums before the
//! native library reads a file, because native index files are trusted input:
//! a search follows the stored entries without bounds checks. An entry that
//! fails a check is removed and the index is built again. The checksums have no
//! key and detect damage only, so a store does not open a directory that other
//! users can write to.
//!
//! The identity covers the index key, which includes the cuVS version, and the
//! build of the writer. A new Algeon build therefore reads none of the entries
//! of an older one. They leave the directory by age when it reaches its limit.

use std::{
    collections::VecDeque,
    fmt,
    fs::{self, DirBuilder, File, FileTimes, OpenOptions, TryLockError},
    io::{self, Read, Write},
    mem,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime},
};

use query_planning::{
    error::{QueryError, QueryErrorCode, Result},
    plan::ResidentVectorIndexKey,
};
use serde::{Deserialize, Serialize};

use super::resident_vector_index::GpuResidentVectorIndexCache;
use crate::runtime::{
    ExecutionCancellation,
    process_exit::{
        ProcessExitPhase, ProcessExitRegistration, ProcessExitShutdown, register_cuda_process_exit_shutdown,
    },
};

const OPERATION: &str = "query_engine.runtime.cache.vector_index_store";
/// File of an entry that holds the native index.
const INDEX_FILE: &str = "index";
/// File of an entry that holds the row identifiers.
const ROW_IDS_FILE: &str = "row_ids";
const MANIFEST_FILE: &str = "manifest";
/// Subdirectory of the configured directory that holds everything a store writes.
const STORE_DIRECTORY: &str = "algeon-vector-indexes";
/// File of the subdirectory that identifies it as one that a store created. A
/// writer locks it.
const MARKER_FILE: &str = "algeon-vector-index-store";
const MARKER_TEXT: &str = "Algeon creates and removes the vector indexes in this directory.\n";
const TEMPORARY_PREFIX: &str = "tmp-";
/// Interval at which a writer looks again for the lock of another process.
const LOCK_RETRY: Duration = Duration::from_millis(50);
const READ_BUFFER_BYTES: usize = 1 << 20;

/// Directory in which built vector indexes outlive the process.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VectorIndexStoreConfig {
    /// Directory in which the store creates its subdirectory
    /// `algeon-vector-indexes`. It is created when it is missing. The user of
    /// this process or root must own it, and no other user may have write
    /// permission.
    pub directory: PathBuf,
    /// Bytes that the files may use. The least recently used indexes are
    /// removed first, and a larger index is not written.
    pub limit_bytes: u64,
    /// Names the build that writes the files; see [`Self::with_writer_build`].
    writer_build: String,
}

impl VectorIndexStoreConfig {
    /// Default size limit, 64 GiB.
    pub const DEFAULT_LIMIT_BYTES: u64 = 64 << 30;

    /// Keeps indexes in `directory` with the default size limit.
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
            limit_bytes: Self::DEFAULT_LIMIT_BYTES,
            writer_build: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// Names the build that writes the files. A process reads only files that
    /// carry its own value, so it must change with the native libraries.
    #[doc(hidden)]
    #[must_use]
    pub fn with_writer_build(mut self, writer_build: String) -> Self {
        self.writer_build = writer_build;
        self
    }

    /// Sets the size limit of the directory.
    #[must_use]
    pub const fn with_limit_bytes(mut self, limit_bytes: u64) -> Self {
        self.limit_bytes = limit_bytes;
        self
    }

    /// Returns `InvalidConfiguration` for an empty path or a zero size limit.
    pub fn validate(&self) -> Result<()> {
        if self.directory.as_os_str().is_empty() {
            return Err(invalid_config("the vector index directory must not be empty"));
        }
        if self.limit_bytes == 0 {
            return Err(invalid_config("the vector index directory limit must be greater than zero"));
        }
        Ok(())
    }
}

fn invalid_config(message: &'static str) -> QueryError {
    QueryError::new(QueryErrorCode::InvalidConfiguration, OPERATION, message)
}

/// What a reader needs to know about an index before it loads the files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredIndexContents {
    /// Name of the vector element type.
    pub element: String,
    pub rows: usize,
    pub columns: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    identity: String,
    contents: StoredIndexContents,
    /// Device bytes that the index held when it was written.
    resident_bytes: u64,
    index: StoredFile,
    row_ids: StoredFile,
}

/// The part of a manifest that identifies an entry, whatever build wrote it.
#[derive(Deserialize)]
struct EntryIdentity {
    identity: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredFile {
    bytes: u64,
    blake3: String,
}

/// An entry whose identity and checksums were verified.
#[derive(Debug)]
pub struct StoredVectorIndex {
    entry: PathBuf,
    contents: StoredIndexContents,
    resident_bytes: u64,
}

impl StoredVectorIndex {
    pub fn index_path(&self) -> PathBuf {
        self.entry.join(INDEX_FILE)
    }

    pub fn row_ids_path(&self) -> PathBuf {
        self.entry.join(ROW_IDS_FILE)
    }

    pub fn contents(&self) -> &StoredIndexContents {
        &self.contents
    }

    /// Device bytes of the loaded index.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Removes the entry after its files could not be loaded.
    pub fn discard(self, reason: &QueryError) {
        warn(&format!("removing an index that could not be loaded: {reason}"));
        if let Err(error) = remove_entry(&self.entry) {
            warn(&format!("the index cannot be removed: {error}"));
        }
    }
}

/// The files that an index writes for one entry.
#[derive(Debug)]
pub struct IndexFiles<'a>(&'a Path);

impl IndexFiles<'_> {
    pub fn index_path(&self) -> PathBuf {
        self.0.join(INDEX_FILE)
    }

    pub fn row_ids_path(&self) -> PathBuf {
        self.0.join(ROW_IDS_FILE)
    }
}

struct WriteJob {
    cache: GpuResidentVectorIndexCache,
    key: ResidentVectorIndexKey,
}

#[derive(Default)]
struct WriterState {
    queue: VecDeque<WriteJob>,
    writing: bool,
    /// No job is accepted. The thread ends when the queue is empty.
    closing: bool,
    /// The thread ends without waiting for the lock of another process.
    abandoned: bool,
    thread: Option<JoinHandle<()>>,
}

struct Shared {
    config: VectorIndexStoreConfig,
    /// The subdirectory that the store owns.
    root: PathBuf,
    writer: Mutex<WriterState>,
    changed: Condvar,
    process_exit: Mutex<Option<ProcessExitRegistration>>,
}

/// The index directory of one backend with the thread that writes to it.
///
/// Dropping the store discards the queued writes and ends the thread after the
/// write that is in progress. The end of the process waits for that write.
pub(crate) struct VectorIndexStore {
    shared: Arc<Shared>,
}

impl fmt::Debug for VectorIndexStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorIndexStore").field("config", &self.shared.config).finish_non_exhaustive()
    }
}

impl VectorIndexStore {
    /// Prepares the directory and starts the writer thread.
    pub(crate) fn open(config: VectorIndexStoreConfig) -> Result<Self> {
        config.validate()?;
        let root = prepare_directory(&config.directory)?;
        let shared = Arc::new(Shared {
            config,
            root,
            writer: Mutex::default(),
            changed: Condvar::new(),
            process_exit: Mutex::default(),
        });
        // An exit of the process that begins here must already find the writer.
        let registration = register_cuda_process_exit_shutdown(Arc::clone(&shared) as _);
        *shared.process_exit.lock().unwrap_or_else(PoisonError::into_inner) = registration;
        let store = Self { shared };
        let writer = Arc::clone(&store.shared);
        // The handle is stored under the lock that the thread takes first.
        let mut state = store.shared.lock();
        let thread = thread::Builder::new()
            .name("algeon-index-writer".to_string())
            .spawn(move || {
                writer.run();
                writer.unregister_process_exit();
            })
            .map_err(|error| {
                store.shared.unregister_process_exit();
                QueryError::new(QueryErrorCode::Internal, OPERATION, "failed to start the vector index writer")
                    .with_source(error)
            })?;
        state.thread = Some(thread);
        // The guard borrows the store that is returned.
        drop(state);
        Ok(store)
    }

    /// Writes the entry of `key` in `cache` on the writer thread. The entry is
    /// pinned when its write starts; an entry evicted before that is skipped.
    pub(super) fn submit(&self, cache: GpuResidentVectorIndexCache, key: ResidentVectorIndexKey) {
        let mut writer = self.shared.lock();
        if !writer.closing {
            writer.queue.push_back(WriteJob { cache, key });
            self.shared.changed.notify_all();
        }
    }

    /// Finds the complete entry of `key`. An unusable entry is removed and
    /// reported as missing.
    pub(super) fn find(
        &self,
        key: &ResidentVectorIndexKey,
        cancellation: &ExecutionCancellation,
    ) -> Result<Option<StoredVectorIndex>> {
        let identity = self.shared.identity(key);
        let entry = self.shared.root.join(&identity);
        match read_entry(&entry, &identity, cancellation) {
            Ok(stored) => {
                // The age of the manifest orders removal. A failure only makes the entry look older.
                let _ = OpenOptions::new()
                    .append(true)
                    .open(entry.join(MANIFEST_FILE))
                    .and_then(|manifest| manifest.set_times(FileTimes::new().set_modified(SystemTime::now())));
                Ok(Some(stored))
            },
            Err(EntryError::Missing) => Ok(None),
            Err(EntryError::Cancelled(error)) => Err(error),
            Err(EntryError::Unreadable(error)) => {
                warn(&format!("index {identity} cannot be read and will be built again: {error}"));
                Ok(None)
            },
            Err(EntryError::Damaged(reason)) => {
                warn(&format!("index {identity} is damaged and will be built again: {reason}"));
                if let Err(error) = remove_entry(&entry) {
                    warn(&format!("index {identity} cannot be removed: {error}"));
                }
                Ok(None)
            },
        }
    }

    /// Accepts no further write and waits until the queued ones are finished.
    /// They continue after an elapsed `deadline`, and a later call waits again.
    pub(crate) fn finish_until(&self, deadline: Instant) -> Result<()> {
        let mut writer = self.shared.lock();
        writer.closing = true;
        self.shared.changed.notify_all();
        while writer.writing || !writer.queue.is_empty() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(QueryError::new(
                    QueryErrorCode::ServiceOverloaded,
                    OPERATION,
                    "timed out writing vector indexes to their directory",
                )
                .with_fact("reason", "vector_index_store_drain_timeout")
                .with_cleanup_deadline_elapsed());
            }
            writer = self.shared.changed.wait_timeout(writer, remaining).unwrap_or_else(PoisonError::into_inner).0;
        }
        Ok(())
    }
}

#[cfg(test)]
impl VectorIndexStore {
    pub(super) fn shut_down_for_process_exit_in_test(&self) {
        self.shared.shutdown_for_process_exit();
    }

    pub(super) fn wait_until_closing_in_test(&self) {
        let writer = self.shared.lock();
        drop(self.shared.changed.wait_while(writer, |writer| !writer.closing).expect("writer state"));
    }
}

impl Drop for VectorIndexStore {
    fn drop(&mut self) {
        let _ = self.shared.stop();
    }
}

impl ProcessExitShutdown for Shared {
    fn phase(&self) -> ProcessExitPhase {
        // A write uses the streams of its cache.
        ProcessExitPhase::SupervisedWorker
    }

    fn shutdown_for_process_exit(&self) {
        // A native write cannot be interrupted, and the static state of the
        // native libraries is destroyed after this hook.
        if let Some(thread) = self.stop() {
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, WriterState> {
        self.writer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Discards the queued writes and lets the thread end.
    fn stop(&self) -> Option<JoinHandle<()>> {
        let mut writer = self.lock();
        let discarded = mem::take(&mut writer.queue);
        writer.closing = true;
        writer.abandoned = true;
        self.changed.notify_all();
        let thread = writer.thread.take();
        // The last owner of a cache destroys its entries, which must not hold up the writer.
        drop(writer);
        if !discarded.is_empty() {
            warn(&format!("{} indexes were not written before the shutdown", discarded.len()));
        }
        thread
    }

    fn unregister_process_exit(&self) {
        if let Some(registration) = self.process_exit.lock().unwrap_or_else(PoisonError::into_inner).take() {
            registration.unregister();
        }
    }

    fn identity(&self, key: &ResidentVectorIndexKey) -> String {
        let mut hasher = blake3::Hasher::new_derive_key("algeon vector index directory entry");
        for part in [self.config.writer_build.as_str(), key.persistent_identity().as_str()] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }

    fn run(&self) {
        let mut writer = self.lock();
        loop {
            let Some(job) = writer.queue.pop_front() else {
                if writer.closing {
                    return;
                }
                writer = self.changed.wait(writer).unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            writer.writing = true;
            // Queries must be able to submit further writes during this one.
            drop(writer);
            if let Err(error) = self.write(job) {
                warn(&format!("an index was not written: {error}"));
            }
            writer = self.lock();
            writer.writing = false;
            self.changed.notify_all();
        }
    }

    fn write(&self, job: WriteJob) -> Result<()> {
        let identity = self.identity(&job.key);
        let entry = self.root.join(&identity);
        // Held until the entry is complete, so that the size limit covers the
        // writes of every process that shares the directory.
        let Some(_lock) = self.lock_directory().map_err(io_error)? else {
            return Ok(());
        };
        remove_abandoned(&self.root).map_err(io_error)?;
        if is_entry(&entry, &identity) {
            return Ok(());
        }
        // The rename of the new entry needs a free name.
        remove_entry(&entry).map_err(io_error)?;
        let Some(resident_bytes) = job.cache.resident_bytes(&job.key)? else {
            return Ok(());
        };
        // The files hold what the device holds, so this keeps the directory
        // within its limit while the entry is written.
        if !self.make_room(resident_bytes).map_err(io_error)? {
            return Ok(());
        }
        let temporary = TemporaryDirectory::create(&self.root).map_err(io_error)?;
        let Some(contents) = job.cache.write_entry(&job.key, &IndexFiles(&temporary.0))? else {
            return Ok(());
        };
        self.publish(&temporary, &entry, identity, contents, resident_bytes).map_err(io_error)
    }

    /// Locks the directory for a write. Returns `None` when the store is closed
    /// while another process holds the lock.
    fn lock_directory(&self) -> io::Result<Option<File>> {
        loop {
            if let Some(lock) = try_lock(&self.root)? {
                return Ok(Some(lock));
            }
            let writer = self.lock();
            if writer.abandoned {
                return Ok(None);
            }
            // Discard the re-acquired guard; the next iteration takes the state lock again.
            drop(self.changed.wait_timeout(writer, LOCK_RETRY).unwrap_or_else(PoisonError::into_inner));
        }
    }

    fn publish(
        &self,
        temporary: &TemporaryDirectory,
        entry: &Path,
        identity: String,
        contents: StoredIndexContents,
        resident_bytes: u64,
    ) -> io::Result<()> {
        let stored = |name| {
            let mut file = File::open(temporary.0.join(name))?;
            let stored = digest(&mut file, || Ok(()))?;
            file.sync_all()?;
            Ok::<_, io::Error>(stored)
        };
        let manifest =
            Manifest { identity, contents, resident_bytes, index: stored(INDEX_FILE)?, row_ids: stored(ROW_IDS_FILE)? };
        let files_bytes = manifest.index.bytes + manifest.row_ids.bytes;
        let manifest = serde_json::to_string(&manifest)?;
        let manifest = format!("{}\n{manifest}\n", blake3::hash(manifest.as_bytes()).to_hex());
        if !self.make_room(files_bytes + manifest.len() as u64)? {
            return Ok(());
        }
        let mut file = File::create_new(temporary.0.join(MANIFEST_FILE))?;
        file.write_all(manifest.as_bytes())?;
        file.sync_all()?;
        File::open(&temporary.0)?.sync_all()?;
        fs::rename(&temporary.0, entry)?;
        File::open(&self.root)?.sync_all()
    }

    /// Removes the least recently used entries until `bytes` more fit. Returns
    /// `false` when they exceed the limit on their own.
    fn make_room(&self, bytes: u64) -> io::Result<bool> {
        let Some(available) = self.config.limit_bytes.checked_sub(bytes) else {
            warn(&format!("an index of {bytes} bytes was not written: the limit is {} bytes", self.config.limit_bytes));
            return Ok(false);
        };
        let mut entries = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if !entry.file_type()?.is_dir() || !entry.file_name().to_str().is_some_and(|name| is_entry(&path, name)) {
                continue;
            }
            let measured = fs::metadata(path.join(MANIFEST_FILE))
                .and_then(|metadata| Ok((metadata.modified()?, directory_bytes(&path)?)));
            // An entry that another process removes at the same time takes no space.
            if let Ok((used, bytes)) = measured {
                entries.push((used, bytes, path));
            }
        }
        entries.sort();
        let mut total = entries.iter().map(|(_used, bytes, _path)| bytes).sum::<u64>();
        for (_used, bytes, path) in entries {
            if total <= available {
                break;
            }
            remove_entry(&path)?;
            total -= bytes;
        }
        Ok(true)
    }
}

/// A directory that disappears unless it was renamed.
struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    fn create(root: &Path) -> io::Result<Self> {
        let path = temporary_path(root)?;
        DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        remove_files(&self.0);
    }
}

fn temporary_path(root: &Path) -> io::Result<PathBuf> {
    let mut random = [0; 8];
    getrandom::fill(&mut random).map_err(io::Error::other)?;
    Ok(root.join(format!("{TEMPORARY_PREFIX}{:016x}", u64::from_le_bytes(random))))
}

/// Creates the subdirectory of the store in `configured` and removes what ended
/// processes left behind. Returns the subdirectory.
fn prepare_directory(configured: &Path) -> Result<PathBuf> {
    let refused = |message: &'static str| {
        QueryError::new(QueryErrorCode::InvalidConfiguration, OPERATION, message)
            .with_fact("directory", configured.display())
    };
    let unusable =
        |error: io::Error| refused("the vector index directory cannot be created or written").with_source(error);
    let writable_by_others = |directory: &Path| {
        let mode = fs::metadata(directory).map_err(unusable)?.mode();
        if mode & 0o022 == 0 {
            return Ok(());
        }
        Err(refused("group or others can write to the vector index directory, so its files cannot be trusted")
            .with_fact("mode", format!("{:o}", mode & 0o7777)))
    };
    let root = configured.join(STORE_DIRECTORY);
    DirBuilder::new().recursive(true).mode(0o700).create(configured).map_err(unusable)?;
    writable_by_others(configured)?;
    match DirBuilder::new().mode(0o700).create(&root) {
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => writable_by_others(&root)?,
        result => result.map_err(unusable)?,
    }
    let marker = root.join(MARKER_FILE);
    // A store writes the marker before anything else. Another process can open
    // the same new directory, so the marker is read after the entries: one that
    // is missing then belongs to none of them.
    let has_entries =
        fs::read_dir(&root).map_err(unusable)?.any(|entry| entry.is_ok_and(|entry| entry.path() != marker));
    if has_entries && !marker.is_file() {
        return Err(refused(
            "the vector index directory has a subdirectory algeon-vector-indexes that Algeon did not create",
        ));
    }
    match OpenOptions::new().create_new(true).write(true).open(&marker) {
        Ok(mut file) => file.write_all(MARKER_TEXT.as_bytes()).map_err(unusable)?,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {},
        Err(error) => return Err(unusable(error)),
    }
    // A later entry needs the permission to create files here, and the owner of
    // a new file is the user of this process. The open file tells it even after
    // another process, which cleans up, removed the name. This process may not
    // wait for the directory lock, because a write can hold it for minutes.
    let user = {
        let path = temporary_path(&root).map_err(unusable)?;
        let probe = OpenOptions::new().create_new(true).write(true).open(&path).map_err(unusable)?;
        let _ = fs::remove_file(&path);
        probe.metadata().map_err(unusable)?.uid()
    };
    for directory in [configured, &root] {
        let owner = fs::metadata(directory).map_err(unusable)?.uid();
        if owner != user && owner != 0 {
            return Err(refused("another user owns the vector index directory, so its files cannot be trusted")
                .with_fact("owner_uid", owner)
                .with_fact("process_uid", user));
        }
    }
    if let Some(_lock) = try_lock(&root).map_err(unusable)? {
        remove_abandoned(&root).map_err(unusable)?;
    }
    Ok(root)
}

/// Locks the directory for the only process that may write to it, until the
/// returned file is closed. Returns `None` while another one holds the lock.
fn try_lock(root: &Path) -> io::Result<Option<File>> {
    let marker = File::open(root.join(MARKER_FILE))?;
    match marker.try_lock() {
        Ok(()) => Ok(Some(marker)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

/// Removes every temporary directory, and the file of a process that ended
/// while it opened the store. The caller holds the directory lock, so no write
/// is in progress.
fn remove_abandoned(root: &Path) -> io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let is_temporary = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix(TEMPORARY_PREFIX))
            .is_some_and(|random| is_lower_hex(random, 16));
        if is_temporary && fs::remove_file(entry.path()).is_err() {
            remove_files(&entry.path());
        }
    }
    Ok(())
}

/// Whether the directory at `path` is an entry with the identity `name`, of
/// this or of another build.
fn is_entry(path: &Path, name: &str) -> bool {
    is_lower_hex(name, blake3::OUT_LEN * 2)
        && fs::read(path.join(MANIFEST_FILE)).is_ok_and(|text| {
            manifest_body(&text)
                .and_then(|manifest| {
                    serde_json::from_str::<EntryIdentity>(manifest)
                        .map_err(|_error| EntryError::Damaged("the manifest names no identity"))
                })
                .is_ok_and(|manifest| manifest.identity == name)
        })
}

fn is_lower_hex(text: &str, digits: usize) -> bool {
    text.len() == digits && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Removes the entry at `entry`. The rename makes an interrupted removal leave
/// a temporary directory instead of a part of an entry.
fn remove_entry(entry: &Path) -> io::Result<()> {
    let root = entry.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let removed = temporary_path(root)?;
    match fs::rename(entry, &removed) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        result => result?,
    }
    remove_files(&removed);
    Ok(())
}

/// Removes the files of an entry and their directory, which stays when it holds
/// anything else.
fn remove_files(directory: &Path) {
    for name in [INDEX_FILE, ROW_IDS_FILE, MANIFEST_FILE] {
        let _ = fs::remove_file(directory.join(name));
    }
    let _ = fs::remove_dir(directory);
}

fn directory_bytes(directory: &Path) -> io::Result<u64> {
    let mut bytes = 0;
    for file in fs::read_dir(directory)? {
        bytes += file?.metadata()?.len();
    }
    Ok(bytes)
}

enum EntryError {
    Missing,
    Cancelled(QueryError),
    Unreadable(io::Error),
    Damaged(&'static str),
}

fn read_entry(
    entry: &Path,
    identity: &str,
    cancellation: &ExecutionCancellation,
) -> std::result::Result<StoredVectorIndex, EntryError> {
    let text = match fs::read(entry.join(MANIFEST_FILE)) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Err(EntryError::Missing),
        Err(error) => return Err(EntryError::Unreadable(error)),
    };
    let manifest = serde_json::from_str::<Manifest>(manifest_body(&text)?)
        .map_err(|_error| EntryError::Damaged("the manifest has an unknown form"))?;
    if manifest.identity != identity {
        return Err(EntryError::Damaged("the entry belongs to another index"));
    }
    for (name, expected) in [(INDEX_FILE, &manifest.index), (ROW_IDS_FILE, &manifest.row_ids)] {
        let mut file = match File::open(entry.join(name)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(EntryError::Damaged("a file is missing"));
            },
            Err(error) => return Err(EntryError::Unreadable(error)),
        };
        if file.metadata().map_err(EntryError::Unreadable)?.len() != expected.bytes {
            return Err(EntryError::Damaged("a file does not have its recorded length"));
        }
        let actual =
            digest(&mut file, || cancellation.check(OPERATION).map_err(io::Error::other)).map_err(|error| {
                // Only the cancellation check above produces a query error here.
                match error.downcast::<QueryError>() {
                    Ok(cancelled) => EntryError::Cancelled(cancelled),
                    Err(error) => EntryError::Unreadable(error),
                }
            })?;
        if actual != *expected {
            return Err(EntryError::Damaged("a file checksum does not match"));
        }
    }
    Ok(StoredVectorIndex {
        entry: entry.to_path_buf(),
        contents: manifest.contents,
        resident_bytes: manifest.resident_bytes,
    })
}

/// The manifest in `text`, whose first line is the checksum of the rest.
fn manifest_body(text: &[u8]) -> std::result::Result<&str, EntryError> {
    let text = str::from_utf8(text).map_err(|_error| EntryError::Damaged("the manifest is not text"))?;
    let (checksum, manifest) = text.split_once('\n').ok_or(EntryError::Damaged("the manifest is truncated"))?;
    let manifest = manifest.trim_end();
    if blake3::hash(manifest.as_bytes()).to_hex().as_str() != checksum {
        return Err(EntryError::Damaged("the manifest checksum does not match"));
    }
    Ok(manifest)
}

/// Length and checksum of `file`, with `check` called between blocks.
fn digest(file: &mut File, check: impl Fn() -> io::Result<()>) -> io::Result<StoredFile> {
    let mut hasher = blake3::Hasher::new();
    let mut buffer = vec![0; READ_BUFFER_BYTES];
    loop {
        check()?;
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(StoredFile { bytes: hasher.count(), blake3: hasher.finalize().to_hex().to_string() })
}

fn io_error(error: io::Error) -> QueryError {
    QueryError::new(QueryErrorCode::Internal, OPERATION, "failed to write to the vector index directory")
        .with_source(error)
}

fn warn(message: &str) {
    eprintln!("[query-engine] warning: vector index directory: {message}");
}

#[cfg(test)]
pub(super) mod tests {
    use std::{fs, os::unix::fs::PermissionsExt, sync::Barrier, thread};

    use tempfile::TempDir;

    use super::*;
    use crate::runtime::cache::resident_vector_index::tests::key;

    const INDEX: &[u8] = b"native index bytes";

    /// Damages the entry in a directory.
    type Damage<'a> = &'a dyn Fn(&Path);

    /// A directory that no other user can write to, whatever the umask is.
    pub(in crate::runtime::cache) fn private_directory() -> TempDir {
        tempfile::Builder::new().permissions(fs::Permissions::from_mode(0o700)).tempdir().expect("directory")
    }

    fn store(directory: &Path, limit_bytes: u64, writer_build: &str) -> VectorIndexStore {
        let config = VectorIndexStoreConfig::new(directory)
            .with_limit_bytes(limit_bytes)
            .with_writer_build(writer_build.to_string());
        VectorIndexStore::open(config).expect("store")
    }

    /// Publishes an entry as the writer thread does after the index wrote its files.
    fn publish(store: &VectorIndexStore, key: &ResidentVectorIndexKey) -> PathBuf {
        let shared = &store.shared;
        let temporary = TemporaryDirectory::create(&shared.root).expect("temporary directory");
        fs::write(temporary.0.join(INDEX_FILE), INDEX).expect("index file");
        fs::write(temporary.0.join(ROW_IDS_FILE), b"row ids").expect("row id file");
        let identity = shared.identity(key);
        let entry = shared.root.join(&identity);
        let contents = StoredIndexContents { element: "Float32".into(), rows: 4, columns: 2 };
        shared.publish(&temporary, &entry, identity, contents, 64).expect("publish");
        entry
    }

    fn find(store: &VectorIndexStore, key: &ResidentVectorIndexKey) -> Option<StoredVectorIndex> {
        store.find(key, &ExecutionCancellation::new()).expect("find")
    }

    #[test]
    fn an_entry_is_found_only_by_its_key_and_the_build_that_wrote_it() {
        let directory = private_directory();
        let writer = store(directory.path(), 1 << 20, "build 1");
        publish(&writer, &key(16));

        let stored = find(&writer, &key(16)).expect("the written entry");
        assert_eq!(stored.contents(), &StoredIndexContents { element: "Float32".into(), rows: 4, columns: 2 });
        assert_eq!(stored.resident_bytes(), 64);
        assert_eq!(fs::read(stored.index_path()).expect("index file"), INDEX);
        assert!(find(&writer, &key(17)).is_none());
        assert!(find(&store(directory.path(), 1 << 20, "build 2"), &key(16)).is_none());
    }

    #[test]
    fn a_damaged_entry_is_removed_instead_of_read() {
        let truncate = |path: PathBuf| {
            let bytes = fs::read(&path).expect("read");
            fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate");
        };
        let flip = |path: PathBuf| {
            let mut bytes = fs::read(&path).expect("read");
            let middle = bytes.len() / 2;
            bytes[middle] ^= 1;
            fs::write(&path, bytes).expect("flip");
        };
        let damages: [(&str, Damage<'_>); 7] = [
            ("truncated index", &|entry| truncate(entry.join(INDEX_FILE))),
            ("changed index", &|entry| flip(entry.join(INDEX_FILE))),
            ("missing index", &|entry| fs::remove_file(entry.join(INDEX_FILE)).expect("remove")),
            ("changed row ids", &|entry| flip(entry.join(ROW_IDS_FILE))),
            ("changed manifest", &|entry| flip(entry.join(MANIFEST_FILE))),
            ("truncated manifest", &|entry| fs::write(entry.join(MANIFEST_FILE), b"").expect("truncate")),
            ("entry of another key", &|entry| {
                let parent = private_directory();
                let other = publish(&store(parent.path(), 1 << 20, "build"), &key(17));
                fs::remove_dir_all(entry).expect("remove");
                fs::create_dir(entry).expect("create");
                for name in [INDEX_FILE, ROW_IDS_FILE, MANIFEST_FILE] {
                    fs::copy(other.join(name), entry.join(name)).expect("copy");
                }
            }),
        ];
        for (damage, apply) in damages {
            let directory = private_directory();
            let store = store(directory.path(), 1 << 20, "build");
            let entry = publish(&store, &key(16));
            apply(&entry);
            assert!(find(&store, &key(16)).is_none(), "{damage}");
            assert!(!entry.exists(), "{damage}");
            publish(&store, &key(16));
            assert!(find(&store, &key(16)).is_some(), "{damage}: the next build writes it again");
        }
    }

    #[test]
    fn the_size_limit_removes_the_least_recently_used_entry() {
        let directory = private_directory();
        let probe = store(directory.path(), 1 << 20, "build");
        let entry_bytes = directory_bytes(&publish(&probe, &key(1))).expect("size");
        publish(&probe, &key(2));
        for (n_lists, age_secs) in [(1, 20), (2, 10)] {
            let manifest = probe.shared.root.join(probe.shared.identity(&key(n_lists))).join(MANIFEST_FILE);
            let used = SystemTime::now() - Duration::from_secs(age_secs);
            let file = OpenOptions::new().append(true).open(manifest).expect("manifest");
            file.set_times(FileTimes::new().set_modified(used)).expect("age");
        }
        // Reading the older entry makes it the more recently used one.
        assert!(find(&probe, &key(1)).is_some());

        let limited = store(directory.path(), 2 * entry_bytes + entry_bytes / 2, "build");
        publish(&limited, &key(3));
        let found = [1, 2, 3].map(|n_lists| find(&limited, &key(n_lists)).is_some());
        assert_eq!(found, [true, false, true]);
        assert!(!limited.shared.make_room(3 * entry_bytes).expect("room"), "an entry above the limit is not written");
        assert!(find(&limited, &key(1)).is_some(), "and removes nothing");
    }

    /// Every path below `directory`, sorted.
    fn tree(directory: &Path) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(directory).expect("directory") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                paths.extend(tree(&path));
            }
            paths.push(path);
        }
        paths.sort();
        paths
    }

    #[test]
    fn the_size_limit_removes_nothing_that_the_store_did_not_write() {
        let directory = private_directory();
        let probe = store(directory.path(), 1 << 20, "build");
        let first = publish(&probe, &key(1));
        let entry_bytes = directory_bytes(&first).expect("size");
        let root = &probe.shared.root;
        // Beside the store, and in its directory with a name of an entry or another one.
        let foreign = [
            directory.path().join("events"),
            directory.path().join("0".repeat(64)),
            root.join("notes"),
            root.join("1".repeat(64)),
        ];
        let long_ago = FileTimes::new().set_modified(SystemTime::now() - Duration::from_secs(1_000));
        for path in &foreign {
            fs::create_dir(path).expect("foreign directory");
            fs::write(path.join("part.parquet"), vec![0; 4_096]).expect("foreign file in a directory");
            File::open(path).expect("foreign directory").set_times(long_ago).expect("age");
        }
        for path in [directory.path().join("table.parquet"), root.join("2".repeat(64))] {
            fs::write(&path, vec![0; 4_096]).expect("foreign file");
        }
        let foreign = tree(directory.path()).into_iter().filter(|path| !path.starts_with(&first)).collect::<Vec<_>>();

        // Another build shares the directory, and its limit holds one entry.
        let limited = store(directory.path(), entry_bytes + entry_bytes / 2, "build 2");
        let second = publish(&limited, &key(2));
        let mut expected = foreign;
        expected.extend(tree(&second));
        expected.push(second);
        expected.sort();
        assert_eq!(tree(directory.path()), expected, "only the older entry leaves");
    }

    #[test]
    fn a_directory_that_the_store_cannot_trust_is_refused() {
        let refusal = |directory: &Path| {
            let error = VectorIndexStore::open(VectorIndexStoreConfig::new(directory)).expect_err("refused");
            assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
            error.to_string()
        };
        for writable in ["", STORE_DIRECTORY] {
            for mode in [0o770, 0o702] {
                let directory = private_directory();
                drop(store(directory.path(), 1 << 20, "build"));
                let path = directory.path().join(writable);
                fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("mode");
                assert!(refusal(directory.path()).contains("group or others can write"), "{mode:o} {writable}");
            }
        }
        let directory = private_directory();
        let taken = directory.path().join(STORE_DIRECTORY);
        DirBuilder::new().mode(0o700).create(&taken).expect("directory");
        drop(store(directory.path(), 1 << 20, "build"));
        fs::remove_file(taken.join(MARKER_FILE)).expect("marker");
        fs::write(taken.join("data"), b"data").expect("foreign file");
        assert!(refusal(directory.path()).contains("Algeon did not create"));
        assert_eq!(tree(directory.path()), [taken.clone(), taken.join("data")]);
    }

    /// Servers that start together prepare the same new directory.
    #[test]
    fn a_new_directory_can_be_prepared_by_several_processes_at_once() {
        const PROCESSES: usize = 8;
        for _ in 0..500 {
            let directory = private_directory();
            let start = Barrier::new(PROCESSES);
            thread::scope(|scope| {
                for _ in 0..PROCESSES {
                    scope.spawn(|| {
                        start.wait();
                        prepare_directory(directory.path()).expect("every process accepts the directory");
                    });
                }
            });
            assert_eq!(tree(directory.path()).len(), 2, "the subdirectory and its marker are left");
        }
    }

    #[test]
    fn a_temporary_directory_is_removed_once_no_writer_holds_the_lock() {
        let directory = private_directory();
        let root = store(directory.path(), 1 << 20, "build").shared.root.clone();
        let temporary = temporary_path(&root).expect("name");
        fs::create_dir(&temporary).expect("temporary directory");
        fs::write(temporary.join(INDEX_FILE), INDEX).expect("partial index");
        let writer = try_lock(&root).expect("lock").expect("no other writer");
        drop(store(directory.path(), 1 << 20, "build"));
        assert!(temporary.exists(), "its writer runs");
        // The kernel releases the lock of a process that ends in the same way.
        drop(writer);
        drop(store(directory.path(), 1 << 20, "build"));
        assert!(!temporary.exists());
    }
}
