//! A read-only local mirror of Iceberg metadata files in front of the S3
//! FileIO storage.
//!
//! A catalog with a `local_metadata` table reads through
//! [`LocalMetadataMirrorFactory`]. The object `s3://<bucket>/<key>` is the
//! file `<directory>/<bucket>/<key>`; `s3a` and `s3n` name the same file, and
//! the key is used as written, percent-encoding included. Every read path of
//! the storage (whole file, ranged reader, size and existence) picks its
//! source by one rule:
//!
//! - a regular, non-empty file under the root is read, with no S3 request;
//! - no file under the root follows `on_miss`: the S3 storage reads the
//!   object, or the read fails as a missing source without an S3 request;
//! - anything else under that name (a symbolic link, a path leaving the
//!   root, a directory or special file, an empty or unreadable file) fails
//!   the read without an S3 request.
//!
//! Only FileIO reads come here: table metadata JSON, manifest lists and
//! manifests. Data and delete files go through the DataFusion object store.
//! Writes and deletes of a catalog go to the S3 storage alone; nothing in
//! this module creates, changes or removes a file of the mirror.

use std::{
    error::Error as StdError,
    fmt,
    fs::File,
    io::{self, Read},
    ops::Range,
    os::{fd::OwnedFd, unix::fs::FileExt},
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use algeon::{
    error::ErrorCode,
    server::{ServerIcebergLocalMetadataConfig, ServerIcebergLocalMetadataMiss},
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use iceberg::{
    Error as IcebergError, ErrorKind as IcebergErrorKind, Result as IcebergResult,
    io::{FileMetadata, FileRead, FileWrite, InputFile, OutputFile, Storage, StorageConfig, StorageFactory},
};
use rustix::{
    fs::{Mode, OFlags, ResolveFlags, open, openat2},
    io::Errno,
};
use serde::{Deserialize, Serialize};
use tokio::task::{JoinError, spawn_blocking};

/// `openat2` attempts before a lookup that keeps racing concurrent renames
/// or mounts under the root fails.
const MAX_RESOLVE_ATTEMPTS: usize = 8;

/// Why a read of the mirror failed. The string form is the log-safe
/// `local_metadata_failure` fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalMetadataFailure {
    /// The mirror has no file for the object and `on_miss` is `error`.
    Missing,
    PermissionDenied,
    /// The name holds a `..` segment, crosses a symbolic link or leaves the
    /// root.
    UnsafePath,
    NotRegularFile,
    EmptyFile,
    Io,
    /// The kernel refused `openat2`, which needs Linux 5.6.
    Unavailable,
}

impl LocalMetadataFailure {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::PermissionDenied => "permission_denied",
            Self::UnsafePath => "unsafe_path",
            Self::NotRegularFile => "not_regular_file",
            Self::EmptyFile => "empty_file",
            Self::Io => "io",
            Self::Unavailable => "openat2_unavailable",
        }
    }

    pub(crate) const fn code(self) -> ErrorCode {
        match self {
            Self::Missing => ErrorCode::SourceObjectNotFound,
            Self::PermissionDenied => ErrorCode::SourceAccessDenied,
            Self::UnsafePath | Self::NotRegularFile | Self::EmptyFile | Self::Io | Self::Unavailable => {
                ErrorCode::SourceDependencyFailure
            },
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::Missing => "has no file for",
            Self::PermissionDenied => "may not read the file of",
            Self::UnsafePath => "resolves through a symbolic link or outside its root for",
            Self::NotRegularFile => "holds something other than a regular file for",
            Self::EmptyFile => "holds an empty file for",
            Self::Io => "failed to read the file of",
            Self::Unavailable => "needs openat2 (Linux 5.6) to open the file of",
        }
    }
}

/// The typed cause of an Iceberg error raised by the mirror. Error
/// classification finds it in the source chain, so a missing mirror file is
/// never mistaken for a table the catalog does not have.
#[derive(Debug)]
pub(crate) struct LocalMetadataError {
    failure: LocalMetadataFailure,
    /// The object URI the read named. It names caller data, so it is not a
    /// log-safe fact.
    location: String,
    source: Option<io::Error>,
}

impl LocalMetadataError {
    pub(crate) const fn failure(&self) -> LocalMetadataFailure {
        self.failure
    }

    pub(crate) fn location(&self) -> &str {
        &self.location
    }
}

impl fmt::Display for LocalMetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the local Iceberg metadata mirror {} {}", self.failure.description(), self.location)
    }
}

impl StdError for LocalMetadataError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_ref().map(|source| source as &(dyn StdError + 'static))
    }
}

fn local_error(failure: LocalMetadataFailure, location: &str, source: Option<io::Error>) -> IcebergError {
    IcebergError::new(IcebergErrorKind::Unexpected, "failed to read Iceberg metadata from the local mirror")
        .with_source(LocalMetadataError { failure, location: location.to_string(), source })
}

/// A failed step of a blocking mirror read, before the location is attached.
struct Failed {
    failure: LocalMetadataFailure,
    source: Option<io::Error>,
}

impl Failed {
    fn io(source: io::Error) -> Self {
        let failure = match source.kind() {
            io::ErrorKind::PermissionDenied => LocalMetadataFailure::PermissionDenied,
            _ => LocalMetadataFailure::Io,
        };
        Self { failure, source: Some(source) }
    }
}

/// `on_miss` in a form the FileIO can serialize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum MissPolicy {
    Remote,
    Error,
}

/// The mirror's root directory. The descriptor is opened once and every
/// lookup resolves beneath it, so a root replaced or renamed later does not
/// redirect reads. A deserialized root opens its directory on first use.
#[derive(Debug, Serialize, Deserialize)]
struct MirrorRoot {
    directory: PathBuf,
    #[serde(skip)]
    descriptor: OnceLock<OwnedFd>,
}

impl MirrorRoot {
    fn descriptor(&self) -> io::Result<&OwnedFd> {
        if let Some(descriptor) = self.descriptor.get() {
            return Ok(descriptor);
        }
        let opened = open(&self.directory, OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC, Mode::empty())?;
        Ok(self.descriptor.get_or_init(|| opened))
    }
}

/// The mirror file of one object: open, regular and non-empty.
struct MirroredFile {
    file: File,
    size: u64,
}

/// The path of `location` relative to the mirror root, or `None` when the
/// mirror cannot hold the object: a location that is not an `s3`, `s3a` or
/// `s3n` URI, or a key with an empty or `.` segment, which no file name can
/// spell. A `..` segment or NUL byte is rejected instead of resolved.
fn mirror_path(location: &str) -> Result<Option<&str>, LocalMetadataFailure> {
    let Some((scheme, rest)) = location.split_once("://") else {
        return Ok(None);
    };
    if !["s3", "s3a", "s3n"].iter().any(|s3| scheme.eq_ignore_ascii_case(s3)) {
        return Ok(None);
    }
    if rest.contains('\0') || rest.split('/').any(|segment| segment == "..") {
        return Err(LocalMetadataFailure::UnsafePath);
    }
    let representable = rest.contains('/') && rest.split('/').all(|segment| !segment.is_empty() && segment != ".");
    Ok(representable.then_some(rest))
}

/// Opens the file at `relative` beneath `root`, or `None` when the mirror
/// has no such file.
///
/// `RESOLVE_BENEATH` makes the kernel refuse any path that leaves the root
/// and `RESOLVE_NO_SYMLINKS` any symbolic link on the way, so a link is
/// never followed, even to a file inside the root. `O_NONBLOCK` returns from
/// opening a FIFO at once; the type check then rejects it.
fn open_mirrored(root: &MirrorRoot, relative: &str) -> Result<Option<MirroredFile>, Failed> {
    let directory = root.descriptor().map_err(Failed::io)?;
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NONBLOCK | OFlags::NOCTTY;
    let resolve = ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_MAGICLINKS;
    let mut attempts = 0;
    let descriptor = loop {
        attempts += 1;
        let errno = match openat2(directory, relative, flags, Mode::empty(), resolve) {
            Ok(descriptor) => break descriptor,
            // RESOLVE_BENEATH fails with EAGAIN when a concurrent rename or
            // mount could have raced the lookup; the retry resolves afresh.
            Err(Errno::AGAIN | Errno::INTR) if attempts < MAX_RESOLVE_ATTEMPTS => continue,
            Err(errno) => errno,
        };
        let failure = match errno {
            // A name longer than the file system allows cannot be in the mirror.
            Errno::NOENT | Errno::NOTDIR | Errno::NAMETOOLONG => return Ok(None),
            Errno::LOOP | Errno::XDEV => LocalMetadataFailure::UnsafePath,
            Errno::ACCESS => LocalMetadataFailure::PermissionDenied,
            // A socket cannot be opened for reading.
            Errno::NXIO => LocalMetadataFailure::NotRegularFile,
            // Seccomp filters report a blocked syscall as EPERM.
            Errno::NOSYS | Errno::PERM => LocalMetadataFailure::Unavailable,
            _ => LocalMetadataFailure::Io,
        };
        return Err(Failed { failure, source: Some(io::Error::from(errno)) });
    };
    let file = File::from(descriptor);
    let metadata = file.metadata().map_err(Failed::io)?;
    if !metadata.is_file() {
        return Err(Failed { failure: LocalMetadataFailure::NotRegularFile, source: None });
    }
    // Metadata JSON and Avro files are never empty; an empty file is a copy
    // the synchronizer did not finish.
    if metadata.len() == 0 {
        return Err(Failed { failure: LocalMetadataFailure::EmptyFile, source: None });
    }
    Ok(Some(MirroredFile { file, size: metadata.len() }))
}

/// Builds [`MirrorStorage`] over the storage `remote` builds.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct LocalMetadataMirrorFactory {
    root: Arc<MirrorRoot>,
    on_miss: MissPolicy,
    remote: Arc<dyn StorageFactory>,
}

impl LocalMetadataMirrorFactory {
    /// A factory for the mirror `config` names. Fails when its directory
    /// cannot be opened for reading.
    pub(crate) fn open(config: &ServerIcebergLocalMetadataConfig, remote: Arc<dyn StorageFactory>) -> io::Result<Self> {
        let root = MirrorRoot { directory: config.directory.clone(), descriptor: OnceLock::new() };
        root.descriptor()?;
        let on_miss = match config.on_miss {
            ServerIcebergLocalMetadataMiss::Remote => MissPolicy::Remote,
            ServerIcebergLocalMetadataMiss::Error => MissPolicy::Error,
        };
        Ok(Self { root: Arc::new(root), on_miss, remote })
    }
}

#[typetag::serde(name = "AlgeonLocalMetadataMirrorFactory")]
impl StorageFactory for LocalMetadataMirrorFactory {
    fn build(&self, config: &StorageConfig) -> IcebergResult<Arc<dyn Storage>> {
        Ok(Arc::new(MirrorStorage {
            root: Arc::clone(&self.root),
            on_miss: self.on_miss,
            remote: self.remote.build(config)?,
        }))
    }
}

/// The S3 storage of a catalog with its reads answered from the mirror
/// first.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct MirrorStorage {
    root: Arc<MirrorRoot>,
    on_miss: MissPolicy,
    remote: Arc<dyn Storage>,
}

impl MirrorStorage {
    /// Runs `read` on the mirror file of `location` on the blocking pool.
    /// `None` means the mirror has no file for it.
    async fn local<T: Send + 'static>(
        &self,
        location: &str,
        read: impl FnOnce(MirroredFile) -> io::Result<T> + Send + 'static,
    ) -> IcebergResult<Option<T>> {
        let relative = match mirror_path(location) {
            Ok(Some(relative)) => relative.to_string(),
            Ok(None) => return Ok(None),
            Err(failure) => return Err(local_error(failure, location, None)),
        };
        let root = Arc::clone(&self.root);
        let outcome = spawn_blocking(move || {
            let Some(file) = open_mirrored(&root, &relative)? else {
                return Ok(None);
            };
            read(file).map(Some).map_err(Failed::io)
        })
        .await;
        match outcome {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(Failed { failure, source })) => Err(local_error(failure, location, source)),
            Err(join) => Err(blocking_read_error(join)),
        }
    }

    /// The storage that reads an object the mirror lacks, or the missing
    /// source error when `on_miss` is `error`.
    fn remote_on_miss(&self, location: &str) -> IcebergResult<&Arc<dyn Storage>> {
        match self.on_miss {
            MissPolicy::Remote => Ok(&self.remote),
            MissPolicy::Error => Err(local_error(LocalMetadataFailure::Missing, location, None)),
        }
    }
}

fn blocking_read_error(join: JoinError) -> IcebergError {
    IcebergError::new(IcebergErrorKind::Unexpected, "a read of the local Iceberg metadata mirror did not finish")
        .with_source(join)
}

#[typetag::serde(name = "AlgeonLocalMetadataMirrorStorage")]
#[async_trait]
impl Storage for MirrorStorage {
    async fn exists(&self, path: &str) -> IcebergResult<bool> {
        match self.local(path, |_| Ok(())).await? {
            Some(()) => Ok(true),
            None => match self.on_miss {
                MissPolicy::Remote => self.remote.exists(path).await,
                MissPolicy::Error => Ok(false),
            },
        }
    }

    async fn metadata(&self, path: &str) -> IcebergResult<FileMetadata> {
        match self.local(path, |mirrored| Ok(mirrored.size)).await? {
            Some(size) => Ok(FileMetadata { size }),
            None => self.remote_on_miss(path)?.metadata(path).await,
        }
    }

    async fn read(&self, path: &str) -> IcebergResult<Bytes> {
        let read = |mut mirrored: MirroredFile| {
            let mut bytes = Vec::with_capacity(usize::try_from(mirrored.size).unwrap_or_default());
            mirrored.file.read_to_end(&mut bytes)?;
            Ok(Bytes::from(bytes))
        };
        match self.local(path, read).await? {
            Some(bytes) => Ok(bytes),
            None => self.remote_on_miss(path)?.read(path).await,
        }
    }

    async fn reader(&self, path: &str) -> IcebergResult<Box<dyn FileRead>> {
        match self.local(path, |mirrored| Ok(mirrored.file)).await? {
            Some(file) => Ok(Box::new(MirroredFileRead { file: Arc::new(file), location: path.to_string() })),
            None => self.remote_on_miss(path)?.reader(path).await,
        }
    }

    async fn write(&self, path: &str, bs: Bytes) -> IcebergResult<()> {
        self.remote.write(path, bs).await
    }

    async fn writer(&self, path: &str) -> IcebergResult<Box<dyn FileWrite>> {
        self.remote.writer(path).await
    }

    async fn delete(&self, path: &str) -> IcebergResult<()> {
        self.remote.delete(path).await
    }

    async fn delete_prefix(&self, path: &str) -> IcebergResult<()> {
        self.remote.delete_prefix(path).await
    }

    async fn delete_stream(&self, paths: BoxStream<'static, String>) -> IcebergResult<()> {
        self.remote.delete_stream(paths).await
    }

    /// The input file keeps this storage, so its reads consult the mirror.
    /// The remote storage's own `new_input` would read S3 alone.
    fn new_input(&self, path: &str) -> IcebergResult<InputFile> {
        Ok(InputFile::new(Arc::new(self.clone()), path.to_string()))
    }

    /// An output file belongs to the remote storage alone, so a writer's
    /// existence check and overwrite never see the mirror.
    fn new_output(&self, path: &str) -> IcebergResult<OutputFile> {
        self.remote.new_output(path)
    }
}

/// Ranged reads of one open mirror file.
struct MirroredFileRead {
    file: Arc<File>,
    location: String,
}

#[async_trait]
impl FileRead for MirroredFileRead {
    async fn read(&self, range: Range<u64>) -> IcebergResult<Bytes> {
        let file = Arc::clone(&self.file);
        let outcome = spawn_blocking(move || {
            let length = usize::try_from(range.end.saturating_sub(range.start)).map_err(io::Error::other)?;
            let mut bytes = vec![0; length];
            file.read_exact_at(&mut bytes, range.start)?;
            Ok(Bytes::from(bytes))
        })
        .await;
        match outcome {
            Ok(Ok(bytes)) => Ok(bytes),
            Ok(Err(source)) => {
                let Failed { failure, source } = Failed::io(source);
                Err(local_error(failure, &self.location, source))
            },
            Err(join) => Err(blocking_read_error(join)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        fs::{self, File, Permissions},
        ops::Range,
        os::unix::fs::{PermissionsExt, symlink},
        path::PathBuf,
        sync::{Arc, Mutex},
    };

    use algeon::{
        error::{DataFusionErrorExt, ErrorCode},
        server::{ServerIcebergLocalMetadataConfig, ServerIcebergLocalMetadataMiss},
    };
    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion::catalog::CatalogProvider;
    use futures::stream::BoxStream;
    use iceberg::{
        Catalog, CatalogBuilder, Error as IcebergError, ErrorKind as IcebergErrorKind, NamespaceIdent,
        Result as IcebergResult, TableCreation,
        io::{
            FileIO, FileIOBuilder, FileMetadata, FileRead, FileWrite, InputFile, OutputFile, Storage, StorageConfig,
            StorageFactory,
        },
        memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder},
        spec::{NestedField, PrimitiveType, Schema, Type},
    };
    use serde::{Deserialize, Serialize};
    use tempfile::TempDir;

    use super::LocalMetadataMirrorFactory;
    use crate::{catalog::IcebergCatalogProvider, error::iceberg_error};

    /// The remote storage behind a mirror: objects held in memory, with
    /// every call recorded as `<operation> <location>`.
    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    struct Remote {
        #[serde(skip)]
        objects: Arc<Mutex<HashMap<String, Bytes>>>,
        #[serde(skip)]
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl Remote {
        fn put(&self, location: &str, bytes: &'static [u8]) {
            self.objects.lock().unwrap().insert(location.to_string(), Bytes::from_static(bytes));
        }

        fn object(&self, operation: &str, location: &str) -> IcebergResult<Bytes> {
            self.calls.lock().unwrap().push(format!("{operation} {location}"));
            self.objects
                .lock()
                .unwrap()
                .get(location)
                .cloned()
                .ok_or_else(|| IcebergError::new(IcebergErrorKind::Unexpected, format!("no object {location}")))
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }

        /// The calls so far that did not write.
        fn reads(&self) -> Vec<String> {
            self.calls().into_iter().filter(|call| !call.starts_with("write ")).collect()
        }
    }

    #[typetag::serde(name = "MirrorTestRemoteFactory")]
    impl StorageFactory for Remote {
        fn build(&self, _config: &StorageConfig) -> IcebergResult<Arc<dyn Storage>> {
            Ok(Arc::new(self.clone()))
        }
    }

    #[typetag::serde(name = "MirrorTestRemote")]
    #[async_trait]
    impl Storage for Remote {
        async fn exists(&self, path: &str) -> IcebergResult<bool> {
            Ok(self.object("exists", path).is_ok())
        }

        async fn metadata(&self, path: &str) -> IcebergResult<FileMetadata> {
            Ok(FileMetadata { size: self.object("metadata", path)?.len() as u64 })
        }

        async fn read(&self, path: &str) -> IcebergResult<Bytes> {
            self.object("read", path)
        }

        async fn reader(&self, path: &str) -> IcebergResult<Box<dyn FileRead>> {
            Ok(Box::new(RemoteRead(self.object("reader", path)?)))
        }

        async fn write(&self, path: &str, bs: Bytes) -> IcebergResult<()> {
            self.calls.lock().unwrap().push(format!("write {path}"));
            self.objects.lock().unwrap().insert(path.to_string(), bs);
            Ok(())
        }

        async fn writer(&self, _path: &str) -> IcebergResult<Box<dyn FileWrite>> {
            unimplemented!("the mirror tests write whole objects")
        }

        async fn delete(&self, path: &str) -> IcebergResult<()> {
            self.calls.lock().unwrap().push(format!("delete {path}"));
            Ok(())
        }

        async fn delete_prefix(&self, path: &str) -> IcebergResult<()> {
            self.delete(path).await
        }

        async fn delete_stream(&self, _paths: BoxStream<'static, String>) -> IcebergResult<()> {
            unimplemented!("the mirror tests delete single objects")
        }

        fn new_input(&self, path: &str) -> IcebergResult<InputFile> {
            Ok(InputFile::new(Arc::new(self.clone()), path.to_string()))
        }

        fn new_output(&self, path: &str) -> IcebergResult<OutputFile> {
            Ok(OutputFile::new(Arc::new(self.clone()), path.to_string()))
        }
    }

    struct RemoteRead(Bytes);

    #[async_trait]
    impl FileRead for RemoteRead {
        async fn read(&self, range: Range<u64>) -> IcebergResult<Bytes> {
            Ok(self.0.slice(range.start as usize..range.end as usize))
        }
    }

    /// A mirror root inside a temporary directory, in front of a [`Remote`].
    struct Mirror {
        dir: TempDir,
        remote: Remote,
        factory: Arc<LocalMetadataMirrorFactory>,
        storage: Arc<dyn Storage>,
    }

    impl Mirror {
        fn new(on_miss: ServerIcebergLocalMetadataMiss) -> Self {
            let dir = tempfile::tempdir().unwrap();
            fs::create_dir(dir.path().join("root")).unwrap();
            let remote = Remote::default();
            let config = ServerIcebergLocalMetadataConfig { directory: dir.path().join("root"), on_miss };
            let factory = Arc::new(LocalMetadataMirrorFactory::open(&config, Arc::new(remote.clone())).unwrap());
            let storage = factory.build(&StorageConfig::new()).unwrap();
            Self { dir, remote, factory, storage }
        }

        fn path(&self, relative: &str) -> PathBuf {
            self.dir.path().join("root").join(relative)
        }

        fn write(&self, relative: &str, bytes: &[u8]) {
            let path = self.path(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }

        /// The outcome of each read path for `location`: existence, size,
        /// whole file and ranged reader.
        async fn read_paths(&self, location: &str) -> [IcebergResult<String>; 4] {
            let text = |bytes: Bytes| String::from_utf8(bytes.to_vec()).unwrap();
            let ranged = async {
                let reader = self.storage.reader(location).await?;
                let size = self.storage.metadata(location).await?.size;
                reader.read(0..size).await
            };
            [
                self.storage.exists(location).await.map(|exists| exists.to_string()),
                self.storage.metadata(location).await.map(|metadata| metadata.size.to_string()),
                self.storage.read(location).await.map(text),
                ranged.await.map(text),
            ]
        }
    }

    /// The adapter code and `local_metadata_failure` fact of a failed read.
    fn classify(source: IcebergError) -> (ErrorCode, Option<String>) {
        let error = iceberg_error("test", "failed", source);
        (error.code(), error.fact_value("local_metadata_failure").map(str::to_string))
    }

    fn failures(outcomes: [IcebergResult<String>; 4]) -> Vec<(ErrorCode, Option<String>)> {
        outcomes.into_iter().map(|outcome| classify(outcome.expect_err("the read must fail"))).collect()
    }

    #[tokio::test]
    async fn a_mirrored_file_answers_every_read_path_and_scheme_alias_without_a_remote_call() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Remote);
        mirror.write("bucket/table/metadata/snap-1.avro", b"mirrored");
        mirror.remote.put("s3://bucket/table/metadata/snap-1.avro", b"remote copy");

        for scheme in ["s3", "s3a", "s3n"] {
            let location = format!("{scheme}://bucket/table/metadata/snap-1.avro");
            let outcomes = mirror.read_paths(&location).await.map(Result::unwrap);
            assert_eq!(outcomes, ["true", "8", "mirrored", "mirrored"], "{location}");
            // The input file must keep the mirror in front of the remote.
            let input = mirror.storage.new_input(&location).unwrap();
            assert_eq!(input.read().await.unwrap(), "mirrored", "{location}");
            assert_eq!(input.reader().await.unwrap().read(2..6).await.unwrap(), "rror", "{location}");
        }
        assert_eq!(mirror.remote.calls(), Vec::<String>::new());
    }

    /// The key holds `AccessDenied`, which the AWS marker search would take
    /// for a credential failure if the mirror cause did not decide first.
    #[tokio::test]
    async fn a_file_the_mirror_lacks_is_read_remotely_without_a_copy_or_fails_without_a_remote_call() {
        let location = "s3://bucket/AccessDenied/metadata/new.avro";

        let lenient = Mirror::new(ServerIcebergLocalMetadataMiss::Remote);
        lenient.remote.put(location, b"remote");
        let outcomes = lenient.read_paths(location).await.map(Result::unwrap);
        assert_eq!(outcomes, ["true", "6", "remote", "remote"]);
        let calls = ["exists", "metadata", "read", "reader", "metadata"].map(|call| format!("{call} {location}"));
        assert_eq!(lenient.remote.calls(), calls);
        assert!(!lenient.path("bucket").exists(), "the remote read must not fill the mirror");

        let strict = Mirror::new(ServerIcebergLocalMetadataMiss::Error);
        strict.remote.put(location, b"remote");
        let [exists, reads @ ..] = strict.read_paths(location).await;
        assert_eq!(exists.unwrap(), "false");
        for read in reads {
            let error = iceberg_error("test", "failed", read.expect_err("the read must fail"));
            assert_eq!(error.code(), ErrorCode::SourceObjectNotFound, "{error}");
            assert_eq!(error.fact_value("metadata_location"), Some(location), "{error}");
            let log_safe = error.facts().log_safe_projection().retained_entries();
            assert_eq!(log_safe, [("local_metadata_failure".to_string(), "missing".to_string())], "{error}");
        }
        assert_eq!(strict.remote.calls(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn percent_encoded_and_decoded_keys_name_different_mirror_files() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Error);
        mirror.write("bucket/table/metadata/a%3Db.avro", b"encoded");
        assert_eq!(mirror.storage.read("s3://bucket/table/metadata/a%3Db.avro").await.unwrap(), "encoded");
        let decoded = mirror.storage.read("s3://bucket/table/metadata/a=b.avro").await.unwrap_err();
        assert_eq!(classify(decoded), (ErrorCode::SourceObjectNotFound, Some("missing".to_string())));

        mirror.write("bucket/table/metadata/a=b.avro", b"decoded");
        assert_eq!(mirror.storage.read("s3://bucket/table/metadata/a=b.avro").await.unwrap(), "decoded");
        assert_eq!(mirror.storage.read("s3://bucket/table/metadata/a%3Db.avro").await.unwrap(), "encoded");
    }

    /// Each location has a readable remote object, so a fallback to the
    /// remote would succeed and show as a recorded call.
    #[tokio::test]
    async fn unsafe_and_broken_mirror_files_fail_every_read_path_without_a_remote_call() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Remote);
        fs::write(mirror.dir.path().join("outside.avro"), b"outside").unwrap();
        mirror.write("bucket/real.avro", b"real");
        mirror.write("bucket/empty.avro", b"");
        mirror.write("bucket/locked.avro", b"locked");
        fs::create_dir(mirror.path("bucket/directory.avro")).unwrap();
        symlink(mirror.path("bucket/real.avro"), mirror.path("bucket/link.avro")).unwrap();
        symlink(mirror.path("bucket"), mirror.path("alias")).unwrap();
        fs::set_permissions(mirror.path("bucket/locked.avro"), Permissions::from_mode(0o000)).unwrap();

        let mut cases = vec![
            ("s3://bucket/../outside.avro", ErrorCode::SourceDependencyFailure, "unsafe_path"),
            ("s3://bucket/link.avro", ErrorCode::SourceDependencyFailure, "unsafe_path"),
            ("s3://alias/real.avro", ErrorCode::SourceDependencyFailure, "unsafe_path"),
            ("s3://bucket/directory.avro", ErrorCode::SourceDependencyFailure, "not_regular_file"),
            ("s3://bucket/empty.avro", ErrorCode::SourceDependencyFailure, "empty_file"),
        ];
        // A privileged test process can read a file without permission bits.
        if File::open(mirror.path("bucket/locked.avro")).is_err() {
            cases.push(("s3://bucket/locked.avro", ErrorCode::SourceAccessDenied, "permission_denied"));
        }
        for (location, code, failure) in cases {
            mirror.remote.put(location, b"remote");
            let expected = (code, Some(failure.to_string()));
            assert_eq!(failures(mirror.read_paths(location).await), vec![expected; 4], "{location}");
        }
        assert_eq!(mirror.remote.calls(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn writes_and_deletes_reach_the_remote_storage_and_leave_the_mirror_alone() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Remote);
        let location = "s3://bucket/table/metadata/v1.metadata.json";
        mirror.write("bucket/table/metadata/v1.metadata.json", b"mirrored");

        let output = mirror.storage.new_output(location).unwrap();
        assert!(!output.exists().await.unwrap(), "an output file must not see the mirror's copy");
        output.write(Bytes::from_static(b"written")).await.unwrap();
        mirror.storage.delete(location).await.unwrap();

        assert_eq!(mirror.remote.calls(), ["exists", "write", "delete"].map(|call| format!("{call} {location}")));
        assert_eq!(fs::read(mirror.path("bucket/table/metadata/v1.metadata.json")).unwrap(), b"mirrored");
    }

    #[tokio::test]
    async fn a_deserialized_file_io_reads_the_same_mirror() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Error);
        mirror.write("bucket/table/metadata/snap-1.avro", b"mirrored");
        let factory = Arc::clone(&mirror.factory) as Arc<dyn StorageFactory>;
        let serialized = FileIOBuilder::new(factory).build().serialize_all().unwrap();
        let file_io = FileIO::deserialize_all(&serialized).unwrap();
        let input = file_io.new_input("s3://bucket/table/metadata/snap-1.avro").unwrap();
        assert_eq!(input.read().await.unwrap(), "mirrored");
    }

    /// A memory catalog reads a table's metadata JSON through its FileIO on
    /// every load, as the Glue catalog does.
    #[tokio::test]
    async fn a_metadata_json_the_mirror_lacks_is_a_missing_source_while_the_table_stays_listed() {
        let mirror = Mirror::new(ServerIcebergLocalMetadataMiss::Error);
        let catalog = MemoryCatalogBuilder::default()
            .with_storage_factory(Arc::clone(&mirror.factory) as Arc<dyn StorageFactory>)
            .load("test", HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), "s3://bucket/warehouse".to_string())]))
            .await
            .unwrap();
        let namespace = NamespaceIdent::new("ns".to_string());
        catalog.create_namespace(&namespace, HashMap::new()).await.unwrap();
        let schema = Schema::builder()
            .with_fields(vec![NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into()])
            .build()
            .unwrap();
        let creation = TableCreation::builder().name("people".to_string()).schema(schema).build();
        let table = catalog.create_table(&namespace, creation).await.unwrap();
        let location = table.metadata_location().unwrap().to_string();

        let provider = IcebergCatalogProvider::try_new(Arc::new(catalog), None).await.unwrap();
        let schema = provider.schema("ns").unwrap();
        let error = schema.table("people").await.expect_err("the mirror lacks the metadata JSON");
        let error = error.find_algeon_error().unwrap_or_else(|| panic!("not an Algeon error: {error}"));
        assert_eq!(error.code(), ErrorCode::SourceObjectNotFound, "{error}");
        assert_eq!(error.fact_value("local_metadata_failure"), Some("missing"), "{error}");
        assert_eq!(error.fact_value("metadata_location"), Some(location.as_str()), "{error}");
        assert!(schema.table_exist("people"));

        let json = mirror.remote.objects.lock().unwrap()[&location].clone();
        mirror.write(location.strip_prefix("s3://").unwrap(), &json);
        assert!(schema.table("people").await.unwrap().is_some());
        assert_eq!(mirror.remote.reads(), Vec::<String>::new());
    }
}
