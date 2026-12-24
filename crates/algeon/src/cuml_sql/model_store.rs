//! Planning-time model file resolution for `cuml_forest_predict`.

#[cfg(feature = "cuml")]
use std::{
    fs::File,
    os::fd::OwnedFd,
    time::{Instant, SystemTime},
};
use std::{path::PathBuf, sync::Arc};

#[cfg(feature = "cuml")]
use cuml::{ForestModelFormat, ForestOutput, ForestOutputKind, ForestPrecision};
#[cfg(feature = "cuml")]
use query_engine::native_error::cuml_query_error;
#[cfg(feature = "cuml")]
use query_planning::plan::{
    MlForestModelCacheOutcome, MlForestModelDigest, MlForestModelFacts, MlForestOutputContract, MlForestPrecision,
};
use query_planning::plan::{MlForestModelFormat, MlForestModelSnapshot};
use query_runtime::runtime::GpuFunctionMetrics;
#[cfg(feature = "cuml")]
use query_runtime::runtime::{GpuCacheOutcome, GpuFunctionCache};

use super::{
    CumlModelStoreConfig, CumlOperation, CumlValidatedOptions,
    error::{feature_disabled, invalid_call},
};
#[cfg(feature = "cuml")]
use super::{
    error::invalid_option,
    forest_features::{UnreadableFeatureNames, read_feature_names},
    model_cache::{ForestModelCache, ParsedForestModel},
};
use crate::error::{Error, ErrorCode, Result};

/// Configuration key that supplies the models root, as the server reports it
/// in `config_field` and the `required_option` rejection fact.
pub(super) const MODELS_ROOT_OPTION: &str = "models.root";

#[cfg(feature = "cuml")]
const INSPECT: &str = "algeon_datafusion.cuml_sql.inspect_forest_model";

/// Rejection text for a forest call or validation without a models root. It
/// names both configuration surfaces, because the same session code serves the
/// server and embedded sessions.
pub(super) const MODEL_ROOT_UNCONFIGURED_MESSAGE: &str = "cuml_forest_predict requires a models root: set `root` in the \
     `[models]` table of the server configuration file, or `CumlSqlConfig::model_store` for an embedded session";

/// Output the SQL `output` option requests from a forest model.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ForestOutputRequest {
    Scores,
    ClassIndex,
}

/// How the columns of a wide input map to model features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForestFeatureBinding {
    /// By the names the model file stores; by position when it stores none.
    Name,
    Position,
}

/// Validated model options of one call.
#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "cuml"), expect(dead_code, reason = "only the cuml model loader reads the reference"))]
pub(crate) struct ForestModelReference {
    pub(crate) path: String,
    pub(crate) format: MlForestModelFormat,
    pub(crate) output: ForestOutputRequest,
    pub(crate) feature_binding: ForestFeatureBinding,
}

/// Models root that `cuml_forest_predict` reads model files from.
///
/// Every file reachable beneath the root, including hard links and bind
/// mounts placed there, is trusted as a model source, so the root must not be
/// writable by untrusted users. Symlinks must be relative and stay beneath
/// the root. Each planning pass (`GetFlightInfo`, `DoGet`, and prepared
/// statement creation) resolves the named file synchronously. The first pass
/// that sees a file's content also reads and parses it, so its latency grows
/// with model size; later passes use the parsed model in the cache.
#[derive(Debug)]
pub(crate) struct CumlModelStore {
    /// Canonical absolute directory at install time.
    root: PathBuf,
    max_model_bytes: u64,
    cache_limit_bytes: u64,
    #[cfg(feature = "cuml")]
    cache: ForestModelCache,
    /// `O_PATH` descriptor of `root` opened at install. Model paths resolve
    /// beneath this directory inode, so renaming the root or swapping a
    /// symlink among its ancestors after install cannot move the anchor.
    #[cfg(feature = "cuml")]
    root_fd: OwnedFd,
    /// Counts the model cache lookups of the backend the session was installed
    /// on. Absent without a backend.
    #[cfg(feature = "cuml")]
    metrics: Option<GpuFunctionMetrics>,
}

/// Installations compare by configuration; the descriptor identity and the
/// cached models are not part of it.
impl PartialEq for CumlModelStore {
    fn eq(&self, other: &Self) -> bool {
        (&self.root, self.max_model_bytes, self.cache_limit_bytes)
            == (&other.root, other.max_model_bytes, other.cache_limit_bytes)
    }
}

impl Eq for CumlModelStore {}

impl CumlModelStore {
    pub(crate) fn try_new(
        config: CumlModelStoreConfig,
        #[cfg_attr(not(feature = "cuml"), expect(unused_variables, reason = "no model is loaded without cuML"))]
        metrics: Option<GpuFunctionMetrics>,
    ) -> Result<Self> {
        let invalid = |message: &str| {
            Error::new(ErrorCode::InvalidRequest, "algeon_datafusion.cuml_sql.install", message)
                .with_log_safe_fact("reason", "invalid_model_store")
        };
        if config.max_model_bytes == 0 {
            return Err(invalid("cuML max_model_bytes must be positive"));
        }
        let root = config
            .root
            .canonicalize()
            .map_err(|error| invalid("cuML models root cannot be resolved").with_source(error))?;
        if !root.is_dir() {
            return Err(invalid("cuML models root is not a directory"));
        }
        Ok(Self {
            #[cfg(feature = "cuml")]
            root_fd: open::open_root(&root)
                .map_err(|error| invalid("cuML models root cannot be opened").with_source(error))?,
            root,
            max_model_bytes: config.max_model_bytes,
            cache_limit_bytes: config.cache_limit_bytes,
            #[cfg(feature = "cuml")]
            cache: ForestModelCache::new(config.cache_limit_bytes),
            #[cfg(feature = "cuml")]
            metrics,
        })
    }
}

/// Availability reason of `cuml_forest_predict` in a session without a models
/// root.
pub(super) const MODEL_ROOT_UNCONFIGURED: &str = "model_root_unconfigured";

/// Rejects an operation that reads a model file when this build or session
/// cannot load one: without the cuml feature, or without a models root.
/// Operations without a model pass. The relation planner checks this before it
/// binds arguments, so the reason `gpu_list_functions` reports is the first
/// error such a call returns.
pub(super) fn require_model_store(operation: CumlOperation, store: Option<&CumlModelStore>) -> Result<()> {
    if operation != CumlOperation::ForestPredict {
        return Ok(());
    }
    if !cfg!(feature = "cuml") {
        return Err(feature_disabled(operation));
    }
    if store.is_none() {
        return Err(invalid_call(operation, MODEL_ROOT_UNCONFIGURED, MODEL_ROOT_UNCONFIGURED_MESSAGE)
            .with_log_safe_fact("required_option", MODELS_ROOT_OPTION));
    }
    Ok(())
}

/// Binds the model a validated call names, or `None` for operations without
/// one. The feature and root checks run before any file access.
pub(super) fn bind_operation_model(
    operation: CumlOperation,
    store: Option<&CumlModelStore>,
    options: &CumlValidatedOptions,
) -> Result<Option<Arc<MlForestModelSnapshot>>> {
    let Some(reference) = options.forest_model_reference() else {
        return Ok(None);
    };
    require_model_store(operation, store)?;
    let store = store.expect("require_model_store rejects a model operation without a store");
    load_snapshot(operation, store, reference).map(|snapshot| Some(Arc::new(snapshot)))
}

#[cfg(not(feature = "cuml"))]
fn load_snapshot(
    _operation: CumlOperation,
    _store: &CumlModelStore,
    _reference: &ForestModelReference,
) -> Result<MlForestModelSnapshot> {
    unreachable!("bind_operation_model rejects forest models without the cuml feature")
}

#[cfg(feature = "cuml")]
fn load_snapshot(
    operation: CumlOperation,
    store: &CumlModelStore,
    reference: &ForestModelReference,
) -> Result<MlForestModelSnapshot> {
    let (model, cache_outcome) = resolve_model(operation, store, reference)?;
    // Counted per lookup: planning parses a model once, and the query's later
    // planning passes find it.
    if let Some(metrics) = &store.metrics {
        let outcome = match cache_outcome {
            MlForestModelCacheOutcome::Hit => GpuCacheOutcome::Hit,
            MlForestModelCacheOutcome::Miss => GpuCacheOutcome::Miss,
        };
        metrics.record_cache_lookup(operation.descriptor().sql_function_name, GpuFunctionCache::ForestModel, outcome);
    }
    let info = &model.info;
    let request = match reference.output {
        ForestOutputRequest::Scores => ForestOutput::Scores,
        ForestOutputRequest::ClassIndex => ForestOutput::ClassIndex,
    };
    let output = match info.output_kind(request) {
        Ok(ForestOutputKind::Score) => MlForestOutputContract::Score,
        Ok(ForestOutputKind::ClassIndex { classes }) => MlForestOutputContract::ClassIndex { classes },
        Ok(ForestOutputKind::Vector(width)) => MlForestOutputContract::Vector(width),
        Err(_) => {
            return Err(invalid_option(
                operation,
                "class_index_requires_multiple_outputs",
                Some("output"),
                "output => 'class_index' requires a model with at least two outputs",
            ));
        },
    };
    let facts = MlForestModelFacts {
        num_features: info.num_features,
        num_trees: info.num_trees,
        native_output_stride: info.native_output_stride,
        precision: match info.precision {
            ForestPrecision::Single => MlForestPrecision::Single,
            ForestPrecision::Double => MlForestPrecision::Double,
        },
    };
    let snapshot = MlForestModelSnapshot::new(
        model.digest,
        Arc::clone(&model.checkpoint),
        reference.format,
        facts,
        output,
        cache_outcome,
    )
    .map_err(|error| {
        Error::from_native(INSPECT, "forest model facts are inconsistent with the requested output", error)
    })?;
    if reference.feature_binding == ForestFeatureBinding::Position {
        return Ok(snapshot);
    }
    let names_rejected = || {
        invalid_call(
            operation,
            "model_feature_names_rejected",
            "the model file does not store one readable, distinct name per feature; set feature_binding => 'position' \
             to bind columns in input order",
        )
        .with_log_safe_fact("model_format", reference.format.as_str())
    };
    match &model.feature_names {
        Ok(Some(names)) => {
            snapshot.with_feature_names(Arc::clone(names)).map_err(|error| names_rejected().with_source(error))
        },
        Ok(None) => Ok(snapshot),
        Err(UnreadableFeatureNames) => Err(names_rejected()),
    }
}

/// Finds the parsed model of the named file.
#[cfg(feature = "cuml")]
fn resolve_model(
    operation: CumlOperation,
    store: &CumlModelStore,
    reference: &ForestModelReference,
) -> Result<(Arc<ParsedForestModel>, MlForestModelCacheOutcome)> {
    let file = open::open_model(operation, store, &reference.path)?;
    resolve_file(&store.cache, &file, reference.format, SystemTime::now(), || {
        open::read_bounded(operation, &file, store.max_model_bytes)
    })
}

/// The parsed model of an open file, which `read` returns the content of. The
/// file is read and hashed unless its stamp at `now` proves that a cached
/// model came from the same content.
#[cfg(feature = "cuml")]
fn resolve_file(
    cache: &ForestModelCache,
    file: &File,
    format: MlForestModelFormat,
    now: SystemTime,
    read: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<(Arc<ParsedForestModel>, MlForestModelCacheOutcome)> {
    // The stamp must precede the read. A write after a settled stamp gives the
    // file another one for good, so bytes that changed during the read are
    // recorded under a stamp that no later lookup presents.
    let stamp = open::settled_stamp(file, now)?;
    if let Some(model) = stamp.and_then(|stamp| cache.by_stamp(&stamp, format)) {
        return Ok((model, MlForestModelCacheOutcome::Hit));
    }
    let bytes = read()?;
    let digest = MlForestModelDigest::of(&bytes);
    cache.get_or_parse(digest, format, stamp, || parse_model(&bytes, digest, format))
}

#[cfg(feature = "cuml")]
fn parse_model(bytes: &[u8], digest: MlForestModelDigest, format: MlForestModelFormat) -> Result<ParsedForestModel> {
    let started = Instant::now();
    let native_format = match format {
        MlForestModelFormat::XgboostJson => ForestModelFormat::XgboostJson,
        MlForestModelFormat::XgboostUbjson => ForestModelFormat::XgboostUbjson,
        MlForestModelFormat::XgboostLegacy => ForestModelFormat::XgboostLegacy,
        MlForestModelFormat::LightGbm => ForestModelFormat::LightGbm,
        MlForestModelFormat::TreeliteCheckpoint => ForestModelFormat::TreeliteCheckpoint,
    };
    let (info, checkpoint) = cuml::inspect_forest_model(bytes, native_format).map_err(|error| {
        // The caller sees this text. An importer message can quote the model
        // file, so only a cause with fixed text is passed on.
        let rejection = error.detail_value("rejection").map(str::to_owned);
        let cause = match rejection {
            Some(_) => error.message().to_owned(),
            None => format!("nvForest cannot load it as a single-target {} model", format.as_str()),
        };
        let error = Error::from_native(
            INSPECT,
            "cuml_forest_predict cannot score the model file",
            cuml_query_error(INSPECT, cause, error),
        )
        .with_log_safe_fact("reason", "model_rejected")
        .with_log_safe_fact("model_format", format.as_str());
        match rejection {
            Some(rejection) => error.with_log_safe_fact("rejection", rejection),
            None => error,
        }
    })?;
    let model = ParsedForestModel {
        digest,
        checkpoint: checkpoint.into(),
        info,
        feature_names: read_feature_names(bytes, format).map(|names| names.map(Into::into)),
    };
    tracing::debug!(
        model_digest = %digest,
        model_format = format.as_str(),
        model_bytes = bytes.len(),
        parse_micros = started.elapsed().as_micros() as u64,
        "parsed a forest model file"
    );
    Ok(model)
}

#[cfg(feature = "cuml")]
mod open {
    use std::{
        ffi::CString,
        fs::{File, OpenOptions},
        io::{self, Read},
        mem,
        os::{
            fd::{AsRawFd, FromRawFd, OwnedFd},
            unix::fs::{MetadataExt, OpenOptionsExt},
        },
        path::{Component, Path},
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::CumlModelStore;
    use crate::{
        cuml_sql::{CumlOperation, error::invalid_call, model_cache::FileStamp},
        error::{Error, ErrorCode, Result},
    };

    const OPEN: &str = "algeon_datafusion.cuml_sql.model_store";
    /// `openat2` attempts before a lookup that keeps racing concurrent
    /// renames or mounts is rejected.
    const MAX_RESOLVE_ATTEMPTS: usize = 8;

    /// Opens the models root as an `O_PATH | O_DIRECTORY | O_CLOEXEC`
    /// descriptor; `std` adds `O_CLOEXEC`, and `O_PATH` ignores the read mode.
    pub(super) fn open_root(root: &Path) -> io::Result<OwnedFd> {
        OpenOptions::new().read(true).custom_flags(libc::O_PATH | libc::O_DIRECTORY).open(root).map(OwnedFd::from)
    }

    /// Opens a model file named relative to the models root for reading.
    ///
    /// The path resolves with `openat2(RESOLVE_BENEATH)` from the root
    /// descriptor opened at install, so the kernel rejects `..` escapes, absolute symlinks, and
    /// relative symlinks leaving the root with `EXDEV` before it looks up
    /// anything outside the root. Relative symlinks that stay beneath the root
    /// resolve normally. The resolved file is held as an `O_PATH` descriptor,
    /// which opens no device and never blocks on a FIFO; only a regular file
    /// within `max_model_bytes` is then reopened for reading.
    pub(super) fn open_model(operation: CumlOperation, store: &CumlModelStore, relative: &str) -> Result<File> {
        let rejected = |rejection: &'static str, message: &str| -> Error {
            invalid_call(operation, "model_path_rejected", message)
                .with_log_safe_fact("rejection", rejection)
                .with_fact("model", relative)
        };
        if relative.is_empty() || relative.contains('\0') {
            return Err(rejected("invalid_path", "model path must be a non-empty path without NUL bytes"));
        }
        for component in Path::new(relative).components() {
            match component {
                Component::Normal(_) | Component::CurDir => {},
                Component::ParentDir => {
                    return Err(rejected("parent_component", "model path must not contain '..'"));
                },
                Component::RootDir | Component::Prefix(_) => {
                    return Err(rejected("absolute_path", "model path must be relative to the models root"));
                },
            }
        }
        let path = open_beneath(&store.root_fd, relative.as_bytes()).map_err(|error| match error.raw_os_error() {
            Some(libc::EXDEV) => rejected("outside_root", "model path resolves outside the models root"),
            Some(libc::ENOENT | libc::ENOTDIR) => {
                rejected("not_found", "model file does not exist under the models root")
            },
            Some(libc::EACCES) => rejected("permission_denied", "model file is not readable"),
            Some(libc::ELOOP) => rejected("symlink_loop", "model path has too many levels of symbolic links"),
            Some(libc::ENAMETOOLONG) => rejected("name_too_long", "model path or one of its components is too long"),
            Some(libc::EAGAIN | libc::EINTR) => rejected(
                "resolution_retry_exhausted",
                "model path lookup kept racing concurrent renames or mounts under the models root",
            ),
            // Seccomp filters report a blocked syscall as EPERM.
            Some(libc::ENOSYS | libc::EPERM) => Error::new(
                ErrorCode::Internal,
                OPEN,
                "openat2 is unavailable (ENOSYS/EPERM); model files require Linux 5.6+",
            )
            .with_log_safe_fact("reason", "openat2_unavailable")
            .with_source(error),
            _ => io_error("failed to resolve the model path", error),
        })?;
        let path = File::from(path);
        let metadata = path.metadata().map_err(|error| io_error("failed to stat the model file", error))?;
        if !metadata.is_file() {
            return Err(rejected("not_regular_file", "model path is not a regular file"));
        }
        if metadata.len() > store.max_model_bytes {
            return Err(too_large(operation, store.max_model_bytes));
        }
        // Reopening the O_PATH descriptor's magic link yields the same inode
        // without resolving the path again.
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
            .open(format!("/proc/self/fd/{}", path.as_raw_fd()))
            .map_err(|error| match error.raw_os_error() {
                Some(libc::EACCES) => rejected("permission_denied", "model file is not readable"),
                _ => io_error("failed to open the model file", error),
            })?;
        let opened = file.metadata().map_err(|error| io_error("failed to stat the model file", error))?;
        if (opened.dev(), opened.ino()) != (metadata.dev(), metadata.ino()) {
            return Err(Error::new(ErrorCode::Internal, OPEN, "reopened model file is a different inode"));
        }
        Ok(file)
    }

    /// The stamp that identifies the file's current content, or `None` when
    /// its times cannot prove that: on a file system whose times this kernel
    /// does not maintain alone, such as NFS or FUSE, and soon after a change.
    /// `now` must not be later than the call.
    pub(super) fn settled_stamp(file: &File, now: SystemTime) -> Result<Option<FileStamp>> {
        let stat = |error| io_error("failed to stat the model file", error);
        // SAFETY: `statfs` is plain integers, so the all-zero value is valid.
        let mut file_system: libc::statfs = unsafe { mem::zeroed() };
        // SAFETY: the descriptor is open and the call only writes `file_system`.
        if unsafe { libc::fstatfs(file.as_raw_fd(), &raw mut file_system) } != 0 {
            return Err(stat(io::Error::last_os_error()));
        }
        let metadata = file.metadata().map_err(stat)?;
        let stamp = FileStamp {
            device: metadata.dev(),
            inode: metadata.ino(),
            bytes: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        };
        // A clock before the epoch counts as time zero, which settles no file.
        let now = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
        let kernel_keeps_times =
            matches!(file_system.f_type, libc::EXT4_SUPER_MAGIC | libc::XFS_SUPER_MAGIC | libc::BTRFS_SUPER_MAGIC);
        Ok((kernel_keeps_times && stamp.settled(now)).then_some(stamp))
    }

    /// `openat2(2)` with `O_PATH | O_CLOEXEC` and
    /// `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS`, relative to `directory`.
    fn open_beneath(directory: &OwnedFd, path: &[u8]) -> io::Result<OwnedFd> {
        let path = CString::new(path).map_err(io::Error::other)?;
        // `open_how` is non-exhaustive; the kernel requires unused bytes to be zero.
        // SAFETY: `open_how` is plain integers, so the all-zero value is valid.
        let mut how: libc::open_how = unsafe { mem::zeroed() };
        how.flags = (libc::O_PATH | libc::O_CLOEXEC) as u64;
        how.resolve = libc::RESOLVE_BENEATH | libc::RESOLVE_NO_MAGICLINKS;
        let mut error = io::Error::from_raw_os_error(libc::EAGAIN);
        for _ in 0..MAX_RESOLVE_ATTEMPTS {
            // SAFETY: `path` is NUL-terminated and `how` outlives the call with
            // its exact size passed.
            let fd = unsafe {
                libc::syscall(
                    libc::SYS_openat2,
                    directory.as_raw_fd(),
                    path.as_ptr(),
                    &raw const how,
                    mem::size_of::<libc::open_how>(),
                )
            };
            if fd >= 0 {
                // SAFETY: a successful openat2 returns a new descriptor this
                // function owns; descriptors fit in `c_int`.
                return Ok(unsafe { OwnedFd::from_raw_fd(fd as libc::c_int) });
            }
            error = io::Error::last_os_error();
            // RESOLVE_BENEATH fails with EAGAIN when a concurrent rename or
            // mount could have raced the lookup; the retry resolves afresh.
            if !matches!(error.raw_os_error(), Some(libc::EAGAIN | libc::EINTR)) {
                return Err(error);
            }
        }
        Err(error)
    }

    pub(super) fn read_bounded(operation: CumlOperation, file: &File, max_model_bytes: u64) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        file.take(max_model_bytes.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|error| io_error("failed to read the model file", error))?;
        // The file can grow between fstat and read.
        if bytes.len() as u64 > max_model_bytes {
            return Err(too_large(operation, max_model_bytes));
        }
        Ok(bytes)
    }

    fn too_large(operation: CumlOperation, max_model_bytes: u64) -> Error {
        invalid_call(operation, "model_too_large", "model file exceeds the configured max_model_bytes")
            .with_log_safe_fact("max_model_bytes", max_model_bytes)
    }

    fn io_error(message: &'static str, error: io::Error) -> Error {
        Error::new(ErrorCode::Internal, OPEN, message).with_source(error)
    }
}

#[cfg(all(test, feature = "cuml"))]
mod tests {
    use std::{
        cell::Cell,
        env,
        fs::{self, File},
        io::Read,
        os::unix::fs::MetadataExt,
        path::{Path, PathBuf},
        time::{Duration, SystemTime},
    };

    use query_planning::plan::{MlForestModelCacheOutcome, MlForestModelDigest, MlForestModelFormat};
    use tempfile::TempDir;

    use super::resolve_file;
    use crate::cuml_sql::model_cache::ForestModelCache;

    const HIT: MlForestModelCacheOutcome = MlForestModelCacheOutcome::Hit;
    const MISS: MlForestModelCacheOutcome = MlForestModelCacheOutcome::Miss;

    /// A model file, and the cache of the store that serves it.
    struct ModelFile {
        cache: ForestModelCache,
        path: PathBuf,
        _directory: TempDir,
    }

    impl ModelFile {
        fn new() -> Self {
            // Build output is on a disk file system, whose times the kernel
            // maintains. The default temporary directory can be a tmpfs.
            let build_output = env::current_exe().unwrap().parent().unwrap().to_path_buf();
            let directory = tempfile::tempdir_in(build_output).unwrap();
            let path = directory.path().join("model.json");
            let fixture = "../../components/cuml/algeon-cuml/tests/fixtures/forest/xgb_binary_logistic.json";
            fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture), &path).unwrap();
            Self { cache: ForestModelCache::new(1 << 20), path, _directory: directory }
        }

        /// Resolves the file as if `later` had passed since its last change.
        /// Returns the digest, the cache outcome and whether the file was read.
        fn resolve(
            &self,
            later: Duration,
            read: impl Fn(&File) -> Vec<u8>,
        ) -> (MlForestModelDigest, MlForestModelCacheOutcome, bool) {
            let file = File::open(&self.path).unwrap();
            let was_read = Cell::new(false);
            let (model, outcome) =
                resolve_file(&self.cache, &file, MlForestModelFormat::XgboostJson, SystemTime::now() + later, || {
                    was_read.set(true);
                    Ok(read(&file))
                })
                .unwrap();
            (model.digest, outcome, was_read.get())
        }

        /// Writes the file in place. The tests do not wait out the settle time,
        /// so the write repeats until the kernel's coarse clock has moved on.
        fn rewrite(&self, content: &[u8]) {
            let changed = || {
                let metadata = fs::metadata(&self.path).unwrap();
                (metadata.ctime(), metadata.ctime_nsec())
            };
            let before = changed();
            while changed() == before {
                fs::write(&self.path, content).unwrap();
            }
        }

        fn content(&self) -> Vec<u8> {
            fs::read(&self.path).unwrap()
        }

        /// The current content with its last digit changed, so the size stays.
        fn other_content(&self) -> Vec<u8> {
            let mut content = self.content();
            let digit = content.iter().rposition(u8::is_ascii_digit).unwrap();
            content[digit] = if content[digit] == b'0' { b'1' } else { b'0' };
            content
        }
    }

    fn read_all(mut file: &File) -> Vec<u8> {
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        bytes
    }

    /// Long enough for a file that was just written to count as unchanged.
    const SETTLED: Duration = Duration::from_secs(90);

    #[test]
    fn an_unchanged_file_is_read_once_after_it_settles() {
        let model = ModelFile::new();
        let digest = MlForestModelDigest::of(&model.content());
        let recent = Duration::from_secs(30);
        assert_eq!(model.resolve(recent, read_all), (digest, MISS, true));
        assert_eq!(model.resolve(recent, read_all), (digest, HIT, true), "a later write could leave the same stamp");
        assert_eq!(model.resolve(SETTLED, read_all), (digest, HIT, true), "the first settled stamp needs a read");
        assert_eq!(model.resolve(SETTLED, read_all), (digest, HIT, false));
    }

    #[test]
    fn new_content_of_equal_size_and_modification_time_is_read() {
        let model = ModelFile::new();
        let original = MlForestModelDigest::of(&model.content());
        let modified = fs::metadata(&model.path).unwrap().modified().unwrap();
        model.resolve(SETTLED, read_all);
        assert_eq!(model.resolve(SETTLED, read_all), (original, HIT, false));

        let content = model.other_content();
        model.rewrite(&content);
        File::options().write(true).open(&model.path).unwrap().set_modified(modified).unwrap();
        let metadata = fs::metadata(&model.path).unwrap();
        assert_eq!((metadata.modified().unwrap(), metadata.len()), (modified, content.len() as u64));
        assert_eq!(model.resolve(SETTLED, read_all), (MlForestModelDigest::of(&content), MISS, true));
    }

    #[test]
    fn a_change_during_the_read_is_seen_by_the_next_one() {
        // A write in place after the read returned the old content.
        let model = ModelFile::new();
        let (old, new) = (model.content(), model.other_content());
        let (old_digest, new_digest) = (MlForestModelDigest::of(&old), MlForestModelDigest::of(&new));
        let written = model.resolve(SETTLED, |file| {
            let bytes = read_all(file);
            model.rewrite(&new);
            bytes
        });
        assert_eq!(written, (old_digest, MISS, true));
        assert_eq!(model.resolve(SETTLED, read_all), (new_digest, MISS, true));
        assert_eq!(model.resolve(SETTLED, read_all), (new_digest, HIT, false));

        // Another file renamed over the path before the read. The open file
        // still has the content that its stamp describes.
        let replaced = model.resolve(Duration::ZERO, |file| {
            let staged = model.path.with_extension("new");
            fs::write(&staged, &old).unwrap();
            fs::rename(&staged, &model.path).unwrap();
            read_all(file)
        });
        assert_eq!(replaced, (new_digest, HIT, true));
        assert_eq!(model.resolve(SETTLED, read_all), (old_digest, HIT, true));
        assert_eq!(model.resolve(SETTLED, read_all), (old_digest, HIT, false));
    }
}
