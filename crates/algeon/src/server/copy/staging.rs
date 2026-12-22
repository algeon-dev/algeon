//! The object store a `COPY` writes through. It keeps the finished output
//! aside, so a failed or cancelled statement leaves no target behind.

use std::{
    fmt,
    io::ErrorKind,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
};

use async_trait::async_trait;
use datafusion::object_store::{
    CopyOptions, Error as ObjectStoreError, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as ObjectStoreResult,
    UploadPart, local::LocalFileSystem, path::Path as ObjectPath,
};
use futures::{
    FutureExt, StreamExt,
    stream::{BoxStream, empty},
};
use query_runtime::runtime::S3CreateOnlyStore;
use tokio::{fs, runtime::Handle};
use uuid::Uuid;

use crate::server::coordinator::QueryBackgroundLease;

/// Where the output goes, in the form its writes need.
#[derive(Debug, Clone)]
pub(super) enum OutputStore {
    /// `staged` and `target` are in one directory. A hard link gives the
    /// complete file its target name and fails when that name exists.
    Local {
        files: Arc<LocalFileSystem>,
        staged: ObjectPath,
        target: ObjectPath,
    },
    S3 {
        objects: S3CreateOnlyStore,
        key: ObjectPath,
    },
}

impl OutputStore {
    /// `target` is an absolute path. The staged name starts with a dot and
    /// lacks the `.parquet` extension, so a table over the directory skips it.
    pub(super) fn local(target: &Path) -> ObjectStoreResult<Self> {
        let directory = target.parent().unwrap_or(Path::new("/"));
        Ok(Self::Local {
            files: Arc::new(LocalFileSystem::new().with_fsync(true)),
            staged: ObjectPath::from_absolute_path(directory.join(format!(".copy-{}.tmp", Uuid::new_v4())))?,
            target: ObjectPath::from_absolute_path(target)?,
        })
    }

    async fn put_multipart(&self) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        match self {
            Self::Local { files, staged, .. } => files.put_multipart(staged).await,
            Self::S3 { objects, key } => objects.put_multipart(key).await,
        }
    }

    async fn put(&self, payload: PutPayload) -> ObjectStoreResult<()> {
        match self {
            Self::Local { files, staged, .. } => match files.put(staged, payload).await {
                Ok(_) => self.link_staged().await,
                Err(error) => {
                    self.remove_temporary_files().await;
                    Err(error)
                },
            },
            Self::S3 { objects, key } => objects.put(key, payload).await.map(drop),
        }
    }

    async fn complete(&self, upload: &mut dyn MultipartUpload) -> ObjectStoreResult<()> {
        upload.complete().await?;
        self.link_staged().await
    }

    /// Removes what an upload that did not complete has written.
    async fn discard(&self, mut upload: Box<dyn MultipartUpload>) {
        let aborted = upload.abort().await;
        match self {
            // After a failed completion, `LocalFileSystem` refuses the abort
            // and leaves its file behind.
            Self::Local { .. } => self.remove_temporary_files().await,
            Self::S3 { .. } => {
                if let Err(error) = aborted {
                    tracing::warn!(%error, "failed to abort the multipart upload of a COPY");
                }
            },
        }
    }

    /// Gives a complete staged file its target name.
    async fn link_staged(&self) -> ObjectStoreResult<()> {
        let Self::Local { files, staged, target } = self else {
            return Ok(());
        };
        let linked = files.copy_if_not_exists(staged, target).await;
        self.remove_temporary_files().await;
        linked
    }

    async fn remove_temporary_files(&self) {
        let Self::Local { files, staged, .. } = self else {
            return;
        };
        let staged = match files.path_to_filesystem(staged) {
            Ok(staged) => staged,
            Err(error) => {
                tracing::warn!(%error, "failed to locate the temporary file of a COPY");
                return;
            },
        };
        // `LocalFileSystem` writes a new file as `<name>#1` and then renames it.
        let mut partial = staged.clone().into_os_string();
        partial.push("#1");
        for file in [partial, staged.into_os_string()] {
            match fs::remove_file(file).await {
                Ok(()) => {},
                Err(error) if error.kind() == ErrorKind::NotFound => {},
                Err(error) => tracing::warn!(%error, "failed to remove the temporary file of a COPY"),
            }
        }
    }
}

/// A started upload. Dropping it before it completes discards what it wrote
/// in a task of its own, because a dropped S3 upload keeps its parts.
#[derive(Debug)]
struct OpenUpload {
    output: OutputStore,
    upload: Option<Box<dyn MultipartUpload>>,
    work: Arc<QueryBackgroundLease>,
    runtime: Handle,
}

impl OpenUpload {
    async fn start(output: OutputStore, work: Arc<QueryBackgroundLease>) -> ObjectStoreResult<Self> {
        let upload = Some(output.put_multipart().await?);
        Ok(Self { output, upload, work, runtime: Handle::current() })
    }

    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.upload.as_mut().expect("an open upload has not completed").put_part(data)
    }

    async fn complete(mut self) -> ObjectStoreResult<()> {
        let upload = self.upload.as_mut().expect("an open upload has not completed");
        self.output.complete(upload.as_mut()).await?;
        self.upload = None;
        Ok(())
    }
}

impl Drop for OpenUpload {
    fn drop(&mut self) {
        if let Some(upload) = self.upload.take() {
            let output = self.output.clone();
            let work = Arc::clone(&self.work);
            self.runtime.spawn(async move {
                let _work = work;
                output.discard(upload).await;
            });
        }
    }
}

/// Accepts the writes of one file and holds the result until
/// [`Self::publish`]. Dropping the store discards the result.
#[derive(Debug)]
pub(super) struct StagingStore {
    output: OutputStore,
    finished: Arc<Mutex<Option<Finished>>>,
    /// The first storage failure. The Parquet writer turns errors into text,
    /// and this keeps the typed one.
    failure: Arc<Mutex<Option<ObjectStoreError>>>,
    /// Keeps the shutdown drain waiting while the output is written,
    /// published or discarded.
    work: Arc<QueryBackgroundLease>,
}

#[derive(Debug)]
enum Finished {
    Payload(PutPayload),
    Upload(OpenUpload),
}

impl StagingStore {
    pub(super) fn new(output: OutputStore, work: QueryBackgroundLease) -> Self {
        Self { output, finished: Arc::default(), failure: Arc::default(), work: Arc::new(work) }
    }

    pub(super) fn take_failure(&self) -> Option<ObjectStoreError> {
        self.failure.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    /// Makes the finished output visible at the target in one atomic step.
    pub(super) async fn publish(&self) -> ObjectStoreResult<()> {
        let finished = self.finished.lock().unwrap_or_else(PoisonError::into_inner).take();
        match finished {
            Some(Finished::Payload(payload)) => self.output.put(payload).await,
            Some(Finished::Upload(upload)) => upload.complete().await,
            None => Err(staging_error("the writer finished without closing its output")),
        }
    }
}

impl fmt::Display for StagingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CopyStaging")
    }
}

/// Every write is for the one output, so the locations DataFusion passes are
/// not read.
#[async_trait]
impl ObjectStore for StagingStore {
    async fn put_opts(
        &self,
        _location: &ObjectPath,
        payload: PutPayload,
        _options: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        *self.finished.lock().unwrap_or_else(PoisonError::into_inner) = Some(Finished::Payload(payload));
        Ok(staged_result())
    }

    async fn put_multipart_opts(
        &self,
        _location: &ObjectPath,
        _options: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        // A cancelled statement drops this future. The task still receives the
        // upload that S3 creates, and dropping its result aborts the upload.
        let upload = tokio::spawn(OpenUpload::start(self.output.clone(), Arc::clone(&self.work)))
            .await
            .map_err(staging_error)?
            .map_err(|error| record(&self.failure, error))?;
        Ok(Box::new(StagedUpload {
            upload: Some(upload),
            finished: Arc::clone(&self.finished),
            failure: Arc::clone(&self.failure),
        }))
    }

    async fn get_opts(&self, _location: &ObjectPath, _options: GetOptions) -> ObjectStoreResult<GetResult> {
        Err(ObjectStoreError::NotImplemented { operation: "get".to_string(), implementer: self.to_string() })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        let implementer = self.to_string();
        locations
            .map(move |_| {
                Err(ObjectStoreError::NotImplemented {
                    operation: "delete".to_string(),
                    implementer: implementer.clone(),
                })
            })
            .boxed()
    }

    fn list(&self, _prefix: Option<&ObjectPath>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        empty().boxed()
    }

    async fn list_with_delimiter(&self, _prefix: Option<&ObjectPath>) -> ObjectStoreResult<ListResult> {
        Err(ObjectStoreError::NotImplemented { operation: "list".to_string(), implementer: self.to_string() })
    }

    async fn copy_opts(&self, _from: &ObjectPath, _to: &ObjectPath, _options: CopyOptions) -> ObjectStoreResult<()> {
        Err(ObjectStoreError::NotImplemented { operation: "copy".to_string(), implementer: self.to_string() })
    }
}

/// Forwards parts to the real upload and sets it aside instead of completing
/// it.
#[derive(Debug)]
struct StagedUpload {
    upload: Option<OpenUpload>,
    finished: Arc<Mutex<Option<Finished>>>,
    failure: Arc<Mutex<Option<ObjectStoreError>>>,
}

#[async_trait]
impl MultipartUpload for StagedUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let Some(upload) = &mut self.upload else {
            return async { Err(staging_error("the output is already closed")) }.boxed();
        };
        let part = upload.put_part(data);
        let failure = Arc::clone(&self.failure);
        async move { part.await.map_err(|error| record(&failure, error)) }.boxed()
    }

    async fn complete(&mut self) -> ObjectStoreResult<PutResult> {
        let upload = self.upload.take().ok_or_else(|| staging_error("the output is already closed"))?;
        *self.finished.lock().unwrap_or_else(PoisonError::into_inner) = Some(Finished::Upload(upload));
        Ok(staged_result())
    }

    async fn abort(&mut self) -> ObjectStoreResult<()> {
        self.upload = None;
        Ok(())
    }
}

/// Keeps the first typed failure and returns the text form of `error`.
fn record(failure: &Mutex<Option<ObjectStoreError>>, error: ObjectStoreError) -> ObjectStoreError {
    let text = staging_error(error.to_string());
    failure.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(error);
    text
}

fn staged_result() -> PutResult {
    PutResult { e_tag: None, version: None, extensions: Default::default() }
}

fn staging_error(message: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ObjectStoreError {
    ObjectStoreError::Generic { store: "CopyStaging", source: message.into() }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tokio::task::yield_now;

    use super::*;
    use crate::server::coordinator::test_support::executing_query;

    /// `LocalFileSystem` cannot rename its partial file over a directory, so
    /// it fails after it has given up the file.
    #[tokio::test]
    async fn a_failed_local_publication_leaves_no_temporary_file() {
        let (coordinator, query) = executing_query();
        for multipart in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let output = OutputStore::local(&directory.path().join("x.parquet")).unwrap();
            let OutputStore::Local { files, staged, .. } = &output else { unreachable!() };
            let blocked = files.path_to_filesystem(staged).unwrap();
            fs::create_dir(&blocked).unwrap();

            let store = StagingStore::new(output, coordinator.lease_background_work(&query.key).unwrap());
            let location = ObjectPath::from("ignored");
            if multipart {
                let mut upload = store.put_multipart(&location).await.unwrap();
                upload.put_part(PutPayload::from_static(b"part")).await.unwrap();
                upload.complete().await.unwrap();
            } else {
                store.put(&location, PutPayload::from_static(b"object")).await.unwrap();
            }
            store.publish().await.unwrap_err();
            let work = Arc::downgrade(&store.work);
            drop(store);
            while work.strong_count() > 0 {
                yield_now().await;
            }
            let left: Vec<_> = fs::read_dir(&directory).unwrap().map(|entry| entry.unwrap().path()).collect();
            assert_eq!(left, [blocked], "multipart: {multipart}");
        }
    }
}
