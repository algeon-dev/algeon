//! S3 writes that create an object and never replace one.

use std::sync::Arc;

use async_trait::async_trait;
use object_store::{
    ClientOptions, Error as ObjectStoreError, HeaderValue, MultipartUpload, ObjectStore, ObjectStoreExt, PutMode,
    PutPayload, PutResult, Result as ObjectStoreResult, RetryError, UploadPart,
    aws::AmazonS3,
    client::{HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpService, ReqwestConnector},
    path::Path,
};

/// Connects clients that send `If-None-Match: *` with
/// `CompleteMultipartUpload`, for which [`AmazonS3`] has no create mode.
///
/// `AmazonS3` also connects the clients of its credential sources through this
/// type, so the header depends on the request and not on the client. It is not
/// signed. S3 requires a signature only for `Host` and `x-amz-*` headers.
#[derive(Debug)]
pub(super) struct CreateOnlyConnector;

impl HttpConnector for CreateOnlyConnector {
    fn connect(&self, options: &ClientOptions) -> ObjectStoreResult<HttpClient> {
        Ok(HttpClient::new(CreateOnlyClient(ReqwestConnector::default().connect(options)?)))
    }
}

#[derive(Debug)]
struct CreateOnlyClient(HttpClient);

#[async_trait]
impl HttpService for CreateOnlyClient {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        // `CompleteMultipartUpload` is the only `POST` that names an upload.
        let names_upload =
            request.uri().query().is_some_and(|query| query.split('&').any(|pair| pair.starts_with("uploadId=")));
        if request.method() == "POST" && names_upload {
            request.headers_mut().insert("if-none-match", HeaderValue::from_static("*"));
        }
        self.0.execute(request).await
    }
}

/// Writes new objects of one bucket. A write to a key that holds an object
/// fails with [`ObjectStoreError::AlreadyExists`], which the store decides
/// atomically with the write through `If-None-Match: *`.
///
/// A retried request whose first response was lost also fails that way, so an
/// `AlreadyExists` object can be the one this store wrote.
///
/// S3 can also refuse a write because of a concurrent request for the same
/// key. If the key then holds no object, the write fails with
/// [`ObjectStoreError::Generic`], and a new write can succeed.
#[derive(Debug, Clone)]
pub struct S3CreateOnlyStore {
    objects: Arc<AmazonS3>,
}

impl S3CreateOnlyStore {
    /// `objects` must connect through [`CreateOnlyConnector`].
    pub(super) fn new(objects: AmazonS3) -> Self {
        Self { objects: Arc::new(objects) }
    }

    /// Whether `key` holds an object now.
    pub async fn exists(&self, key: &Path) -> ObjectStoreResult<bool> {
        match self.objects.head(key).await {
            Ok(_) => Ok(true),
            Err(ObjectStoreError::NotFound { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Writes `payload` to `key` in one request.
    pub async fn put(&self, key: &Path, payload: PutPayload) -> ObjectStoreResult<PutResult> {
        match self.objects.put_opts(key, payload, PutMode::Create.into()).await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.refused_write(key, error).await),
        }
    }

    /// Starts a multipart upload. The object appears when
    /// [`MultipartUpload::complete`] succeeds. The caller aborts an upload that
    /// it does not complete, because dropping one keeps its parts in the bucket.
    pub async fn put_multipart(&self, key: &Path) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        let upload = self.objects.put_multipart(key).await?;
        Ok(Box::new(CreateOnlyUpload { store: self.clone(), key: key.clone(), upload }))
    }

    /// The error for a conditional write to `key` that failed with `error`.
    async fn refused_write(&self, key: &Path, error: ObjectStoreError) -> ObjectStoreError {
        match error {
            // Stores answer `If-None-Match` with 412, and some with 304.
            ObjectStoreError::Precondition { .. } | ObjectStoreError::NotModified { .. } => {
                ObjectStoreError::AlreadyExists { path: key.to_string(), source: Box::new(error) }
            },
            // `object_store` also maps HTTP 409 to `AlreadyExists`. S3 sends it
            // when a delete of the key finishes during the write, which leaves
            // the key free.
            ObjectStoreError::AlreadyExists { path, source } if source.is::<RetryError>() => {
                match self.exists(key).await {
                    Ok(true) => ObjectStoreError::AlreadyExists { path, source },
                    Ok(false) | Err(_) => ObjectStoreError::Generic { store: "S3", source },
                }
            },
            error => error,
        }
    }
}

#[derive(Debug)]
struct CreateOnlyUpload {
    store: S3CreateOnlyStore,
    key: Path,
    upload: Box<dyn MultipartUpload>,
}

#[async_trait]
impl MultipartUpload for CreateOnlyUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.upload.put_part(data)
    }

    /// On failure the upload stays open until it is aborted. S3 accepts no
    /// second completion after a 409, so a new attempt has to write every part
    /// again.
    async fn complete(&mut self) -> ObjectStoreResult<PutResult> {
        match self.upload.complete().await {
            Ok(result) => Ok(result),
            Err(error) => Err(self.store.refused_write(&self.key, error).await),
        }
    }

    async fn abort(&mut self) -> ObjectStoreResult<()> {
        self.upload.abort().await
    }
}

#[cfg(test)]
mod tests;
