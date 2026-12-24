use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::Mutex,
    thread,
};

use object_store::{RetryConfig, aws::AmazonS3Builder};

use super::*;

const KEY: &str = "out/x.parquet";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Request {
    method: String,
    target: String,
    create_only: bool,
}

/// An S3 bucket and an instance metadata service on one loopback port. Like a
/// cache, the metadata service answers `If-None-Match: *` with 304.
struct Endpoint {
    url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Endpoint {
    /// `write_status` answers `PutObject` and `CompleteMultipartUpload`, and
    /// `key_exists` answers `HeadObject`.
    fn start(write_status: u16, key_exists: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        // The thread ends with the test process.
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let request = read_request(&stream);
                let (status, body) = respond(&request, write_status, key_exists);
                seen.lock().unwrap().push(request);
                write!(
                    stream,
                    "HTTP/1.1 {status} Status\r\nContent-Length: {}\r\nETag: \"tag\"\r\nLast-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\nConnection: close\r\n\r\n{body}",
                    body.len(),
                )
                .unwrap();
            }
        });
        Self { url, requests }
    }

    /// A store without static keys, so it asks the metadata service for them.
    fn store(&self) -> S3CreateOnlyStore {
        let objects = AmazonS3Builder::new()
            .with_bucket_name("bucket")
            .with_region("us-east-1")
            .with_endpoint(&self.url)
            .with_metadata_endpoint(&self.url)
            .with_allow_http(true)
            .with_retry(RetryConfig { max_retries: 0, ..RetryConfig::default() })
            .with_http_connector(CreateOnlyConnector)
            .build()
            .unwrap();
        S3CreateOnlyStore::new(objects)
    }

    fn requests(&self) -> Vec<Request> {
        self.requests.lock().unwrap().clone()
    }
}

fn read_request(stream: &TcpStream) -> Request {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let mut words = line.split_whitespace().map(str::to_string);
    let (method, target) = (words.next().unwrap(), words.next().unwrap());
    let (mut create_only, mut length) = (false, 0);
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        let Some((name, value)) = line.trim_end().split_once(": ") else { break };
        match name.to_ascii_lowercase().as_str() {
            "if-none-match" => create_only = value == "*",
            "content-length" => length = value.parse().unwrap(),
            _ => {},
        }
    }
    reader.read_exact(&mut vec![0; length]).unwrap();
    Request { method, target, create_only }
}

fn respond(request: &Request, write_status: u16, key_exists: bool) -> (u16, &'static str) {
    const ROLE: &str = "/latest/meta-data/iam/security-credentials/";
    let (path, query) = request.target.split_once('?').unwrap_or((&request.target, ""));
    if path.starts_with("/latest/") {
        return match path {
            _ if request.create_only => (304, ""),
            "/latest/api/token" => (200, "token"),
            ROLE => (200, "role"),
            _ => (
                200,
                r#"{"AccessKeyId":"id","SecretAccessKey":"secret","Token":"token","Expiration":"2100-01-01T00:00:00Z"}"#,
            ),
        };
    }
    match request.method.as_str() {
        "HEAD" => (if key_exists { 200 } else { 404 }, ""),
        "DELETE" => (204, ""),
        "PUT" if query.contains("partNumber=") => (200, ""),
        "POST" if !query.contains("uploadId=") => {
            (200, "<InitiateMultipartUploadResult><UploadId>upload</UploadId></InitiateMultipartUploadResult>")
        },
        "POST" if write_status == 200 => {
            (200, "<CompleteMultipartUploadResult><ETag>tag</ETag></CompleteMultipartUploadResult>")
        },
        _ => (write_status, ""),
    }
}

async fn put_multipart(store: &S3CreateOnlyStore) -> ObjectStoreResult<PutResult> {
    let mut upload = store.put_multipart(&Path::from(KEY)).await?;
    upload.put_part(PutPayload::from_static(b"part")).await?;
    upload.complete().await
}

#[tokio::test]
async fn only_the_requests_that_create_an_object_are_conditional() {
    let endpoint = Endpoint::start(200, false);
    let store = endpoint.store();
    put_multipart(&store).await.unwrap();
    store.put(&Path::from(KEY), PutPayload::from_static(b"object")).await.unwrap();

    let requests = endpoint.requests();
    let conditional: Vec<_> =
        requests.iter().filter(|request| request.create_only).map(|request| request.method.as_str()).collect();
    assert_eq!(conditional, ["POST", "PUT"], "{requests:?}");
    assert!(requests.iter().any(|request| request.target.starts_with("/latest/")), "{requests:?}");
}

#[tokio::test]
async fn a_conflict_means_the_object_exists_only_if_it_does() {
    for (write_status, key_exists, already_exists) in
        [(409, false, false), (409, true, true), (412, true, true), (304, true, true)]
    {
        let endpoint = Endpoint::start(write_status, key_exists);
        let store = endpoint.store();
        let multipart = put_multipart(&store).await.unwrap_err();
        let single = store.put(&Path::from(KEY), PutPayload::from_static(b"object")).await.unwrap_err();
        for error in [multipart, single] {
            let expected = if already_exists {
                matches!(error, ObjectStoreError::AlreadyExists { .. })
            } else {
                matches!(error, ObjectStoreError::Generic { .. })
            };
            assert!(expected, "{write_status}, key exists: {key_exists}: {error:?}");
        }
    }
}
