//! A remote lake in process: an S3 service and an Iceberg REST catalog
//! service on loopback that record the requests of the code under test.
//!
//! Tables are written through a memory catalog whose FileIO uses a second,
//! unrecorded endpoint over the same objects. The REST service also reads
//! table metadata JSON through it, so no recorded request comes from the
//! fixture itself.

use std::{
    collections::{BTreeMap, HashMap},
    fs, mem,
    ops::Range,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use algeon::{
    native_exec::S3SourceStorageProfile,
    server::{
        ServerIcebergCatalogConfig, ServerIcebergCatalogKind, ServerIcebergLocalMetadataConfig,
        ServerIcebergLocalMetadataMiss, ServerIcebergRestAuth, ServerIcebergRestCatalogConfig,
    },
};
use algeon_iceberg::IcebergCatalogProvider;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, Request, State},
    http::{
        HeaderMap, Method, StatusCode,
        header::{CONTENT_RANGE, RANGE},
    },
    middleware::{Next, from_fn_with_state},
    response::{IntoResponse, Response},
    routing::{any, get},
    serve,
};
use datafusion::{execution::object_store::ObjectStoreUrl, prelude::SessionContext};
use iceberg::{
    Catalog, CatalogBuilder, ErrorKind, NamespaceIdent, TableIdent,
    io::{S3_ALLOW_ANONYMOUS, S3_ENDPOINT, S3_PATH_STYLE_ACCESS, S3_REGION},
    memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder},
    spec::DataFile,
    table::Table,
};
use iceberg_catalog_rest::{ListNamespaceResponse, ListTablesResponse, LoadTableResult};
use iceberg_storage_opendal::OpenDalStorageFactory;
use query_runtime::runtime::SourceStorageProfile;
use tokio::net::TcpListener;

use crate::support::{
    NAMESPACE, Warehouse, data_file, people_arrow_schema, people_batch, people_schema, write_parquet_bytes,
};

const BUCKET: &str = "lake";
const REGION: &str = "eu-west-2";

#[derive(Debug)]
pub(crate) struct ObjectRequest {
    method: Method,
    bucket: String,
    key: String,
}

impl ObjectRequest {
    pub(crate) fn location(&self) -> String {
        format!("s3://{}/{}", self.bucket, self.key)
    }
}

/// The requests the recorded endpoints received, split by what they read.
#[derive(Debug, Default)]
pub(crate) struct Requests {
    /// Method and path of each catalog API request.
    catalog: Vec<(Method, String)>,
    /// Object requests under a table's `metadata/` directory.
    pub(crate) metadata: Vec<ObjectRequest>,
    /// Every other object request.
    parquet: Vec<ObjectRequest>,
    /// Requests the services do not implement.
    unexpected: Vec<String>,
}

impl Requests {
    pub(crate) fn table_loads(&self, name: &str) -> usize {
        let load = (Method::GET, format!("/v1/namespaces/{NAMESPACE}/tables/{name}"));
        self.catalog.iter().filter(|request| **request == load).count()
    }

    pub(crate) fn parquet_gets(&self) -> usize {
        self.parquet.iter().filter(|request| request.method == Method::GET).count()
    }
}

/// Object bytes by key.
type Objects = Arc<Mutex<BTreeMap<String, Bytes>>>;

/// One endpoint of the S3 service. `log` is `None` for the fixture's own.
#[derive(Clone)]
struct S3Endpoint {
    objects: Objects,
    log: Option<Arc<Mutex<Requests>>>,
}

/// A warehouse on the in-process S3 service, served by the REST catalog.
pub(crate) struct RemoteLake {
    /// Writes tables through the unrecorded endpoint. Its directory holds
    /// the mirror.
    warehouse: Warehouse,
    objects: Objects,
    log: Arc<Mutex<Requests>>,
    storage: S3SourceStorageProfile,
    catalog_uri: String,
}

impl RemoteLake {
    pub(crate) async fn start() -> Self {
        let objects = Objects::default();
        let log = Arc::new(Mutex::new(Requests::default()));
        let s3 = |log| {
            let endpoint = S3Endpoint { objects: Arc::clone(&objects), log };
            Router::new().route("/{bucket}/{*key}", any(serve_object)).fallback(unexpected_object).with_state(endpoint)
        };
        let recorded_s3 = listen(s3(Some(Arc::clone(&log)))).await;
        let fixture_s3 = listen(s3(None)).await;

        let properties = [
            (S3_ENDPOINT, fixture_s3),
            (S3_REGION, REGION.to_string()),
            (S3_PATH_STYLE_ACCESS, "true".to_string()),
            (S3_ALLOW_ANONYMOUS, "true".to_string()),
            (MEMORY_CATALOG_WAREHOUSE, format!("s3://{BUCKET}/warehouse")),
        ];
        let properties = properties.into_iter().map(|(key, value)| (key.to_string(), value)).collect();
        let catalog = MemoryCatalogBuilder::default()
            .with_storage_factory(Arc::new(OpenDalStorageFactory::S3 { customized_credential_load: None }))
            .load("backing", properties)
            .await
            .unwrap();
        catalog.create_namespace(&NamespaceIdent::new(NAMESPACE.to_string()), HashMap::new()).await.unwrap();
        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        let rest = Router::new()
            .route("/v1/config", get(rest_config))
            .route("/v1/namespaces", get(rest_namespaces))
            .route("/v1/namespaces/{namespace}/tables", get(rest_tables))
            .route("/v1/namespaces/{namespace}/tables/{table}", get(rest_table))
            .with_state(Arc::clone(&catalog))
            .layer(from_fn_with_state(Arc::clone(&log), record_catalog_request));

        Self {
            warehouse: Warehouse { dir: tempfile::tempdir().unwrap(), catalog },
            objects,
            log,
            storage: S3SourceStorageProfile::default_chain()
                .with_endpoint(recorded_s3)
                .with_region(REGION)
                .with_path_style_access(true)
                .with_unsigned_requests(),
            catalog_uri: listen(rest).await,
        }
    }

    /// The unpartitioned table `people` with ids 1, 2 and 101, 102 in two
    /// data files, each appended by its own snapshot.
    pub(crate) async fn people(&self) -> Table {
        let table = self.warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
        let table = self.append_people(&table, &[1, 2]).await;
        self.append_people(&table, &[101, 102]).await
    }

    /// Commits one data file of [`people_batch`] rows with ids `ids`.
    pub(crate) async fn append_people(&self, table: &Table, ids: &[i64]) -> Table {
        let bytes = write_parquet_bytes(&people_batch(&people_arrow_schema(Some([1, 2, 3])), ids));
        let size = bytes.len() as u64;
        let location = format!("{}/data/from-{}.parquet", table.metadata().location(), ids[0]);
        self.objects.lock().unwrap().insert(object_key(&location).to_string(), Bytes::from(bytes));
        let file: DataFile = data_file(&location, size, ids.len() as u64).build().unwrap();
        self.warehouse.append(table, vec![file]).await
    }

    /// Copies every metadata object except the locations `except` into the
    /// mirror.
    pub(crate) fn synchronize(&self, except: &[&str]) {
        for (key, bytes) in self.objects.lock().unwrap().iter().filter(|(key, _)| is_metadata(key)) {
            if except.iter().any(|location| object_key(location) == key) {
                continue;
            }
            let path = self.mirror().join(BUCKET).join(key);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
    }

    fn mirror(&self) -> PathBuf {
        PathBuf::from(self.warehouse.local_path("mirror"))
    }

    /// Whether the mirror has a file for `location`.
    pub(crate) fn is_mirrored(&self, location: &str) -> bool {
        self.mirror().join(BUCKET).join(object_key(location)).exists()
    }

    /// Connects a new catalog and provider and registers them on `ctx` as
    /// `iceberg`, with data files read from the recorded S3 endpoint. The
    /// catalog reads the mirror when `on_miss` is set.
    pub(crate) async fn register(&self, ctx: &SessionContext, on_miss: Option<ServerIcebergLocalMetadataMiss>) {
        let options = ServerIcebergCatalogConfig {
            name: "iceberg".to_string(),
            kind: ServerIcebergCatalogKind::Rest(ServerIcebergRestCatalogConfig {
                uri: self.catalog_uri.clone(),
                warehouse: None,
                prefix: None,
                auth: ServerIcebergRestAuth::None,
            }),
            local_metadata: on_miss
                .map(|on_miss| ServerIcebergLocalMetadataConfig { directory: self.mirror(), on_miss }),
        };
        let provider = IcebergCatalogProvider::connect(&options, Some(&self.storage)).await.unwrap();
        ctx.register_catalog("iceberg", Arc::new(provider));
        let store =
            SourceStorageProfile::s3("lake", self.storage.clone()).build_s3_object_store(BUCKET, REGION).unwrap();
        ctx.register_object_store(ObjectStoreUrl::parse(format!("s3://{BUCKET}")).unwrap().as_ref(), store);
    }

    /// The requests recorded since the last call.
    pub(crate) fn take_requests(&self) -> Requests {
        let requests = mem::take(&mut *self.log.lock().unwrap());
        assert!(requests.unexpected.is_empty(), "requests the fixture does not serve: {requests:?}");
        requests
    }
}

/// The key of a location in the lake's bucket.
fn object_key(location: &str) -> &str {
    location.strip_prefix("s3://").and_then(|rest| rest.strip_prefix(BUCKET)?.strip_prefix('/')).unwrap()
}

fn is_metadata(key: &str) -> bool {
    key.contains("/metadata/")
}

/// Serves `router` on a loopback port until the test's runtime ends.
async fn listen(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { serve(listener, router).await.unwrap() });
    uri
}

/// `PUT` of a whole object, and `GET` of one or of a range of it. The clients
/// under test send nothing else; another method is recorded and refused.
async fn serve_object(
    State(endpoint): State<S3Endpoint>,
    Path((bucket, key)): Path<(String, String)>,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(log) = &endpoint.log {
        let request = ObjectRequest { method: method.clone(), bucket: bucket.clone(), key: key.clone() };
        let mut log = log.lock().unwrap();
        if is_metadata(&key) { log.metadata.push(request) } else { log.parquet.push(request) }
    }
    let mut objects = endpoint.objects.lock().unwrap();
    if method == Method::PUT {
        objects.insert(key, body);
        return StatusCode::OK.into_response();
    }
    if method != Method::GET {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let Some(object) = objects.get(&key).filter(|_| bucket == BUCKET) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match requested_range(&headers, object.len()) {
        None => object.clone().into_response(),
        Some(range) => {
            let content_range = format!("bytes {}-{}/{}", range.start, range.end - 1, object.len());
            (StatusCode::PARTIAL_CONTENT, [(CONTENT_RANGE, content_range)], object.slice(range)).into_response()
        },
    }
}

/// The bytes a `Range` header of the form `a-b` or `-suffix` selects.
fn requested_range(headers: &HeaderMap, size: usize) -> Option<Range<usize>> {
    let range = headers.get(RANGE)?.to_str().unwrap();
    let (first, last) = range.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
    let last = last.parse::<usize>().unwrap();
    Some(match first {
        "" => size.saturating_sub(last)..size,
        first => first.parse().unwrap()..size.min(last + 1),
    })
}

async fn unexpected_object(State(endpoint): State<S3Endpoint>, request: Request) -> StatusCode {
    if let Some(log) = &endpoint.log {
        log.lock().unwrap().unexpected.push(format!("{} {}", request.method(), request.uri()));
    }
    StatusCode::METHOD_NOT_ALLOWED
}

async fn record_catalog_request(State(log): State<Arc<Mutex<Requests>>>, request: Request, next: Next) -> Response {
    log.lock().unwrap().catalog.push((request.method().clone(), request.uri().path().to_string()));
    next.run(request).await
}

async fn rest_config() -> impl IntoResponse {
    Json(HashMap::from([("defaults", HashMap::<String, String>::new()), ("overrides", HashMap::new())]))
}

async fn rest_namespaces(State(catalog): State<Arc<dyn Catalog>>) -> impl IntoResponse {
    let namespaces = catalog.list_namespaces(None).await.unwrap();
    Json(ListNamespaceResponse { namespaces, next_page_token: None })
}

async fn rest_tables(State(catalog): State<Arc<dyn Catalog>>, Path(namespace): Path<String>) -> impl IntoResponse {
    let identifiers = catalog.list_tables(&NamespaceIdent::new(namespace)).await.unwrap();
    Json(ListTablesResponse { identifiers, next_page_token: None })
}

/// The client maps the 404 status alone to a missing table.
async fn rest_table(
    State(catalog): State<Arc<dyn Catalog>>,
    Path((namespace, table)): Path<(String, String)>,
) -> Response {
    match catalog.load_table(&TableIdent::new(NamespaceIdent::new(namespace), table)).await {
        Ok(table) => Json(LoadTableResult {
            metadata_location: table.metadata_location().map(str::to_string),
            metadata: table.metadata().clone(),
            config: HashMap::new(),
            storage_credentials: None,
        })
        .into_response(),
        Err(error) if error.kind() == ErrorKind::TableNotFound => StatusCode::NOT_FOUND.into_response(),
        Err(error) => panic!("the backing catalog failed to load a table: {error}"),
    }
}
