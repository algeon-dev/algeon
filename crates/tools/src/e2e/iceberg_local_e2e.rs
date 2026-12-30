//! Explicit E2E for Iceberg REST and Glue catalogs served over Flight SQL.
//!
//! The runner needs the local services of
//! `crates/tools/fixtures/iceberg-local/compose.yaml`: RustFS, the Iceberg
//! REST fixture and moto as Glue. It writes tables with iceberg-rust through
//! the same catalog connections the server makes, starts the Flight SQL
//! server in process the way the `algeon_server` launcher does with the
//! `iceberg` feature, and checks the catalogs through a Flight SQL client:
//! the catalog, namespace and table listings, tables created and dropped
//! behind the running server, a native aggregate over a
//! REST table and a Glue table, metadata-only schema changes, the visible
//! rows of a snapshot with a position-delete file and vector index reuse
//! across snapshots.
//!
//! It then serves both catalogs with a `local_metadata` mirror, once per
//! `on_miss` value, behind proxies that record every request the server sends
//! to RustFS and to the catalogs. With a complete mirror the first query
//! sends no S3 request for an Iceberg metadata file and still reads Parquet
//! from RustFS. After a commit whose new manifest the mirror lacks, the next
//! query reads the new snapshot (`remote`) or fails with
//! `source_object_not_found` (`error`).
//!
//! The runner removes every namespace, table and object it wrote.

use std::{
    collections::{BTreeMap, HashMap},
    env,
    error::Error,
    fs, mem,
    net::{SocketAddr, TcpListener},
    ops::Range,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use algeon::{
    backend::GpuMemoryOwnership,
    planner::GpuExecutionMode,
    server::{
        ALGEON_SERVER_CONFIG_FILE_ENV, ERROR_CODE_METADATA_KEY, FlightSqlServer, ServerConfig, ServerShutdown,
        backend_from_server_config, build_session_context_with_backend,
    },
};
use algeon_iceberg::{IcebergTableListRefresher, connect_catalog, register_iceberg_catalogs};
use arrow::{
    array::{Array, ArrayRef, Float32Array, Int64Array, RecordBatch, StringArray},
    compute::{cast, concat_batches},
    datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef},
};
use arrow_flight::{
    Action, FlightInfo,
    error::FlightError,
    sql::{CommandGetDbSchemas, CommandGetTables, client::FlightSqlServiceClient},
};
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{
        StatusCode,
        header::{CONNECTION, TRANSFER_ENCODING},
    },
    response::Response,
};
use futures::TryStreamExt;
use iceberg::{
    Catalog, MetadataLocation, NamespaceIdent, TableCreation, TableIdent,
    io::FileIO,
    spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, MAIN_BRANCH, ManifestListWriter,
        ManifestWriterBuilder, NestedField, Operation, PrimitiveType, Schema, Snapshot, Struct, Summary,
        TableMetadataBuilder, Type,
    },
    table::Table,
    transaction::{AddColumn, ApplyTransactionAction, Transaction},
    writer::{
        IcebergWriter, IcebergWriterBuilder,
        base_writer::data_file_writer::DataFileWriterBuilder,
        file_writer::{
            ParquetWriterBuilder,
            location_generator::{DefaultFileNameGenerator, DefaultLocationGenerator},
            rolling_writer::RollingFileWriterBuilder,
        },
    },
};
use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
use reqwest::Client;
use tokio::{net::TcpListener as TokioTcpListener, task::JoinHandle, time::sleep};
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;

use crate::connection_retry::{ConnectionRetryConfig, connect_with_retry};

type E2eResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Host ports of the services, read by the compose files too.
const S3_PORT: (&str, u16) = ("ALGEON_S3_LOCAL_PORT", 9000);
const REST_PORT: (&str, u16) = ("ALGEON_ICEBERG_LOCAL_REST_PORT", 8181);
const GLUE_PORT: (&str, u16) = ("ALGEON_ICEBERG_LOCAL_GLUE_PORT", 5001);
const REGION: &str = "us-east-1";
const REST_WAREHOUSE: &str = "s3://algeon-e2e/warehouse/";
const GLUE_WAREHOUSE: &str = "s3://algeon-e2e/glue-warehouse";
const REST_CATALOG: &str = "rest";
const GLUE_CATALOG: &str = "glue";
const TABLE: &str = "events";
const DELETES_TABLE: &str = "events_with_deletes";
/// Created and dropped while the server runs.
const CREATED_TABLE: &str = "created_later";
const VECTORS_TABLE: &str = "vectors";
const VECTORS_DELETES_TABLE: &str = "vectors_with_deletes";
/// Created in both catalogs by the local metadata check, after the listing
/// checks.
const MIRRORED_TABLE: &str = "mirrored";
/// Ids of the two data files each mirrored table starts with.
const MIRRORED_FILES: [Range<i64>; 2] = [0..400, 400..900];
/// `x-algeon-error-code` of a read whose file the mirror lacks.
const MISSING_SOURCE_CODE: &str = "source_object_not_found";
/// One process installs device memory options once, so every server of the run
/// has the cache share that index reuse needs.
const CACHE_SHARE_BYTES: u64 = 512 * 1024 * 1024;
const GROUPS: i64 = 7;
/// Ids of the two data files of the REST table.
const REST_FILES: [Range<i64>; 2] = [0..1_000, 1_000..2_500];
const GLUE_IDS: Range<i64> = 0..700;
/// Iceberg's reserved field ids of the position-delete file columns.
const DELETE_FILE_PATH_FIELD_ID: i32 = 2_147_483_546;
const DELETE_POS_FIELD_ID: i32 = 2_147_483_545;
const CONNECT_BUDGET: Duration = Duration::from_secs(30);
const CONNECT_BACKOFF: Duration = Duration::from_millis(100);
const STATS_BUDGET: Duration = Duration::from_secs(30);
const CORRELATION_ID_HEADER: &str = "x-algeon-correlation-id";

/// Catalog objects the run created, removed in reverse order at the end.
#[derive(Default)]
struct Written {
    tables: Vec<(Arc<dyn Catalog>, TableIdent)>,
    namespaces: Vec<(Arc<dyn Catalog>, NamespaceIdent)>,
    locations: Vec<(FileIO, String)>,
}

pub async fn run(args: Vec<String>) -> E2eResult<()> {
    if let Some(arg) = args.first() {
        if arg == "-h" || arg == "--help" {
            print_usage();
            return Ok(());
        }
        return Err(format!("unknown iceberg-local-e2e argument: {arg}").into());
    }
    let secs = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let namespace = format!("e2e_{}_{secs}", std::process::id());
    let config_dir = env::temp_dir().join(format!("algeon-iceberg-local-e2e-{namespace}"));
    let config = server_config(&config_dir, &Endpoints::local()?, None)?;
    let rest = connect_catalog(&config.iceberg_catalogs[0], config.s3_storage()).await?;
    let glue = connect_catalog(&config.iceberg_catalogs[1], config.s3_storage()).await?;

    let mut written = Written::default();
    let result = async {
        write_tables(&rest, &glue, &namespace, &mut written).await?;
        for mode in
            [GpuExecutionMode::FunctionsOnly, GpuExecutionMode::NativePreferred, GpuExecutionMode::NativeRequired]
        {
            let mut config = config.clone();
            config.native_optimizer_config = config.native_optimizer_config.with_execution_mode(mode);
            serve(config, async |addr| check_server(addr, &namespace, rest.as_ref(), glue.as_ref(), mode).await)
                .await?;
        }
        check_local_metadata(&config_dir, &namespace, &rest, &glue, &mut written).await?;
        E2eResult::Ok(())
    }
    .await;
    let cleanup = remove(written).await;
    fs::remove_dir_all(&config_dir)?;
    result?;
    cleanup?;
    println!("cleanup ok");
    println!("iceberg_local_e2e ok");
    Ok(())
}

fn print_usage() {
    let ((s3, s3_port), (rest, rest_port), (glue, glue_port)) = (S3_PORT, REST_PORT, GLUE_PORT);
    println!(
        "Usage: iceberg-local-e2e\n\n\
         Writes Iceberg tables through a REST catalog and a Glue catalog, serves both from an in-process\n\
         Flight SQL server, and removes what it wrote. It checks listings, aggregates and metadata-only\n\
         schema changes and vector index reuse in native_required mode and checks visible rows after a\n\
         position delete in all three modes. It then serves both catalogs with a local_metadata mirror\n\
         and counts the S3 and catalog requests of queries over a complete mirror and over a commit\n\
         the mirror has not received, for each on_miss value. It needs the services of\n\
         crates/tools/fixtures/iceberg-local/compose.yaml on 127.0.0.1: RustFS on port {s3_port} ({s3}),\n\
         the REST catalog on {rest_port} ({rest}) and moto as Glue on {glue_port} ({glue}).\n\
         S3 and Glue credentials come from the default AWS chain.\n\n\
           docker compose -f crates/tools/fixtures/iceberg-local/compose.yaml up -d --wait\n\
           AWS_ACCESS_KEY_ID=algeon-e2e AWS_SECRET_ACCESS_KEY=algeon-e2e-secret \\\n\
             flock /tmp/cudf-gpu.lock cargo run -p tools --features iceberg-local-e2e -- iceberg-local-e2e\n\
           docker compose -f crates/tools/fixtures/iceberg-local/compose.yaml down -v"
    );
}

/// Addresses of the S3 service and the two catalogs a server configuration
/// names: the local services, or proxies in front of them.
struct Endpoints {
    s3: String,
    rest: String,
    glue: String,
}

impl Endpoints {
    fn local() -> E2eResult<Self> {
        Ok(Self { s3: local_endpoint(S3_PORT)?, rest: local_endpoint(REST_PORT)?, glue: local_endpoint(GLUE_PORT)? })
    }
}

/// The server configuration, loaded from a TOML file like the launcher's.
/// The REST entry comes first and the Glue entry second. `local_metadata`
/// gives both the same mirror directory and `on_miss` value.
fn server_config(dir: &Path, endpoints: &Endpoints, local_metadata: Option<(&Path, &str)>) -> E2eResult<ServerConfig> {
    fs::create_dir_all(dir)?;
    let path = dir.join("server.toml");
    let Endpoints { s3, rest, glue } = endpoints;
    let local_metadata = local_metadata.map_or_else(String::new, |(directory, on_miss)| {
        format!(
            "\n[iceberg.catalogs.local_metadata]\ndirectory = \"{}\"\non_miss = \"{on_miss}\"\n",
            directory.display()
        )
    });
    let toml = format!(
        "[native]\nexecution_mode = \"native_required\"\n\n\
         [s3]\nendpoint = \"{s3}\"\nregion = \"{REGION}\"\npath_style = true\n\n\
         [[iceberg.catalogs]]\nname = \"{REST_CATALOG}\"\nkind = \"rest\"\nuri = \"{rest}\"\nwarehouse = \"{REST_WAREHOUSE}\"\n\
         {local_metadata}\n\
         [[iceberg.catalogs]]\nname = \"{GLUE_CATALOG}\"\nkind = \"glue\"\nwarehouse = \"{GLUE_WAREHOUSE}\"\n\
         region = \"{REGION}\"\nendpoint = \"{glue}\"\n\
         {local_metadata}\n\
         [[admission.device_profiles]]\ndevice_ordinal = 0\ncache_cap_bytes = {CACHE_SHARE_BYTES}\n"
    );
    fs::write(&path, toml)?;
    let config = ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, path.to_string_lossy().into_owned())])?;
    Ok(config.with_gpu_memory_ownership([(0, GpuMemoryOwnership::WholeDeviceExclusive)]))
}

fn local_endpoint((variable, default): (&str, u16)) -> E2eResult<String> {
    let port = match env::var(variable) {
        Ok(port) => port.parse().map_err(|error| format!("{variable}={port} is not a port: {error}"))?,
        Err(_) => default,
    };
    Ok(format!("http://127.0.0.1:{port}"))
}

/// `id`, `grp` and `val`, all required longs.
fn events_schema() -> E2eResult<Schema> {
    Ok(Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::required(2, "grp", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::required(3, "val", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()?)
}

/// REST: `events` with two data files from one `fast_append`, and
/// `events_with_deletes`, a snapshot of `events` plus a position delete.
/// Glue: `events` with one data file.
async fn write_tables(
    rest: &Arc<dyn Catalog>,
    glue: &Arc<dyn Catalog>,
    namespace: &str,
    written: &mut Written,
) -> E2eResult<()> {
    let rest_events = create_table(rest, namespace, TABLE, written).await?;
    let mut files = Vec::new();
    for (index, ids) in REST_FILES.iter().enumerate() {
        files.extend(write_events(&rest_events, &format!("part-{index}"), ids.clone()).await?);
    }
    if files.len() != REST_FILES.len() {
        return Err(format!("expected {} REST data files, wrote {}", REST_FILES.len(), files.len()).into());
    }
    let target = files[0].file_path().to_string();
    let rest_events = append(rest.as_ref(), &rest_events, files).await?;
    let deletes_ident = TableIdent::new(NamespaceIdent::new(namespace.to_string()), DELETES_TABLE.to_string());
    commit_position_delete(rest.as_ref(), &rest_events, &deletes_ident, &target).await?;
    written.tables.push((Arc::clone(rest), deletes_ident));
    println!("rest tables written: {TABLE} ({} data files), {DELETES_TABLE} (1 position delete)", REST_FILES.len());

    let glue_events = create_table(glue, namespace, TABLE, written).await?;
    let files = write_events(&glue_events, "part-0", GLUE_IDS).await?;
    append(glue.as_ref(), &glue_events, files).await?;
    println!("glue table written: {TABLE} (1 data file)");
    Ok(())
}

/// Creates the events table `name`, and its namespace when this run has not
/// created it in `catalog` yet.
async fn create_table(
    catalog: &Arc<dyn Catalog>,
    namespace: &str,
    name: &str,
    written: &mut Written,
) -> E2eResult<Table> {
    let namespace = NamespaceIdent::new(namespace.to_string());
    if !written.namespaces.iter().any(|(owner, created)| Arc::ptr_eq(owner, catalog) && *created == namespace) {
        catalog.create_namespace(&namespace, HashMap::new()).await?;
        written.namespaces.push((Arc::clone(catalog), namespace.clone()));
    }
    let creation = TableCreation::builder().name(name.to_string()).schema(events_schema()?).build();
    let table = catalog.create_table(&namespace, creation).await?;
    written.tables.push((Arc::clone(catalog), table.identifier().clone()));
    written.locations.push((table.file_io().clone(), table.metadata().location().to_string()));
    Ok(table)
}

fn events_batch(schema: &ArrowSchemaRef, ids: Range<i64>) -> E2eResult<RecordBatch> {
    let ids = ids.collect::<Vec<_>>();
    Ok(RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int64Array::from(ids.clone())) as ArrayRef,
            Arc::new(Int64Array::from(ids.iter().map(|id| id % GROUPS).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(ids.iter().map(|id| id * 3).collect::<Vec<_>>())),
        ],
    )?)
}

/// Writes `ids` with Iceberg's Parquet writer, which records field ids and
/// column bounds, under the table's data directory.
async fn write_events(table: &Table, prefix: &str, ids: Range<i64>) -> E2eResult<Vec<DataFile>> {
    let arrow_schema: ArrowSchemaRef = Arc::new(table.metadata().current_schema().as_ref().try_into()?);
    write_batch(table, prefix, events_batch(&arrow_schema, ids)?).await
}

async fn write_batch(table: &Table, prefix: &str, batch: RecordBatch) -> E2eResult<Vec<DataFile>> {
    let iceberg_schema = Arc::clone(table.metadata().current_schema());
    let rolling = RollingFileWriterBuilder::new_with_default_file_size(
        ParquetWriterBuilder::new(Default::default(), iceberg_schema),
        table.file_io().clone(),
        DefaultLocationGenerator::new(table.metadata())?,
        DefaultFileNameGenerator::new(prefix.to_string(), None, DataFileFormat::Parquet),
    );
    let mut writer = DataFileWriterBuilder::new(rolling).build(None).await?;
    writer.write(batch).await?;
    Ok(writer.close().await?)
}

async fn append(catalog: &dyn Catalog, table: &Table, files: Vec<DataFile>) -> E2eResult<Table> {
    let transaction = Transaction::new(table);
    let transaction = transaction.fast_append().add_data_files(files).apply(transaction)?;
    Ok(transaction.commit(catalog).await?)
}

/// Registers `ident` as `table` plus a snapshot whose delete manifest holds
/// one position delete for the data file at `target`. Iceberg's
/// transactions cannot commit delete files, so the delete file, manifest,
/// manifest list and metadata are written by hand.
async fn commit_position_delete(
    catalog: &dyn Catalog,
    table: &Table,
    ident: &TableIdent,
    target: &str,
) -> E2eResult<()> {
    let metadata = table.metadata();
    let parent = metadata.current_snapshot().ok_or("the table has no snapshot to delete from")?;
    let snapshot_id = parent.snapshot_id() + 1;
    let sequence_number = metadata.last_sequence_number() + 1;
    let file_io = table.file_io();
    let metadata_dir = format!("{}/metadata", metadata.location());

    let delete_path = format!("{}/data/deletes-{snapshot_id}.parquet", metadata.location());
    let delete_bytes = position_delete_parquet(target)?;
    let delete_size = u64::try_from(delete_bytes.len())?;
    file_io.new_output(&delete_path)?.write(delete_bytes.into()).await?;
    let mut delete_file = DataFileBuilder::default();
    delete_file
        .content(DataContentType::PositionDeletes)
        .file_path(delete_path)
        .file_format(DataFileFormat::Parquet)
        .partition(Struct::empty())
        .record_count(1)
        .file_size_in_bytes(delete_size)
        .referenced_data_file(Some(target.to_string()));
    let manifest_output = file_io.new_output(format!("{metadata_dir}/deletes-{snapshot_id}.avro"))?;
    let mut manifest = ManifestWriterBuilder::new(
        manifest_output,
        Some(snapshot_id),
        Arc::clone(metadata.current_schema()),
        metadata.default_partition_spec().as_ref().clone(),
    )
    .build_v2_deletes();
    manifest.add_file(delete_file.build()?, sequence_number)?;
    let delete_manifest = manifest.write_manifest_file().await?;

    let existing = table.manifest_list_reader(parent).load().await?.consume_entries();
    let manifest_list = format!("{metadata_dir}/snap-{snapshot_id}.avro");
    let mut list = ManifestListWriter::v2(
        file_io.new_output(&manifest_list)?.writer().await?,
        snapshot_id,
        Some(parent.snapshot_id()),
        sequence_number,
    );
    list.add_manifests(existing.into_iter().chain([delete_manifest]))?;
    list.close().await?;

    let snapshot = Snapshot::builder()
        .with_snapshot_id(snapshot_id)
        .with_parent_snapshot_id(Some(parent.snapshot_id()))
        .with_sequence_number(sequence_number)
        .with_timestamp_ms(parent.timestamp_ms() + 1)
        .with_manifest_list(manifest_list)
        .with_summary(Summary { operation: Operation::Delete, additional_properties: HashMap::new() })
        .with_schema_id(metadata.current_schema_id())
        .build();
    let new_metadata = TableMetadataBuilder::new_from_metadata(metadata.clone(), None)
        .set_branch_snapshot(snapshot, MAIN_BRANCH)?
        .build()?
        .metadata;
    // The next version gets a new file name; the current file stays the
    // metadata of `table`.
    let location = MetadataLocation::from_str(table.metadata_location().ok_or("the table has no metadata location")?)?
        .with_next_version()
        .try_with_new_metadata(&new_metadata)?;
    new_metadata.write_to(file_io, &location).await?;
    catalog.register_table(ident, location.to_string()).await?;
    Ok(())
}

/// A position-delete file that deletes row 0 of `target`.
fn position_delete_parquet(target: &str) -> E2eResult<Vec<u8>> {
    let field = |name: &str, data_type, id: i32| {
        Field::new(name, data_type, false)
            .with_metadata(HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string())]))
    };
    let schema = Arc::new(ArrowSchema::new(vec![
        field("file_path", DataType::Utf8, DELETE_FILE_PATH_FIELD_ID),
        field("pos", DataType::Int64, DELETE_POS_FIELD_ID),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec![target])) as ArrayRef, Arc::new(Int64Array::from(vec![0_i64]))],
    )?;
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(bytes)
}

/// Drops the tables and namespaces and deletes every object under the table
/// locations. Every step runs; the first failure is returned.
async fn remove(written: Written) -> E2eResult<()> {
    let mut first_error: Option<Box<dyn Error + Send + Sync>> = None;
    let mut record = |result: E2eResult<()>| {
        if let Err(error) = result
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    };
    for (catalog, ident) in written.tables.iter().rev() {
        record(catalog.drop_table(ident).await.map_err(Into::into));
    }
    for (catalog, namespace) in written.namespaces.iter().rev() {
        record(catalog.drop_namespace(namespace).await.map_err(Into::into));
    }
    for (file_io, location) in &written.locations {
        record(file_io.delete_prefix(location).await.map_err(Into::into));
    }
    first_error.map_or(Ok(()), Err)
}

/// Builds the server as the launcher does: the backend and shared session
/// from `config`, the Iceberg catalogs registered on that session, then the
/// Flight SQL server around both. Runs `check` against its address and stops
/// the server.
async fn serve(config: ServerConfig, check: impl AsyncFnOnce(SocketAddr) -> E2eResult<()>) -> E2eResult<()> {
    let backend = backend_from_server_config(&config)?;
    let ctx = build_session_context_with_backend(&config, &backend).await?;
    register_iceberg_catalogs(&ctx, &config).await?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let shutdown = CancellationToken::new();
    let server = FlightSqlServer::builder()
        .config(config)
        .backend(backend)
        .session_context(Arc::new(ctx))
        .table_list_refresher(Arc::new(IcebergTableListRefresher))
        .listener(listener)
        .shutdown(ServerShutdown::Token(shutdown.clone()))
        .build()
        .await?;
    let serving = tokio::spawn(server.serve());
    let checks = check(addr).await;
    shutdown.cancel();
    let served = serving.await?;
    checks?;
    served?;
    Ok(())
}

async fn connect(addr: SocketAddr) -> E2eResult<FlightSqlServiceClient<Channel>> {
    let url = format!("http://{addr}");
    connect_with_retry(
        &url,
        ConnectionRetryConfig::time_budget(CONNECT_BUDGET, CONNECT_BACKOFF),
        FlightSqlServiceClient::new,
        |error| format!("no Flight SQL server accepted connections at {url}: {error}"),
    )
    .await
}

async fn check_server(
    addr: SocketAddr,
    namespace: &str,
    rest: &dyn Catalog,
    glue: &dyn Catalog,
    mode: GpuExecutionMode,
) -> E2eResult<()> {
    let mut client = connect(addr).await?;

    check_position_delete(&mut client, namespace, mode).await?;
    if mode != GpuExecutionMode::NativeRequired {
        return Ok(());
    }

    let info = client.get_catalogs().await?;
    let catalogs = string_column(&fetch(&mut client, info).await?, "catalog_name")?;
    for name in [REST_CATALOG, GLUE_CATALOG] {
        if !catalogs.iter().any(|catalog| catalog == name) {
            return Err(format!("GetCatalogs returned {catalogs:?}, missing {name}").into());
        }
    }
    println!("catalogs listed ok: {REST_CATALOG}, {GLUE_CATALOG}");

    for catalog in [REST_CATALOG, GLUE_CATALOG] {
        let info = client
            .get_db_schemas(CommandGetDbSchemas { catalog: Some(catalog.into()), db_schema_filter_pattern: None })
            .await?;
        let schemas = string_column(&fetch(&mut client, info).await?, "db_schema_name")?;
        if !schemas.iter().any(|schema| schema == namespace) {
            return Err(format!("GetDbSchemas for {catalog} returned {schemas:?}, missing {namespace}").into());
        }
        println!("{catalog} namespace listed ok: {namespace}");
    }

    for (catalog, expected) in [(REST_CATALOG, vec![TABLE, DELETES_TABLE]), (GLUE_CATALOG, vec![TABLE])] {
        check_tables(&mut client, catalog, namespace, None, &expected).await?;
    }

    // The catalogs change behind the running server.
    let created = TableIdent::new(NamespaceIdent::new(namespace.into()), CREATED_TABLE.into());
    for (catalog, external, others) in
        [(REST_CATALOG, rest, vec![TABLE, DELETES_TABLE]), (GLUE_CATALOG, glue, vec![TABLE])]
    {
        let creation = TableCreation::builder().name(CREATED_TABLE.to_string()).schema(events_schema()?).build();
        let table = external.create_table(created.namespace(), creation).await?;
        let listed = async {
            let all = others.iter().copied().chain([CREATED_TABLE]).collect::<Vec<_>>();
            check_tables(&mut client, catalog, namespace, None, &all).await?;
            check_tables(&mut client, catalog, namespace, Some("created%"), &[CREATED_TABLE]).await
        }
        .await;
        external.drop_table(&created).await?;
        table.file_io().delete_prefix(table.metadata().location()).await?;
        listed?;
        check_tables(&mut client, catalog, namespace, None, &others).await?;
    }

    let rest_ids = REST_FILES.iter().flat_map(Clone::clone).collect::<Vec<_>>();
    for (catalog, ids) in [(REST_CATALOG, rest_ids), (GLUE_CATALOG, GLUE_IDS.collect())] {
        let query = format!(
            "SELECT grp, COUNT(*) AS n, SUM(val) AS total FROM {catalog}.{namespace}.{TABLE} GROUP BY grp ORDER BY grp"
        );
        let (gpu_path, reason_code, detail) = explain_gpu(&mut client, &query).await?;
        if gpu_path != "native" {
            return Err(format!(
                "EXPLAIN GPU over {catalog}.{namespace}.{TABLE} reports gpu_path {gpu_path}, reason {reason_code}: {detail}"
            )
            .into());
        }
        let info = client.execute(query, None).await?;
        let rows = aggregate_rows(&fetch(&mut client, info).await?)?;
        let expected = expected_rows(&ids);
        if rows != expected {
            return Err(format!("{catalog}.{namespace}.{TABLE} returned {rows:?}, expected {expected:?}").into());
        }
        println!("{catalog} aggregate ok: native plan, {} rows over {} ids", rows.len(), ids.len());
    }

    check_schema_changes(&mut client, rest, namespace).await?;
    check_index_reuse(&mut client, rest, namespace).await
}

/// Searches a vector table before and after an append, and a snapshot of the
/// same data files with a position delete. The appended vector is the query
/// point, so an index kept from another snapshot returns the wrong neighbor.
async fn check_index_reuse(
    client: &mut FlightSqlServiceClient<Channel>,
    rest: &dyn Catalog,
    namespace: &str,
) -> E2eResult<()> {
    let float = Type::Primitive(PrimitiveType::Float);
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::required(2, "d0", float.clone()).into(),
            NestedField::required(3, "d1", float).into(),
        ])
        .build()?;
    let namespace_ident = NamespaceIdent::new(namespace.into());
    let creation = TableCreation::builder().name(VECTORS_TABLE.to_string()).schema(schema).build();
    let table = rest.create_table(&namespace_ident, creation).await?;
    let deletes_ident = TableIdent::new(namespace_ident, VECTORS_DELETES_TABLE.to_string());
    let checks = async {
        let grid = write_batch(&table, "grid", vector_batch(&table, (0..64_u8).map(|id| (id.into(), id.into())))?);
        let appended = append(rest, &table, grid.await?).await?;
        expect_neighbor(client, namespace, VECTORS_TABLE, 10, "built").await?;
        expect_neighbor(client, namespace, VECTORS_TABLE, 10, "hit").await?;

        let closer = write_batch(&appended, "closer", vector_batch(&appended, [(1_000, 10.25)])?).await?;
        let target = closer[0].file_path().to_string();
        let appended = append(rest, &appended, closer).await?;
        expect_neighbor(client, namespace, VECTORS_TABLE, 1_000, "built").await?;
        expect_neighbor(client, namespace, VECTORS_TABLE, 1_000, "hit").await?;

        commit_position_delete(rest, &appended, &deletes_ident, &target).await?;
        let deleted = async {
            expect_neighbor(client, namespace, VECTORS_DELETES_TABLE, 10, "built").await?;
            expect_neighbor(client, namespace, VECTORS_DELETES_TABLE, 10, "hit").await
        }
        .await;
        rest.drop_table(&deletes_ident).await?;
        deleted
    }
    .await;
    rest.drop_table(table.identifier()).await?;
    table.file_io().delete_prefix(table.metadata().location()).await?;
    checks
}

/// Rows of `(id, d0)` with `d1` zero.
fn vector_batch(table: &Table, rows: impl IntoIterator<Item = (i64, f32)>) -> E2eResult<RecordBatch> {
    let schema: ArrowSchemaRef = Arc::new(table.metadata().current_schema().as_ref().try_into()?);
    let (ids, d0): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let d1 = vec![0.0_f32; ids.len()];
    let columns: Vec<ArrayRef> =
        vec![Arc::new(Int64Array::from(ids)), Arc::new(Float32Array::from(d0)), Arc::new(Float32Array::from(d1))];
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Searches for the point `(10.25, 0)`. One list searched whole makes the
/// nearest neighbor exact.
async fn expect_neighbor(
    client: &mut FlightSqlServiceClient<Channel>,
    namespace: &str,
    table: &str,
    neighbor: i64,
    outcome: &str,
) -> E2eResult<()> {
    let query = format!(
        "SELECT neighbor_id FROM cuvs_ivf_flat(\
         dataset => (SELECT id, d0, d1 FROM {REST_CATALOG}.{namespace}.{table}), \
         queries => (SELECT 0 AS id, CAST(10.25 AS REAL) AS d0, CAST(0 AS REAL) AS d1), \
         k => 1, metric => 'sqeuclidean', n_lists => 1, n_probes => 1)"
    );
    let correlation_id = format!("{namespace}-{table}-{neighbor}-{outcome}");
    client.set_header(CORRELATION_ID_HEADER, correlation_id.clone());
    let batches = execute(client, &query).await?;
    let mut neighbors = Vec::<i64>::new();
    for batch in &batches {
        let ids = batch.column(0).as_any().downcast_ref::<Int64Array>().ok_or("neighbor_id is not Int64")?;
        neighbors.extend(ids.values());
    }
    let observed = index_cache_outcome(&sealed_query_stats(client, &correlation_id).await?)?;
    let expected = format!(
        "outcome={outcome},bypass_reason=none,shard=none,shard_count=none,matching_rows=none,dataset_rows=none,\
         exact_search=none,evicted_bytes=0"
    );
    if neighbors != [neighbor] || observed != expected {
        return Err(format!(
            "{table}: search returned {neighbors:?} with {observed}, expected {neighbor} with {expected}"
        )
        .into());
    }
    println!("vector index over {table}: {outcome}, neighbor {neighbor} ok");
    Ok(())
}

/// Polls `GetQueryStats` until the attempt report of `id` seals.
async fn sealed_query_stats(client: &mut FlightSqlServiceClient<Channel>, id: &str) -> E2eResult<String> {
    let deadline = Instant::now() + STATS_BUDGET;
    loop {
        let action = Action { r#type: "GetQueryStats".to_string(), body: id.as_bytes().to_vec().into() };
        let mut results = client.do_action(action).await?;
        let result = results.message().await?.ok_or("GetQueryStats returned no result")?;
        let stats = String::from_utf8(result.body.to_vec())?;
        if stats.contains("# sealed=true\n") {
            return Ok(stats);
        }
        if Instant::now() >= deadline {
            return Err(format!("the statistics of {id} never sealed:\n{stats}").into());
        }
        sleep(Duration::from_millis(20)).await;
    }
}

/// The `vector_index_cache_rows` cell of the `[execution]` report.
fn index_cache_outcome(stats: &str) -> E2eResult<String> {
    let (_, execution) = stats.split_once("\n[execution]\n").ok_or("the statistics have no execution section")?;
    let mut lines = execution.lines().filter(|line| !line.starts_with('#'));
    let column = lines
        .next()
        .and_then(|header| header.split('\t').position(|name| name == "vector_index_cache_rows"))
        .ok_or("the execution report has no vector_index_cache_rows column")?;
    let cell = lines.next().and_then(|row| row.split('\t').nth(column));
    Ok(cell.ok_or("the execution report has no row")?.to_string())
}

/// One request a [`RecordingProxy`] forwarded.
struct ProxiedRequest {
    method: String,
    path: String,
    /// `x-amz-target`, the operation of an AWS JSON request such as Glue's.
    target: Option<String>,
}

struct ProxyState {
    upstream: String,
    client: Client,
    requests: Mutex<Vec<ProxiedRequest>>,
}

/// An HTTP proxy in front of one local service that records every request.
/// A server whose configuration names the proxy sends its requests for that
/// service through it, so the record is exactly what the server asked for.
/// Requests are forwarded with their headers, so their signatures stay valid.
struct RecordingProxy {
    endpoint: String,
    state: Arc<ProxyState>,
    serving: JoinHandle<()>,
}

impl RecordingProxy {
    async fn start(upstream: String) -> E2eResult<Self> {
        let state = Arc::new(ProxyState { upstream, client: Client::new(), requests: Mutex::default() });
        let listener = TokioTcpListener::bind("127.0.0.1:0").await?;
        let endpoint = format!("http://{}", listener.local_addr()?);
        let app = Router::new().fallback(forward).with_state(Arc::clone(&state));
        let serving = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("recording proxy stopped: {error}");
            }
        });
        Ok(Self { endpoint, state, serving })
    }

    /// The requests recorded since the last call.
    fn take(&self) -> Vec<ProxiedRequest> {
        mem::take(&mut *self.state.requests.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

impl Drop for RecordingProxy {
    fn drop(&mut self) {
        self.serving.abort();
    }
}

async fn forward(State(state): State<Arc<ProxyState>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let target = parts.headers.get("x-amz-target").and_then(|target| target.to_str().ok()).map(str::to_string);
    state.requests.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(ProxiedRequest {
        method: parts.method.to_string(),
        path: parts.uri.path().to_string(),
        target,
    });
    let path = parts.uri.path_and_query().map_or("/", |path| path.as_str());
    let forwarded = async {
        let body = to_bytes(body, usize::MAX).await.map_err(|error| error.to_string())?;
        let response = state
            .client
            .request(parts.method, format!("{}{path}", state.upstream))
            .headers(parts.headers)
            .body(body)
            .send()
            .await
            .map_err(|error| error.to_string())?;
        let (status, mut headers) = (response.status(), response.headers().clone());
        let body = response.bytes().await.map_err(|error| error.to_string())?;
        // The body is forwarded whole, so the upstream framing does not apply.
        headers.remove(TRANSFER_ENCODING);
        headers.remove(CONNECTION);
        let mut proxied = Response::new(Body::from(body));
        *proxied.status_mut() = status;
        *proxied.headers_mut() = headers;
        Ok::<_, String>(proxied)
    };
    forwarded.await.unwrap_or_else(|error| {
        let mut failed = Response::new(Body::from(error));
        *failed.status_mut() = StatusCode::BAD_GATEWAY;
        failed
    })
}

/// The proxies a mirrored server reaches its S3 service and catalogs through.
struct MirrorProxies {
    s3: RecordingProxy,
    rest: RecordingProxy,
    glue: RecordingProxy,
}

/// What a mirrored server requested for one statement over `MIRRORED_TABLE`.
struct MirrorRequests {
    /// Table loads the catalog answered.
    catalog_loads: usize,
    /// Request paths of S3 requests for Iceberg metadata files.
    metadata: Vec<String>,
    /// S3 requests for Parquet files.
    parquet: usize,
}

impl MirrorProxies {
    async fn start(local: Endpoints) -> E2eResult<Self> {
        Ok(Self {
            s3: RecordingProxy::start(local.s3).await?,
            rest: RecordingProxy::start(local.rest).await?,
            glue: RecordingProxy::start(local.glue).await?,
        })
    }

    fn endpoints(&self) -> Endpoints {
        Endpoints { s3: self.s3.endpoint.clone(), rest: self.rest.endpoint.clone(), glue: self.glue.endpoint.clone() }
    }

    /// The requests since the last call, with the table loads of `catalog`.
    fn take(&self, catalog: &str) -> MirrorRequests {
        let (rest, glue) = (self.rest.take(), self.glue.take());
        let catalog_loads = if catalog == REST_CATALOG {
            let table = format!("/tables/{MIRRORED_TABLE}");
            rest.iter().filter(|request| request.method == "GET" && request.path.ends_with(&table)).count()
        } else {
            glue.iter().filter(|request| request.target.as_deref() == Some("AWSGlue.GetTable")).count()
        };
        let s3 = self.s3.take();
        MirrorRequests {
            catalog_loads,
            metadata: s3
                .iter()
                .filter(|request| request.path.contains("/metadata/"))
                .map(|request| format!("{} {}", request.method, request.path))
                .collect(),
            parquet: s3.iter().filter(|request| request.path.ends_with(".parquet")).count(),
        }
    }
}

/// The metadata files a reader of a table's current snapshot opens.
struct MetadataFiles {
    json: String,
    manifest_list: String,
    manifests: Vec<String>,
}

async fn metadata_files(table: &Table) -> E2eResult<MetadataFiles> {
    let json = table.metadata_location().ok_or("the table has no metadata location")?.to_string();
    let snapshot = table.metadata().current_snapshot().ok_or("the table has no snapshot")?;
    let manifest_list = table.manifest_list_reader(snapshot).load().await?;
    Ok(MetadataFiles {
        json,
        manifest_list: snapshot.manifest_list().to_string(),
        manifests: manifest_list.entries().iter().map(|manifest| manifest.manifest_path.clone()).collect(),
    })
}

/// Where the mirror at `mirror` keeps the object at `location`.
fn mirror_file(mirror: &Path, location: &str) -> E2eResult<PathBuf> {
    let relative = location.strip_prefix("s3://").ok_or_else(|| format!("{location} is not an s3:// location"))?;
    Ok(mirror.join(relative))
}

/// Copies the objects at `locations` into the mirror the way a synchronizer
/// must: to a temporary file beside the target, then renamed into place.
async fn publish(file_io: &FileIO, mirror: &Path, locations: &[&str]) -> E2eResult<()> {
    for location in locations {
        let bytes = file_io.new_input(location)?.read().await?;
        let path = mirror_file(mirror, location)?;
        fs::create_dir_all(path.parent().ok_or("a mirror file has a parent directory")?)?;
        let temporary = path.with_extension("publishing");
        fs::write(&temporary, &bytes)?;
        fs::rename(&temporary, &path)?;
    }
    Ok(())
}

/// Serves both catalogs with a `local_metadata` mirror behind recording
/// proxies, once per `on_miss` value, and checks each catalog's
/// `MIRRORED_TABLE`. `rest` and `glue` write to the services directly, the
/// way an engine other than the server commits.
async fn check_local_metadata(
    config_dir: &Path,
    namespace: &str,
    rest: &Arc<dyn Catalog>,
    glue: &Arc<dyn Catalog>,
    written: &mut Written,
) -> E2eResult<()> {
    let catalogs = [(REST_CATALOG, rest), (GLUE_CATALOG, glue)];
    let ident = TableIdent::new(NamespaceIdent::new(namespace.to_string()), MIRRORED_TABLE.to_string());
    for (_, catalog) in catalogs {
        let table = create_table(catalog, namespace, MIRRORED_TABLE, written).await?;
        let mut files = Vec::new();
        for (index, ids) in MIRRORED_FILES.iter().enumerate() {
            files.extend(write_events(&table, &format!("part-{index}"), ids.clone()).await?);
        }
        append(catalog.as_ref(), &table, files).await?;
    }
    let start = MIRRORED_FILES.iter().flat_map(Clone::clone).collect::<Vec<_>>();
    let mut ids = [start.clone(), start];

    let proxies = MirrorProxies::start(Endpoints::local()?).await?;
    for (round, on_miss) in ["remote", "error"].into_iter().enumerate() {
        let mirror = config_dir.join(format!("mirror-{on_miss}"));
        for (_, catalog) in catalogs {
            let table = catalog.load_table(&ident).await?;
            let files = metadata_files(&table).await?;
            let mut locations = vec![files.json.as_str(), files.manifest_list.as_str()];
            locations.extend(files.manifests.iter().map(String::as_str));
            publish(table.file_io(), &mirror, &locations).await?;
        }
        let config = server_config(&config_dir.join(on_miss), &proxies.endpoints(), Some((&mirror, on_miss)))?;
        let appended = i64::try_from(round)? * 1_000 + 10_000;
        serve(config, async |addr| {
            let mut client = connect(addr).await?;
            for ((name, catalog), ids) in catalogs.into_iter().zip(&mut ids) {
                let mirrored = MirroredCatalog { name, catalog: catalog.as_ref(), ident: &ident, mirror: &mirror };
                mirrored.check(&mut client, &proxies, on_miss, ids, appended..appended + 100).await?;
            }
            Ok(())
        })
        .await?;
    }
    Ok(())
}

/// One catalog of a mirrored server and the mirror directory it reads.
struct MirroredCatalog<'a> {
    name: &'a str,
    /// Writes to the catalog and its storage directly, not through the mirror.
    catalog: &'a dyn Catalog,
    ident: &'a TableIdent,
    mirror: &'a Path,
}

impl MirroredCatalog<'_> {
    /// Queries the table over a complete mirror, appends `appended` and
    /// queries again while the mirror lacks the commit's new manifest.
    /// `ids` are the table's rows before and, on return, after the append.
    async fn check(
        &self,
        client: &mut FlightSqlServiceClient<Channel>,
        proxies: &MirrorProxies,
        on_miss: &str,
        ids: &mut Vec<i64>,
        appended: Range<i64>,
    ) -> E2eResult<()> {
        let name = self.name;
        let query = format!(
            "SELECT grp, COUNT(*) AS n, SUM(val) AS total FROM {name}.{}.{MIRRORED_TABLE} GROUP BY grp ORDER BY grp",
            self.ident.namespace().join(".")
        );

        // The first statement this server runs over the table.
        let requests = self.query(client, proxies, &query, ids).await?;
        if !requests.metadata.is_empty() || requests.parquet == 0 || requests.catalog_loads == 0 {
            return Err(format!(
                "{name} over a complete mirror sent {} catalog loads, metadata requests {:?} and {} Parquet requests",
                requests.catalog_loads, requests.metadata, requests.parquet
            )
            .into());
        }
        println!(
            "{name} complete mirror ok (on_miss = {on_miss}): {} catalog loads, 0 metadata S3 requests, {} Parquet S3 requests",
            requests.catalog_loads, requests.parquet
        );

        let table = self.catalog.load_table(self.ident).await?;
        let before = metadata_files(&table).await?;
        let files = write_events(&table, &format!("append-{on_miss}"), appended.clone()).await?;
        let table = append(self.catalog, &table, files).await?;
        let after = metadata_files(&table).await?;
        ids.extend(appended);
        let [manifest] = after
            .manifests
            .iter()
            .filter(|manifest| !before.manifests.contains(manifest))
            .map(String::as_str)
            .collect::<Vec<_>>()[..]
        else {
            return Err(format!("expected the append to {name} to add one manifest: {:?}", after.manifests).into());
        };
        let file_io = table.file_io();

        if on_miss == "remote" {
            publish(file_io, self.mirror, &[&after.json, &after.manifest_list]).await?;
            let requests = self.query(client, proxies, &query, ids).await?;
            let object = format!("/{}", manifest.strip_prefix("s3://").ok_or("the manifest is not in S3")?);
            let only_the_manifest =
                requests.metadata.iter().all(|request| request.split(' ').next_back() == Some(object.as_str()));
            if requests.metadata.is_empty() || !only_the_manifest {
                return Err(format!(
                    "{name} must read only {object} from S3 after the commit, sent {:?}",
                    requests.metadata
                )
                .into());
            }
            if mirror_file(self.mirror, manifest)?.exists() {
                return Err(format!("{name} wrote {manifest} into the mirror").into());
            }
            println!(
                "{name} unsynchronized manifest ok (on_miss = remote): new rows, metadata S3 requests {:?}, mirror unchanged",
                requests.metadata
            );
            return Ok(());
        }

        // Glue reads the metadata JSON through the mirror; REST returns it.
        if name == GLUE_CATALOG {
            self.expect_missing_source(client, proxies, &query).await?;
            check_tables(client, name, &self.ident.namespace().join("."), Some("mirrored%"), &[MIRRORED_TABLE]).await?;
            println!("{name} missing metadata JSON ok (on_miss = error): {MISSING_SOURCE_CODE}, table still listed");
        }
        publish(file_io, self.mirror, &[&after.json, &after.manifest_list]).await?;
        self.expect_missing_source(client, proxies, &query).await?;
        publish(file_io, self.mirror, &[manifest]).await?;
        let requests = self.query(client, proxies, &query, ids).await?;
        if !requests.metadata.is_empty() {
            return Err(format!("{name} sent metadata requests {:?} over a complete mirror", requests.metadata).into());
        }
        println!(
            "{name} unsynchronized manifest ok (on_miss = error): {MISSING_SOURCE_CODE} with 0 metadata S3 requests, new rows once synchronized"
        );
        Ok(())
    }

    /// Runs `query`, which must return the aggregate of `ids`, and returns
    /// the requests it caused.
    async fn query(
        &self,
        client: &mut FlightSqlServiceClient<Channel>,
        proxies: &MirrorProxies,
        query: &str,
        ids: &[i64],
    ) -> E2eResult<MirrorRequests> {
        proxies.take(self.name);
        let rows = aggregate_rows(&execute(client, query).await?)?;
        let requests = proxies.take(self.name);
        let expected = expected_rows(ids);
        if rows != expected {
            return Err(format!("{query} returned {rows:?}, expected {expected:?}").into());
        }
        Ok(requests)
    }

    /// Runs `query`, which must fail because the mirror lacks a metadata
    /// file, without an S3 request for one.
    async fn expect_missing_source(
        &self,
        client: &mut FlightSqlServiceClient<Channel>,
        proxies: &MirrorProxies,
        query: &str,
    ) -> E2eResult<()> {
        proxies.take(self.name);
        let outcome = execute(client, query).await;
        let requests = proxies.take(self.name);
        match outcome {
            Ok(batches) => {
                return Err(format!(
                    "{query} returned {:?} although the mirror lacks a metadata file",
                    aggregate_rows(&batches)?
                )
                .into());
            },
            Err(error) => {
                let code = match &error {
                    FlightError::Tonic(status) => {
                        status.metadata().get(ERROR_CODE_METADATA_KEY).and_then(|code| code.to_str().ok())
                    },
                    _ => None,
                };
                if code != Some(MISSING_SOURCE_CODE) {
                    return Err(format!("{query} must fail with {MISSING_SOURCE_CODE}, got {code:?}: {error}").into());
                }
            },
        }
        if !requests.metadata.is_empty() {
            return Err(format!("{query} failed but sent metadata requests {:?}", requests.metadata).into());
        }
        Ok(())
    }
}

/// `GetTables` for `catalog.namespace` returns exactly `expected`.
async fn check_tables(
    client: &mut FlightSqlServiceClient<Channel>,
    catalog: &str,
    namespace: &str,
    pattern: Option<&str>,
    expected: &[&str],
) -> E2eResult<()> {
    let info = client
        .get_tables(CommandGetTables {
            catalog: Some(catalog.into()),
            db_schema_filter_pattern: Some(namespace.into()),
            table_name_filter_pattern: pattern.map(str::to_string),
            table_types: vec![],
            include_schema: false,
        })
        .await?;
    let mut tables = string_column(&fetch(client, info).await?, "table_name")?;
    tables.sort();
    let mut expected = expected.to_vec();
    expected.sort_unstable();
    if tables != expected {
        return Err(format!("GetTables for {catalog}.{namespace} returned {tables:?}, expected {expected:?}").into());
    }
    println!("{catalog} tables listed ok: {}", tables.join(", "));
    Ok(())
}

async fn check_schema_changes(
    client: &mut FlightSqlServiceClient<Channel>,
    rest: &dyn Catalog,
    namespace: &str,
) -> E2eResult<()> {
    let ident = TableIdent::new(NamespaceIdent::new(namespace.into()), TABLE.into());
    let table = rest.load_table(&ident).await?;
    let snapshot = table.metadata().current_snapshot_id();
    let transaction = Transaction::new(&table);
    transaction.update_schema().delete_column("val").apply(transaction)?.commit(rest).await?;
    let dropped = rest.load_table(&ident).await?;
    let query = format!("SELECT * FROM {REST_CATALOG}.{namespace}.{TABLE} ORDER BY id LIMIT 2");
    let rows = execute(client, &query).await?;
    let schema = rows.first().ok_or("no batches after dropping val")?.schema();
    let expected = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("grp", DataType::Int64, false),
        ])),
        vec![Arc::new(Int64Array::from(vec![0, 1])), Arc::new(Int64Array::from(vec![0, 1]))],
    )?;
    if concat_batches(&schema, &rows)? != expected {
        return Err(format!("{query} after dropping val returned {rows:?}").into());
    }

    let transaction = Transaction::new(&dropped);
    let column = AddColumn::optional("val", Type::Primitive(PrimitiveType::Long));
    transaction.update_schema().add_column(column).apply(transaction)?.commit(rest).await?;
    let replaced = rest.load_table(&ident).await?;
    if dropped.metadata().current_snapshot_id() != snapshot
        || replaced.metadata().current_snapshot_id() != snapshot
        || replaced.metadata().current_schema().field_id_by_name("val") != Some(4)
    {
        return Err("expected metadata-only commits replacing val (field 3) with field 4".into());
    }
    let query = format!(
        "SELECT COUNT(*) AS n, COUNT(val) AS present, SUM(val) AS total FROM {REST_CATALOG}.{namespace}.{TABLE}"
    );
    let old_rows = REST_FILES.iter().map(|ids| ids.end - ids.start).sum::<i64>();
    for (count, present, total) in [(old_rows, 0, None), (old_rows + 2, 2, Some(15_003))] {
        if present != 0 {
            let files = write_events(&replaced, "replacement", 2500..2502).await?;
            append(rest, &replaced, files).await?;
        }
        let (path, reason, detail) = explain_gpu(client, &query).await?;
        if path != "native" {
            return Err(format!("{query} reports {path}, reason {reason}: {detail}").into());
        }
        let rows = execute(client, &query).await?;
        let schema = rows.first().ok_or("no batches after replacing val")?.schema();
        let expected = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                Field::new("n", DataType::Int64, false),
                Field::new("present", DataType::Int64, false),
                Field::new("total", DataType::Int64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![count])),
                Arc::new(Int64Array::from(vec![present])),
                Arc::new(Int64Array::from(vec![total])),
            ],
        )?;
        if concat_batches(&schema, &rows)? != expected {
            return Err(format!("{query} returned {rows:?}, expected {expected:?}").into());
        }
    }
    println!("replacement column ok: native NULLs in old files and values in new files");
    Ok(())
}

async fn check_position_delete(
    client: &mut FlightSqlServiceClient<Channel>,
    namespace: &str,
    mode: GpuExecutionMode,
) -> E2eResult<()> {
    let table = format!("{REST_CATALOG}.{namespace}.{DELETES_TABLE}");
    // The writer deletes row zero of the first file, whose ids start at zero.
    let expected_ids = REST_FILES.iter().flat_map(Clone::clone).skip(1).collect::<Vec<_>>();
    let count = i64::try_from(expected_ids.len())?;
    for (query, expected) in [
        (format!("SELECT id AS event_id FROM {table}"), expected_ids),
        (format!("SELECT COUNT(*) AS n FROM {table}"), vec![count]),
    ] {
        if mode != GpuExecutionMode::FunctionsOnly {
            let (path, reason, detail) = explain_gpu(client, &query).await?;
            if path != "native" {
                return Err(format!("{mode:?}: {query} reports {path}, reason {reason}: {detail}").into());
            }
        }
        let batches = execute(client, &query).await?;
        let mut actual = Vec::new();
        for batch in &batches {
            let column = batch.column(0).as_any().downcast_ref::<Int64Array>().ok_or("result column is not Int64")?;
            actual.extend(column.iter());
        }
        actual.sort_unstable();
        let expected = expected.into_iter().map(Some).collect::<Vec<_>>();
        if actual != expected {
            return Err(format!("{mode:?}: {query} returned {actual:?}, expected {expected:?}").into());
        }
    }
    println!("{mode:?}: position delete returned {count} visible rows");
    Ok(())
}

/// Runs `sql` and collects its batches. A planning or execution failure
/// keeps its gRPC status, whether GetFlightInfo or DoGet returns it.
async fn execute(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> Result<Vec<RecordBatch>, FlightError> {
    let info = client.execute(sql.to_string(), None).await?;
    fetch(client, info).await
}

async fn fetch(
    client: &mut FlightSqlServiceClient<Channel>,
    info: FlightInfo,
) -> Result<Vec<RecordBatch>, FlightError> {
    let mut batches = Vec::new();
    for endpoint in info.endpoint {
        let Some(ticket) = endpoint.ticket else {
            continue;
        };
        batches.extend(client.do_get(ticket).await?.try_collect::<Vec<_>>().await?);
    }
    Ok(batches)
}

/// The `gpu_path`, `reason_code` and `detail_json` of the summary row
/// `EXPLAIN GPU` returns for `query`.
async fn explain_gpu(client: &mut FlightSqlServiceClient<Channel>, query: &str) -> E2eResult<(String, String, String)> {
    let batches = execute(client, &format!("EXPLAIN GPU {query}")).await?;
    let row_kinds = string_column(&batches, "row_kind")?;
    let gpu_paths = string_column(&batches, "gpu_path")?;
    let reason_codes = string_column(&batches, "reason_code")?;
    let details = string_column(&batches, "detail_json")?;
    let summary = row_kinds.iter().position(|kind| kind == "summary").ok_or("EXPLAIN GPU returned no summary row")?;
    Ok((gpu_paths[summary].clone(), reason_codes[summary].clone(), details[summary].clone()))
}

fn string_column(batches: &[RecordBatch], name: &str) -> E2eResult<Vec<String>> {
    let mut values = Vec::new();
    for batch in batches {
        let column = cast(batch.column(batch.schema().index_of(name)?), &DataType::Utf8)?;
        let column = column.as_any().downcast_ref::<StringArray>().ok_or("cast to Utf8 returned another array")?;
        values.extend((0..column.len()).map(|row| column.value(row).to_string()));
    }
    Ok(values)
}

fn aggregate_rows(batches: &[RecordBatch]) -> E2eResult<Vec<(i64, i64, i64)>> {
    let mut rows = Vec::new();
    for batch in batches {
        let column = |index: usize| -> E2eResult<&Int64Array> {
            Ok(batch.column(index).as_any().downcast_ref::<Int64Array>().ok_or("result column is not Int64")?)
        };
        let (grp, count, total) = (column(0)?, column(1)?, column(2)?);
        for row in 0..batch.num_rows() {
            rows.push((grp.value(row), count.value(row), total.value(row)));
        }
    }
    Ok(rows)
}

fn expected_rows(ids: &[i64]) -> Vec<(i64, i64, i64)> {
    let mut groups = BTreeMap::<i64, (i64, i64)>::new();
    for id in ids {
        let entry = groups.entry(id % GROUPS).or_default();
        entry.0 += 1;
        entry.1 += id * 3;
    }
    groups.into_iter().map(|(grp, (count, total))| (grp, count, total)).collect()
}
