//! The Iceberg data source: the TPC-H tables of one namespace of a catalog
//! that an Algeon server TOML file configures.
//!
//! The catalog connects once per process, as the server connects it at
//! startup. Every CPU and native session registers the same
//! [`IcebergCatalogProvider`] as its default catalog, so each query loads its
//! tables in `SessionContext::sql` the way a server query does.

use std::{collections::BTreeMap, fmt::Display, sync::Arc};

use algeon_datafusion::{
    native_exec::S3SourceStorageProfile,
    server::{ALGEON_SERVER_CONFIG_FILE_ENV, ServerConfig},
};
use algeon_iceberg::{IcebergCatalogProvider, connect_catalog};
use datafusion::{
    catalog::CatalogProvider,
    execution::{SessionStateBuilder, runtime_env::RuntimeEnv},
};
use futures::TryStreamExt;
use iceberg::{Catalog, Error as IcebergError, NamespaceIdent, TableIdent, table::Table};
use workloads::tpch::TpchScaleFactor;

use super::{
    DataFusionError, DataFusionResult, NativeTpchRuntimeResources, NativeTpchScaleFactor, SessionConfig,
    SessionContext, TPCH_TABLES,
    config::{ALGEON_TPCH_BENCH_ICEBERG_CONFIG_ENV, ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV, NativeTpchIcebergSource},
    dataset::{REQUIRED_COLUMNS, benchmark_runtime_env, expected_table_row_counts},
    plan_error, tpch_error,
};

/// The TPC-H tables of one Iceberg namespace, the provider every session
/// registers, and the process-wide runtime environment once
/// [`Self::bind_runtime`] has run.
pub(super) struct IcebergTables {
    catalog: String,
    namespace: String,
    provider: Arc<dyn CatalogProvider>,
    storage: S3SourceStorageProfile,
    scale: TpchScaleFactor,
    runtime_env: Option<Arc<RuntimeEnv>>,
}

impl IcebergTables {
    /// `config` with the catalog and namespace as its default, so the
    /// unqualified TPC-H table names resolve through the Iceberg schema.
    pub(super) fn session_config(&self, config: SessionConfig) -> SessionConfig {
        config.with_default_catalog_and_schema(self.catalog.as_str(), self.namespace.as_str())
    }

    pub(super) fn runtime_env(&self) -> DataFusionResult<Arc<RuntimeEnv>> {
        self.runtime_env
            .clone()
            .ok_or_else(|| plan_error("the Iceberg data source has no runtime environment before the backend is built"))
    }

    pub(super) fn execution_runtime_env(&self) -> Option<Arc<RuntimeEnv>> {
        self.runtime_env.clone()
    }

    pub(super) fn s3_storage(&self) -> &S3SourceStorageProfile {
        &self.storage
    }

    /// Builds the runtime environment every CPU and native session shares:
    /// the server's file metadata cache limit and the `s3://` object store
    /// registry that [`AlgeonGpuBackend::install_on`] installs from the
    /// backend's `[s3]` storage, as on the server session. Only the runtime
    /// environment of that builder is kept; CPU sessions get no native rule.
    ///
    /// [`AlgeonGpuBackend::install_on`]: algeon_datafusion::backend::AlgeonGpuBackend::install_on
    pub(super) fn bind_runtime(&mut self, resources: &NativeTpchRuntimeResources) -> DataFusionResult<()> {
        if resources.backend().is_none() {
            return Err(plan_error(
                "the Iceberg data source reads S3 through the benchmark backend, which is not built",
            ));
        }
        let mut builder =
            resources.install_on(SessionStateBuilder::new().with_runtime_env(benchmark_runtime_env()?))?;
        self.runtime_env = builder.runtime_env().clone();
        self.runtime_env()?;
        Ok(())
    }

    /// Registers the catalog on `ctx` and returns the declared scale factor,
    /// which the catalog row counts were checked against.
    pub(super) fn register(&self, ctx: &SessionContext) -> TpchScaleFactor {
        ctx.register_catalog(self.catalog.as_str(), Arc::clone(&self.provider));
        self.scale
    }
}

/// Loads the server TOML file of `source`, connects its catalog, and
/// describes the eight TPC-H tables of the namespace from their current
/// snapshots.
pub(super) async fn connect(
    source: &NativeTpchIcebergSource,
    scale_factor: NativeTpchScaleFactor,
) -> DataFusionResult<(IcebergTables, IcebergDatasetMetadata)> {
    let config_file = source.config_file.display();
    let server_config =
        ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, source.config_file.to_string_lossy().into_owned())])
            .map_err(|error| {
            plan_error(format!("{ALGEON_TPCH_BENCH_ICEBERG_CONFIG_ENV}={config_file} cannot be loaded: {error}"))
        })?;
    let Some(options) = server_config.iceberg_catalogs.iter().find(|options| options.name == source.catalog) else {
        let names = server_config.iceberg_catalogs.iter().map(|options| options.name.as_str()).collect::<Vec<_>>();
        return Err(plan_error(format!(
            "{ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV} names catalog `{}`, which {config_file} does not configure; its [[iceberg.catalogs]] names are [{}]",
            source.catalog,
            names.join(", ")
        )));
    };
    let storage = server_config.s3_storage().cloned().ok_or_else(|| {
        plan_error(format!("{config_file} has no [s3] table; the Iceberg data source reads data files through it"))
    })?;
    let catalog = connect_catalog(options, Some(&storage)).await.map_err(DataFusionError::from)?;
    let metadata = describe_tables(catalog.as_ref(), source, scale_factor).await?;
    let provider =
        IcebergCatalogProvider::try_new(catalog, Some(storage.clone())).await.map_err(DataFusionError::from)?;
    if provider.schema(&source.namespace).is_none() {
        return Err(plan_error(format!(
            "Iceberg catalog `{}` lists no top-level namespace `{}`",
            source.catalog, source.namespace
        )));
    }
    let scale = TpchScaleFactor::from_label(scale_factor.as_str())
        .map_err(tpch_error)?
        .expect("benchmark scale factor labels declare a scale");
    let tables = IcebergTables {
        catalog: source.catalog.clone(),
        namespace: source.namespace.clone(),
        provider: Arc::new(provider),
        storage,
        scale,
        runtime_env: None,
    };
    Ok((tables, metadata))
}

async fn describe_tables(
    catalog: &dyn Catalog,
    source: &NativeTpchIcebergSource,
    scale_factor: NativeTpchScaleFactor,
) -> DataFusionResult<IcebergDatasetMetadata> {
    let namespace = NamespaceIdent::new(source.namespace.clone());
    let mut tables = Vec::with_capacity(TPCH_TABLES.len());
    for &name in TPCH_TABLES {
        let ident = TableIdent::new(namespace.clone(), name.to_string());
        let table = catalog.load_table(&ident).await.map_err(|error| {
            plan_error(format!(
                "Iceberg table {}.{}.{name} cannot be loaded: {error}",
                source.catalog, source.namespace
            ))
        })?;
        tables.push(describe_table(&table, name).await?);
    }
    Ok(IcebergDatasetMetadata {
        catalog: source.catalog.clone(),
        namespace: source.namespace.clone(),
        scale_factor,
        tables,
    })
}

/// Facts of the current snapshot of `table`, summed over the data files
/// `plan_files` returns for it.
async fn describe_table(table: &Table, name: &str) -> DataFusionResult<IcebergTableMetadata> {
    let metadata = table.metadata();
    let columns = metadata.current_schema().as_struct().fields().iter().map(|field| field.name.clone()).collect();
    let mut described = IcebergTableMetadata {
        table: name.to_string(),
        snapshot_id: None,
        columns,
        file_count: 0,
        row_count: 0,
        byte_size: 0,
    };
    let Some(snapshot) = metadata.current_snapshot() else {
        return Ok(described);
    };
    let snapshot_id = snapshot.snapshot_id();
    let plan_error_for = |error: IcebergError| {
        plan_error(format!("Iceberg table {name} snapshot {snapshot_id} cannot be planned: {error}"))
    };
    let tasks = table
        .scan()
        .snapshot_id(snapshot_id)
        .build()
        .map_err(plan_error_for)?
        .plan_files()
        .await
        .map_err(plan_error_for)?
        .try_collect::<Vec<_>>()
        .await
        .map_err(plan_error_for)?;
    for task in &tasks {
        // A data file with deletes holds rows the snapshot does not show, so
        // manifest record counts would overstate the table.
        if !task.deletes().is_empty() {
            return Err(plan_error(format!(
                "Iceberg table {name} snapshot {snapshot_id} has delete files for {}; its row count cannot come from data files",
                task.data_file_path()
            )));
        }
        let rows = task.record_count().ok_or_else(|| {
            plan_error(format!(
                "Iceberg table {name} snapshot {snapshot_id} records no row count for {}",
                task.data_file_path()
            ))
        })?;
        described.row_count += rows;
        described.byte_size += task.file_size_in_bytes();
    }
    described.snapshot_id = Some(snapshot_id);
    described.file_count = tasks.len();
    Ok(described)
}

/// The TPC-H tables of one Iceberg namespace, described from the catalog at
/// the start of the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IcebergDatasetMetadata {
    pub(super) catalog: String,
    pub(super) namespace: String,
    pub(super) scale_factor: NativeTpchScaleFactor,
    /// Per-table facts in canonical TPC-H table order.
    pub(super) tables: Vec<IcebergTableMetadata>,
}

/// One Iceberg table's current snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IcebergTableMetadata {
    pub(super) table: String,
    /// `None` for a table without a current snapshot.
    pub(super) snapshot_id: Option<i64>,
    /// Column names of the current schema.
    pub(super) columns: Vec<String>,
    /// Data files of the snapshot.
    pub(super) file_count: usize,
    /// Sum of the manifest `record_count` of the data files.
    pub(super) row_count: u64,
    /// Sum of the manifest `file_size_in_bytes` of the data files.
    pub(super) byte_size: u64,
}

impl IcebergDatasetMetadata {
    /// `<catalog>.<namespace>`, the value of `ALGEON_TPCH_BENCH_ICEBERG_SCHEMA`.
    pub(super) fn root(&self) -> String {
        format!("{}.{}", self.catalog, self.namespace)
    }

    pub(super) fn file_count(&self) -> usize {
        self.tables.iter().map(|table| table.file_count).sum()
    }

    pub(super) fn total_rows(&self) -> u64 {
        self.tables.iter().map(|table| table.row_count).sum()
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.tables.iter().map(|table| table.byte_size).sum()
    }

    /// `table=value` pairs in table order, the format of the Parquet maps.
    pub(super) fn table_map<T: Display>(&self, value: impl Fn(&IcebergTableMetadata) -> T) -> String {
        self.tables.iter().map(|table| format!("{}={}", table.table, value(table))).collect::<Vec<_>>().join(",")
    }
}

/// Requires all eight TPC-H tables, each with a current snapshot, its
/// required columns, data files and the row count of `expected_scale_factor`.
pub(super) fn validate_iceberg_metadata(
    metadata: &IcebergDatasetMetadata,
    expected_scale_factor: NativeTpchScaleFactor,
) -> DataFusionResult<()> {
    let root = metadata.root();
    let expected_row_counts = expected_table_row_counts(expected_scale_factor)?;
    let required_columns = REQUIRED_COLUMNS.iter().copied().collect::<BTreeMap<_, _>>();
    for &expected_table in TPCH_TABLES {
        let Some(table) = metadata.tables.iter().find(|table| table.table == expected_table) else {
            return Err(plan_error(format!("Iceberg namespace {root} has no TPC-H table {expected_table}")));
        };
        if table.snapshot_id.is_none() {
            return Err(plan_error(format!("Iceberg table {root}.{expected_table} has no current snapshot")));
        }
        for column in required_columns[expected_table] {
            if !table.columns.iter().any(|name| name == column) {
                return Err(plan_error(format!(
                    "Iceberg table {root}.{expected_table} is missing required column {column}"
                )));
            }
        }
        let expected_rows = expected_row_counts[expected_table];
        if table.row_count != expected_rows {
            return Err(plan_error(format!(
                "native TPC-H benchmark dataset_mode={} requires {} row count {expected_table}={expected_rows}; Iceberg table {root}.{expected_table} holds {}",
                expected_scale_factor.dataset_mode_str(),
                expected_scale_factor.label(),
                table.row_count
            )));
        }
        if table.file_count == 0 || table.byte_size == 0 {
            return Err(plan_error(format!("Iceberg table {root}.{expected_table} has no data file bytes")));
        }
    }
    Ok(())
}
