//! Iceberg REST and Glue catalogs as DataFusion catalogs.

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use algeon::{
    error::{Error, ErrorCode, Result},
    native_exec::S3SourceStorageProfile,
    server::{
        ServerIcebergCatalogConfig, ServerIcebergCatalogKind, ServerIcebergGlueCatalogConfig, ServerIcebergRestAuth,
        ServerIcebergRestCatalogConfig, TableListRefresher,
    },
};
use async_trait::async_trait;
use datafusion::{
    catalog::{CatalogProvider, SchemaProvider, TableProvider},
    common::{DataFusionError, Result as DataFusionResult},
    datasource::TableType,
};
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableIdent, io::StorageFactory};
use iceberg_catalog_glue::{
    GLUE_CATALOG_PROP_CATALOG_ID, GLUE_CATALOG_PROP_URI, GLUE_CATALOG_PROP_WAREHOUSE, GlueCatalogBuilder,
};
use iceberg_catalog_rest::{
    REST_CATALOG_PROP_AUTH_TYPE, REST_CATALOG_PROP_URI, REST_CATALOG_PROP_WAREHOUSE, RestCatalogBuilder,
};
use iceberg_storage_opendal::OpenDalStorageFactory;

use crate::{
    error::iceberg_error,
    storage::{LocalMetadataMirrorFactory, file_io_properties},
    table::IcebergTableProvider,
};

const CONNECT_OPERATION: &str = "algeon_iceberg.catalog.connect";
const LIST_OPERATION: &str = "algeon_iceberg.catalog.list";

/// Connects the Iceberg catalog `options` describes, an
/// `[[iceberg.catalogs]]` entry of the server configuration.
///
/// Metadata files are read with FileIO properties derived from `storage`.
/// When `options` has a `local_metadata` table, a metadata file is read from
/// that directory when it holds one, and otherwise as its `on_miss` says;
/// the directory must open for reading, or the call fails with
/// `invalid_configuration`. The Glue client is built on the caller's Tokio
/// runtime, which must be current.
pub async fn connect_catalog(
    options: &ServerIcebergCatalogConfig,
    storage: Option<&S3SourceStorageProfile>,
) -> Result<Arc<dyn Catalog>> {
    let mut properties = storage.map(file_io_properties).unwrap_or_default();
    let remote: Arc<dyn StorageFactory> = Arc::new(OpenDalStorageFactory::S3 { customized_credential_load: None });
    let factory = match &options.local_metadata {
        None => remote,
        Some(local_metadata) => {
            let mirror = LocalMetadataMirrorFactory::open(local_metadata, remote).map_err(|source| {
                Error::new(
                    ErrorCode::InvalidConfiguration,
                    CONNECT_OPERATION,
                    format!(
                        "iceberg.catalogs.local_metadata.directory `{}` of catalog `{}` cannot be opened as a directory",
                        local_metadata.directory.display(),
                        options.name
                    ),
                )
                .with_fact("config_field", "iceberg.catalogs.local_metadata.directory")
                .with_fact("catalog", &options.name)
                .with_source(source)
            })?;
            Arc::new(mirror)
        },
    };
    let connect_error = |source| {
        iceberg_error(CONNECT_OPERATION, "failed to connect the Iceberg catalog", source)
            .with_fact("catalog", &options.name)
    };
    match &options.kind {
        ServerIcebergCatalogKind::Rest(rest) => {
            properties.extend(rest_properties(rest));
            let catalog = RestCatalogBuilder::default()
                .with_storage_factory(factory)
                .load(options.name.clone(), properties)
                .await
                .map_err(connect_error)?;
            Ok(Arc::new(catalog))
        },
        ServerIcebergCatalogKind::Glue(glue) => {
            properties.extend(glue_properties(glue));
            let catalog = GlueCatalogBuilder::default()
                .with_storage_factory(factory)
                .load(options.name.clone(), properties)
                .await
                .map_err(connect_error)?;
            Ok(Arc::new(catalog))
        },
    }
}

/// REST catalog properties. Vended credentials are never requested: data
/// files are read with the server's storage, not the catalog's.
fn rest_properties(rest: &ServerIcebergRestCatalogConfig) -> HashMap<String, String> {
    let mut properties = HashMap::from([(REST_CATALOG_PROP_URI.to_string(), rest.uri.clone())]);
    let mut set = |key: &str, value: &Option<String>| {
        if let Some(value) = value {
            properties.insert(key.to_string(), value.clone());
        }
    };
    set(REST_CATALOG_PROP_WAREHOUSE, &rest.warehouse);
    set("prefix", &rest.prefix);
    match &rest.auth {
        ServerIcebergRestAuth::None => {
            properties.insert(REST_CATALOG_PROP_AUTH_TYPE.to_string(), "none".to_string());
        },
        ServerIcebergRestAuth::OAuth2 { credential, server_uri, scope } => {
            properties.insert(REST_CATALOG_PROP_AUTH_TYPE.to_string(), "oauth2".to_string());
            properties.insert("credential".to_string(), credential.expose().to_string());
            if let Some(server_uri) = server_uri {
                properties.insert("oauth2-server-uri".to_string(), server_uri.clone());
            }
            if let Some(scope) = scope {
                properties.insert("scope".to_string(), scope.clone());
            }
        },
        ServerIcebergRestAuth::Token(token) => {
            properties.insert(REST_CATALOG_PROP_AUTH_TYPE.to_string(), "oauth2".to_string());
            properties.insert("token".to_string(), token.expose().to_string());
        },
    }
    properties
}

fn glue_properties(glue: &ServerIcebergGlueCatalogConfig) -> HashMap<String, String> {
    let mut properties = HashMap::from([(GLUE_CATALOG_PROP_WAREHOUSE.to_string(), glue.warehouse.clone())]);
    for (key, value) in [
        (GLUE_CATALOG_PROP_CATALOG_ID, &glue.catalog_id),
        ("region_name", &glue.region),
        (GLUE_CATALOG_PROP_URI, &glue.endpoint),
    ] {
        if let Some(value) = value {
            properties.insert(key.to_string(), value.clone());
        }
    }
    properties
}

/// A DataFusion catalog over one Iceberg catalog, with one schema per
/// top-level namespace.
///
/// Namespaces are listed once, when the provider is built, and nested
/// namespaces are not listed. Table names are listed then and again by each
/// [`IcebergSchemaProvider::refresh_table_names`]. [`SchemaProvider::table`]
/// loads the table from the catalog on every call, so a table created later
/// is queryable by name before a refresh lists it.
#[derive(Debug)]
pub struct IcebergCatalogProvider {
    schemas: HashMap<String, Arc<IcebergSchemaProvider>>,
}

impl IcebergCatalogProvider {
    /// Connects the catalog `options` describes and lists its namespaces
    /// and tables.
    pub async fn connect(
        options: &ServerIcebergCatalogConfig,
        storage: Option<&S3SourceStorageProfile>,
    ) -> Result<Self> {
        let catalog = connect_catalog(options, storage).await?;
        Self::try_new(catalog, storage.cloned()).await.map_err(|error| error.with_fact("catalog", &options.name))
    }

    /// Lists the namespaces and tables of a connected `catalog`. `storage`
    /// is the S3 storage the session reads data files with.
    pub async fn try_new(catalog: Arc<dyn Catalog>, storage: Option<S3SourceStorageProfile>) -> Result<Self> {
        let namespaces = catalog.list_namespaces(None).await.map_err(list_error)?;
        let mut schemas = HashMap::new();
        for namespace in namespaces {
            let [name] = namespace.as_ref().as_slice() else {
                continue;
            };
            let names = list_table_names(catalog.as_ref(), &namespace).await?;
            let schema = IcebergSchemaProvider {
                catalog: Arc::clone(&catalog),
                namespace: namespace.clone(),
                listing: Mutex::new(TableListing { refresh: 0, names }),
                refreshes: AtomicU64::new(0),
                storage: storage.clone(),
                cached_tables: Mutex::new(HashMap::new()),
            };
            schemas.insert(name.clone(), Arc::new(schema));
        }
        Ok(Self { schemas })
    }
}

fn list_error(source: iceberg::Error) -> Error {
    iceberg_error(LIST_OPERATION, "failed to list the Iceberg catalog", source)
}

async fn list_table_names(catalog: &dyn Catalog, namespace: &NamespaceIdent) -> Result<Vec<String>> {
    let tables = catalog.list_tables(namespace).await.map_err(list_error)?;
    Ok(tables.into_iter().map(|table| table.name().to_string()).collect())
}

impl CatalogProvider for IcebergCatalogProvider {
    fn schema_names(&self) -> Vec<String> {
        let mut names = self.schemas.keys().cloned().collect::<Vec<_>>();
        names.sort();
        names
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        self.schemas.get(name).map(|schema| Arc::clone(schema) as Arc<dyn SchemaProvider>)
    }
}

/// The table names of one namespace, replaced as a whole.
struct TableListing {
    /// The refresh that listed `names`, 0 for the listing at construction.
    refresh: u64,
    names: Vec<String>,
}

/// One Iceberg namespace as a DataFusion schema.
pub struct IcebergSchemaProvider {
    catalog: Arc<dyn Catalog>,
    namespace: NamespaceIdent,
    listing: Mutex<TableListing>,
    /// Refreshes started so far. Numbers them in the order they were started.
    refreshes: AtomicU64,
    storage: Option<S3SourceStorageProfile>,
    /// Last loaded provider per table, reused while the catalog returns the
    /// same metadata and snapshot so Iceberg's per-table manifest cache
    /// survives across planning passes without hiding new commits.
    cached_tables: Mutex<HashMap<String, Arc<IcebergTableProvider>>>,
}

impl IcebergSchemaProvider {
    /// Lists the namespace's tables again and replaces the names
    /// [`SchemaProvider::table_names`] returns.
    ///
    /// A namespace the catalog no longer has lists no tables. Any other
    /// failure keeps the current names. When refreshes overlap, the names
    /// of the one started last stay, whichever finishes last. Tables already
    /// resolved for a query are unaffected.
    pub async fn refresh_table_names(&self) -> Result<()> {
        let refresh = self.refreshes.fetch_add(1, Ordering::Relaxed) + 1;
        let names = match list_table_names(self.catalog.as_ref(), &self.namespace).await {
            Ok(names) => names,
            Err(error) if error.code() == ErrorCode::ObjectNotFound => Vec::new(),
            Err(error) => return Err(error.with_fact("namespace", &self.namespace)),
        };
        let mut listing = self.listing.lock().unwrap_or_else(PoisonError::into_inner);
        if refresh > listing.refresh {
            *listing = TableListing { refresh, names };
        }
        Ok(())
    }
}

/// Refreshes the table names of [`IcebergSchemaProvider`] schemas when the
/// Flight SQL server answers `GetTables`.
#[derive(Debug, Default, Clone, Copy)]
pub struct IcebergTableListRefresher;

#[async_trait]
impl TableListRefresher for IcebergTableListRefresher {
    async fn refresh(&self, schema: &dyn SchemaProvider) -> Result<()> {
        match schema.downcast_ref::<IcebergSchemaProvider>() {
            Some(schema) => schema.refresh_table_names().await,
            None => Ok(()),
        }
    }
}

impl fmt::Debug for IcebergSchemaProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IcebergSchemaProvider")
            .field("namespace", &self.namespace)
            .field("table_names", &self.table_names())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl SchemaProvider for IcebergSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.listing.lock().unwrap_or_else(PoisonError::into_inner).names.clone()
    }

    async fn table(&self, name: &str) -> DataFusionResult<Option<Arc<dyn TableProvider>>> {
        let ident = TableIdent::new(self.namespace.clone(), name.to_string());
        let loaded = match self.catalog.load_table(&ident).await {
            Ok(table) => table,
            Err(source) => {
                let error = iceberg_error("algeon_iceberg.load_table", "failed to load the Iceberg table", source)
                    .with_fact("table", &ident);
                if error.code() == ErrorCode::ObjectNotFound {
                    self.cached_tables.lock().unwrap_or_else(PoisonError::into_inner).remove(name);
                    return Ok(None);
                }
                return Err(DataFusionError::from(error));
            },
        };
        if let Some(cached) = self.cached_tables.lock().unwrap_or_else(PoisonError::into_inner).get(name).cloned()
            && cached.matches_loaded(&loaded)
        {
            return Ok(Some(cached as Arc<dyn TableProvider>));
        }
        let provider =
            Arc::new(IcebergTableProvider::from_loaded(loaded, self.storage.clone()).map_err(DataFusionError::from)?);
        self.cached_tables
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(name.to_string(), Arc::clone(&provider));
        Ok(Some(provider as Arc<dyn TableProvider>))
    }

    /// Answers for listed names without loading each table's metadata.
    async fn table_type(&self, name: &str) -> DataFusionResult<Option<TableType>> {
        if self.table_exist(name) {
            return Ok(Some(TableType::Base));
        }
        Ok(self.table(name).await?.map(|table| table.table_type()))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.listing.lock().unwrap_or_else(PoisonError::into_inner).names.iter().any(|table| table == name)
    }
}
