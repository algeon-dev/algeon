//! Table names of a namespace after an external writer changes the catalog.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use algeon::{error::ErrorCode, server::TableListRefresher};
use algeon_iceberg::{IcebergCatalogProvider, IcebergTableListRefresher};
use async_trait::async_trait;
use datafusion::{
    catalog::{CatalogProvider, MemorySchemaProvider, SchemaProvider},
    datasource::TableType,
};
use iceberg::{
    Catalog, Error as IcebergError, ErrorKind, Namespace, NamespaceIdent, Result as IcebergResult, TableCommit,
    TableCreation, TableIdent, table::Table,
};
use tokio::sync::oneshot;

use crate::support::{Warehouse, people_schema, sorted_ids, write_people};

/// The answer to one `list_tables` call. A held call reports that it reached
/// the catalog, then waits for its answer.
enum Listing {
    Fail,
    Hold { reached: oneshot::Sender<()>, answer: oneshot::Receiver<Vec<&'static str>> },
}

/// `inner`, with the next `list_tables` calls answered from `script`.
#[derive(Debug)]
struct ScriptedCatalog {
    inner: Arc<dyn Catalog>,
    script: Mutex<Vec<Listing>>,
}

impl std::fmt::Debug for Listing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Fail => "Fail",
            Self::Hold { .. } => "Hold",
        })
    }
}

#[async_trait]
impl Catalog for ScriptedCatalog {
    async fn list_namespaces(&self, parent: Option<&NamespaceIdent>) -> IcebergResult<Vec<NamespaceIdent>> {
        self.inner.list_namespaces(parent).await
    }

    async fn list_tables(&self, namespace: &NamespaceIdent) -> IcebergResult<Vec<TableIdent>> {
        let next = self.script.lock().unwrap().pop();
        match next {
            None => self.inner.list_tables(namespace).await,
            Some(Listing::Fail) => Err(IcebergError::new(ErrorKind::Unexpected, "connection reset")),
            Some(Listing::Hold { reached, answer }) => {
                reached.send(()).unwrap();
                let names = answer.await.unwrap();
                Ok(names.into_iter().map(|name| TableIdent::new(namespace.clone(), name.to_string())).collect())
            },
        }
    }

    async fn load_table(&self, table: &TableIdent) -> IcebergResult<Table> {
        self.inner.load_table(table).await
    }

    async fn create_namespace(&self, _: &NamespaceIdent, _: HashMap<String, String>) -> IcebergResult<Namespace> {
        unimplemented!()
    }

    async fn get_namespace(&self, _: &NamespaceIdent) -> IcebergResult<Namespace> {
        unimplemented!()
    }

    async fn namespace_exists(&self, _: &NamespaceIdent) -> IcebergResult<bool> {
        unimplemented!()
    }

    async fn update_namespace(&self, _: &NamespaceIdent, _: HashMap<String, String>) -> IcebergResult<()> {
        unimplemented!()
    }

    async fn drop_namespace(&self, _: &NamespaceIdent) -> IcebergResult<()> {
        unimplemented!()
    }

    async fn create_table(&self, _: &NamespaceIdent, _: TableCreation) -> IcebergResult<Table> {
        unimplemented!()
    }

    async fn drop_table(&self, _: &TableIdent) -> IcebergResult<()> {
        unimplemented!()
    }

    async fn purge_table(&self, _: &TableIdent) -> IcebergResult<()> {
        unimplemented!()
    }

    async fn table_exists(&self, _: &TableIdent) -> IcebergResult<bool> {
        unimplemented!()
    }

    async fn rename_table(&self, _: &TableIdent, _: &TableIdent) -> IcebergResult<()> {
        unimplemented!()
    }

    async fn register_table(&self, _: &TableIdent, _: String) -> IcebergResult<Table> {
        unimplemented!()
    }

    async fn update_table(&self, _: TableCommit) -> IcebergResult<Table> {
        unimplemented!()
    }
}

/// A warehouse with `ns.people` and its `ns` schema over a scripted catalog.
async fn listed_namespace() -> (Warehouse, Arc<ScriptedCatalog>, Arc<dyn SchemaProvider>) {
    let warehouse = Warehouse::new().await;
    warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let catalog = Arc::new(ScriptedCatalog { inner: Arc::clone(&warehouse.catalog), script: Mutex::default() });
    let provider = IcebergCatalogProvider::try_new(Arc::clone(&catalog) as Arc<dyn Catalog>, None).await.unwrap();
    let schema = provider.schema("ns").unwrap();
    assert_eq!(schema.table_names(), ["people"]);
    (warehouse, catalog, schema)
}

#[tokio::test]
async fn a_refresh_lists_external_creates_and_drops_without_touching_planned_queries() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    warehouse.append(&table, write_people(&table, &[1, 2]).await).await;
    let ctx = warehouse.session().await;
    let schema = ctx.catalog("iceberg").unwrap().schema("ns").unwrap();
    let planned = ctx.sql("SELECT id FROM iceberg.ns.people").await.unwrap();

    warehouse.create_table("orders", people_schema(), None, HashMap::new()).await;
    warehouse.catalog.drop_table(table.identifier()).await.unwrap();
    assert_eq!(schema.table_names(), ["people"], "names change only by a refresh");
    IcebergTableListRefresher.refresh(schema.as_ref()).await.unwrap();
    assert_eq!(schema.table_names(), ["orders"]);
    assert!(schema.table_exist("orders") && !schema.table_exist("people"));
    assert_eq!(schema.table_type("orders").await.unwrap(), Some(TableType::Base));
    assert_eq!(schema.table_type("people").await.unwrap(), None);

    // The query resolved its table before the drop.
    let batches = planned.collect().await.unwrap();
    assert_eq!(batches.iter().map(|batch| batch.num_rows()).sum::<usize>(), 2);
    assert!(ctx.sql("SELECT id FROM iceberg.ns.people").await.is_err());
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.orders").await, Vec::<i64>::new());

    // Dropping the namespace leaves nothing to list.
    let orders = TableIdent::new(NamespaceIdent::new("ns".to_string()), "orders".to_string());
    warehouse.catalog.drop_table(&orders).await.unwrap();
    warehouse.catalog.drop_namespace(orders.namespace()).await.unwrap();
    IcebergTableListRefresher.refresh(schema.as_ref()).await.unwrap();
    assert_eq!(schema.table_names(), Vec::<String>::new());

    // Schemas of other catalogs pass through.
    IcebergTableListRefresher.refresh(&MemorySchemaProvider::new()).await.unwrap();
}

#[tokio::test]
async fn a_failed_refresh_keeps_the_names_and_a_later_one_replaces_them() {
    let (warehouse, catalog, schema) = listed_namespace().await;
    warehouse.create_table("orders", people_schema(), None, HashMap::new()).await;
    catalog.script.lock().unwrap().push(Listing::Fail);
    let error = IcebergTableListRefresher.refresh(schema.as_ref()).await.unwrap_err();
    assert_eq!(error.code(), ErrorCode::SourceDependencyFailure);
    assert_eq!(error.fact_value("namespace"), Some("ns"));
    assert_eq!(schema.table_names(), ["people"]);

    IcebergTableListRefresher.refresh(schema.as_ref()).await.unwrap();
    let mut names = schema.table_names();
    names.sort();
    assert_eq!(names, ["orders", "people"]);
}

/// Two refreshes overlap at the catalog and answer in reverse order.
#[tokio::test]
async fn an_older_listing_does_not_replace_a_newer_one() {
    let (_warehouse, catalog, schema) = listed_namespace().await;
    let hold = || {
        let (reached, at_catalog) = oneshot::channel();
        let (answer, held) = oneshot::channel();
        catalog.script.lock().unwrap().push(Listing::Hold { reached, answer: held });
        let schema = Arc::clone(&schema);
        let refresh = tokio::spawn(async move { IcebergTableListRefresher.refresh(schema.as_ref()).await });
        (at_catalog, answer, refresh)
    };
    let (at_catalog, older, older_refresh) = hold();
    at_catalog.await.unwrap();
    let (at_catalog, newer, newer_refresh) = hold();
    at_catalog.await.unwrap();

    newer.send(vec!["people", "orders"]).unwrap();
    newer_refresh.await.unwrap().unwrap();
    assert_eq!(schema.table_names(), ["people", "orders"]);
    older.send(vec!["people"]).unwrap();
    older_refresh.await.unwrap().unwrap();
    assert_eq!(schema.table_names(), ["people", "orders"]);
}
