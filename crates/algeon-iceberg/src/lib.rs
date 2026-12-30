//! Iceberg tables as native Algeon scans.
//!
//! [`register_iceberg_catalogs`] registers one DataFusion catalog per
//! configured Iceberg REST or Glue catalog. Each namespace is a schema and
//! each table an [`IcebergTableProvider`], which plans the current snapshot
//! with Iceberg's manifest pruning and scans its data files as Parquet. The
//! data files are read with the session's `[s3]` storage, never with
//! credentials a catalog returns.
//!
//! A catalog entry with a `local_metadata` table reads Iceberg metadata files
//! (table metadata JSON, manifest lists and manifests) from a read-only local
//! directory when it holds them. The catalog still decides the current
//! snapshot on every table lookup, and data and delete files still come from
//! `[s3]`.
//!
//! Scans apply Parquet position deletes, V3 Puffin deletion vectors and
//! equality deletes on top-level `boolean`, `int`, `long`, `date` and
//! `string` keys, widen compatible numeric columns, and supply missing
//! top-level values from identity partitions or initial defaults. Unsupported
//! delete forms and ambiguous column bindings fail with
//! `unsupported_table_feature` in every execution mode.

mod binding;
mod catalog;
mod error;
mod predicate;
mod schema;
mod storage;
mod table;

use std::sync::Arc;

use algeon::{
    error::{Error, ErrorCode, Result},
    server::ServerConfig,
};
use datafusion::prelude::SessionContext;

pub use crate::{
    catalog::{IcebergCatalogProvider, IcebergSchemaProvider, IcebergTableListRefresher, connect_catalog},
    table::IcebergTableProvider,
};

/// Connects every `[[iceberg.catalogs]]` entry of `config` and registers it
/// on `ctx` under its name. Data files are read with the `[s3]` storage of
/// `config`.
///
/// Catalogs connect in file order on the caller's Tokio runtime; the first
/// failure is returned and leaves the catalogs registered before it in
/// place. A name the session already holds, such as its default catalog,
/// fails with `invalid_configuration` instead of replacing that catalog.
///
/// Pass [`IcebergTableListRefresher`] to the Flight SQL server builder so that
/// `GetTables` lists the tables the catalog holds at the time of the request.
pub async fn register_iceberg_catalogs(ctx: &SessionContext, config: &ServerConfig) -> Result<()> {
    for options in &config.iceberg_catalogs {
        if ctx.catalog(&options.name).is_some() {
            return Err(Error::new(
                ErrorCode::InvalidConfiguration,
                "algeon_iceberg.register_catalogs",
                format!("iceberg.catalogs name `{}` is already a catalog of the server session", options.name),
            )
            .with_fact("config_field", "iceberg.catalogs.name"));
        }
        let provider = IcebergCatalogProvider::connect(options, config.s3_storage()).await?;
        ctx.register_catalog(options.name.clone(), Arc::new(provider));
    }
    Ok(())
}
