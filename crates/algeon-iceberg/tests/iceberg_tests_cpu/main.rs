//! CPU tests of Iceberg scan planning: plan shape, pruning, the storage
//! paths, catalog registration, the local metadata mirror, native planning of
//! a remote table, and every rejection of a snapshot the Parquet scan would
//! misread.

mod evolution;
#[path = "../support/evolution.rs"]
mod evolution_fixture;
mod listing;
mod local_metadata;
mod native_planning;
mod pruning;
mod register;
mod rejections;
#[path = "../support/remote.rs"]
mod remote;
mod scan;
#[path = "../support/warehouse.rs"]
mod support;
