#![doc = include_str!("../README.md")]
//!
//! ## Entry points
//!
//! | Task | API |
//! | --- | --- |
//! | Configure one backend per process | [`GpuBackend::builder`] |
//! | Run relational SQL | [`GpuBackend::session`], [`GpuBackend::sql`] |
//! | Register GPU functions | [`GpuBackend::session_builder`] |
//! | Use your DataFusion builder | [`GpuBackend::install_on`] |
//! | Run an existing DataFrame | [`GpuBackend::dataframe`] |
//! | Read results and the final report | [`Query::collect`] or [`Query::stream`] and [`QueryStream::finish`] |
//! | Decide whether to retry | [`QueryFailure::retry_advice`] |
//! | Inspect the plan or cancel during planning | [`GpuBackend::begin_attempt`] |
//! | Shut down on Tokio | [`GpuBackend::close_and_wait_async`] |
//!
//! ## Other modules
//!
//! | Purpose | Modules |
//! | --- | --- |
//! | SQL table functions | [`cugraph_sql`], [`cuvs_sql`], [`cuml_sql`], [`gpu_functions`] |
//! | Reports and diagnostics | [`report`], [`native_report`], [`gpu_coverage`], [`observability`], [`build_info`] |
//! | Errors and reason codes | [`error`], [`capability`] |
//! | Plan structures exposed for tooling | [`planner`], [`native_exec`], [`source_cardinality`] |
//! | Flight SQL server, feature `server` | `server` |
//!
//! ## Features
//!
//! See [Dependencies](#dependencies) for the native libraries each feature
//! needs. Disabling a feature has the following effects.
//!
//! - Without `cugraph`, graph functions return a typed capability error.
//! - Without `cuvs` or `cuml`, registered functions in that family remain
//!   discoverable but fail before staging input.
//! - Without `nvml`, device telemetry reports `FeatureDisabled` and leaves
//!   NVML values unset. CUDA telemetry and admission are unchanged.
//! - Without `server`, the `server` module is absent.
//!
//! Repository tools use `bench-support` for benchmarks and tests, and
//! `qualification` to close admission on one GPU during multi-GPU validation.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]
// Checking Send on the nested DataFusion planning and Flight SQL futures
// exceeds rustc's default trait recursion depth.
#![recursion_limit = "256"]

#[cfg(test)]
extern crate self as algeon;

pub mod attempt;
pub mod backend;
pub mod build_info;
pub mod capability;
#[cfg(all(test, any(feature = "cugraph", feature = "server")))]
#[path = "../tests/support/closing_backend.rs"]
mod closing_backend;
pub mod cugraph_sql;
pub mod cuml_sql;
pub mod cuvs_sql;
pub mod error;
mod final_plan_observation;
pub mod gpu_coverage;
pub mod gpu_functions;
mod gpu_query_planner;
#[cfg(feature = "cuvs")]
mod loaded_library;
#[cfg(feature = "server")]
mod metadata_query;
mod name_suggestion;
mod native;
pub mod native_exec;
pub mod native_report;
pub mod observability;
mod physical_plan;
pub mod planner;
pub mod query;
mod query_order;
pub mod report;
mod s3_storage;
#[cfg(feature = "server")]
pub mod server;
pub mod session;
pub mod source_cardinality;

pub use attempt::{AttemptDisposition, AttemptOptions, AttemptOutcome, QueryAttempt, QueryAttemptReport};
pub use backend::{
    GpuBackend, GpuDeviceConfig, GpuDeviceMemoryLimit, GpuDeviceProfile, GpuMemoryOwnership, GpuQueuePolicy,
};
pub use error::{DataFusionErrorExt, Error, ErrorCode, ErrorKind, ErrorStatus, QueryFailure, QueryResult};
pub use planner::GpuExecutionMode;
pub use query::{Query, QueryOutput, QueryStream};
