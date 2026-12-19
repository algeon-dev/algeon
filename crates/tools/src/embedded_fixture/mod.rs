//! Shared state for the REST and Flight acceptance fixture.
//!
//! Holds state passed between the fixture HTTP API frontend, Flight SQL
//! frontend, pipeline registry, and shared GPU backend.

use std::{net::SocketAddr, sync::Arc};

use algeon::backend::GpuBackend;
use datafusion::prelude::SessionContext;

pub mod flight;
pub mod pipelines;
pub mod rest;

#[derive(Clone)]
pub struct AppState {
    pub ctx: Arc<SessionContext>,
    pub backend: GpuBackend,
    pub pipelines: pipelines::PipelineRegistry,
}

impl AppState {
    pub fn new(ctx: Arc<SessionContext>, backend: GpuBackend) -> Self {
        Self { ctx, backend, pipelines: pipelines::PipelineRegistry::default() }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BindAddrs {
    pub rest: SocketAddr,
    pub flight: Option<SocketAddr>,
}
