//! The standard `grpc.health.v1.Health` service on the Flight SQL port.
//!
//! It is a separate gRPC service, so the Flight SQL credentials do not apply
//! to it. A configured client CA still does, because TLS ends before gRPC.

use std::time::Duration;

use arrow_flight::flight_service_server::FlightServiceServer;
use futures::stream::{self, BoxStream, StreamExt};
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status, server::NamedService};
use tonic_health::pb::{
    HealthCheckRequest, HealthCheckResponse, health_check_response::ServingStatus, health_server::Health,
};

use super::{backend::GpuBackend, flight::DatafusionAlgeonFlightSqlService};
use crate::observability::BackendAdmissionHealth;

const FLIGHT_SERVICE_NAME: &str = FlightServiceServer::<DatafusionAlgeonFlightSqlService>::NAME;

/// How often `Watch` compares the status with the last one it sent.
const WATCH_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Clone)]
pub(super) struct ServerHealth {
    backend: GpuBackend,
    shutdown: CancellationToken,
}

impl ServerHealth {
    /// `shutdown` is cancelled when the drain starts.
    pub(super) fn new(backend: GpuBackend, shutdown: CancellationToken) -> Self {
        Self { backend, shutdown }
    }

    /// The server is one unit: the overall service (`""`) and the Flight
    /// service always have the same status.
    fn status(&self, service: &str) -> ServingStatus {
        if !matches!(service, "" | FLIGHT_SERVICE_NAME) {
            return ServingStatus::ServiceUnknown;
        }
        let admits = |health| health == BackendAdmissionHealth::Open;
        let a_device_admits =
            self.backend.metrics_snapshot().devices.iter().flatten().any(|device| admits(device.admission.health));
        if a_device_admits && !self.shutdown.is_cancelled() {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        }
    }
}

fn response(status: ServingStatus) -> HealthCheckResponse {
    HealthCheckResponse { status: status.into() }
}

#[tonic::async_trait]
impl Health for ServerHealth {
    async fn check(&self, request: Request<HealthCheckRequest>) -> Result<Response<HealthCheckResponse>, Status> {
        match self.status(&request.get_ref().service) {
            ServingStatus::ServiceUnknown => Err(Status::not_found("the server does not have this service")),
            status => Ok(Response::new(response(status))),
        }
    }

    type WatchStream = BoxStream<'static, Result<HealthCheckResponse, Status>>;

    /// Ends after it has reported the shutdown. An open stream would
    /// otherwise hold the drain until the grace runs out.
    async fn watch(&self, request: Request<HealthCheckRequest>) -> Result<Response<Self::WatchStream>, Status> {
        let service = request.into_inner().service;
        let watch = (self.clone(), service, None);
        let statuses = stream::unfold(watch, |(health, service, last)| async move {
            loop {
                let stopping = health.shutdown.is_cancelled();
                let status = health.status(&service);
                if last != Some(status) {
                    return Some((Ok(response(status)), (health, service, Some(status))));
                }
                if stopping {
                    return None;
                }
                tokio::select! {
                    () = health.shutdown.cancelled() => {},
                    () = sleep(WATCH_INTERVAL) => {},
                }
            }
        });
        Ok(Response::new(statuses.boxed()))
    }
}
