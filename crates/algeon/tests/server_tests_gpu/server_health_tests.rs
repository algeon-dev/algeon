//! `grpc.health.v1.Health` on the Flight SQL port.

use std::time::Duration;

use algeon::{
    backend::{GpuBackend, GpuMemoryOwnership},
    server::{
        AuthConfig, AuthMode, FlightSqlServer, Result as ServerResult, ServerConfig, ServerShutdown, StaticUserConfig,
        backend_from_server_config, hash_password, init_cuda_device,
    },
};
use tokio::{task::JoinHandle, time::timeout};
use tokio_util::sync::CancellationToken;
use tonic::{
    Code, Streaming,
    transport::{Channel, Endpoint},
};
use tonic_health::pb::{
    HealthCheckRequest, HealthCheckResponse, health_check_response::ServingStatus, health_client::HealthClient,
};

const FLIGHT_SERVICE: &str = "arrow.flight.protocol.FlightService";

fn request(service: &str) -> HealthCheckRequest {
    HealthCheckRequest { service: service.to_string() }
}

async fn next_status(watch: &mut Streaming<HealthCheckResponse>) -> Option<ServingStatus> {
    let next = timeout(Duration::from_secs(10), watch.message()).await.expect("a status change is sent");
    next.unwrap().map(|response| response.status())
}

/// A server with authentication on, and a health client without credentials.
async fn health_test_server() -> (GpuBackend, HealthClient<Channel>, CancellationToken, JoinHandle<ServerResult<()>>) {
    init_cuda_device(0).unwrap();
    let mut config = ServerConfig::from_vars(Vec::<(String, String)>::new()).unwrap();
    config.gpu_memory_ownership = vec![(0, GpuMemoryOwnership::WholeDeviceExclusive)];
    config.auth = AuthConfig {
        mode: AuthMode::BasicBearer {
            users: vec![StaticUserConfig {
                username: "alice".to_string(),
                password_hash: hash_password("s3cret").unwrap(),
            }],
            token_ttl_secs: 3600,
        },
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let backend = backend_from_server_config(&config).unwrap();
    let shutdown = CancellationToken::new();
    let server = FlightSqlServer::builder()
        .config(config)
        .backend(backend.clone())
        .listener(listener)
        .shutdown(ServerShutdown::Token(shutdown.clone()))
        .build()
        .await
        .unwrap();
    let server = tokio::spawn(server.serve());
    let channel = Endpoint::from_shared(format!("http://{addr}")).unwrap().connect().await.unwrap();
    (backend, HealthClient::new(channel), shutdown, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_needs_no_credentials_on_an_authenticated_server() {
    let (_backend, mut client, shutdown, server) = health_test_server().await;
    for service in ["", FLIGHT_SERVICE] {
        let status = client.check(request(service)).await.unwrap().into_inner().status();
        assert_eq!(status, ServingStatus::Serving, "{service:?}");
    }
    let unknown = client.check(request("another.Service")).await.unwrap_err();
    assert_eq!(unknown.code(), Code::NotFound);

    shutdown.cancel();
    timeout(Duration::from_secs(30), server).await.expect("the server drains").unwrap().unwrap();
}

/// `qualification` provides the only way to close a device without a CUDA fault.
#[cfg(feature = "qualification")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_embedded_server_reports_a_closed_backend_and_leaves_shutdown_to_its_owner() {
    let (backend, mut client, shutdown, server) = health_test_server().await;
    let mut watch = client.watch(request(FLIGHT_SERVICE)).await.unwrap().into_inner();
    assert_eq!(next_status(&mut watch).await, Some(ServingStatus::Serving));
    assert_eq!(backend.unrecoverable_fault(), None);

    backend.quarantine_device_for_qualification(0).unwrap();
    assert_eq!(next_status(&mut watch).await, Some(ServingStatus::NotServing));
    let fault = timeout(Duration::from_secs(10), backend.wait_for_unrecoverable_fault()).await.unwrap();
    assert_eq!(fault.closures().iter().map(|closure| closure.device_ordinal).collect::<Vec<_>>(), [0]);
    // The answer also proves that the server still serves after the fault.
    assert_eq!(client.check(request("")).await.unwrap().into_inner().status(), ServingStatus::NotServing);

    shutdown.cancel();
    timeout(Duration::from_secs(30), server).await.expect("the server drains").unwrap().unwrap();
}

/// A watch that outlived the shutdown would hold the drain for the whole grace.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_reports_not_serving_and_ends_an_open_watch() {
    let (_backend, mut client, shutdown, server) = health_test_server().await;
    let mut watch = client.watch(request("")).await.unwrap().into_inner();
    let mut unknown = client.watch(request("another.Service")).await.unwrap().into_inner();
    assert_eq!(next_status(&mut watch).await, Some(ServingStatus::Serving));
    assert_eq!(next_status(&mut unknown).await, Some(ServingStatus::ServiceUnknown));

    shutdown.cancel();
    assert_eq!(next_status(&mut watch).await, Some(ServingStatus::NotServing));
    assert_eq!(next_status(&mut watch).await, None);
    timeout(Duration::from_secs(10), server).await.expect("the drain does not wait for the watch").unwrap().unwrap();
}
