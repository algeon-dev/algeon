// `[observability.otlp]` against an in-process OTLP/gRPC collector.

use std::{collections::BTreeMap, sync::Mutex};

use algeon::{
    build_info::build_info,
    observability::{BackendMetricKind, backend_metric_descriptors},
    server::ServerOtlpConfig,
};
use opentelemetry_proto::tonic::{
    collector::metrics::v1::{
        ExportMetricsServiceRequest, ExportMetricsServiceResponse,
        metrics_service_server::{MetricsService, MetricsServiceServer},
    },
    common::v1::{KeyValue, any_value},
    metrics::v1::{AggregationTemporality, Metric, metric, number_data_point},
};
use tonic::{
    Request, Response, Status,
    transport::{Server, server::TcpIncoming},
};

use super::*;

/// The attribute values of one data point, in export order.
pub(super) fn series(attributes: &[KeyValue]) -> String {
    attributes
        .iter()
        .map(|attribute| match attribute.value.as_ref().and_then(|value| value.value.as_ref()) {
            Some(any_value::Value::StringValue(value)) => value.as_str(),
            other => panic!("{other:?}"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The data points of the sum metric `name` by their attribute values.
pub(super) fn sums(metrics: &BTreeMap<String, Metric>, name: &str) -> BTreeMap<String, i64> {
    let Some(metric::Data::Sum(sum)) = &metrics[name].data else {
        panic!("{name}");
    };
    sum.data_points
        .iter()
        .map(|point| match point.value {
            Some(number_data_point::Value::AsInt(value)) => (series(&point.attributes), value),
            ref other => panic!("{other:?}"),
        })
        .collect()
}

/// Records every request, and refuses each one while `refuse` is set.
#[derive(Clone, Default)]
pub(super) struct Collector {
    requests: Arc<Mutex<Vec<ExportMetricsServiceRequest>>>,
    refuse: Arc<AtomicBool>,
}

#[tonic::async_trait]
impl MetricsService for Collector {
    async fn export(
        &self,
        request: Request<ExportMetricsServiceRequest>,
    ) -> std::result::Result<Response<ExportMetricsServiceResponse>, Status> {
        if self.refuse.load(Ordering::SeqCst) {
            return Err(Status::unavailable("collector is restarting"));
        }
        self.requests.lock().unwrap().push(request.into_inner());
        Ok(Response::new(ExportMetricsServiceResponse::default()))
    }
}

impl Collector {
    pub(super) async fn serve(&self) -> String {
        let incoming = TcpIncoming::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let endpoint = format!("http://{}", incoming.local_addr().unwrap());
        tokio::spawn(
            Server::builder().add_service(MetricsServiceServer::new(self.clone())).serve_with_incoming(incoming),
        );
        endpoint
    }

    /// The metrics of the last request, by name.
    pub(super) fn last_metrics(&self) -> BTreeMap<String, Metric> {
        let requests = self.requests.lock().unwrap();
        let [resource_metrics] = &requests.last().expect("an export").resource_metrics[..] else {
            panic!("one resource per request");
        };
        let attributes = resource_metrics
            .resource
            .as_ref()
            .unwrap()
            .attributes
            .iter()
            .map(|attribute| (attribute.key.as_str(), attribute.value.clone().unwrap().value.unwrap()))
            .collect::<BTreeMap<_, _>>();
        let string = |value: &str| any_value::Value::StringValue(value.to_string());
        assert_eq!(attributes["service.name"], string("algeon-server"));
        assert_eq!(attributes["service.version"], string(build_info().version));
        resource_metrics.scope_metrics[0].metrics.iter().map(|metric| (metric.name.clone(), metric.clone())).collect()
    }
}

/// The value of `algeon.gpu.attempts.completed`, over all outcomes.
fn completed_attempts(metrics: &BTreeMap<String, Metric>) -> i64 {
    let Some(metric::Data::Sum(sum)) = &metrics["algeon.gpu.attempts.completed"].data else {
        panic!("{metrics:?}");
    };
    sum.data_points
        .iter()
        .map(|point| match point.value {
            Some(number_data_point::Value::AsInt(value)) => value,
            ref other => panic!("{other:?}"),
        })
        .sum()
}

async fn start_exporting_server(
    otlp: ServerOtlpConfig,
) -> (FlightSqlServiceClient<Channel>, CancellationToken, JoinHandle<ServerResult<()>>, tempfile::TempDir) {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    config.observability.otlp = Some(otlp);
    let dir = FlightSqlTempfileBuilder::new().prefix("algeon-otlp-").tempdir().unwrap();
    let path = dir.path().join("edges.parquet");
    write_update_edges_parquet(&path);
    let shutdown = CancellationToken::new();
    let server = FlightSqlServer::builder()
        .config(config)
        .listener(listener)
        .shutdown(ServerShutdown::Token(shutdown.clone()))
        .build()
        .await
        .unwrap();
    server
        .session_context()
        .register_parquet("edges", path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    let server = tokio::spawn(server.serve());
    (connect_with_retry(addr).await, shutdown, server, dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clean_shutdown_exports_every_metric_kind_of_the_last_query() {
    let collector = Collector::default();
    let endpoint = collector.serve().await;
    // Only the first tick and the final export fall inside the test.
    let otlp = ServerOtlpConfig { endpoint, export_interval: Duration::from_secs(3600) };
    let (mut client, shutdown, server, _dir) = start_exporting_server(otlp).await;
    execute_batches(&mut client, "SELECT src FROM edges ORDER BY src LIMIT 1").await;
    shutdown.cancel();
    timeout(Duration::from_secs(30), server).await.unwrap().unwrap().unwrap();

    let metrics = collector.last_metrics();
    assert_eq!(completed_attempts(&metrics), 1);
    for descriptor in backend_metric_descriptors() {
        let metric = metrics.get(descriptor.name).unwrap_or_else(|| panic!("{} is not exported", descriptor.name));
        assert_eq!(metric.unit, descriptor.unit.as_ucum(), "{}", descriptor.name);
        let cumulative = AggregationTemporality::Cumulative as i32;
        match (descriptor.kind, metric.data.as_ref().unwrap()) {
            (BackendMetricKind::Counter, metric::Data::Sum(sum)) => {
                assert!(sum.is_monotonic && sum.aggregation_temporality == cumulative);
            },
            (BackendMetricKind::Gauge | BackendMetricKind::Max, metric::Data::Gauge(gauge)) => {
                assert_eq!(gauge.data_points.len(), 1, "one GPU: {}", descriptor.name);
            },
            (BackendMetricKind::Histogram, metric::Data::Histogram(histogram)) => {
                assert_eq!(histogram.aggregation_temporality, cumulative);
                // The query calls no GPU table function, so only that histogram is empty.
                assert_eq!(
                    histogram.data_points.iter().any(|point| point.count > 0),
                    descriptor.name != "algeon.gpu.function.duration",
                    "{histogram:?}"
                );
                for point in &histogram.data_points {
                    assert!(point.start_time_unix_nano <= point.time_unix_nano);
                    assert_eq!(point.explicit_bounds.len() + 1, point.bucket_counts.len());
                    assert_eq!(point.bucket_counts.iter().sum::<u64>(), point.count);
                }
            },
            (kind, data) => panic!("{} has kind {kind:?} but was exported as {data:?}", descriptor.name),
        }
    }
}

/// The exporter runs beside the queries: they succeed while every export
/// fails, and the export after the collector returns carries their counts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_exports_leave_queries_alone_and_recover() {
    let collector = Collector::default();
    collector.refuse.store(true, Ordering::SeqCst);
    let endpoint = collector.serve().await;
    let otlp = ServerOtlpConfig { endpoint, export_interval: Duration::from_millis(100) };
    let (mut client, shutdown, server, _dir) = start_exporting_server(otlp).await;
    execute_batches(&mut client, "SELECT src FROM edges ORDER BY src LIMIT 1").await;
    collector.refuse.store(false, Ordering::SeqCst);
    timeout(Duration::from_secs(10), async {
        while collector.requests.lock().unwrap().is_empty() || completed_attempts(&collector.last_metrics()) == 0 {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the periodic export resumes and counts the query");
    shutdown.cancel();
    timeout(Duration::from_secs(30), server).await.unwrap().unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unreachable_collector_does_not_delay_shutdown() {
    let unused = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", unused.local_addr().unwrap());
    drop(unused);
    let otlp = ServerOtlpConfig { endpoint, export_interval: Duration::from_millis(100) };
    let (mut client, shutdown, server, _dir) = start_exporting_server(otlp).await;
    execute_batches(&mut client, "SELECT src FROM edges ORDER BY src LIMIT 1").await;
    shutdown.cancel();
    timeout(Duration::from_secs(10), server)
        .await
        .expect("a refused connection ends the final export at once")
        .unwrap()
        .expect("a failed export does not fail the server");
}
