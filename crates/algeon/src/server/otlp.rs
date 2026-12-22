//! OTLP/gRPC export of the backend metrics.
//!
//! The engine owns the metric names, units, labels, bucket bounds and
//! aggregation semantics. The exporter reads one coherent
//! [`BackendMetricsSnapshot`] and copies every descriptor into one request.

use std::{
    future::Future,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use opentelemetry_proto::tonic::{
    collector::metrics::v1::{ExportMetricsServiceRequest, metrics_service_client::MetricsServiceClient},
    common::v1::{AnyValue, InstrumentationScope, KeyValue, any_value},
    metrics::v1::{
        AggregationTemporality, Gauge, Histogram, HistogramDataPoint, Metric, NumberDataPoint, ResourceMetrics,
        ScopeMetrics, Sum, metric, number_data_point,
    },
    resource::v1::Resource,
};
use tokio::time::{MissedTickBehavior, interval, timeout_at};
use tokio_util::{sync::CancellationToken, task::AbortOnDropHandle};
use tonic::transport::{Channel, ClientTlsConfig, Endpoint};
use url::Url;

use super::{
    Result, ServerError,
    backend::GpuBackend,
    config::{ServerOtlpConfig, install_rustls_crypto_provider},
};
use crate::{
    build_info::build_info,
    observability::{
        BackendMetricAttribute, BackendMetricAttributeValue, BackendMetricDescriptor, BackendMetricKind,
        BackendMetricSample, BackendMetricSampleValue, BackendMetricsSnapshot, backend_metric_descriptors,
    },
};

/// Bounds the connection attempt and the export call, each.
const EXPORT_TIMEOUT: Duration = Duration::from_secs(10);

/// Why `endpoint` cannot name an OTLP/gRPC collector, or `None` when it can.
pub(super) fn endpoint_problem(endpoint: &str) -> Option<&'static str> {
    let Ok(url) = Url::parse(endpoint) else {
        return Some("must be an absolute URL such as http://collector:4317");
    };
    if !matches!(url.scheme(), "http" | "https") {
        return Some("must use http or https");
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Some("must not contain credentials");
    }
    if !matches!(url.path(), "" | "/") || url.query().is_some() || url.fragment().is_some() {
        return Some("must not contain a path, query or fragment; OTLP/gRPC has a fixed method path");
    }
    None
}

/// Exports every backend metric to one OTLP/gRPC collector.
///
/// Counters are cumulative monotonic sums and histograms are cumulative, both
/// counted from the exporter's creation time. Gauges and maxima are gauges.
/// The exporter holds no schedule: each [`Self::export`] sends one snapshot.
pub struct OtlpMetricsExporter {
    client: MetricsServiceClient<Channel>,
    resource: Resource,
    start_time_unix_nano: u64,
    snapshot: Box<dyn Fn() -> BackendMetricsSnapshot + Send + Sync>,
}

impl OtlpMetricsExporter {
    /// Creates an exporter for `endpoint`, an `http` or `https` URL without a
    /// path. `https` verifies the collector against the system trust roots.
    ///
    /// The connection opens at the first export and reopens after a failure.
    /// `service_name` and `service_version` become the resource attributes
    /// `service.name` and `service.version`. `snapshot` returns the metrics to
    /// send, normally [`GpuBackend::metrics_snapshot`]. Must be called inside
    /// a Tokio runtime.
    pub fn new(
        endpoint: &str,
        service_name: &str,
        service_version: &str,
        snapshot: impl Fn() -> BackendMetricsSnapshot + Send + Sync + 'static,
    ) -> Result<Self> {
        const FIELD: &str = "observability.otlp.endpoint";
        if let Some(problem) = endpoint_problem(endpoint) {
            return Err(ServerError::invalid_config(FIELD, problem));
        }
        let invalid = |error| ServerError::invalid_config_with_source(FIELD, "cannot be used", error);
        let mut channel = Endpoint::from_shared(endpoint.to_string())
            .map_err(invalid)?
            .connect_timeout(EXPORT_TIMEOUT)
            .timeout(EXPORT_TIMEOUT);
        if channel.uri().scheme_str() == Some("https") {
            install_rustls_crypto_provider();
            channel = channel.tls_config(ClientTlsConfig::new().with_enabled_roots()).map_err(invalid)?;
        }
        Ok(Self {
            client: MetricsServiceClient::new(channel.connect_lazy()),
            resource: Resource {
                attributes: vec![
                    attribute("service.name", string_value(service_name)),
                    attribute("service.version", string_value(service_version)),
                ],
                ..Default::default()
            },
            start_time_unix_nano: unix_nanos_now(),
            snapshot: Box::new(snapshot),
        })
    }

    /// Sends the current snapshot. Fails with `server_transport_failure` when
    /// the collector cannot be reached, answers with an error, or rejects data
    /// points. A failed export needs no repair: the next one is cumulative.
    pub async fn export(&self) -> Result<()> {
        let request = metrics_request(
            &(self.snapshot)(),
            self.resource.clone(),
            self.start_time_unix_nano,
            // The wall clock can step back below the start time.
            unix_nanos_now().max(self.start_time_unix_nano),
        )?;
        let response =
            self.client.clone().export(request).await.map_err(|status| {
                ServerError::metrics_export("the OTLP collector did not accept the metrics", status)
            })?;
        match response.into_inner().partial_success {
            Some(partial) if partial.rejected_data_points != 0 => Err(ServerError::metrics_export(
                "the OTLP collector rejected data points",
                std::io::Error::other(format!("{} rejected: {}", partial.rejected_data_points, partial.error_message)),
            )),
            _ => Ok(()),
        }
    }
}

fn metrics_request(
    snapshot: &BackendMetricsSnapshot,
    resource: Resource,
    start_time_unix_nano: u64,
    time_unix_nano: u64,
) -> Result<ExportMetricsServiceRequest> {
    let metrics = backend_metric_descriptors()
        .iter()
        .map(|descriptor| {
            let samples = snapshot
                .project_backend_metric(descriptor)
                .map_err(|error| ServerError::metrics_export("the backend metrics cannot be projected", error))?;
            Ok(otlp_metric(descriptor, samples, start_time_unix_nano, time_unix_nano))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ExportMetricsServiceRequest {
        resource_metrics: vec![ResourceMetrics {
            resource: Some(resource),
            scope_metrics: vec![ScopeMetrics {
                scope: Some(InstrumentationScope {
                    name: "algeon".to_string(),
                    version: build_info().version.to_string(),
                    ..Default::default()
                }),
                metrics,
                ..Default::default()
            }],
            ..Default::default()
        }],
    })
}

fn otlp_metric(
    descriptor: &BackendMetricDescriptor,
    samples: Vec<BackendMetricSample>,
    start_time_unix_nano: u64,
    time_unix_nano: u64,
) -> Metric {
    let mut numbers = Vec::new();
    let mut histograms = Vec::new();
    for sample in samples {
        let attributes = sample.attributes.iter().map(otlp_attribute).collect();
        match sample.value {
            BackendMetricSampleValue::Scalar(value) => numbers.push(NumberDataPoint {
                attributes,
                start_time_unix_nano,
                time_unix_nano,
                value: Some(number_data_point::Value::AsInt(i64::try_from(value).unwrap_or(i64::MAX))),
                ..Default::default()
            }),
            BackendMetricSampleValue::Histogram(histogram) => histograms.push(HistogramDataPoint {
                attributes,
                start_time_unix_nano,
                time_unix_nano,
                count: histogram.count,
                sum: Some(histogram.sum),
                bucket_counts: histogram.bucket_counts.to_vec(),
                explicit_bounds: histogram.explicit_bounds,
                ..Default::default()
            }),
        }
    }
    let cumulative = AggregationTemporality::Cumulative as i32;
    let data = match descriptor.kind {
        BackendMetricKind::Counter => {
            metric::Data::Sum(Sum { data_points: numbers, aggregation_temporality: cumulative, is_monotonic: true })
        },
        BackendMetricKind::Gauge | BackendMetricKind::Max => metric::Data::Gauge(Gauge { data_points: numbers }),
        BackendMetricKind::Histogram => {
            metric::Data::Histogram(Histogram { data_points: histograms, aggregation_temporality: cumulative })
        },
    };
    Metric {
        name: descriptor.name.to_string(),
        unit: descriptor.unit.as_ucum().to_string(),
        data: Some(data),
        ..Default::default()
    }
}

fn otlp_attribute(source: &BackendMetricAttribute) -> KeyValue {
    let value = match source.value {
        BackendMetricAttributeValue::I64(value) => any_value::Value::IntValue(value),
        BackendMetricAttributeValue::Str(value) => string_value(value),
    };
    attribute(source.key, value)
}

fn string_value(value: &str) -> any_value::Value {
    any_value::Value::StringValue(value.to_string())
}

fn attribute(key: &str, value: any_value::Value) -> KeyValue {
    KeyValue { key: key.to_string(), value: Some(AnyValue { value: Some(value) }), ..Default::default() }
}

fn unix_nanos_now() -> u64 {
    let since_epoch = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    u64::try_from(since_epoch.as_nanos()).unwrap_or(u64::MAX)
}

/// The server's periodic export. It runs on its own task and reads the same
/// snapshot an embedding application can, so a slow collector delays only the
/// next export. Dropping it aborts the task.
pub(super) struct MetricsExportTask {
    stop: CancellationToken,
    task: AbortOnDropHandle<OtlpMetricsExporter>,
}

impl MetricsExportTask {
    pub(super) fn start(config: &ServerOtlpConfig, backend: GpuBackend) -> Result<Self> {
        let exporter = OtlpMetricsExporter::new(&config.endpoint, "algeon-server", build_info().version, move || {
            backend.metrics_snapshot()
        })?;
        tracing::info!(
            endpoint = %config.endpoint,
            export_interval_secs = config.export_interval.as_secs(),
            "exporting backend metrics over OTLP/gRPC"
        );
        let stop = CancellationToken::new();
        let period = config.export_interval;
        let task = AbortOnDropHandle::new(tokio::spawn({
            let stop = stop.clone();
            async move {
                // An export in progress is dropped at the stop, because the
                // final export carries the same cumulative values.
                let _ = stop.run_until_cancelled(export_periodically(period, || exporter.export())).await;
                exporter
            }
        }));
        Ok(Self { stop, task })
    }

    /// Sends the last snapshot after the drain, no later than `deadline`.
    pub(super) async fn finish(self, deadline: Instant) {
        self.stop.cancel();
        let exported = timeout_at(deadline.into(), async {
            let exporter =
                self.task.await.map_err(|error| ServerError::metrics_export("the OTLP export task failed", error))?;
            exporter.export().await
        })
        .await;
        match exported {
            Ok(Ok(())) => {},
            Ok(Err(error)) => tracing::warn!(%error, "final OTLP metrics export failed"),
            Err(_) => tracing::warn!("final OTLP metrics export did not finish within the shutdown grace"),
        }
    }
}

/// Exports at once and then every `period`. Of consecutive failures only the
/// first is logged above debug level, and the recovery reports their number.
async fn export_periodically<F>(period: Duration, mut export: impl FnMut() -> F) -> !
where F: Future<Output = Result<()>> {
    let mut ticks = interval(period);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut failures = 0_u64;
    loop {
        ticks.tick().await;
        match export().await {
            Ok(()) if failures > 0 => {
                tracing::info!(failed_exports = failures, "OTLP metrics export recovered");
                failures = 0;
            },
            Ok(()) => {},
            Err(error) => {
                failures += 1;
                if failures == 1 {
                    tracing::warn!(%error, "OTLP metrics export failed; retrying at the next interval");
                } else {
                    tracing::debug!(%error, failed_exports = failures, "OTLP metrics export failed again");
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io,
        sync::{Arc, Mutex},
    };

    use tokio::time::sleep;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::fmt::{MakeWriter, Subscriber as FmtSubscriber};

    use super::*;

    #[derive(Clone, Default)]
    struct Logs(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Logs {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for Logs {
        type Writer = Self;

        fn make_writer(&'a self) -> Self {
            self.clone()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn repeated_export_failures_log_once_and_report_the_recovery() {
        let logs = Logs::default();
        let subscriber = FmtSubscriber::builder().with_ansi(false).with_writer(logs.clone()).finish();
        let mut exports = 0;
        let export = || {
            exports += 1;
            let failed = exports <= 5;
            async move {
                match failed {
                    true => Err(ServerError::metrics_export("collector down", io::Error::other("refused"))),
                    false => Ok(()),
                }
            }
        };
        tokio::select! {
            () = export_periodically(Duration::from_secs(60), export).with_subscriber(subscriber) => {},
            () = sleep(Duration::from_secs(60 * 7 + 1)) => {},
        }
        assert_eq!(exports, 8);
        let logs = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert_eq!(logs.matches("OTLP metrics export failed").count(), 1, "{logs}");
        assert!(logs.contains("collector down: refused"), "{logs}");
        assert!(logs.contains("OTLP metrics export recovered") && logs.contains("failed_exports=5"), "{logs}");
    }
}
