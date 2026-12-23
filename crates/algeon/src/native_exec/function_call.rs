//! Counts one GPU table function call on the backend and reports it in the
//! query's metrics.

use std::time::Instant;

use datafusion::error::DataFusionError;
use query_runtime::{
    metrics::{VectorIndexCacheOutcome, VectorIndexCacheRow},
    runtime::{GpuCacheOutcome, GpuFunctionCache, GpuFunctionCall, GpuFunctionCallOutcome, GpuFunctionMetrics},
};

use super::{AlgeonNativeMetrics, NativeExecutionConfig};
use crate::error::{ErrorKind, FailedStatement, classify};

/// One running call of a GPU table function. It starts when the input
/// relations that the call always reads are ready, so the time and the
/// failures of the producers that compute them are not the function's. A
/// dataset that only some plans of an index call read is computed inside the
/// call. Dropping it without [`Self::finish`] counts a cancelled call, or a
/// failed one during an unwind.
pub(crate) struct GpuTableFunctionCall {
    function: &'static str,
    started: Instant,
    metrics: AlgeonNativeMetrics,
    backend: Option<(GpuFunctionMetrics, GpuFunctionCall)>,
    input_rows: u64,
    finished: bool,
}

impl GpuTableFunctionCall {
    /// Starts a call of the catalog function `function` whose per-query row
    /// goes to `metrics`.
    pub(crate) fn start(config: &NativeExecutionConfig, function: &'static str, metrics: AlgeonNativeMetrics) -> Self {
        let backend = config.function_metrics().map(|backend| {
            let call = backend.start_call(function);
            (backend, call)
        });
        Self { function, started: Instant::now(), metrics, backend, input_rows: 0, finished: false }
    }

    /// Adds rows the call read from its input relations.
    pub(crate) fn add_input_rows(&mut self, rows: u64) {
        self.input_rows = self.input_rows.saturating_add(rows);
    }

    /// Counts one lookup the call made in `cache`.
    pub(crate) fn record_cache_lookup(&self, cache: GpuFunctionCache, outcome: GpuCacheOutcome) {
        if let Some((backend, _)) = &self.backend {
            backend.record_cache_lookup(self.function, cache, outcome);
        }
    }

    /// Counts the index cache lookups that the call's metrics report.
    pub(crate) fn record_vector_index_lookups(&self, rows: &[VectorIndexCacheRow]) {
        for row in rows {
            let outcome = match row.outcome {
                VectorIndexCacheOutcome::Hit => GpuCacheOutcome::Hit,
                VectorIndexCacheOutcome::Loaded => GpuCacheOutcome::Loaded,
                VectorIndexCacheOutcome::Built => GpuCacheOutcome::Built,
                VectorIndexCacheOutcome::Bypass(_) => GpuCacheOutcome::Bypass,
            };
            self.record_cache_lookup(GpuFunctionCache::VectorIndex, outcome);
        }
    }

    /// Ends the call with `result`, which holds the output row count of a call
    /// that succeeded.
    pub(crate) fn finish(mut self, result: Result<u64, &DataFusionError>) {
        let (outcome, output_rows) = match result {
            Ok(rows) => (GpuFunctionCallOutcome::Ok, rows),
            Err(error) => (failure_outcome(error), 0),
        };
        self.record(outcome, output_rows);
    }

    /// Ends a BFS follower that must run the call itself after all, without
    /// counting it.
    #[cfg(feature = "cugraph")]
    pub(crate) fn discard(mut self) {
        self.finished = true;
        if let Some((_, call)) = self.backend.take() {
            call.discard();
        }
    }

    fn record(&mut self, outcome: GpuFunctionCallOutcome, output_rows: u64) {
        self.finished = true;
        // The backend can count another outcome, which the row reports too.
        let (outcome, elapsed_ns) = match self.backend.take() {
            Some((_, call)) => call.finish(outcome, self.input_rows, output_rows),
            None => (outcome, u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX)),
        };
        self.metrics.record_gpu_function_row(self.function, outcome, elapsed_ns, self.input_rows, output_rows);
    }
}

fn failure_outcome(error: &DataFusionError) -> GpuFunctionCallOutcome {
    let code = classify(error, FailedStatement::Other);
    if code.kind() == ErrorKind::Cancelled {
        GpuFunctionCallOutcome::Cancelled
    } else {
        GpuFunctionCallOutcome::Error(code.as_str())
    }
}

impl Drop for GpuTableFunctionCall {
    fn drop(&mut self) {
        if !self.finished {
            self.record(GpuFunctionCallOutcome::abandoned(), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use datafusion::{error::DataFusionError, physical_plan::metrics::ExecutionPlanMetricsSet};

    use super::GpuTableFunctionCall;
    use crate::{
        error::{Error, ErrorCode},
        native_exec::{AlgeonNativeMetrics, NativeExecutionConfig},
        native_report::NativeDataFusionExecutionMetrics,
    };

    #[test]
    fn a_function_row_reports_how_its_call_ended() {
        let config = NativeExecutionConfig::default();
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = AlgeonNativeMetrics::new(&metrics_set, 0);
        let start = || GpuTableFunctionCall::start(&config, "cuvs_cagra", metrics.clone());
        for code in [ErrorCode::QueryTimeout, ErrorCode::DeviceFault] {
            start().finish(Err(&DataFusionError::from(Error::new(code, "test", "the call failed"))));
        }
        drop(start());
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _call = start();
            panic!("the call unwinds");
        }));
        assert!(unwound.is_err());

        let rows = NativeDataFusionExecutionMetrics::from_metrics(&metrics_set.clone_inner()).gpu_function_rows;
        let mut outcomes = rows.iter().map(|row| (row.outcome.as_str(), row.error_code.as_str())).collect::<Vec<_>>();
        outcomes.sort_unstable();
        assert_eq!(
            outcomes,
            [("cancelled", "none"), ("cancelled", "none"), ("error", "device_fault"), ("error", "internal")]
        );
    }
}
