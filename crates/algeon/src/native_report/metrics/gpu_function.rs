use datafusion::physical_plan::metrics::MetricsSet;

use super::labels::{labels_by_name, string_label, usize_label};

const NATIVE_GPU_FUNCTION_ROWS_METRIC_NAME: &str = "native_gpu_function_rows";

/// Stable nested metric row for one GPU table function call.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeGpuFunctionMetricRow {
    /// Catalog name of the function.
    pub function: String,
    /// `ok`, `error` or `cancelled`.
    pub outcome: String,
    /// Stable error code of a failed call, otherwise `none`.
    pub error_code: String,
    /// Nanoseconds from the function's inputs being ready to its result.
    pub elapsed_ns: usize,
    /// Rows read from the input relations, without reads that only supply
    /// passthrough columns.
    pub input_rows: usize,
    /// Rows returned.
    pub output_rows: usize,
}

impl NativeGpuFunctionMetricRow {
    /// Serializes this nested row as stable comma-separated key/value pairs.
    pub fn to_stable_kv_row(&self) -> String {
        format!(
            "function={},outcome={},error_code={},elapsed_ns={},input_rows={},output_rows={}",
            self.function, self.outcome, self.error_code, self.elapsed_ns, self.input_rows, self.output_rows,
        )
    }
}

pub(super) fn gpu_function_rows(metrics: &MetricsSet) -> Vec<NativeGpuFunctionMetricRow> {
    let mut rows = metrics
        .iter()
        .filter(|metric| metric.value().name() == NATIVE_GPU_FUNCTION_ROWS_METRIC_NAME)
        .map(|metric| labels_by_name(metric.labels()))
        .filter(|labels| labels.contains_key("function"))
        .map(|labels| NativeGpuFunctionMetricRow {
            function: string_label(&labels, "function"),
            outcome: string_label(&labels, "outcome"),
            error_code: string_label(&labels, "error_code"),
            elapsed_ns: usize_label(&labels, "elapsed_ns"),
            input_rows: usize_label(&labels, "input_rows"),
            output_rows: usize_label(&labels, "output_rows"),
        })
        .collect::<Vec<_>>();
    rows.sort();
    rows
}
