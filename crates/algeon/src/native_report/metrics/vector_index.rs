use datafusion::physical_plan::metrics::MetricsSet;

use super::labels::{labels_by_name, optional_str, optional_string_label, string_label};

const NATIVE_VECTOR_INDEX_CACHE_ROWS_METRIC_NAME: &str = "native_vector_index_cache_rows";

/// Stable nested metric row for one vector search that can use a resident index.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeVectorIndexCacheMetricRow {
    /// `hit`, `built` or `bypass`.
    pub outcome: String,
    /// Why the search bypassed the cache.
    pub bypass_reason: Option<String>,
}

impl NativeVectorIndexCacheMetricRow {
    /// Serializes this nested row as stable comma-separated key/value pairs.
    pub fn to_stable_kv_row(&self) -> String {
        format!("outcome={},bypass_reason={}", self.outcome, optional_str(self.bypass_reason.as_deref()))
    }
}

pub(super) fn vector_index_cache_rows(metrics: &MetricsSet) -> Vec<NativeVectorIndexCacheMetricRow> {
    let mut rows = metrics
        .iter()
        .filter(|metric| metric.value().name() == NATIVE_VECTOR_INDEX_CACHE_ROWS_METRIC_NAME)
        .map(|metric| labels_by_name(metric.labels()))
        .filter(|labels| labels.contains_key("outcome"))
        .map(|labels| NativeVectorIndexCacheMetricRow {
            outcome: string_label(&labels, "outcome"),
            bypass_reason: optional_string_label(&labels, "bypass_reason"),
        })
        .collect::<Vec<_>>();
    rows.sort();
    rows
}
