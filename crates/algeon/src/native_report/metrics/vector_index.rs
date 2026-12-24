use datafusion::physical_plan::metrics::MetricsSet;

use super::labels::{
    labels_by_name, optional_str, optional_string_label, optional_usize, optional_usize_label, string_label,
    usize_label,
};

const NATIVE_VECTOR_INDEX_CACHE_ROWS_METRIC_NAME: &str = "native_vector_index_cache_rows";

/// Stable nested metric row for one vector search that can use a resident
/// index, or for its search in one dataset shard.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativeVectorIndexCacheMetricRow {
    /// `hit`, `loaded`, `built` or `bypass`.
    pub outcome: String,
    /// Why the search bypassed the cache.
    pub bypass_reason: Option<String>,
    /// Zero-based dataset shard, when the outcome covers one of several.
    pub shard: Option<usize>,
    /// Number of dataset shards, when the outcome covers one of several.
    pub shard_count: Option<usize>,
    /// Dataset rows that pass the predicate, when the search counted them.
    pub matching_rows: Option<usize>,
    /// Dataset rows before the predicate, when the search counted them.
    pub dataset_rows: Option<usize>,
    /// `used`, `many_rows` or `exceeds_query_memory` for a filtered dataset:
    /// whether the search compared the queries with every matching row, or why
    /// it used an index.
    pub exact_search: Option<String>,
    /// Bytes of other cache entries that were evicted for the index.
    pub evicted_bytes: usize,
}

impl NativeVectorIndexCacheMetricRow {
    /// Serializes this nested row as stable comma-separated key/value pairs.
    pub fn to_stable_kv_row(&self) -> String {
        format!(
            "outcome={},bypass_reason={},shard={},shard_count={},matching_rows={},dataset_rows={},exact_search={},evicted_bytes={}",
            self.outcome,
            optional_str(self.bypass_reason.as_deref()),
            optional_usize(self.shard),
            optional_usize(self.shard_count),
            optional_usize(self.matching_rows),
            optional_usize(self.dataset_rows),
            optional_str(self.exact_search.as_deref()),
            self.evicted_bytes,
        )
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
            shard: optional_usize_label(&labels, "shard"),
            shard_count: optional_usize_label(&labels, "shard_count"),
            matching_rows: optional_usize_label(&labels, "matching_rows"),
            dataset_rows: optional_usize_label(&labels, "dataset_rows"),
            exact_search: optional_string_label(&labels, "exact_search"),
            evicted_bytes: usize_label(&labels, "evicted_bytes"),
        })
        .collect::<Vec<_>>();
    rows.sort();
    rows
}
