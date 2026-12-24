use query_planning::plan::VectorIndexCacheBypass;
use serde_json::{Value, json};

/// How one vector search used the resident index cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIndexCacheOutcome {
    /// The search read a retained index. The dataset input was not executed.
    Hit,
    /// The search read an index that was loaded from the index directory. The
    /// dataset input was not executed.
    Loaded,
    /// The search built an index and the cache retained it.
    Built,
    /// The search used a query-local index or no index.
    Bypass(VectorIndexCacheBypass),
}

impl VectorIndexCacheOutcome {
    /// Stable lowercase outcome code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Loaded => "loaded",
            Self::Built => "built",
            Self::Bypass(_) => "bypass",
        }
    }

    /// Why the search bypassed the cache.
    pub const fn bypass_reason(self) -> Option<VectorIndexCacheBypass> {
        match self {
            Self::Hit | Self::Loaded | Self::Built => None,
            Self::Bypass(reason) => Some(reason),
        }
    }
}

/// Number of dataset rows and of those that pass the predicate of a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorRowFilterCounts {
    /// Rows for which the predicate is true.
    pub matching_rows: u64,
    /// Rows of the unfiltered dataset.
    pub dataset_rows: u64,
}

/// Whether a search over the filtered rows of a dataset compared the queries
/// with all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorExactSearch {
    /// Few rows pass the filter or the index search came back short, so the
    /// queries were compared with all of them.
    Used,
    /// Enough rows pass the filter for an index search.
    ManyRows,
    /// Few rows pass the filter, but reading their vectors would exceed the
    /// memory of the query.
    ExceedsQueryMemory,
}

impl VectorExactSearch {
    /// Stable lowercase code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Used => "used",
            Self::ManyRows => "many_rows",
            Self::ExceedsQueryMemory => "exceeds_query_memory",
        }
    }
}

/// Position of one shard of a dataset that is searched in several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorShardPosition {
    /// Zero-based position in dataset order.
    pub index: u64,
    /// Number of shards of the dataset.
    pub count: u64,
}

/// Index use of one vector search, or of its search in one dataset shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorIndexCacheRow {
    /// How the search used the resident index cache.
    pub outcome: VectorIndexCacheOutcome,
    /// Shard that the outcome covers; `None` when it covers the whole dataset.
    pub shard: Option<VectorShardPosition>,
    /// Rows counted before the search, when it selects part of an indexed table.
    pub row_filter: Option<VectorRowFilterCounts>,
    /// Whether an exact search answered; `None` for a dataset without a filter
    /// and when each shard decided on its own.
    pub exact_search: Option<VectorExactSearch>,
    /// Bytes of other cache entries that were evicted to build or load the index.
    pub evicted_bytes: u64,
}

impl VectorIndexCacheRow {
    /// Serializes this row as named JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "outcome": self.outcome.as_str(),
            "bypass_reason": self.outcome.bypass_reason().map(VectorIndexCacheBypass::as_str),
            "shard": self.shard.map(|shard| shard.index),
            "shard_count": self.shard.map(|shard| shard.count),
            "matching_rows": self.row_filter.map(|rows| rows.matching_rows),
            "dataset_rows": self.row_filter.map(|rows| rows.dataset_rows),
            "exact_search": self.exact_search.map(VectorExactSearch::as_str),
            "evicted_bytes": self.evicted_bytes,
        })
    }
}
