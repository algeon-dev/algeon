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
        })
    }
}
