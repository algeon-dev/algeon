use query_planning::plan::VectorIndexCacheBypass;
use serde_json::{Value, json};

/// How one vector search used the resident index cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIndexCacheOutcome {
    /// The search read a retained index. The dataset input was not executed.
    Hit,
    /// The search built an index and the cache retained it.
    Built,
    /// The search used a query-local index.
    Bypass(VectorIndexCacheBypass),
}

impl VectorIndexCacheOutcome {
    /// Stable lowercase outcome code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Built => "built",
            Self::Bypass(_) => "bypass",
        }
    }

    /// Why the search bypassed the cache.
    pub const fn bypass_reason(self) -> Option<VectorIndexCacheBypass> {
        match self {
            Self::Hit | Self::Built => None,
            Self::Bypass(reason) => Some(reason),
        }
    }

    /// Serializes this outcome as named JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "outcome": self.as_str(),
            "bypass_reason": self.bypass_reason().map(VectorIndexCacheBypass::as_str),
        })
    }
}
