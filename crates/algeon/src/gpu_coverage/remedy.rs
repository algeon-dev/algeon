//! Stable actionable guidance for native candidate-selection outcomes and for
//! rejected queries.
//!
//! Each code has one sentence, which must be right for every query that gets
//! it, wherever a surface shows it and in every execution mode. What differs
//! between those queries goes into [`Blocking`](crate::report::Blocking), and a
//! reason without such a sentence has no remedy.

use query_planning::plan::NativePlanCostReason;

use super::model::{QueryGpuRemedy, QueryGpuRemedyKind};
#[cfg(test)]
use crate::capability::{CapabilityReason, EXCLUDE_UNSUPPORTED_TYPE, FILTER_OUT_NULLS};

/// A numeric relation column whose accepted types include `Float64`.
pub(crate) const CAST_TO_DOUBLE: QueryGpuRemedy = QueryGpuRemedy::new(
    "cast_to_double",
    QueryGpuRemedyKind::UserAction,
    "Cast the input column to DOUBLE if precision loss is acceptable.",
);

/// A relation without a column that the call requires.
pub(crate) const PROVIDE_RELATION_COLUMN: QueryGpuRemedy = QueryGpuRemedy::new(
    "provide_relation_column",
    QueryGpuRemedyKind::UserAction,
    "Give the relation a column with the required name.",
);

/// A relation with a column that the function does not declare.
pub(crate) const RENAME_OR_REMOVE_COLUMN: QueryGpuRemedy = QueryGpuRemedy::new(
    "rename_or_remove_column",
    QueryGpuRemedyKind::UserAction,
    "Rename the column to a name that the relation accepts, or remove it from the relation.",
);

/// Vertex columns of one call whose types differ, each of them accepted.
pub(crate) const MATCH_VERTEX_TYPES: QueryGpuRemedy = QueryGpuRemedy::new(
    "match_vertex_types",
    QueryGpuRemedyKind::UserAction,
    "Give every vertex column and vertex option of the call the same type.",
);

/// A relation column that is a statement parameter without a cast.
pub(crate) const CAST_PARAMETER: QueryGpuRemedy = QueryGpuRemedy::new(
    "cast_parameter",
    QueryGpuRemedyKind::UserAction,
    "Cast the parameter to a type that the column accepts. Without a cast, the parameter has no type when the statement is prepared.",
);

/// One relation that reads two calls of a GPU function under the same name.
pub(crate) const ALIAS_EACH_CALL: QueryGpuRemedy = QueryGpuRemedy::new(
    "alias_each_call",
    QueryGpuRemedyKind::UserAction,
    "Give each call of the GPU function its own alias.",
);

pub(super) const fn cost_remedy(reason: NativePlanCostReason) -> QueryGpuRemedy {
    match reason {
        NativePlanCostReason::NoColumnData => QueryGpuRemedy::new(
            "keep_cpu_without_column_data",
            QueryGpuRemedyKind::CpuPreferred,
            "The plan reads no column data, so there is no GPU work to accelerate; DataFusion produces its rows directly.",
        ),
        NativePlanCostReason::HostLiteralPassthrough => QueryGpuRemedy::new(
            "keep_cpu_for_host_literal_rows",
            QueryGpuRemedyKind::CpuPreferred,
            "The plan only returns rows it already holds in host memory; DataFusion returns them without a device round trip.",
        ),
    }
}

/// Every remedy that a rejected query or candidate can have. A cost decision
/// rejects nothing, so its remedies are left out.
#[cfg(test)]
pub(super) fn rejection_remedies() -> Vec<QueryGpuRemedy> {
    let of_reasons = CapabilityReason::ALL.iter().map(|reason| reason.facts().remedy);
    of_reasons
        .chain([
            FILTER_OUT_NULLS,
            EXCLUDE_UNSUPPORTED_TYPE,
            CAST_TO_DOUBLE,
            CAST_PARAMETER,
            PROVIDE_RELATION_COLUMN,
            RENAME_OR_REMOVE_COLUMN,
            MATCH_VERTEX_TYPES,
            ALIAS_EACH_CALL,
        ])
        .collect()
}

#[cfg(test)]
mod tests {
    use query_planning::plan::NativePlanCostReason;

    use super::{cost_remedy, rejection_remedies};
    use crate::{capability::CapabilityReason, error::MAX_LOG_SAFE_FACT_VALUE_BYTES};

    #[test]
    fn every_capability_reason_has_a_stable_nonempty_remedy() {
        for reason in CapabilityReason::ALL {
            let remedy = reason.facts().remedy;
            assert!(!remedy.code.is_empty(), "{reason:?}");
            assert!(!remedy.guidance.is_empty(), "{reason:?}");
        }
    }

    /// The status metadata and the statistics have the same limit, and show
    /// the remedy of a refused plan under `native_required`, without the
    /// columns of a candidate row.
    #[test]
    fn every_remedy_is_whole_and_true_on_every_surface() {
        for remedy in rejection_remedies() {
            let (code, guidance) = (remedy.code, remedy.guidance);
            assert!(guidance.len() <= MAX_LOG_SAFE_FACT_VALUE_BYTES, "{code} has {} bytes", guidance.len());
            assert!(guidance.is_ascii(), "{code}");
            let lower = guidance.to_lowercase();
            for claim in
                ["accept the", "datafusion path", "on cpu", "category", "candidate", "decision row", "coverage"]
            {
                assert!(!lower.contains(claim), "{code} mentions {claim}: {guidance}");
            }
        }
        // A cost decision never rejects a query.
        for reason in [NativePlanCostReason::NoColumnData, NativePlanCostReason::HostLiteralPassthrough] {
            assert!(cost_remedy(reason).guidance.len() <= MAX_LOG_SAFE_FACT_VALUE_BYTES, "{reason:?}");
        }
    }
}
