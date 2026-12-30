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
use crate::capability::{CapabilityReason, EXCLUDE_UNSUPPORTED_TYPE, FILTER_OUT_NULLS, STORE_AS_PARQUET};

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

/// A relation column that is rejected only because it is a statement parameter
/// without a cast.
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

/// Values of a relation column that the function does not accept.
const FILTER_INVALID_VALUES: QueryGpuRemedy = QueryGpuRemedy::new(
    "filter_invalid_values",
    QueryGpuRemedyKind::UserAction,
    "Filter out or change the rows whose value in the column is negative, NaN or infinite.",
);

/// Values of a relation column whose sum is too large for their type.
const SCALE_DOWN_VALUES: QueryGpuRemedy = QueryGpuRemedy::new(
    "scale_down_values",
    QueryGpuRemedyKind::UserAction,
    "Divide every value in the column by the same large number. A ForceAtlas2 layout changes with the size of its weights.",
);

/// Values of a relation column that are too small for their type.
const SCALE_UP_VALUES: QueryGpuRemedy = QueryGpuRemedy::new(
    "scale_up_values",
    QueryGpuRemedyKind::UserAction,
    "Multiply every value in the column by the same large number.",
);

/// A relation column without a value above zero.
const PROVIDE_POSITIVE_VALUE: QueryGpuRemedy = QueryGpuRemedy::new(
    "provide_positive_value",
    QueryGpuRemedyKind::UserAction,
    "Give at least one row a value above zero.",
);

/// A ForceAtlas2 layout whose forces are too large for `FLOAT`.
const REDUCE_LAYOUT_VALUES: QueryGpuRemedy = QueryGpuRemedy::new(
    "reduce_layout_values",
    QueryGpuRemedyKind::UserAction,
    "Use smaller weights, vertex attributes, initial positions and options, with every value finite and every mass above zero.",
);

/// Edges that repeat a vertex pair, for a function without a rule for them.
const RESOLVE_DUPLICATE_EDGES: QueryGpuRemedy = QueryGpuRemedy::new(
    "resolve_duplicate_edges",
    QueryGpuRemedyKind::UserAction,
    "Aggregate the repeated edges to one row, or set duplicate_edges to 'last' to keep the last row of each.",
);

/// ForceAtlas2 initial positions for a part of the graph.
const COMPLETE_INITIAL_POSITIONS: QueryGpuRemedy = QueryGpuRemedy::new(
    "complete_initial_positions",
    QueryGpuRemedyKind::UserAction,
    "Give initial_positions one row for each vertex of the graph and no row for another vertex.",
);

/// The remedies of [`remedy_of_rejected_values`] that no other rejection has.
#[cfg(test)]
pub(super) const RUN_TIME_REMEDIES: [QueryGpuRemedy; 7] = [
    FILTER_INVALID_VALUES,
    SCALE_DOWN_VALUES,
    SCALE_UP_VALUES,
    PROVIDE_POSITIVE_VALUE,
    REDUCE_LAYOUT_VALUES,
    RESOLVE_DUPLICATE_EDGES,
    COMPLETE_INITIAL_POSITIONS,
];

/// The remedy of a call that the engine rejected for `reason` while it ran.
///
/// `code` is the one the engine chose from this catalog. Without it, the reason
/// decides when one sentence is right for all its queries. The change for
/// `distance_step_too_small` depends on the weights, so it has a code only when
/// the engine chose one, and otherwise the message of the engine states it.
pub(crate) fn remedy_of_rejected_values(reason: &str, code: Option<&str>) -> Option<QueryGpuRemedy> {
    match (code, reason) {
        (Some(code), _) => {
            [CAST_TO_DOUBLE, SCALE_UP_VALUES, PROVIDE_POSITIVE_VALUE].into_iter().find(|remedy| remedy.code == code)
        },
        (None, "weight_out_of_range") => Some(FILTER_INVALID_VALUES),
        (None, "weight_sum_overflow") => Some(SCALE_DOWN_VALUES),
        (None, "positions_not_finite") => Some(REDUCE_LAYOUT_VALUES),
        (None, "duplicate_edges") => Some(RESOLVE_DUPLICATE_EDGES),
        (None, "initial_positions_incomplete") => Some(COMPLETE_INITIAL_POSITIONS),
        (None, _) => None,
    }
}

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
pub(crate) fn rejection_remedies() -> Vec<QueryGpuRemedy> {
    let of_reasons = CapabilityReason::ALL.iter().filter_map(|reason| reason.facts().remedy);
    of_reasons
        .chain([
            FILTER_OUT_NULLS,
            EXCLUDE_UNSUPPORTED_TYPE,
            STORE_AS_PARQUET,
            CAST_TO_DOUBLE,
            CAST_PARAMETER,
            PROVIDE_RELATION_COLUMN,
            RENAME_OR_REMOVE_COLUMN,
            MATCH_VERTEX_TYPES,
            ALIAS_EACH_CALL,
        ])
        .chain(RUN_TIME_REMEDIES)
        .collect()
}

#[cfg(test)]
mod tests {
    use query_planning::plan::NativePlanCostReason;

    use super::{cost_remedy, rejection_remedies};
    use crate::error::MAX_LOG_SAFE_FACT_VALUE_BYTES;

    /// The status metadata and the statistics have the same limit, and show
    /// the remedy of a refused plan under `native_required`, without the
    /// columns of a candidate row.
    #[test]
    fn every_remedy_is_whole_and_true_on_every_surface() {
        for remedy in rejection_remedies() {
            let (code, guidance) = (remedy.code, remedy.guidance);
            assert!(!code.is_empty() && !guidance.is_empty(), "{code}: {guidance}");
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
