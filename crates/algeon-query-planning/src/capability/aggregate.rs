//! Aggregate-strategy capability analysis.
//!
//! This module classifies grouped aggregate stages into a selected execution
//! strategy plus locally rejected candidate strategies. It does not enable an
//! optimized path by itself; executor admission must still have a concrete
//! reservation and execution contract before selecting anything except the
//! default libcudf groupby strategy.

use std::collections::BTreeMap;

use arrow::datatypes::{DataType, Schema};

use crate::{
    datatypes::is_arrow_fixed_width,
    expr::{AggregateExpr, AggregateFunction, AggregateSpec, Expr},
};

/// Aggregate execution stage being evaluated for strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateExecutionStage {
    /// One-shot grouped aggregate over a resident input frame.
    Single,
    /// Chunk-local partial grouped aggregate before final merge.
    Partial,
    /// Final grouped aggregate merge over partial aggregate rows.
    FinalMerge,
}

fn aggregate_expr_is_exact_distinct_count(expr: &AggregateExpr) -> bool {
    expr.function == AggregateFunction::NUnique || expr.distinct && expr.function == AggregateFunction::Count
}

/// Native aggregate state shape relevant to bounded admission.
///
/// Grouping sets, non-count distinct functions, and non-mergeable functions
/// have no contract here (`None`): node capability already rejects those
/// specs, so no edge may rely on their state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateStateContract {
    /// No distinct or group-only dedup state is required.
    Plain,
    /// Grouped keys with no aggregate expressions, the shape `SELECT DISTINCT` lowers to.
    DedupGroupOnly,
    /// Exact count-distinct state represented as `COUNT(DISTINCT col)` or
    /// native `NUnique(col)`.
    ExactDistinctCount,
}

/// The state shape bounded admission may rely on for `spec`, or `None` when the
/// spec has no mergeable state contract (see [`AggregateStateContract`]).
pub(crate) fn aggregate_state_contract(spec: &AggregateSpec) -> Option<AggregateStateContract> {
    if spec.grouping_sets.is_some() {
        return None;
    }
    if spec.aggr_exprs.is_empty() && !spec.group_exprs.is_empty() {
        return Some(AggregateStateContract::DedupGroupOnly);
    }

    let mut has_exact_distinct_count = false;
    for expr in &spec.aggr_exprs {
        if aggregate_expr_is_exact_distinct_count(expr) {
            has_exact_distinct_count = true;
        } else if expr.function == AggregateFunction::Median || expr.distinct {
            // Non-mergeable functions and non-count distincts have no edge
            // contract here; node capability already rejects those specs.
            return None;
        }
    }

    if has_exact_distinct_count {
        Some(AggregateStateContract::ExactDistinctCount)
    } else {
        Some(AggregateStateContract::Plain)
    }
}

impl AggregateExecutionStage {
    /// Stable report label for this aggregate stage.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Partial => "partial",
            Self::FinalMerge => "final_merge",
        }
    }
}

/// Native grouped aggregate execution strategy label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateExecutionStrategy {
    /// Existing default path using libcudf groupby directly on group keys.
    LibcudfGroupby,
    /// Candidate path that partitions partial outputs before grouped merge.
    PartitionedMerge,
}

impl AggregateExecutionStrategy {
    /// Stable report label for this aggregate strategy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LibcudfGroupby => "libcudf_groupby",
            Self::PartitionedMerge => "partitioned_merge",
        }
    }
}

/// Local rejection for an aggregate strategy candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateStrategyCandidateRejection {
    /// Candidate strategy that was rejected.
    pub strategy: AggregateExecutionStrategy,
    /// Stable local rejection code.
    pub reason: &'static str,
}

/// Capability decision for one aggregate strategy selection point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateStrategyCapabilityDecision {
    /// Strategy that is available for execution now.
    pub selected_strategy: AggregateExecutionStrategy,
    /// Candidate optimized strategies that were not admitted.
    pub rejected_candidates: Vec<AggregateStrategyCandidateRejection>,
    /// Stable shape and admission facts for reports.
    pub facts: BTreeMap<&'static str, String>,
}

impl AggregateStrategyCapabilityDecision {
    /// Formats rejected candidates as `strategy:reason` segments for TSV facts.
    pub fn rejected_candidate_summary(&self) -> String {
        if self.rejected_candidates.is_empty() {
            return "none".to_string();
        }
        self.rejected_candidates
            .iter()
            .map(|rejection| format!("{}:{}", rejection.strategy.as_str(), rejection.reason))
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// Returns the aggregate-strategy capability decision for an aggregate stage.
///
/// Partitioned merge is selected when the stage and spec allow it, otherwise
/// the libcudf groupby default.
/// The `facts` keys and every reason string are report contracts read by TSV
/// consumers.
pub fn aggregate_strategy_capability_decision(
    spec: &AggregateSpec,
    input_schema: &Schema,
    stage: AggregateExecutionStage,
) -> AggregateStrategyCapabilityDecision {
    let partitioned_merge_rejected_reason = partitioned_merge_rejected_reason(spec, stage);
    let selected_strategy = if partitioned_merge_rejected_reason.is_none() {
        AggregateExecutionStrategy::PartitionedMerge
    } else {
        AggregateExecutionStrategy::LibcudfGroupby
    };
    let mut rejected_candidates = Vec::new();
    if let Some(reason) = partitioned_merge_rejected_reason {
        rejected_candidates.push(AggregateStrategyCandidateRejection {
            strategy: AggregateExecutionStrategy::PartitionedMerge,
            reason,
        });
    }
    let mut facts = BTreeMap::from([
        ("selected_strategy", selected_strategy.as_str().to_string()),
        ("execution_stage", stage.as_str().to_string()),
        ("group_key_count", spec.group_exprs.len().to_string()),
        ("group_key_exprs", aggregate_group_key_exprs(spec)),
        ("group_key_dtypes", aggregate_group_key_dtypes(spec, input_schema)),
        ("aggregate_functions", aggregate_function_list(spec)),
        ("aggregate_filter_count", aggregate_filter_count(spec).to_string()),
        ("distinct_aggregate_count", distinct_aggregate_count(spec).to_string()),
        ("grouping_mode", aggregate_grouping_mode(spec).to_string()),
        ("grouping_sets_present", spec.grouping_sets.is_some().to_string()),
        ("plain_column_group_keys", spec.group_exprs.iter().all(is_plain_column_expr).to_string()),
        ("string_group_key_count", string_group_key_count(spec, input_schema).to_string()),
        ("fixed_width_group_key_count", fixed_width_group_key_count(spec, input_schema).to_string()),
        ("hidden_host_preparation", "false".to_string()),
        ("partitioned_merge_rejected_reason", partitioned_merge_rejected_reason.unwrap_or("none").to_string()),
        (
            "partitioned_merge_contract_status",
            if partitioned_merge_rejected_reason.is_none() { "available" } else { "blocked_by_shape_or_stage" }
                .to_string(),
        ),
        ("partitioned_merge_required_contract", "partitioned_merge_execution_contract".to_string()),
        ("default_strategy_available", "true".to_string()),
    ]);
    facts.insert(
        "rejected_candidate_strategies",
        rejected_candidates
            .iter()
            .map(|rejection| format!("{}:{}", rejection.strategy.as_str(), rejection.reason))
            .collect::<Vec<_>>()
            .join(";"),
    );
    AggregateStrategyCapabilityDecision { selected_strategy, rejected_candidates, facts }
}

/// First reason the partitioned merge cannot run `spec` at `stage`, or `None`.
fn partitioned_merge_rejected_reason(spec: &AggregateSpec, stage: AggregateExecutionStage) -> Option<&'static str> {
    if spec.grouping_sets.is_some() {
        return Some("partitioned_merge_grouping_sets_unsupported");
    }
    if spec.group_exprs.is_empty() {
        return Some("partitioned_merge_requires_grouped_aggregate");
    }
    if stage != AggregateExecutionStage::FinalMerge {
        return Some("partitioned_merge_requires_final_merge_stage");
    }
    if aggregate_spec_has_floating_statistical_aggregate(spec) {
        return Some("partitioned_merge_floating_statistical_aggregate_unsupported");
    }
    if aggregate_spec_has_median(spec) {
        return Some("partitioned_merge_median_unsupported");
    }
    if distinct_aggregate_count(spec) > 0 {
        return Some("partitioned_merge_distinct_aggregate_unsupported");
    }
    None
}

fn aggregate_spec_has_floating_statistical_aggregate(spec: &AggregateSpec) -> bool {
    spec.aggr_exprs.iter().any(|expr| expr.function.is_floating_statistical())
}

fn aggregate_spec_has_median(spec: &AggregateSpec) -> bool {
    spec.aggr_exprs.iter().any(|expr| expr.function == AggregateFunction::Median)
}

fn aggregate_group_key_exprs(spec: &AggregateSpec) -> String {
    if spec.group_exprs.is_empty() {
        return "none".to_string();
    }
    spec.group_exprs.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

fn aggregate_group_key_dtypes(spec: &AggregateSpec, input_schema: &Schema) -> String {
    if spec.group_exprs.is_empty() {
        return "none".to_string();
    }
    spec.group_exprs.iter().map(|expr| aggregate_group_key_dtype(expr, input_schema)).collect::<Vec<_>>().join(",")
}

fn aggregate_group_key_dtype(expr: &Expr, input_schema: &Schema) -> String {
    match expr {
        Expr::Column(column) => input_schema
            .field_with_name(column.name())
            .map(|field| format!("{:?}", field.data_type()))
            .unwrap_or_else(|_| "missing_column".to_string()),
        Expr::Alias { expr, .. } => aggregate_group_key_dtype(expr, input_schema),
        _ => "non_column_expr".to_string(),
    }
}

fn aggregate_grouping_mode(spec: &AggregateSpec) -> &'static str {
    if spec.grouping_sets.is_some() {
        "grouping_sets"
    } else if spec.group_exprs.is_empty() {
        "scalar"
    } else {
        "grouped"
    }
}

fn string_group_key_count(spec: &AggregateSpec, input_schema: &Schema) -> usize {
    spec.group_exprs
        .iter()
        .filter(|expr| plain_column_group_key_dtype(expr, input_schema).is_some_and(aggregate_string_key_dtype))
        .count()
}

fn fixed_width_group_key_count(spec: &AggregateSpec, input_schema: &Schema) -> usize {
    spec.group_exprs
        .iter()
        .filter(|expr| plain_column_group_key_dtype(expr, input_schema).is_some_and(aggregate_fixed_width_key_dtype))
        .count()
}

fn plain_column_group_key_dtype<'a>(expr: &Expr, input_schema: &'a Schema) -> Option<&'a DataType> {
    match expr {
        Expr::Column(column) => input_schema.field_with_name(column.name()).ok().map(|field| field.data_type()),
        Expr::Alias { expr, .. } => plain_column_group_key_dtype(expr, input_schema),
        _ => None,
    }
}

fn is_plain_column_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Column(_) => true,
        Expr::Alias { expr, .. } => is_plain_column_expr(expr),
        _ => false,
    }
}

fn aggregate_function_list(spec: &AggregateSpec) -> String {
    if spec.aggr_exprs.is_empty() {
        return "none".to_string();
    }
    spec.aggr_exprs
        .iter()
        .map(|expr| {
            let mut label = aggregate_function_label(expr.function).to_string();
            if expr.distinct {
                label.push_str("_distinct");
            }
            label
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn aggregate_function_label(function: AggregateFunction) -> &'static str {
    function.as_str()
}

fn aggregate_filter_count(spec: &AggregateSpec) -> usize {
    spec.aggr_exprs.iter().filter(|expr| expr.filter.is_some()).count()
}

fn distinct_aggregate_count(spec: &AggregateSpec) -> usize {
    spec.aggr_exprs.iter().filter(|expr| aggregate_expr_is_exact_distinct_count(expr)).count()
}

fn aggregate_string_key_dtype(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
}

fn aggregate_fixed_width_key_dtype(data_type: &DataType) -> bool {
    is_arrow_fixed_width(data_type) || matches!(data_type, DataType::Float16)
}
