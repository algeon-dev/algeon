//! Normalization of a DataFusion physical subtree into one native input tree.
//!
//! Normalization removes the operators that only move rows (repartition,
//! coalesce, cooperative yield), reconstructs a partial/final aggregate pair as
//! one aggregate under the final schema, and turns a sort-preserving merge into
//! one sort over the concatenated partitions. The result keeps a reference to
//! each DataFusion operator it represents, so a rejection can name the right
//! one. A rejection carries the candidate shape, the blocking operator, and
//! what one partition would change.

use std::{borrow::Cow, sync::Arc};

use arrow::datatypes::DataType;
use datafusion::{
    common::{NullHandling, ScalarValue},
    datasource::{memory::MemorySourceConfig, source::DataSourceExec},
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr,
        expressions::{CastExpr, Literal},
        projection::{ProjectionExpr, ProjectionExprs, update_expr},
    },
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties, Partitioning,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        coop::CooperativeExec,
        empty::EmptyExec,
        filter::FilterExec,
        joins::{CrossJoinExec, HashJoinExec, NestedLoopJoinExec},
        limit::{GlobalLimitExec, LocalLimitExec},
        placeholder_row::PlaceholderRowExec,
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        union::{InterleaveExec, UnionExec},
        unnest::UnnestExec,
        windows::{BoundedWindowAggExec, WindowAggExec},
    },
};
use query_planning::{
    datatypes::{diagnostic_arrow_type, is_supported_list_carry_type},
    expr::LimitSpec as NativeLimitSpec,
};

use crate::{
    capability::CapabilityReason,
    native::{
        ResultOrder, order_keys::window_numbers_planned_rows, pruning::scan_applies_its_own_predicate,
        validate::validate_sort_ordering,
    },
    native_exec::{
        gpu_resident_producer_hard_output_row_upper_bound, gpu_resident_producer_input_name,
        gpu_resident_producer_unique_output_key,
    },
    physical_plan::DataFusionCpuBoundaryExec,
    report::{GpuCandidate, PlanBlocker, SinglePartitionOutcome, UNSUPPORTED_NATIVE_PLAN_OPERATOR, UnnestDefect},
};

mod distributed_aggregate;
mod types;

use distributed_aggregate::peel_distributed_aggregate_pair_if_present;
pub(in crate::native) use types::{
    NativePlanRejection, NormalizedNativeAggregate, NormalizedNativeCrossJoin, NormalizedNativeFilter,
    NormalizedNativeGpuResidentSource, NormalizedNativeHashJoin, NormalizedNativeInput, NormalizedNativeLimit,
    NormalizedNativeLiteralSource, NormalizedNativeNestedLoopJoin, NormalizedNativePlan, NormalizedNativeProjection,
    NormalizedNativeSort, NormalizedNativeSortExprs, NormalizedNativeSortOrigin, NormalizedNativeSource,
    NormalizedNativeUnion, NormalizedNativeUnionExec, NormalizedNativeUnnest, NormalizedNativeWindow,
    NormalizedNativeWindowExec,
};

/// Normalizes the physical subtree rooted at `plan` into one native input
/// tree. A rejection carries the candidate shape and the operator that blocked
/// it. When the root itself has no native counterpart, the shape is the
/// unsupported plan shape and the blocker keeps the root operator's name.
pub(super) fn normalize_native_plan(
    plan: &dyn ExecutionPlan,
    result_order: ResultOrder,
) -> Result<NormalizedNativePlan<'_>, NativePlanRejection> {
    let output_schema_fields = plan.schema().fields().len();
    let plan = peel_repartition(plan);
    let root_shape = if root_operator_is_normalized(plan) { plan.name() } else { UNSUPPORTED_NATIVE_PLAN_OPERATOR };
    let candidate = GpuCandidate::new(root_shape, output_schema_fields);
    let context = NormalizationContext { candidate, limits_read_order: result_order.limits_read_order() };
    let input = normalize_native_input(plan, context, false)?;
    Ok(NormalizedNativePlan::new(input, output_schema_fields))
}

/// What the normalization of every operator of one plan shares.
#[derive(Clone)]
struct NormalizationContext {
    /// The candidate that a rejection reports.
    candidate: GpuCandidate,
    /// Whether a limit keeps the first rows of the order DataFusion planned.
    limits_read_order: bool,
}

fn root_operator_is_normalized(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<SortPreservingMergeExec>().is_some()
        || plan.downcast_ref::<LocalLimitExec>().is_some()
        || plan.downcast_ref::<GlobalLimitExec>().is_some()
        || plan.downcast_ref::<UnnestExec>().is_some()
        || plan.downcast_ref::<SortExec>().is_some()
        || plan.downcast_ref::<ProjectionExec>().is_some()
        || plan.downcast_ref::<AggregateExec>().is_some()
        || plan.downcast_ref::<WindowAggExec>().is_some()
        || plan.downcast_ref::<BoundedWindowAggExec>().is_some()
        || plan.downcast_ref::<FilterExec>().is_some()
        || plan.downcast_ref::<DataSourceExec>().is_some()
        || plan.downcast_ref::<PlaceholderRowExec>().is_some()
        || plan.downcast_ref::<EmptyExec>().is_some()
        || plan.downcast_ref::<CoalescePartitionsExec>().is_some()
        || plan.downcast_ref::<HashJoinExec>().is_some()
        || plan.downcast_ref::<CrossJoinExec>().is_some()
        || plan.downcast_ref::<NestedLoopJoinExec>().is_some()
        || plan.downcast_ref::<UnionExec>().is_some()
        || plan.downcast_ref::<InterleaveExec>().is_some()
        || gpu_resident_producer_input_name(plan).is_some()
}

/// `normalized` with the row order DataFusion planned for `plan`, the plan it
/// was normalized from. The sort goes above the native operator that loses the
/// order, where the rows still have every key, also one that the output lacks
/// or reports as a coarser value: `SELECT date_trunc('day', ts) ... ORDER BY ts`
/// reports an order by day only.
pub(super) fn restore_result_order<'a>(
    normalized: NormalizedNativePlan<'a>,
    plan: &'a dyn ExecutionPlan,
) -> NormalizedNativePlan<'a> {
    let output_schema_fields = normalized.candidate.output_schema_fields;
    let mut input = normalized.input;
    restore_row_order(&mut input, plan, None, &[]);
    NormalizedNativePlan::new(input, output_schema_fields)
}

/// A sort that [`restore_row_order`] added.
struct RestoredOrder {
    /// The sort also applies the requested fetch.
    fetched: bool,
}

/// Makes the native rows of `input` follow the order DataFusion planned for
/// `rows`, the plan it was normalized from. Returns `None` when they already do
/// or when DataFusion planned no order.
///
/// DataFusion plans no sort where a declared or established order survives, as
/// through its `DISTINCT` or the probe side of its hash join. A native operator
/// that does not keep the order gets that sort above it, below any projection
/// that drops a key. With only projections in between, the sort takes `fetch`.
///
/// `window_keys` are the keys of the windows above, over the columns of `rows`.
/// After a join on `d.did = q.id`, DataFusion states the order by `d.did` for a
/// window over `q.id`. The native window needs the column it reads, so the sort
/// names that one.
fn restore_row_order<'a>(
    input: &mut NormalizedNativeInput<'a>,
    rows: &'a dyn ExecutionPlan,
    fetch: Option<NativeLimitSpec>,
    window_keys: &[Arc<dyn PhysicalExpr>],
) -> Option<RestoredOrder> {
    if input.keeps_row_order() || !plan_rows_are_ordered(rows) {
        return None;
    }
    let below = match input {
        NormalizedNativeInput::Projection(node) => {
            let keys = keys_below_projection(window_keys, node.projection.expr());
            Some((&mut node.input, node.projection.input().as_ref(), fetch, keys))
        },
        NormalizedNativeInput::Filter(node) => {
            let below = node.filter.input();
            let keys = match node.filter.projection().as_deref() {
                Some(outputs) => {
                    let outputs = ProjectionExprs::from_indices(outputs, below.schema().as_ref());
                    keys_below_projection(window_keys, outputs.as_ref())
                },
                None => window_keys.to_vec(),
            };
            Some((&mut node.input, below.as_ref(), None, keys))
        },
        NormalizedNativeInput::Unnest(node) => Some((&mut node.input, node.unnest.input().as_ref(), None, Vec::new())),
        // A window that does not read its partitions in the planned order sorts
        // its input by its own keys, so the planned order goes above it.
        NormalizedNativeInput::Window(node) if node.window.reads_sorted_input() => {
            // A window appends its outputs, so a key above it has the same
            // position below. The keys above come first: a projection between
            // two windows can drop a column that only the lower one names, and
            // the lower one reads the sort directly.
            let keys = node.window.window_expr().iter().flat_map(|expr| {
                expr.partition_by().iter().chain(expr.order_by().iter().map(|key| &key.expr)).cloned()
            });
            let keys = window_keys.iter().cloned().chain(keys).collect();
            Some((&mut node.input, node.window.input(), None, keys))
        },
        _ => None,
    };
    if let Some((input, rows, fetch, keys)) = below
        && let Some(restored) = restore_row_order(input, rows, fetch, &keys)
    {
        return Some(restored);
    }
    let ordering = ordering_over_keys(rows, window_keys)?;
    *input = NormalizedNativeInput::Sort(NormalizedNativeSort {
        origin: NormalizedNativeSortOrigin::PlannedRowOrder,
        sort: NormalizedNativeSortExprs::from_ordering(Cow::Owned(ordering), rows.schema(), rows.schema()),
        fetch,
        input: Box::new(input.clone()),
    });
    Some(RestoredOrder { fetched: fetch.is_some() })
}

/// `keys` over the input of a projection with the outputs `outputs`.
fn keys_below_projection(keys: &[Arc<dyn PhysicalExpr>], outputs: &[ProjectionExpr]) -> Vec<Arc<dyn PhysicalExpr>> {
    keys.iter().filter_map(|key| update_expr(key, outputs, true).ok().flatten()).collect()
}

/// The order of `rows`, with each key that equals one of `keys` in every row
/// stated as that one.
fn ordering_over_keys(rows: &dyn ExecutionPlan, keys: &[Arc<dyn PhysicalExpr>]) -> Option<LexOrdering> {
    let ordering = rows.properties().output_ordering()?;
    let equal = rows.properties().equivalence_properties().eq_group();
    let normalized = keys.iter().map(|key| equal.normalize_expr(Arc::clone(key))).collect::<Vec<_>>();
    let stated = ordering.iter().map(|planned| {
        let canonical = equal.normalize_expr(Arc::clone(&planned.expr));
        let position = normalized.iter().position(|key| key.eq(&canonical));
        let expr = position.map_or(&planned.expr, |position| &keys[position]);
        PhysicalSortExpr::new(Arc::clone(expr), planned.options)
    });
    LexOrdering::new(stated)
}

/// Normalizes a merge of sorted partitions. One native sort over the
/// concatenated partitions by the merge's keys reproduces the merge, so the
/// merge accepts any key the native sort lowers. When the partitions come from
/// a per-partition sort, the merge only adds its fetch, which must not ask for
/// more rows than each partition kept.
fn normalize_sort_preserving_merge<'a>(
    merge: &'a SortPreservingMergeExec,
    context: NormalizationContext,
) -> Result<NormalizedNativeInput<'a>, NativePlanRejection> {
    let unsupported = || NativePlanRejection {
        candidate: context.candidate.clone(),
        reason: CapabilityReason::NativeSortPreservingMergeUnsupported,
        blocker: Box::new(PlanBlocker::Operator(merge.name().to_string())),
        single_partition: merge_single_partition_outcome(merge),
    };
    if !plan_partitions_match_ordering(merge.input().as_ref(), merge.expr()) {
        return Err(unsupported());
    }
    let merge_fetch = merge.fetch().map(NativeLimitSpec::fetch);
    let (projection, below_projection) = peel_root_projection(merge.input().as_ref());
    if let Some(sort) = below_projection.downcast_ref::<SortExec>() {
        match (merge.fetch(), sort.fetch()) {
            (None, Some(_)) => return Err(unsupported()),
            (Some(merge_fetch), Some(sort_fetch)) if sort_fetch < merge_fetch => return Err(unsupported()),
            _ => {},
        }
        if projection.is_some() || merge.expr() == sort.expr() {
            let sorted = normalize_native_input(merge.input().as_ref(), context, true)?;
            return Ok(with_merge_fetch(sorted, merge_fetch, merge.input().as_ref()));
        }
    }
    let input = normalize_native_input(merge.input().as_ref(), context, true)?;
    Ok(NormalizedNativeInput::Sort(NormalizedNativeSort {
        origin: NormalizedNativeSortOrigin::SortPreservingMerge,
        sort: NormalizedNativeSortExprs::from_ordering(
            Cow::Borrowed(merge.expr()),
            merge.input().schema(),
            merge.schema(),
        ),
        fetch: merge_fetch,
        input: Box::new(input),
    }))
}

/// What one partition does to a merge that normalization rejected. The merge
/// stays when the partitions it reads are union branches. Otherwise DataFusion
/// plans one sort over one partition, which lowers when native sort validation
/// accepts the merge's keys.
fn merge_single_partition_outcome(merge: &SortPreservingMergeExec) -> SinglePartitionOutcome {
    if reads_fixed_partitions(merge.input().as_ref())
        || validate_sort_ordering(merge.expr(), &merge.input().schema()).is_err()
    {
        SinglePartitionOutcome::StillRejected
    } else {
        SinglePartitionOutcome::Lowers
    }
}

/// The merge over its child sort becomes that sort. The child sort keeps at
/// least as many rows per partition as the merge returns, so the merge fetch
/// replaces the sort's own. A projection between them keeps the fetch above
/// it.
fn with_merge_fetch<'a>(
    sorted: NormalizedNativeInput<'a>,
    fetch: Option<NativeLimitSpec>,
    merged: &'a dyn ExecutionPlan,
) -> NormalizedNativeInput<'a> {
    match sorted {
        NormalizedNativeInput::Sort(mut sort) => {
            sort.origin = NormalizedNativeSortOrigin::SortPreservingMergeOverSort { sort_fetch: sort.fetch.is_some() };
            sort.fetch = fetch;
            NormalizedNativeInput::Sort(sort)
        },
        mut projected => {
            if let NormalizedNativeInput::Projection(projection) = &mut projected
                && let NormalizedNativeInput::Sort(sort) = projection.input.as_mut()
            {
                sort.fetch = None;
            }
            match fetch {
                Some(fetch) => with_limit("SortPreservingMergeExec(fetch)", projected, fetch, Some(merged)),
                None => projected,
            }
        },
    }
}

/// `spec` applied to `input`: folded into a sort's fetch or an inner limit,
/// otherwise a new limit node named after `operator`. `rows` is the plan whose
/// first rows the limit keeps, or `None` when any rows satisfy it.
fn with_limit<'a>(
    operator: &'static str,
    mut input: NormalizedNativeInput<'a>,
    spec: NativeLimitSpec,
    rows: Option<&'a dyn ExecutionPlan>,
) -> NormalizedNativeInput<'a> {
    let restored = rows.and_then(|rows| restore_row_order(&mut input, rows, Some(spec), &[]));
    if restored.is_some_and(|restored| restored.fetched) {
        return input;
    }
    let input_ordered = rows.is_some_and(plan_rows_are_ordered);
    match input {
        NormalizedNativeInput::Sort(mut sort) => {
            sort.fetch = Some(sort.fetch.map_or(spec, |inner| compose_limits(inner, spec)));
            NormalizedNativeInput::Sort(sort)
        },
        NormalizedNativeInput::Limit(mut limit) => {
            limit.spec = compose_limits(limit.spec, spec);
            limit.input_ordered |= input_ordered;
            NormalizedNativeInput::Limit(limit)
        },
        input => NormalizedNativeInput::Limit(NormalizedNativeLimit {
            operator,
            spec,
            input_ordered,
            input: Box::new(input),
        }),
    }
}

/// Whether the rows `plan` emits follow an ordering that an operator on its
/// order-preserving chain established, such as a sort or a scan with a
/// declared ordering. DataFusion drops an ordering from the plan properties
/// once a projection removes one of its keys, while the rows keep that order.
/// In `SELECT id FROM t ORDER BY b OFFSET 10`, neither the root nor the limit
/// reports an ordering, yet the client reads the rows by `b` and the offset
/// skips the first ten by `b`.
pub(super) fn plan_rows_are_ordered(plan: &dyn ExecutionPlan) -> bool {
    if plan.output_ordering().is_some() {
        return true;
    }
    match (plan.children().as_slice(), plan.maintains_input_order().as_slice()) {
        ([input], [true]) => plan_rows_are_ordered(input.as_ref()),
        _ => false,
    }
}

fn plan_partitions_match_ordering(plan: &dyn ExecutionPlan, ordering: &LexOrdering) -> bool {
    plan.equivalence_properties().ordering_satisfy(ordering.iter().cloned()).unwrap_or(false)
        || plan.downcast_ref::<UnionExec>().is_some_and(|union| {
            union.inputs().iter().all(|input| plan_partitions_match_ordering(input.as_ref(), ordering))
        })
}

fn compose_limits(inner: NativeLimitSpec, outer: NativeLimitSpec) -> NativeLimitSpec {
    let skip = inner.skip.saturating_add(outer.skip);
    let fetch = match (inner.fetch, outer.fetch) {
        (Some(inner_fetch), Some(outer_fetch)) => Some(inner_fetch.saturating_sub(outer.skip).min(outer_fetch)),
        (Some(inner_fetch), None) => Some(inner_fetch.saturating_sub(outer.skip)),
        (None, Some(outer_fetch)) => Some(outer_fetch),
        (None, None) => None,
    };
    NativeLimitSpec::new(skip, fetch)
}

fn peel_root_projection(plan: &dyn ExecutionPlan) -> (Option<&ProjectionExec>, &dyn ExecutionPlan) {
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        (Some(projection), projection.input().as_ref())
    } else {
        (None, plan)
    }
}

fn projection_is_list_literal_row(projection: &ProjectionExec) -> bool {
    let values = projection.expr().iter().map(|output| literal_row_value(output.expr.as_ref()));
    projection.input().downcast_ref::<PlaceholderRowExec>().is_some()
        && values.clone().all(|value| value.is_some())
        && values.flatten().any(|value| is_supported_list_carry_type(&value.data_type()))
}

/// The value of one output of a literal row. A `UNION` whose other branch is
/// nullable casts the literal to its own type to widen the nullability, which
/// leaves the value as it is.
pub(in crate::native) fn literal_row_value(expression: &dyn PhysicalExpr) -> Option<&ScalarValue> {
    if let Some(literal) = expression.downcast_ref::<Literal>() {
        return Some(literal.value());
    }
    let cast = expression.downcast_ref::<CastExpr>()?;
    literal_row_value(cast.expr().as_ref()).filter(|value| value.data_type() == *cast.cast_type())
}

fn partition_preserving_sort_is_supported(sort: &SortExec, allow_multi_partition: bool) -> bool {
    !sort.preserve_partitioning()
        || allow_multi_partition
        || sort.input().properties().output_partitioning().partition_count() == 1
}

fn normalize_native_input(
    plan: &dyn ExecutionPlan,
    context: NormalizationContext,
    allow_ordered_multi_partition_memory_source: bool,
) -> Result<NormalizedNativeInput<'_>, NativePlanRejection> {
    let limits_read_order = context.limits_read_order;
    // A repartition above a fetch-limited coalesce redistributes the limited
    // rows without changing them, so the limit is found after peeling it.
    let plan = peel_repartition(plan);
    if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>()
        && let Some(fetch) = coalesce.fetch()
    {
        let input = normalize_native_input(coalesce.input().as_ref(), context, false)?;
        // Coalescing partitions keeps no order, so any rows satisfy the fetch.
        return Ok(with_limit("GlobalLimitExec", input, NativeLimitSpec::fetch(fetch), None));
    }
    if let Some(merge) = plan.downcast_ref::<SortPreservingMergeExec>() {
        return normalize_sort_preserving_merge(merge, context);
    }
    if let Some(limit) = plan.downcast_ref::<LocalLimitExec>() {
        // A local limit keeps `fetch` rows of every partition; over one
        // partition that is the global fetch the native plan applies.
        if limit.input().output_partitioning().partition_count() != 1 {
            return Err(NativePlanRejection {
                candidate: context.candidate,
                reason: CapabilityReason::NativeLocalLimitPartitionUnsupported,
                blocker: Box::new(PlanBlocker::Operator(limit.name().to_string())),
                single_partition: SinglePartitionOutcome::Lowers,
            });
        }
        let input = normalize_native_input(limit.input().as_ref(), context, false)?;
        return Ok(with_limit(
            "LocalLimitExec",
            input,
            NativeLimitSpec::fetch(limit.fetch()),
            limits_read_order.then(|| limit.input().as_ref()),
        ));
    }

    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let input = peel_repartition(filter.input().as_ref());
        let child_allows_ordered_multi_partition_memory_source =
            filter.fetch().is_none() && allow_ordered_multi_partition_memory_source;
        let normalized = if let Some(source_exec) = input.downcast_ref::<DataSourceExec>()
            && !data_source_is_memory(source_exec)
            && !scan_applies_its_own_predicate(source_exec, filter)
        {
            NormalizedNativeInput::Source(NormalizedNativeSource { scan: source_exec, filter: Some(filter) })
        } else {
            let input = normalize_native_input(input, context, child_allows_ordered_multi_partition_memory_source)?;
            NormalizedNativeInput::Filter(NormalizedNativeFilter { filter, input: Box::new(input) })
        };
        // DataFusion's limit pushdown gives a filter with several partitions
        // a fetch only below a merge that enforces the same fetch on all of
        // them, so the fetch is read as one over the whole result.
        if let Some(fetch) = filter.fetch() {
            return Ok(with_limit(
                "GlobalLimitExec",
                normalized,
                NativeLimitSpec::fetch(fetch),
                limits_read_order.then_some(filter),
            ));
        }
        return Ok(normalized);
    }
    if let Some(source_exec) = plan.downcast_ref::<DataSourceExec>() {
        if data_source_is_memory(source_exec) {
            if !allow_ordered_multi_partition_memory_source
                && ordered_multi_partition_memory_source_is_unsupported(source_exec)
            {
                return Err(NativePlanRejection {
                    candidate: context.candidate,
                    reason: CapabilityReason::NativeOrderedOutputUnsupported,
                    blocker: Box::new(PlanBlocker::Operator(source_exec.name().to_string())),
                    single_partition: SinglePartitionOutcome::Lowers,
                });
            }
            return Ok(NormalizedNativeInput::LiteralSource(NormalizedNativeLiteralSource::Memory(source_exec)));
        }
        return Ok(NormalizedNativeInput::Source(NormalizedNativeSource { scan: source_exec, filter: None }));
    }
    if let Some(placeholder) = plan.downcast_ref::<PlaceholderRowExec>() {
        return Ok(NormalizedNativeInput::LiteralSource(NormalizedNativeLiteralSource::PlaceholderRow(placeholder)));
    }
    if let Some(empty) = plan.downcast_ref::<EmptyExec>() {
        return Ok(NormalizedNativeInput::LiteralSource(NormalizedNativeLiteralSource::Empty(empty)));
    }
    if let Some(input_name) = gpu_resident_producer_input_name(plan) {
        return Ok(NormalizedNativeInput::GpuResidentSource(NormalizedNativeGpuResidentSource {
            source_exec: plan,
            input_name,
            row_count_upper_bound: gpu_resident_producer_hard_output_row_upper_bound(plan),
            unique_output_key: gpu_resident_producer_unique_output_key(plan),
        }));
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        if projection_is_list_literal_row(projection) {
            return Ok(NormalizedNativeInput::LiteralSource(NormalizedNativeLiteralSource::ListLiteralRow(projection)));
        }
        let input =
            normalize_native_input(projection.input().as_ref(), context, allow_ordered_multi_partition_memory_source)?;
        return Ok(NormalizedNativeInput::Projection(NormalizedNativeProjection {
            projection,
            input: Box::new(input),
        }));
    }
    if let Some(limit) = plan.downcast_ref::<GlobalLimitExec>() {
        // Below an aggregate or a join, which read no row order, only
        // `input_ordered` keeps the sort an offset depends on. DataFusion
        // plans that sort even when a projection hides its keys
        // (apache/datafusion#26488).
        let input = normalize_native_input(limit.input().as_ref(), context, false)?;
        return Ok(with_limit(
            "GlobalLimitExec",
            input,
            NativeLimitSpec::new(limit.skip(), limit.fetch()),
            limits_read_order.then(|| limit.input().as_ref()),
        ));
    }
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let aggregate_peel = peel_distributed_aggregate_pair_if_present(aggregate, context.candidate.clone())?;
        let (pre_aggregate_projection, aggregate_input) =
            peel_root_projection(aggregate_peel.aggregate.input().as_ref());
        let input = normalize_native_input(peel_repartition(aggregate_input), context, false)?;
        return Ok(NormalizedNativeInput::Aggregate(NormalizedNativeAggregate {
            aggregate: aggregate_peel.aggregate,
            pre_aggregate_projection,
            distributed_exchange: aggregate_peel.exchange,
            statistics_output: aggregate,
            aggregate_allows_partial: aggregate_peel.aggregate_allows_partial,
            aggregate_output_schema: aggregate_peel.aggregate_output_schema,
            input: Box::new(input),
        }));
    }
    if let Some(sort) = plan.downcast_ref::<SortExec>() {
        if !partition_preserving_sort_is_supported(sort, allow_ordered_multi_partition_memory_source) {
            return Err(NativePlanRejection {
                candidate: context.candidate,
                reason: CapabilityReason::NativePartitionPreservingSortUnsupported,
                blocker: Box::new(PlanBlocker::Operator(sort.name().to_string())),
                single_partition: SinglePartitionOutcome::Lowers,
            });
        }
        let input = normalize_native_input(sort.input().as_ref(), context, true)?;
        return Ok(NormalizedNativeInput::Sort(NormalizedNativeSort {
            origin: NormalizedNativeSortOrigin::Sort,
            sort: NormalizedNativeSortExprs::from_sort_exec(sort),
            fetch: sort.fetch().map(NativeLimitSpec::fetch),
            input: Box::new(input),
        }));
    }
    if let Some(window) = plan.downcast_ref::<WindowAggExec>() {
        let mut input = normalize_native_input(window.input().as_ref(), context, true)?;
        if window_numbers_planned_rows(window) {
            restore_row_order(&mut input, window.input().as_ref(), None, &[]);
        }
        return Ok(NormalizedNativeInput::Window(NormalizedNativeWindow {
            window: NormalizedNativeWindowExec::Unbounded(window),
            input: Box::new(input),
        }));
    }
    if let Some(window) = plan.downcast_ref::<BoundedWindowAggExec>() {
        let mut input = normalize_native_input(window.input().as_ref(), context, true)?;
        if window_numbers_planned_rows(window) {
            restore_row_order(&mut input, window.input().as_ref(), None, &[]);
        }
        return Ok(NormalizedNativeInput::Window(NormalizedNativeWindow {
            window: NormalizedNativeWindowExec::Bounded(window),
            input: Box::new(input),
        }));
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        let left =
            normalize_native_input(join.left().as_ref(), context.clone(), allow_ordered_multi_partition_memory_source)?;
        let right =
            normalize_native_input(join.right().as_ref(), context, allow_ordered_multi_partition_memory_source)?;
        let normalized = NormalizedNativeHashJoin { join, fetch: None, left: Box::new(left), right: Box::new(right) };
        let Some(fetch) = join.fetch().map(NativeLimitSpec::fetch) else {
            return Ok(NormalizedNativeInput::HashJoin(normalized));
        };
        let mut ordered = NormalizedNativeInput::HashJoin(normalized.clone());
        let restored = limits_read_order.then(|| restore_row_order(&mut ordered, join, Some(fetch), &[])).flatten();
        return Ok(match restored {
            Some(_) => ordered,
            None => NormalizedNativeInput::HashJoin(NormalizedNativeHashJoin { fetch: Some(fetch), ..normalized }),
        });
    }
    if let Some(join) = plan.downcast_ref::<CrossJoinExec>() {
        let left =
            normalize_native_input(join.left().as_ref(), context.clone(), allow_ordered_multi_partition_memory_source)?;
        let right =
            normalize_native_input(join.right().as_ref(), context, allow_ordered_multi_partition_memory_source)?;
        return Ok(NormalizedNativeInput::CrossJoin(NormalizedNativeCrossJoin {
            join,
            left: Box::new(left),
            right: Box::new(right),
        }));
    }
    if let Some(join) = plan.downcast_ref::<NestedLoopJoinExec>() {
        let left =
            normalize_native_input(join.left().as_ref(), context.clone(), allow_ordered_multi_partition_memory_source)?;
        let right =
            normalize_native_input(join.right().as_ref(), context, allow_ordered_multi_partition_memory_source)?;
        return Ok(NormalizedNativeInput::NestedLoopJoin(NormalizedNativeNestedLoopJoin {
            join,
            left: Box::new(left),
            right: Box::new(right),
        }));
    }
    if let Some(unnest) = plan.downcast_ref::<UnnestExec>() {
        let (list_index, keep_empty_lists) = match native_unnest(unnest) {
            Ok(native) => native,
            Err(defect) => {
                return Err(NativePlanRejection {
                    candidate: context.candidate,
                    reason: CapabilityReason::UnsupportedOperator,
                    blocker: Box::new(PlanBlocker::Unnest(defect)),
                    single_partition: SinglePartitionOutcome::StillRejected,
                });
            },
        };
        let input =
            normalize_native_input(unnest.input().as_ref(), context, allow_ordered_multi_partition_memory_source)?;
        return Ok(NormalizedNativeInput::Unnest(NormalizedNativeUnnest {
            unnest,
            list_index,
            keep_empty_lists,
            input: Box::new(input),
        }));
    }
    let union = if let Some(union) = plan.downcast_ref::<UnionExec>() {
        Some(NormalizedNativeUnionExec::Union(union))
    } else {
        plan.downcast_ref::<InterleaveExec>().map(NormalizedNativeUnionExec::Interleave)
    };
    if let Some(union) = union {
        let inputs = union
            .inputs()
            .iter()
            .map(|input| {
                normalize_native_input(input.as_ref(), context.clone(), allow_ordered_multi_partition_memory_source)
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(NormalizedNativeInput::Union(NormalizedNativeUnion { union, inputs }));
    }
    let blocker = match plan.downcast_ref::<DataFusionCpuBoundaryExec>() {
        Some(boundary) => PlanBlocker::MetadataFunction(boundary.function()),
        None => PlanBlocker::Operator(plan.name().to_string()),
    };
    Err(NativePlanRejection {
        candidate: context.candidate,
        reason: CapabilityReason::UnsupportedOperator,
        blocker: Box::new(blocker),
        single_partition: SinglePartitionOutcome::Lowers,
    })
}

/// The list column of an unnest that has a native form, and whether a null or
/// empty list gives a row.
fn native_unnest(unnest: &UnnestExec) -> Result<(usize, bool), UnnestDefect> {
    if !unnest.struct_column_indices().is_empty() {
        return Err(UnnestDefect::StructColumn);
    }
    let [list] = unnest.list_column_indices() else {
        return Err(UnnestDefect::SeveralLists(unnest.list_column_indices().len()));
    };
    if list.depth != 1 {
        return Err(UnnestDefect::NestedList);
    }
    let input_schema = unnest.input().schema();
    let list_type = input_schema.field(list.index_in_input_schema).data_type();
    if !matches!(list_type, DataType::List(_) | DataType::LargeList(_)) || !is_supported_list_carry_type(list_type) {
        return Err(UnnestDefect::ListType(diagnostic_arrow_type(list_type)));
    }
    let keep_empty_lists = match unnest.options().null_handling {
        NullHandling::Drop => false,
        NullHandling::PreserveAndExpandEmpty => true,
        NullHandling::Preserve => return Err(UnnestDefect::NullListsOnly),
    };
    Ok((list.index_in_input_schema, keep_empty_lists))
}

fn peel_repartition(plan: &dyn ExecutionPlan) -> &dyn ExecutionPlan {
    // Repartition, coalesce-partitions without a fetch, and cooperative yield
    // only move rows. Peeling them preserves the child semantics.
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        repartition.input().as_ref()
    } else if let Some(coalesce) = plan.downcast_ref::<CoalescePartitionsExec>() {
        if coalesce.fetch().is_some() { plan } else { coalesce.input().as_ref() }
    } else if let Some(cooperative) = plan.downcast_ref::<CooperativeExec>() {
        cooperative.input().as_ref()
    } else {
        plan
    }
}

/// Whether `stage` delivers partitions that DataFusion keeps at any
/// `datafusion.execution.target_partitions` to the operator above it: the
/// branches of a `UnionExec`, or the partitions of an in-memory table. An
/// aggregate over them keeps its partial and final stages at one partition, and
/// a sort keeps the merge of its sorted partitions.
///
/// The search follows the inputs of `stage` down to such a source. A merge of
/// partitions or a hash repartition on the way ends that path: the partitions
/// below no longer reach the operator above. DataFusion also merges the
/// collected side of a join, so a union there ends at the merge and only a
/// union on the probe side counts. An `InterleaveExec` is not such a union:
/// each of its partitions combines the same hash partition of every input.
fn reads_fixed_partitions(stage: &dyn ExecutionPlan) -> bool {
    stage.is::<UnionExec>()
        || stage
            .downcast_ref::<DataSourceExec>()
            .and_then(|source| source.data_source().downcast_ref::<MemorySourceConfig>())
            .is_some_and(|memory| memory.partitions().len() > 1)
        || stage.children().into_iter().any(|input| {
            let ends_partitions = input.is::<CoalescePartitionsExec>()
                || input.is::<SortPreservingMergeExec>()
                || input
                    .downcast_ref::<RepartitionExec>()
                    .is_some_and(|repartition| matches!(repartition.partitioning(), Partitioning::Hash(..)));
            !ends_partitions && reads_fixed_partitions(input.as_ref())
        })
}

fn data_source_is_memory(source_exec: &DataSourceExec) -> bool {
    source_exec.data_source().downcast_ref::<MemorySourceConfig>().is_some()
}

fn ordered_multi_partition_memory_source_is_unsupported(source_exec: &DataSourceExec) -> bool {
    source_exec
        .data_source()
        .downcast_ref::<MemorySourceConfig>()
        .is_some_and(|memory| source_exec.properties().output_ordering().is_some() && memory.partitions().len() > 1)
}
