//! DataFusion physical-plan lowering into native query-engine IR.
//!
//! Lowering is planning-only. It returns native query plans plus structured
//! planning/source diagnostics and does not execute or allocate GPU memory.
//! Its only I/O is reading Parquet footers, shared per planning pass through
//! `FooterScope`.
//!
//! `lower_physical_plan_to_native` normalizes the DataFusion subtree, lowers it
//! for the demand of its parent, and returns a `NativeLoweringResult`. The
//! `plan` is `Some` only when the report holds a single selected candidate;
//! it then has a host sink in the DataFusion output schema, schema metadata
//! included, and `row_order` names the operator that orders the result when its
//! parent reads that order. `check_native_row_orders` runs after the native
//! optimizer, which may move or remove operators. A candidate the IR cannot
//! express is a reported decline; a lowered plan that breaks an IR invariant is
//! an adapter defect and an error.
//!
//! The translation contract lives in `website/docs/design/native-lowering.mdx`.

mod excluded_rows;
mod expression_contract;
mod footers;
pub(crate) mod lakehouse_pruning;
pub(crate) mod literal;
mod lowering;
#[cfg(test)]
mod lowering_tests;
mod normalize;
mod operator_support;
mod order_keys;
mod pruning;
mod reverse_scan;
mod source;
mod struct_fields;
mod table_format_pruning_policy;
mod validate;

use std::sync::Arc;

use arrow::datatypes::{FieldRef as ArrowFieldRef, SchemaRef as ArrowSchemaRef};
use cudf::interop::arrow_host::is_supported_arrow_type;
use datafusion::{
    datasource::{physical_plan::FileScanConfig, source::DataSourceExec},
    physical_expr::{LexOrdering, PhysicalExpr},
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode},
    },
};
use excluded_rows::attach_excluded_rows;
pub(crate) use expression_contract::{
    ExpressionCapability, ExpressionRejection, ExpressionRejectionKind, ExpressionRejectionSubject, LiteralText,
    MAX_CASE_REWRITE_NODES, RenderedSql, contains_fallible_operation, truncate_sql,
};
#[cfg(test)]
pub(crate) use footers::footer_parses_on_this_thread;
pub(crate) use footers::{FooterCache, FooterScope};
pub use footers::{cache_remote_parquet_footer, cached_remote_parquet_footer};
use lowering::lower_normalized_plan;
use normalize::{
    NormalizedNativeAggregate, NormalizedNativeInput, NormalizedNativeLiteralSource, normalize_native_plan,
    plan_rows_are_ordered, restore_result_order,
};
pub(crate) use operator_support::first_join_operator;
use order_keys::keep_order_keys_of_joins;
pub(crate) use pruning::{scan_applies_its_own_predicate, scan_predicate_exactly_matches_filter};
use query_planning::{
    datatypes::diagnostic_arrow_type,
    error::QueryError,
    expr::SortSpec as NativeSortSpec,
    plan::{NodeId as NativeNodeId, PlanNode as NativePlanNode, QueryPlan as NativeQueryPlan},
    source::{SourceDiagnostics as NativeSourceDiagnostics, SourceNode as NativeSourceNode},
};
use reverse_scan::read_reversed_scans_forward;
pub(crate) use reverse_scan::reads_rows_in_reverse;
use source::source_diagnostics_for_normalized_plan;
pub(crate) use source::{
    ParquetReadStrategyConfig, PlannedHostParquetFiles, S3_STORAGE_PROFILE_ID, ambient_s3_endpoint,
    source_files_are_unchanged,
};
#[cfg(feature = "cugraph")]
pub(crate) use source::{
    datafusion_local_parquet_scan_has_simple_directed_edge_topology, exact_row_count_for_datafusion_local_parquet_scan,
    graph_residency_descriptor_for_datafusion_local_parquet_scan,
    graph_vertex_upper_bound_for_datafusion_local_parquet_scan,
};
use struct_fields::read_struct_fields_as_columns;
pub(crate) use validate::floating_statistical_aggregate_input_is_partitioned;
use validate::{native_zero_column_count_source_is_safe, written_function_name};

use crate::{
    capability::CapabilityReason,
    error::{Error, ErrorCode, Result},
    report::{AggregateDefect, NotSupportedDetail, PlanBlocker, PlanningReport, UnsupportedColumnDetail},
};

/// Rejection raised while lowering a normalized candidate.
///
/// `reason` is the public classification. `cause` names what rejected the
/// candidate when the rejecting site supplies it: the shared expression contract,
/// whose capability and types planning reports project the unsupported
/// category from, or the operator, function, or ordering that blocked it. It
/// is boxed so a `Result` carrying a rejection stays small.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoweringRejection {
    reason: CapabilityReason,
    cause: Option<Box<RejectionCause>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RejectionCause {
    Expression(ExpressionRejection),
    Blocker(PlanBlocker),
}

impl LoweringRejection {
    pub(crate) const fn reason(&self) -> CapabilityReason {
        self.reason
    }

    /// A rejection of `reason` caused by `blocker`.
    pub(crate) fn blocked_by(reason: CapabilityReason, blocker: PlanBlocker) -> Self {
        Self { reason, cause: Some(Box::new(RejectionCause::Blocker(blocker))) }
    }

    /// This rejection with `blocker` as its cause when it carries none.
    pub(crate) fn or_blocked_by(self, blocker: impl FnOnce() -> PlanBlocker) -> Self {
        match self.cause {
            Some(_) => self,
            None => Self::blocked_by(self.reason, blocker()),
        }
    }

    /// The reason and the evidence this rejection carries, with the unsupported
    /// `column` the caller found in the plan schemas.
    pub(crate) fn into_detail(self, column: Option<UnsupportedColumnDetail>) -> (CapabilityReason, NotSupportedDetail) {
        let mut detail = NotSupportedDetail { column, ..NotSupportedDetail::default() };
        match self.cause.map(|cause| *cause) {
            Some(RejectionCause::Expression(expression)) => detail.expression = Some(Box::new(expression)),
            Some(RejectionCause::Blocker(blocker)) => detail.blocker = Some(Box::new(blocker)),
            None => {},
        }
        (self.reason, detail)
    }
}

impl From<CapabilityReason> for LoweringRejection {
    fn from(reason: CapabilityReason) -> Self {
        Self { reason, cause: None }
    }
}

impl From<ExpressionRejection> for LoweringRejection {
    fn from(rejection: ExpressionRejection) -> Self {
        Self { reason: rejection.capability_reason(), cause: Some(Box::new(RejectionCause::Expression(rejection))) }
    }
}

/// Why lowering a normalized candidate produced no native plan.
#[derive(Debug, Clone)]
pub(crate) enum LoweringFailure {
    /// The candidate misses a native contract; DataFusion keeps it.
    Rejected(LoweringRejection),
    /// Lowering built a native plan that breaks the IR construction
    /// invariants. That is an adapter defect, reported as an error rather
    /// than a fallback.
    Invalid(QueryError),
}

impl LoweringFailure {
    /// Names `blocker` for a rejection that names no more specific cause.
    pub(crate) fn blocked_by_if_unnamed(self, blocker: impl FnOnce() -> PlanBlocker) -> Self {
        match self {
            Self::Rejected(rejection) if rejection.cause.is_none() => {
                Self::Rejected(LoweringRejection::blocked_by(rejection.reason, blocker()))
            },
            other => other,
        }
    }

    /// Names the operator whose lowering failed, for a rejection that names no
    /// more specific cause.
    pub(crate) fn within_operator(self, operator: impl FnOnce() -> String) -> Self {
        self.blocked_by_if_unnamed(|| PlanBlocker::Operator(operator()))
    }
}

impl From<LoweringRejection> for LoweringFailure {
    fn from(rejection: LoweringRejection) -> Self {
        Self::Rejected(rejection)
    }
}

impl From<CapabilityReason> for LoweringFailure {
    fn from(reason: CapabilityReason) -> Self {
        Self::Rejected(reason.into())
    }
}

impl From<ExpressionRejection> for LoweringFailure {
    fn from(rejection: ExpressionRejection) -> Self {
        Self::Rejected(rejection.into())
    }
}

impl From<QueryError> for LoweringFailure {
    fn from(error: QueryError) -> Self {
        Self::Invalid(error)
    }
}

impl ExpressionRejection {
    /// Public classification of this rejection, for callers that report no
    /// candidate diagnostics.
    pub(crate) const fn capability_reason(&self) -> CapabilityReason {
        match self.kind() {
            ExpressionRejectionKind::UnsupportedExpression => CapabilityReason::UnsupportedExpression,
            ExpressionRejectionKind::UnsupportedType => CapabilityReason::UnsupportedType,
        }
    }
}

/// What one lowering produced: at most one selected plan, the candidate
/// outcomes, and the source diagnostics of the scans it inspected. Diagnostics
/// are present for declined candidates too, so a report can describe a scan
/// that never ran.
#[derive(Debug, Clone)]
pub(crate) struct NativeLoweringResult {
    /// The lowered plan of the one candidate, when it was selected.
    pub(crate) plan: Option<NativeQueryPlan>,
    pub(crate) report: PlanningReport,
    pub(crate) source_diagnostics: Vec<NativeSourceDiagnostics>,
    /// What orders the rows of `plan`, when its parent reads them in the order
    /// DataFusion planned.
    pub(crate) row_order: Option<NativeRowOrder>,
}

impl NativeLoweringResult {
    #[cfg(test)]
    pub(crate) fn candidate_count(&self) -> usize {
        self.report.outcomes().len()
    }

    #[cfg(test)]
    pub(crate) fn selected_count(&self) -> usize {
        self.report.selected_count()
    }

    #[cfg(test)]
    pub(crate) fn selected_plan(&self) -> &NativeQueryPlan {
        self.plan.as_ref().expect("lowering selected a native plan")
    }

    #[cfg(test)]
    pub(crate) fn not_selected_count(&self) -> usize {
        self.report.not_selected_count()
    }
}

/// Lowers a physical plan using the final native rewrite rules. The result
/// follows the row order DataFusion planned.
///
/// A candidate the native IR cannot express is reported as not supported. A
/// lowered plan that breaks the IR construction invariants is an error.
pub(crate) fn lower_physical_plan_to_native(
    plan: Arc<dyn ExecutionPlan>,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLoweringResult> {
    lower_ordered_physical_plan_to_native(plan, ResultOrder::Required, source_reads)
}

/// [`lower_physical_plan_to_native`] for a caller that knows whether the order
/// of the result is read.
pub(crate) fn lower_ordered_physical_plan_to_native(
    plan: Arc<dyn ExecutionPlan>,
    result_order: ResultOrder,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLoweringResult> {
    lower_physical_plan_to_native_with_mode(plan, NativeLoweringMode::Final, result_order, source_reads)
}

pub(crate) fn lower_count_only_physical_plan_to_native(
    plan: Arc<dyn ExecutionPlan>,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLoweringResult> {
    lower_physical_plan_to_native_with_mode(plan, NativeLoweringMode::CountOnly, ResultOrder::Required, source_reads)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeLoweringMode {
    Final,
    CountOnly,
}

fn lower_physical_plan_to_native_with_mode(
    plan: Arc<dyn ExecutionPlan>,
    mode: NativeLoweringMode,
    result_order: ResultOrder,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLoweringResult> {
    let _footers = FooterScope::enter();
    let plan = attach_excluded_rows(plan).map_err(|error| {
        Error::new(
            ErrorCode::Internal,
            "algeon_datafusion.native.lower",
            "failed to attach excluded rows to Parquet scans",
        )
        .with_source(error)
    })?;
    let plan = read_reversed_scans_forward(plan).map_err(|error| {
        Error::new(
            ErrorCode::Internal,
            "algeon_datafusion.native.lower",
            "failed to replace a reversed Parquet scan with a sort",
        )
        .with_source(error)
    })?;
    let plan = read_struct_fields_as_columns(plan).map_err(|error| {
        Error::new(
            ErrorCode::Internal,
            "algeon_datafusion.native.lower",
            "failed to read struct fields as columns of Parquet scans",
        )
        .with_source(error)
    })?;
    let plan = match mode {
        NativeLoweringMode::Final => keep_order_keys_of_joins(plan, result_order).map_err(|error| {
            Error::new(
                ErrorCode::Internal,
                "algeon_datafusion.native.lower",
                "failed to keep the keys of a planned row order in the output of a join",
            )
            .with_source(error)
        })?,
        // The probe selects no plan with a join.
        NativeLoweringMode::CountOnly => plan,
    };
    let reads_order = result_order == ResultOrder::Required && plan_rows_are_ordered(plan.as_ref());
    let normalized = normalize_native_plan(plan.as_ref(), result_order)
        .map(|normalized| if reads_order { restore_result_order(normalized, plan.as_ref()) } else { normalized });
    match normalized {
        // The probe lowers only a root aggregate that reads no column of a
        // local Parquet or memory source. Every other candidate is left to the
        // final rewrite, reported here with the root operator as blocker.
        Ok(normalized)
            if mode == NativeLoweringMode::CountOnly
                && !root_aggregate(&normalized.input).is_some_and(|root| match root.input.as_ref() {
                    NormalizedNativeInput::Source(source) => native_zero_column_count_source_is_safe(
                        source.filter,
                        root.pre_aggregate_projection,
                        root.aggregate,
                    ),
                    NormalizedNativeInput::LiteralSource(NormalizedNativeLiteralSource::Memory(_)) => {
                        native_zero_column_count_source_is_safe(None, root.pre_aggregate_projection, root.aggregate)
                    },
                    _ => false,
                }) =>
        {
            let mut report = PlanningReport::new();
            report.push_not_supported_with_detail(
                normalized.candidate.clone(),
                CapabilityReason::UnsupportedOperator,
                NotSupportedDetail {
                    blocker: Some(Box::new(PlanBlocker::Operator(plan.name().to_string()))),
                    ..NotSupportedDetail::default()
                },
            );
            Ok(NativeLoweringResult {
                plan: None,
                report,
                source_diagnostics: source_diagnostics_for_normalized_plan(&normalized, source_reads),
                row_order: None,
            })
        },
        Ok(normalized) => {
            let lowered = lower_normalized_plan(&normalized, reads_order, source_reads).and_then(|native_plan| {
                let row_order = if reads_order { native_row_order(&native_plan) } else { None };
                if reads_order && row_order.is_none() {
                    return Err(
                        unreproducible_ordering(DECLARED_OUTPUT_ORDERING, plan.properties().output_ordering()).into()
                    );
                }
                Ok((native_plan, row_order))
            });
            match lowered {
                Err(LoweringFailure::Invalid(error)) => Err(Error::from_native(
                    "algeon_datafusion.native.lower",
                    "native lowering built a malformed native plan",
                    error,
                )),
                Err(LoweringFailure::Rejected(rejection)) => {
                    let of_type = rejection.reason() == CapabilityReason::UnsupportedType;
                    let aggregate = of_type.then(|| unsupported_aggregate_result(plan.as_ref())).flatten();
                    let column = (of_type && aggregate.is_none())
                        .then(|| unsupported_column_for_normalized_plan(&normalized, plan.schema()))
                        .flatten();
                    let (reason, mut detail) = rejection.into_detail(column);
                    detail.blocker = aggregate.map(Box::new).or(detail.blocker);
                    let mut report = PlanningReport::new();
                    report.push_not_supported_with_detail(normalized.candidate.clone(), reason, detail);
                    Ok(NativeLoweringResult {
                        plan: None,
                        report,
                        source_diagnostics: source_diagnostics_for_normalized_plan(&normalized, source_reads),
                        row_order: None,
                    })
                },
                Ok((mut native_plan, row_order)) => {
                    // The Arrow schema at the DataFusion boundary can carry
                    // schema-level metadata. Preserve that contract at the host
                    // sink while keeping the native IR itself DataFusion-free.
                    native_plan = native_plan.with_host_sink_schema(Arc::clone(&plan.schema())).map_err(|error| {
                        Error::from_native(
                            "algeon_datafusion.native.lower",
                            "native lowering built a host sink that differs from the DataFusion schema",
                            error,
                        )
                    })?;
                    let source_diagnostics = source_diagnostics_for_native_plan(&native_plan);
                    let mut report = PlanningReport::new();
                    report.push_selected(normalized.candidate);
                    Ok(NativeLoweringResult { plan: Some(native_plan), report, source_diagnostics, row_order })
                },
            }
        },
        Err(rejection) => {
            let column = (rejection.reason == CapabilityReason::UnsupportedType)
                .then(|| unsupported_column_for_schema(&plan.schema(), "projected"))
                .flatten();
            let mut report = PlanningReport::new();
            report.push_not_supported_with_detail(
                rejection.candidate,
                rejection.reason,
                NotSupportedDetail {
                    column,
                    blocker: Some(rejection.blocker),
                    single_partition: rejection.single_partition,
                    ..NotSupportedDetail::default()
                },
            );
            Ok(NativeLoweringResult { plan: None, report, source_diagnostics: Vec::new(), row_order: None })
        },
    }
}

fn unsupported_column_for_normalized_plan(
    normalized: &normalize::NormalizedNativePlan<'_>,
    output_schema: ArrowSchemaRef,
) -> Option<UnsupportedColumnDetail> {
    unsupported_column_for_schema(&output_schema, "projected")
        .or_else(|| unsupported_column_for_input(&normalized.input))
}

/// An aggregate of `plan` that returns a type without a native form for an
/// argument that has one. The columns above it have the type of its result,
/// but a change to them removes nothing.
fn unsupported_aggregate_result(plan: &dyn ExecutionPlan) -> Option<PlanBlocker> {
    // A partial stage returns state columns in place of results.
    let aggregate =
        plan.downcast_ref::<AggregateExec>().filter(|aggregate| *aggregate.mode() != AggregateMode::Partial);
    let of_node = aggregate.and_then(|aggregate| {
        let schema = aggregate.schema();
        let results = schema.fields().iter().skip(schema.fields().len().checked_sub(aggregate.aggr_expr().len())?);
        let mut calls = aggregate.aggr_expr().iter().zip(results).filter(|(call, result)| {
            let arguments = call.expressions();
            let mut types = arguments.iter().map(|argument| argument.data_type(&aggregate.input_schema()));
            !is_supported_arrow_type(result.data_type())
                && types.all(|data_type| data_type.is_ok_and(|data_type| is_supported_arrow_type(&data_type)))
        });
        calls.next().map(|(call, result)| PlanBlocker::Aggregate {
            function: written_function_name(call).to_string(),
            defect: AggregateDefect::ResultType(result.data_type().clone()),
        })
    });
    of_node.or_else(|| plan.children().into_iter().find_map(|child| unsupported_aggregate_result(child.as_ref())))
}

/// The aggregate below the root projections, sorts and limits.
fn root_aggregate<'n, 'a>(input: &'n NormalizedNativeInput<'a>) -> Option<&'n NormalizedNativeAggregate<'a>> {
    match input {
        NormalizedNativeInput::Aggregate(aggregate) => Some(aggregate),
        NormalizedNativeInput::Projection(projection) => root_aggregate(&projection.input),
        NormalizedNativeInput::Sort(sort) => root_aggregate(&sort.input),
        NormalizedNativeInput::Limit(limit) => root_aggregate(&limit.input),
        _ => None,
    }
}

fn unsupported_column_for_input(input: &NormalizedNativeInput<'_>) -> Option<UnsupportedColumnDetail> {
    match input {
        NormalizedNativeInput::Source(source) => {
            if let Some(filter) = source.filter
                && let Some(detail) =
                    unsupported_column_for_expression(filter.predicate(), &filter.input().schema(), "filter")
            {
                return Some(detail);
            }
            unsupported_column_for_schema(&source.scan.schema(), "source")
                .or_else(|| unsupported_column_for_scan_projection(source.scan))
        },
        NormalizedNativeInput::GpuResidentSource(source) => {
            unsupported_column_for_schema(&source.source_exec.schema(), "source")
        },
        NormalizedNativeInput::LiteralSource(source) => {
            let schema = match source {
                normalize::NormalizedNativeLiteralSource::PlaceholderRow(source) => source.schema(),
                normalize::NormalizedNativeLiteralSource::ListLiteralRow(source) => source.schema(),
                normalize::NormalizedNativeLiteralSource::Empty(source) => source.schema(),
                normalize::NormalizedNativeLiteralSource::Memory(source) => source.schema(),
            };
            unsupported_column_for_schema(&schema, "source")
        },
        NormalizedNativeInput::Filter(filter) => {
            unsupported_column_for_expression(filter.filter.predicate(), &filter.filter.input().schema(), "filter")
                .or_else(|| unsupported_column_for_input(&filter.input))
        },
        NormalizedNativeInput::Projection(projection) => {
            unsupported_column_for_schema(&projection.projection.schema(), "projected")
                .or_else(|| unsupported_column_for_input(&projection.input))
        },
        NormalizedNativeInput::Limit(limit) => unsupported_column_for_input(&limit.input),
        NormalizedNativeInput::Aggregate(aggregate) => {
            // DataFusion renames the keys of a grouping that it adds for a
            // `DISTINCT` call, and the input has the name of the table.
            unsupported_column_for_input(&aggregate.input)
                .or_else(|| unsupported_column_for_schema(&aggregate.aggregate_output_schema, "aggregate"))
        },
        NormalizedNativeInput::Sort(sort) => sort
            .sort
            .ordering()
            .iter()
            .find_map(|expr| unsupported_column_for_expression(&expr.expr, sort.sort.input_schema(), "sort_key"))
            .or_else(|| unsupported_column_for_input(&sort.input)),
        NormalizedNativeInput::Window(window) => unsupported_column_for_schema(&window.window.schema(), "window")
            .or_else(|| unsupported_column_for_input(&window.input)),
        NormalizedNativeInput::HashJoin(join) => {
            unsupported_column_for_input(&join.left).or_else(|| unsupported_column_for_input(&join.right))
        },
        NormalizedNativeInput::CrossJoin(join) => {
            unsupported_column_for_input(&join.left).or_else(|| unsupported_column_for_input(&join.right))
        },
        NormalizedNativeInput::NestedLoopJoin(join) => {
            unsupported_column_for_input(&join.left).or_else(|| unsupported_column_for_input(&join.right))
        },
        NormalizedNativeInput::Unnest(unnest) => unsupported_column_for_input(&unnest.input),
        NormalizedNativeInput::Union(union) => unsupported_column_for_schema(&union.union.schema(), "union")
            .or_else(|| union.inputs.iter().find_map(unsupported_column_for_input)),
    }
}

/// A column of the table, such as a partition column, that the expressions of a
/// scan read and its output does not have.
fn unsupported_column_for_scan_projection(scan: &DataSourceExec) -> Option<UnsupportedColumnDetail> {
    let file_source = scan.data_source().downcast_ref::<FileScanConfig>()?.file_source();
    let table = file_source.table_schema().table_schema();
    let projection = file_source.projection()?;
    projection.iter().find_map(|output| unsupported_column_for_expression(&output.expr, table, "source"))
}

fn unsupported_column_for_expression(
    expression: &Arc<dyn PhysicalExpr>,
    schema: &ArrowSchemaRef,
    role: &'static str,
) -> Option<UnsupportedColumnDetail> {
    let mut required = std::collections::BTreeSet::new();
    validate::collect_required_columns(expression, schema, &mut required).ok()?;
    schema.fields().iter().find_map(|field| {
        (required.contains(field.name()) && !is_supported_arrow_type(field.data_type()))
            .then(|| unsupported_column_detail(field, role))
    })
}

fn unsupported_column_for_schema(schema: &ArrowSchemaRef, role: &'static str) -> Option<UnsupportedColumnDetail> {
    schema
        .fields()
        .iter()
        .find(|field| !is_supported_arrow_type(field.data_type()))
        .map(|field| unsupported_column_detail(field, role))
}

fn unsupported_column_detail(field: &ArrowFieldRef, role: &'static str) -> UnsupportedColumnDetail {
    UnsupportedColumnDetail::new(field.name(), diagnostic_arrow_type(field.data_type()), role)
}

/// Whether the parent of a plan reads its rows in the order DataFusion planned.
///
/// DataFusion declares an order also where nothing asks for one: over a table
/// with a declared order, or Parquet files that record `sorting_columns`, a
/// join or an aggregate reports the order of its input. Only a query with an
/// `ORDER BY`, or an operator that requires ordered input, reads that order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResultOrder {
    Required,
    NotRequired,
    /// The query sorts nothing, so its limits can keep any rows too.
    Unordered,
}

impl ResultOrder {
    /// What the plan of an input requires when its parent reads its rows in no
    /// order.
    pub(crate) const fn of_unordered_input(self) -> Self {
        match self {
            Self::Required | Self::NotRequired => Self::NotRequired,
            Self::Unordered => Self::Unordered,
        }
    }

    /// Whether a limit keeps the first rows of the order DataFusion planned.
    pub(crate) const fn limits_read_order(self) -> bool {
        matches!(self, Self::Required | Self::NotRequired)
    }
}

/// What orders the output rows of a native plan.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NativeRowOrder {
    /// A scan that returns its rows in the order of its files.
    Scan,
    Sort(NativeSortSpec),
}

/// The operator that orders the output rows of `plan`, read through the
/// operators that keep their input's order. `None` when a join, an aggregate
/// or another operator that keeps no order comes first.
///
/// `NormalizedNativeInput::keeps_row_order` applies the same rule before
/// lowering.
fn native_row_order(plan: &NativeQueryPlan) -> Option<NativeRowOrder> {
    native_row_order_below(plan, plan.root_id())
}

fn native_row_order_below(plan: &NativeQueryPlan, mut node_id: NativeNodeId) -> Option<NativeRowOrder> {
    let mut visited = Vec::new();
    while !visited.contains(&node_id) {
        visited.push(node_id);
        node_id = match &plan.node(node_id)?.kind {
            NativePlanNode::Sort(sort) => return Some(NativeRowOrder::Sort(sort.spec.clone())),
            NativePlanNode::Source(source) => {
                return match source.as_ref() {
                    NativeSourceNode::LocalParquet(_) | NativeSourceNode::LiteralBatch(_) => Some(NativeRowOrder::Scan),
                    NativeSourceNode::GpuResident(_) => None,
                };
            },
            NativePlanNode::Filter(filter) => filter.input,
            NativePlanNode::Projection(projection) => projection.input,
            NativePlanNode::Limit(limit) => limit.input,
            NativePlanNode::Window(window) => window.input,
            NativePlanNode::Unnest(unnest) => unnest.input,
            NativePlanNode::Aggregate(_)
            | NativePlanNode::Join(_)
            | NativePlanNode::Union(_)
            | NativePlanNode::EdgeNormalize(_)
            | NativePlanNode::GraphAlgorithm(_)
            | NativePlanNode::VectorAlgorithm(_)
            | NativePlanNode::MlAlgorithm(_) => return None,
        };
    }
    None
}

/// Checks that the native optimizer kept the orders a plan needs: every
/// ordered window reads ordered rows, and the operator that lowering placed to
/// order the result still orders it. `required` is that operator, or `None`
/// when no parent reads the order of the result.
pub(crate) fn check_native_row_orders(
    plan: &NativeQueryPlan,
    required: Option<&NativeRowOrder>,
) -> std::result::Result<(), LoweringRejection> {
    let windows_read_ordered_rows = plan.nodes().iter().all(|node| match &node.kind {
        NativePlanNode::Window(window) if !window.spec.order_by.is_empty() => {
            native_row_order_below(plan, window.input).is_some()
        },
        _ => true,
    });
    if !windows_read_ordered_rows {
        return Err(unreproducible_ordering(WINDOW_INPUT_ORDERING, None));
    }
    if required.is_some() && native_row_order(plan).as_ref() != required {
        return Err(unreproducible_ordering(DECLARED_OUTPUT_ORDERING, None));
    }
    Ok(())
}

const DECLARED_OUTPUT_ORDERING: &str = "declared output ordering";
pub(crate) const WINDOW_INPUT_ORDERING: &str = "window input ordering";

fn unreproducible_ordering(required_by: &'static str, ordering: Option<&LexOrdering>) -> LoweringRejection {
    LoweringRejection::blocked_by(
        CapabilityReason::NativeOrderedOutputUnsupported,
        PlanBlocker::Ordering { required_by, ordering: ordering.map(render_ordering) },
    )
}

/// The ordering as SQL, such as `a ASC NULLS LAST, b DESC NULLS FIRST`.
fn render_ordering(ordering: &LexOrdering) -> RenderedSql {
    let keys = ordering
        .iter()
        .map(|sort_expr| {
            let direction = if sort_expr.options.descending { "DESC" } else { "ASC" };
            let nulls = if sort_expr.options.nulls_first { "FIRST" } else { "LAST" };
            RenderedSql::of(&sort_expr.expr).map(|key| format!("{key} {direction} NULLS {nulls}"))
        })
        .collect::<Vec<_>>();
    RenderedSql::join(&keys, ", ")
}

/// Diagnostics of the lowered local Parquet sources as native execution reads
/// them, after source predicate placement.
fn source_diagnostics_for_native_plan(plan: &NativeQueryPlan) -> Vec<NativeSourceDiagnostics> {
    plan.nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            NativePlanNode::Source(source) => match source.as_ref() {
                NativeSourceNode::LocalParquet(source) => Some(source.placed_diagnostics()),
                NativeSourceNode::GpuResident(_) => None,
                NativeSourceNode::LiteralBatch(_) => None,
            },
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        compute::SortOptions as ArrowSortOptions,
        datatypes::{DataType, Field, Schema, SchemaRef},
        record_batch::RecordBatch,
    };
    use datafusion::physical_expr::{
        LexOrdering, PhysicalSortExpr,
        expressions::{col, lit},
    };
    use query_planning::{
        expr::{AggregateExpr, AggregateFunction, AggregateSpec, Expr, LimitSpec, SortExpr, SortSpec},
        plan::{
            EdgeNormalizeSpec, GraphAlgorithm, GraphAlgorithmParams, GraphAlgorithmSpec, GraphConstructionOptions,
            GraphConstructionPolicy, GraphEdgeColumnBindings, GraphPageRankParams, JoinSpec, JoinType, NodeId,
            ProjectionOutput, QueryPlan, QueryPlanBuilder, WindowFunction, WindowSpec, graph_result_schema_for_params,
        },
        source::{GpuResidentSource, LiteralBatchSource, LocalParquetSource, SourceNode},
    };

    use super::{
        CapabilityReason, DECLARED_OUTPUT_ORDERING, LiteralText, NativeRowOrder, check_native_row_orders,
        native_row_order, unreproducible_ordering,
    };

    /// The operator that orders the output is the last sort or scan below
    /// operators that keep the order of their input.
    #[test]
    fn row_order_is_read_through_operators_that_keep_it() {
        let sorted = |descending| {
            Some(NativeRowOrder::Sort(SortSpec::new(vec![SortExpr::new(Expr::column("key"), descending, false)])))
        };
        let schema = key_schema();
        let batch = RecordBatch::new_empty(Arc::clone(&schema));
        let literal = SourceNode::LiteralBatch(LiteralBatchSource::new(schema, vec![batch]));
        let resident = SourceNode::GpuResident(GpuResidentSource::new("input", key_schema()));
        for (plan, expected) in [
            (plan_over(local_parquet(), key_projection), Some(NativeRowOrder::Scan)),
            (plan_over(literal, |_, source| source), Some(NativeRowOrder::Scan)),
            (plan_over(resident, |_, source| source), None),
            (plan_over(local_parquet(), |builder, source| key_sort(builder, source, true)), sorted(true)),
            (window_plan(), Some(NativeRowOrder::Scan)),
            (window_limit_plan(), sorted(false)),
            (
                plan_over(local_parquet(), |builder, source| {
                    let aggregate = key_count(builder, source);
                    builder.add_limit(aggregate, LimitSpec::fetch(1)).unwrap()
                }),
                None,
            ),
            (join_plan(), None),
            (union_plan(), None),
            (edge_normalize_plan(), None),
            (graph_algorithm_plan(), None),
        ] {
            assert_eq!(native_row_order(&plan), expected, "{plan}");
        }
    }

    #[test]
    fn an_order_that_no_operator_establishes_is_named_with_its_keys() {
        let ordering = LexOrdering::new([
            PhysicalSortExpr::new(col("key", &key_schema()).unwrap(), ArrowSortOptions::new(false, false)),
            PhysicalSortExpr::new(lit(71_i64), ArrowSortOptions::new(true, true)),
        ])
        .expect("test ordering should be non-empty");

        let (reason, detail) = unreproducible_ordering(DECLARED_OUTPUT_ORDERING, Some(&ordering)).into_detail(None);
        let blocking = detail.blocking().expect("the rejection names its ordering");

        assert_eq!(reason, CapabilityReason::NativeOrderedOutputUnsupported);
        assert_eq!(blocking.kind(), "ordering");
        assert_eq!(blocking.text(), "declared output ordering `key ASC NULLS LAST, 71 DESC NULLS FIRST`");
        assert_eq!(
            detail.blocking_with(LiteralText::Masked).unwrap().text(),
            "declared output ordering `key ASC NULLS LAST, ? DESC NULLS FIRST`"
        );
    }

    /// An optimized plan must keep the sort that lowering placed. A scan or a
    /// sort by other directions orders the rows differently.
    #[test]
    fn an_order_that_the_optimizer_changed_is_rejected() {
        let plan = |descending: Option<bool>| {
            plan_over(local_parquet(), |builder, source| {
                let input = match descending {
                    Some(descending) => key_sort(builder, source, descending),
                    None => source,
                };
                key_projection(builder, input)
            })
        };
        let required = native_row_order(&plan(Some(true)));

        check_native_row_orders(&plan(Some(true)), required.as_ref()).expect("the output still reads its sort");
        check_native_row_orders(&plan(None), None).expect("no parent reads the order");
        for changed in [Some(false), None] {
            let rejection = check_native_row_orders(&plan(changed), required.as_ref())
                .expect_err("another operator orders the output");
            assert_eq!(rejection.reason(), CapabilityReason::NativeOrderedOutputUnsupported);
        }
    }

    fn local_parquet() -> SourceNode {
        SourceNode::LocalParquet(local_parquet_source())
    }

    fn plan_over(source: SourceNode, build: impl FnOnce(&mut QueryPlanBuilder, NodeId) -> NodeId) -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(source);
        let root = build(&mut builder, source);
        builder.finish_with_host_sink(root).unwrap()
    }

    fn key_sort(builder: &mut QueryPlanBuilder, input: NodeId, descending: bool) -> NodeId {
        builder.add_sort(input, SortSpec::new(vec![SortExpr::new(Expr::column("key"), descending, false)])).unwrap()
    }

    fn key_projection(builder: &mut QueryPlanBuilder, input: NodeId) -> NodeId {
        let output = ProjectionOutput::new(Expr::column("key"), Field::new("key", DataType::UInt32, false));
        builder.add_projection(input, vec![output]).unwrap()
    }

    fn key_count(builder: &mut QueryPlanBuilder, input: NodeId) -> NodeId {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::UInt32, false),
            Field::new("count_key", DataType::UInt64, false),
        ]));
        let count = AggregateExpr::new(AggregateFunction::Count, Expr::column("key"), "count_key");
        builder.add_aggregate(input, AggregateSpec::new(vec![Expr::column("key")], vec![count]), schema).unwrap()
    }

    fn window_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let window = builder
            .add_window(
                source,
                WindowSpec::new(
                    Vec::new(),
                    vec![SortExpr::new(Expr::column("key"), false, false)],
                    vec![WindowFunction::rank("rank")],
                ),
            )
            .unwrap();
        builder.finish_with_host_sink(window).unwrap()
    }

    fn window_limit_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let sort =
            builder.add_sort(source, SortSpec::new(vec![SortExpr::new(Expr::column("key"), false, false)])).unwrap();
        let window = builder
            .add_window(
                sort,
                WindowSpec::new(
                    Vec::new(),
                    vec![SortExpr::new(Expr::column("key"), false, false)],
                    vec![WindowFunction::rank("rank")],
                ),
            )
            .unwrap();
        let limit = builder.add_limit(window, LimitSpec::fetch(3)).unwrap();
        builder.finish_with_host_sink(limit).unwrap()
    }

    fn join_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let left = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let right = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let join = builder.add_join(left, right, JoinSpec::new(JoinType::Cross, Vec::new()), key_schema()).unwrap();
        builder.finish_with_host_sink(join).unwrap()
    }

    fn union_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let left = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let right = builder.add_source(SourceNode::LocalParquet(local_parquet_source()));
        let union = builder.add_union(vec![left, right], key_schema()).unwrap();
        builder.finish_with_host_sink(union).unwrap()
    }

    fn edge_normalize_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(edge_local_parquet_source()));
        let normalize = builder
            .add_edge_normalize(
                source,
                EdgeNormalizeSpec::python_cugraph(
                    GraphEdgeColumnBindings::new("src", "dst", Option::<String>::None),
                    &GraphConstructionOptions::default(),
                ),
            )
            .unwrap();
        builder.finish_with_host_sink(normalize).unwrap()
    }

    fn graph_algorithm_plan() -> QueryPlan {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(edge_local_parquet_source()));
        let params = GraphAlgorithmParams::PageRank(GraphPageRankParams::default());
        let output_schema = graph_result_schema_for_params(GraphAlgorithm::PageRank, &params);
        let graph = builder
            .add_graph_algorithm(
                source,
                Vec::new(),
                GraphAlgorithmSpec::new(
                    GraphAlgorithm::PageRank,
                    GraphEdgeColumnBindings::new("src", "dst", Option::<String>::None),
                    GraphConstructionOptions { policy: GraphConstructionPolicy::RawLibcugraph, ..Default::default() },
                    params,
                    output_schema,
                ),
            )
            .unwrap();
        builder.finish_with_host_sink(graph).unwrap()
    }

    fn local_parquet_source() -> LocalParquetSource {
        LocalParquetSource::new("ordered.parquet", key_schema(), vec!["key".to_string()])
    }

    fn edge_local_parquet_source() -> LocalParquetSource {
        LocalParquetSource::new("edges.parquet", edge_schema(), vec!["src".to_string(), "dst".to_string()])
    }

    fn key_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("key", DataType::UInt32, false)]))
    }

    fn edge_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("src", DataType::Int64, false),
            Field::new("dst", DataType::Int64, false),
        ]))
    }
}
