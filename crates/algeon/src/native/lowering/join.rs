use std::{collections::BTreeSet, sync::Arc};

use arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::{
    common::{JoinSide as DataFusionJoinSide, NullEquality},
    logical_expr::JoinType,
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ExecutionPlan,
        joins::{HashJoinExec, NestedLoopJoinExec, PartitionMode, utils::JoinFilter},
    },
};
use query_planning::{
    datatypes::is_supported_list_carry_type,
    error::{QueryError, QueryErrorCode},
    expr::{BinaryOp as NativeBinaryOp, ColumnRef as NativeColumnRef, Expr as NativeExpr},
    plan::{
        AdvisoryOutputStatistics, JoinKey as NativeJoinKey, JoinNullEquality as NativeJoinNullEquality,
        JoinSide as NativeJoinSide, JoinSpec as NativeJoinSpec, JoinType as NativeJoinType,
        QueryPlanBuilder as NativeQueryPlanBuilder,
    },
};

use super::{
    Demand, LoweredNativeInput, RequiredFields,
    expr::{collect_required_field_indices, lower_physical_expr_with_bindings, physical_expr_field},
    join_output::{
        JoinOutputRequests, cross_join_output_requests, datafusion_join_output_side, hash_join_output_requests,
        native_join_output, nested_loop_join_output_requests,
    },
    join_residual::{JoinResidualMaterialization, LoweredJoinResidual, lower_join_filter},
    lower_native_input, projection_outputs,
};
use crate::{
    capability::CapabilityReason,
    native::{
        ExpressionRejection, LoweringFailure, LoweringRejection, ParquetReadStrategyConfig,
        expression_contract::{RenderedSql, truncate_sql, validate_join_residual},
        normalize::{
            NormalizedNativeCrossJoin, NormalizedNativeHashJoin, NormalizedNativeInput, NormalizedNativeLiteralSource,
            NormalizedNativeNestedLoopJoin,
        },
    },
    report::{NotInDefect, PlanBlocker, SubqueryValueDefect},
};

/// Native join shape after mapping DataFusion-only join variants to the native
/// side convention. `swap_inputs` records whether DataFusion left/right inputs
/// are reversed before building the native join.
#[derive(Debug, Clone, Copy)]
pub(super) struct CanonicalJoin {
    kind: CanonicalJoinKind,
    swap_inputs: bool,
}

/// The native join type of a canonical join, without the state only one join
/// type carries; the null-aware flag and the mark column join it when the
/// spec is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CanonicalJoinKind {
    Inner,
    Left,
    Full,
    LeftSemi,
    LeftAnti,
    LeftMark,
    Cross,
}

impl CanonicalJoin {
    pub(super) const fn new(kind: CanonicalJoinKind, swap_inputs: bool) -> Self {
        Self { kind, swap_inputs }
    }

    fn order_inputs(
        self,
        left: LoweredNativeInput,
        right: LoweredNativeInput,
    ) -> (LoweredNativeInput, LoweredNativeInput) {
        if self.swap_inputs { (right, left) } else { (left, right) }
    }

    pub(super) fn native_input_index_for_datafusion_side(
        self,
        side: DataFusionJoinSide,
    ) -> Result<usize, LoweringFailure> {
        // Residual predicates are expressed in DataFusion sides, while the
        // native IR addresses ordered join inputs. This is the shared mapping.
        match (self.swap_inputs, side) {
            (false, DataFusionJoinSide::Left) | (true, DataFusionJoinSide::Right) => Ok(0),
            (false, DataFusionJoinSide::Right) | (true, DataFusionJoinSide::Left) => Ok(1),
            (_, DataFusionJoinSide::None) => Err(CapabilityReason::UnsupportedExpression.into()),
        }
    }

    pub(super) fn native_side_for_datafusion_side(
        self,
        side: DataFusionJoinSide,
    ) -> Result<NativeJoinSide, LoweringFailure> {
        match self.native_input_index_for_datafusion_side(side)? {
            0 => Ok(NativeJoinSide::Left),
            1 => Ok(NativeJoinSide::Right),
            _ => unreachable!("canonical native join input index is always 0 or 1"),
        }
    }

    pub(super) fn datafusion_side_for_native_left(self) -> DataFusionJoinSide {
        if self.swap_inputs { DataFusionJoinSide::Right } else { DataFusionJoinSide::Left }
    }

    pub(super) const fn kind(self) -> CanonicalJoinKind {
        self.kind
    }

    /// Rejects the join of a subquery that native execution does not implement.
    ///
    /// Native null-aware execution implements a scalar `NOT IN`, an anti
    /// join over one key. DataFusion plans a multi-column or correlated
    /// `NOT IN` as a null-aware join whose value and correlation keys share
    /// `on`, and an `IN` whose value can be NULL as a null-aware mark join.
    /// Those decide NULL comparisons per row and stay on DataFusion. A native
    /// mark join matches by equality keys alone.
    fn reject_unsupported_subquery(
        self,
        null_aware: bool,
        key_count: usize,
        filter: Option<&JoinFilter>,
    ) -> Result<(), LoweringFailure> {
        let condition = || filter.map(|filter| RenderedSql::of(filter.expression()).map(truncate_sql));
        let blocker = if self.kind == CanonicalJoinKind::LeftMark {
            let defect = if null_aware {
                Some(SubqueryValueDefect::NullableIn)
            } else if let Some(condition) = condition() {
                Some(SubqueryValueDefect::Condition(condition))
            } else {
                (key_count == 0).then_some(SubqueryValueDefect::Uncorrelated)
            };
            defect.map(PlanBlocker::SubqueryValue)
        } else if null_aware && key_count != 1 {
            Some(PlanBlocker::NotIn(NotInDefect::SeveralKeys(key_count)))
        } else if null_aware {
            condition().map(|condition| PlanBlocker::NotIn(NotInDefect::Condition(condition)))
        } else {
            None
        };
        match blocker {
            Some(blocker) => Err(LoweringRejection::blocked_by(CapabilityReason::UnsupportedOperator, blocker).into()),
            None => Ok(()),
        }
    }

    /// The native join type with its type-specific state. A mark join always
    /// names its mark column in the lowered output.
    fn native_join_type(self, null_aware: bool, mark_column: Option<&str>) -> Result<NativeJoinType, LoweringFailure> {
        Ok(match self.kind {
            CanonicalJoinKind::Inner => NativeJoinType::Inner,
            CanonicalJoinKind::Left => NativeJoinType::Left,
            CanonicalJoinKind::Full => NativeJoinType::Full,
            CanonicalJoinKind::LeftSemi => NativeJoinType::LeftSemi,
            CanonicalJoinKind::LeftAnti => NativeJoinType::LeftAnti { null_aware },
            CanonicalJoinKind::Cross => NativeJoinType::Cross,
            CanonicalJoinKind::LeftMark => {
                let mark_column = mark_column.ok_or_else(|| {
                    LoweringFailure::Invalid(QueryError::new(
                        QueryErrorCode::InvalidPlan,
                        "algeon_datafusion.native_lowering.join",
                        "a lowered left mark join has no mark column in its output",
                    ))
                })?;
                NativeJoinType::LeftMark { mark_column: mark_column.to_string() }
            },
        })
    }

    const fn build_side(self) -> NativeJoinSide {
        // Use right-build orientation whenever join semantics allow it so
        // left-deep joined streams can remain on the probe side.
        match self.kind {
            CanonicalJoinKind::Left
            | CanonicalJoinKind::LeftSemi
            | CanonicalJoinKind::LeftAnti
            | CanonicalJoinKind::LeftMark
            | CanonicalJoinKind::Inner => NativeJoinSide::Right,
            CanonicalJoinKind::Full | CanonicalJoinKind::Cross => NativeJoinSide::Left,
        }
    }
}

fn add_join_residual_materializations(
    builder: &mut NativeQueryPlanBuilder,
    input: LoweredNativeInput,
    materializations: &[JoinResidualMaterialization],
) -> Result<LoweredNativeInput, LoweringFailure> {
    // Residual subexpressions that the contract moves before the join are
    // appended as synthetic projection columns on the original DataFusion
    // side. Canonical input ordering happens after this step.
    if materializations.is_empty() {
        return Ok(input);
    }

    let mut expressions =
        input.schema.fields().iter().map(|field| NativeExpr::column(field.name())).collect::<Vec<_>>();
    let mut fields = input.schema.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
    let mut bindings = input.bindings;
    for materialization in materializations {
        expressions.push(materialization.expr.clone());
        fields.push(materialization.field.clone());
        bindings.push(super::FieldBinding {
            frontend_index: usize::MAX - bindings.len(),
            frontend_name: materialization.alias.clone(),
            native_name: materialization.alias.clone(),
        });
    }
    let schema = Arc::new(Schema::new(fields));
    let node = builder.add_projection(input.node, projection_outputs(expressions, &schema)?)?;
    Ok(LoweredNativeInput::with_bindings(node, schema, bindings))
}

fn add_join_residual_materializations_by_side(
    builder: &mut NativeQueryPlanBuilder,
    left: LoweredNativeInput,
    right: LoweredNativeInput,
    residual: &LoweredJoinResidual,
) -> Result<(LoweredNativeInput, LoweredNativeInput), LoweringFailure> {
    Ok((
        add_join_residual_materializations(builder, left, residual.materializations.side(DataFusionJoinSide::Left)?)?,
        add_join_residual_materializations(builder, right, residual.materializations.side(DataFusionJoinSide::Right)?)?,
    ))
}

#[derive(Debug, Clone, Copy)]
enum JoinKeySide {
    Left,
    Right,
}

struct PreparedJoinKeyExpr {
    column_index: Option<usize>,
    synthetic_alias: Option<String>,
}

struct JoinKeyMaterialization {
    expr: Arc<dyn PhysicalExpr>,
    alias: String,
    field: Field,
}

struct PreparedJoinKeys {
    keys: Vec<(PreparedJoinKeyExpr, PreparedJoinKeyExpr)>,
    left_materializations: Vec<JoinKeyMaterialization>,
    right_materializations: Vec<JoinKeyMaterialization>,
}

fn prepare_join_key_expr(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
    side: JoinKeySide,
    key_index: usize,
    required: &mut BTreeSet<usize>,
    materializations: &mut Vec<JoinKeyMaterialization>,
) -> Result<PreparedJoinKeyExpr, LoweringFailure> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        let field = input_schema.fields().get(column.index()).ok_or(CapabilityReason::UnsupportedExpression)?;
        if is_supported_list_carry_type(field.data_type()) {
            return Err(ExpressionRejection::unsupported_value_type(expr, field.data_type().clone()).into());
        }
        required.insert(column.index());
        return Ok(PreparedJoinKeyExpr { column_index: Some(column.index()), synthetic_alias: None });
    }

    collect_required_field_indices(expr, input_schema, required)?;
    let alias = unique_synthetic_join_key_alias(side, key_index, input_schema, materializations);
    let field = physical_expr_field(expr, input_schema, alias.as_str())?;
    if is_supported_list_carry_type(field.data_type()) {
        return Err(ExpressionRejection::unsupported_value_type(expr, field.data_type().clone()).into());
    }
    materializations.push(JoinKeyMaterialization { expr: Arc::clone(expr), alias: alias.clone(), field });
    Ok(PreparedJoinKeyExpr { column_index: None, synthetic_alias: Some(alias) })
}

fn prepare_join_keys(
    join: &NormalizedNativeHashJoin<'_>,
    left_required: &mut BTreeSet<usize>,
    right_required: &mut BTreeSet<usize>,
    left_predicate_required: &mut BTreeSet<usize>,
    right_predicate_required: &mut BTreeSet<usize>,
) -> Result<PreparedJoinKeys, LoweringFailure> {
    let left_schema = join.join.left().schema();
    let right_schema = join.join.right().schema();
    let mut left_materializations = Vec::new();
    let mut right_materializations = Vec::new();
    let mut keys = Vec::with_capacity(join.join.on().len());
    for (key_index, (left, right)) in join.join.on().iter().enumerate() {
        let left = prepare_join_key_expr(
            left,
            &left_schema,
            JoinKeySide::Left,
            key_index,
            left_required,
            &mut left_materializations,
        )?;
        left_predicate_required.extend(left_required.iter().copied());
        let right = prepare_join_key_expr(
            right,
            &right_schema,
            JoinKeySide::Right,
            key_index,
            right_required,
            &mut right_materializations,
        )?;
        right_predicate_required.extend(right_required.iter().copied());
        keys.push((left, right));
    }
    Ok(PreparedJoinKeys { keys, left_materializations, right_materializations })
}

fn add_join_key_materializations(
    builder: &mut NativeQueryPlanBuilder,
    input: LoweredNativeInput,
    input_schema: &SchemaRef,
    materializations: &[JoinKeyMaterialization],
) -> Result<LoweredNativeInput, LoweringFailure> {
    if materializations.is_empty() {
        return Ok(input);
    }

    let mut expressions =
        input.schema.fields().iter().map(|field| NativeExpr::column(field.name())).collect::<Vec<_>>();
    let mut fields = input.schema.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
    let mut bindings = input.bindings;
    for materialization in materializations {
        let expr = lower_physical_expr_with_bindings(&materialization.expr, input_schema, Some(&bindings))?;
        expressions.push(expr.alias(materialization.alias.as_str()));
        fields.push(materialization.field.clone());
        bindings.push(super::FieldBinding {
            frontend_index: usize::MAX - bindings.len(),
            frontend_name: materialization.alias.clone(),
            native_name: materialization.alias.clone(),
        });
    }
    let schema = Arc::new(Schema::new(fields));
    let node = builder.add_projection(input.node, projection_outputs(expressions, &schema)?)?;
    Ok(LoweredNativeInput::with_bindings(node, schema, bindings))
}

fn unique_synthetic_join_key_alias(
    side: JoinKeySide,
    key_index: usize,
    input_schema: &SchemaRef,
    materializations: &[JoinKeyMaterialization],
) -> String {
    let side = match side {
        JoinKeySide::Left => "left",
        JoinKeySide::Right => "right",
    };
    for attempt in 0.. {
        let alias = format!("__algeon_native_join_key_{side}_{key_index}_{attempt}");
        if input_schema.field_with_name(alias.as_str()).is_err()
            && materializations.iter().all(|materialization| materialization.alias != alias)
        {
            return alias;
        }
    }
    unreachable!("unbounded synthetic join key alias search must find a free name")
}

fn lowered_join_key_ref<'a>(
    key: &'a PreparedJoinKeyExpr,
    input: &'a LoweredNativeInput,
) -> Result<(&'a str, &'a str), LoweringFailure> {
    if let Some(alias) = key.synthetic_alias.as_deref() {
        return Ok((alias, alias));
    }
    let column_index = key.column_index.ok_or(CapabilityReason::UnsupportedExpression)?;
    let binding = input.binding_for_frontend_index(column_index)?;
    Ok((binding.native_name.as_str(), binding.frontend_name.as_str()))
}

fn lower_prepared_join_keys(
    prepared: &[(PreparedJoinKeyExpr, PreparedJoinKeyExpr)],
    left: &LoweredNativeInput,
    right: &LoweredNativeInput,
    canonical: CanonicalJoin,
) -> Result<Vec<NativeJoinKey>, LoweringFailure> {
    prepared
        .iter()
        .map(|(left_key, right_key)| {
            let (left_native, left_frontend) = lowered_join_key_ref(left_key, left)?;
            let (right_native, right_frontend) = lowered_join_key_ref(right_key, right)?;
            if canonical.swap_inputs {
                Ok(NativeJoinKey::new(
                    NativeColumnRef::input(0, right_native, right_frontend),
                    NativeColumnRef::input(1, left_native, left_frontend),
                ))
            } else {
                Ok(NativeJoinKey::new(
                    NativeColumnRef::input(0, left_native, left_frontend),
                    NativeColumnRef::input(1, right_native, right_frontend),
                ))
            }
        })
        .collect()
}

fn extend_required_fields_from_join_outputs(
    output_requests: &JoinOutputRequests,
    left_required: &mut BTreeSet<usize>,
    right_required: &mut BTreeSet<usize>,
    left_predicate_required: &mut BTreeSet<usize>,
    right_predicate_required: &mut BTreeSet<usize>,
) {
    for output in &output_requests.outputs {
        match output.datafusion_side {
            DataFusionJoinSide::Left => {
                left_required.insert(output.input_index);
                if output.predicate_required {
                    left_predicate_required.insert(output.input_index);
                }
            },
            DataFusionJoinSide::Right => {
                right_required.insert(output.input_index);
                if output.predicate_required {
                    right_predicate_required.insert(output.input_index);
                }
            },
            DataFusionJoinSide::None => {},
        }
    }
}

fn extend_required_fields_from_residual(
    residual: Option<&LoweredJoinResidual>,
    left_required: &mut BTreeSet<usize>,
    right_required: &mut BTreeSet<usize>,
) {
    if let Some(residual) = residual {
        left_required.extend(residual.left_required.iter().copied());
        right_required.extend(residual.right_required.iter().copied());
    }
}

pub(super) fn lower_hash_join_input(
    join: &NormalizedNativeHashJoin<'_>,
    builder: &mut NativeQueryPlanBuilder,
    required_output_fields: &RequiredFields,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<LoweredNativeInput, LoweringFailure> {
    // Lowering canonicalizes the join type, derives the DataFusion-output-preserving
    // projection, collects key and residual requirements, lowers both children, adds
    // key and residual materializations, then orders the inputs for the native spec.
    let canonical = canonical_join(join.join.join_type())?;
    let output_requests = hash_join_output_requests(join, required_output_fields)?;
    canonical.reject_unsupported_subquery(join.join.null_aware, join.join.on().len(), join.join.filter())?;
    let join_type = canonical.native_join_type(join.join.null_aware, output_requests.mark_column_name.as_deref())?;
    let build_side = native_join_build_side(canonical, join.join.on().len(), join.join.filter().is_some());
    let residual = join
        .join
        .filter()
        .map(|filter| {
            let left_schema = join.join.left().schema();
            let right_schema = join.join.right().schema();
            let contract = validate_join_residual(filter, &left_schema, &right_schema, Some((&join_type, build_side)))?;
            lower_join_filter(&contract, canonical, None)
        })
        .transpose()?;
    let mut left_required = BTreeSet::<usize>::new();
    let mut right_required = BTreeSet::<usize>::new();
    let mut left_predicate_required = BTreeSet::<usize>::new();
    let mut right_predicate_required = BTreeSet::<usize>::new();
    let prepared_keys = prepare_join_keys(
        join,
        &mut left_required,
        &mut right_required,
        &mut left_predicate_required,
        &mut right_predicate_required,
    )?;
    extend_required_fields_from_join_outputs(
        &output_requests,
        &mut left_required,
        &mut right_required,
        &mut left_predicate_required,
        &mut right_predicate_required,
    );
    extend_required_fields_from_residual(residual.as_ref(), &mut left_required, &mut right_required);
    extend_required_fields_from_residual(
        residual.as_ref(),
        &mut left_predicate_required,
        &mut right_predicate_required,
    );
    let left = lower_native_input(
        &join.left,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(left_required, left_predicate_required)),
        source_reads,
    )?;
    let right = lower_native_input(
        &join.right,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(right_required, right_predicate_required)),
        source_reads,
    )?;
    let residual = if join.join.filter().is_some() {
        join.join
            .filter()
            .map(|filter| {
                let left_schema = join.join.left().schema();
                let right_schema = join.join.right().schema();
                let contract =
                    validate_join_residual(filter, &left_schema, &right_schema, Some((&join_type, build_side)))?;
                lower_join_filter(
                    &contract,
                    canonical,
                    Some(super::join_residual::JoinResidualInputBindings { left: &left, right: &right }),
                )
            })
            .transpose()?
    } else {
        residual
    };
    let output_columns = output_requests.lower(&left, &right, canonical)?;
    let left =
        add_join_key_materializations(builder, left, &join.join.left().schema(), &prepared_keys.left_materializations)?;
    let right = add_join_key_materializations(
        builder,
        right,
        &join.join.right().schema(),
        &prepared_keys.right_materializations,
    )?;
    let (left, right) = if let Some(residual) = &residual {
        add_join_residual_materializations_by_side(builder, left, right, residual)?
    } else {
        (left, right)
    };
    let keys = lower_prepared_join_keys(&prepared_keys.keys, &left, &right, canonical)?;
    let inferred_lookup_side = unique_lookup_bounded_side(builder, join, canonical, &left, &right, &keys);
    let (native_left, mut native_right) = canonical.order_inputs(left, right);
    let without_nan = keys_that_match_no_nan(join.join, &keys);
    let mut key_condition = None;
    if canonical.kind == CanonicalJoinKind::Full {
        // This join returns the right rows that match nothing, so they stay.
        key_condition = conjunction(without_nan.into_iter().map(|key| {
            NativeExpr::is_not_distinct_from(
                NativeExpr::Column(key.left.clone()),
                NativeExpr::Column(key.right.clone()),
            )
        }));
    } else if let Some(predicate) = conjunction(without_nan.into_iter().map(|key| {
        // The other joins only look the right rows up, so one that can match
        // nothing is dropped. This is false for `NaN` alone.
        let value = NativeExpr::column(key.right.name());
        NativeExpr::is_not_distinct_from(value.clone(), value)
    })) {
        native_right.node = builder.add_filter(native_right.node, predicate)?;
    }
    let datafusion_order_preserved_side = datafusion_hash_join_order_preserved_side(join, build_side);
    let mut spec = NativeJoinSpec::new(join_type, keys)
        .with_output_projection(output_columns.projection)
        .with_null_equality(lower_join_null_equality(join.join.null_equality()))
        .with_build_side(build_side)
        .with_datafusion_order_preserved_side(datafusion_order_preserved_side);
    if let Some(statistics) = datafusion_join_advisory_output_statistics(join.join) {
        spec = spec.with_advisory_output_statistics(statistics);
    }
    if let Some(predicate) =
        conjunction(key_condition.into_iter().chain(residual.and_then(|residual| residual.predicate)))
    {
        spec = spec.with_residual_predicate(predicate);
    }
    if matches!(canonical.kind, CanonicalJoinKind::Inner | CanonicalJoinKind::Left)
        && let Some(bounded_side) = inferred_lookup_side
    {
        spec = spec.with_at_most_one_match_per_bounded_row(bounded_side);
    }
    let node = builder.add_join(native_left.node, native_right.node, spec, Arc::clone(&output_columns.schema))?;
    let output = native_join_output(
        builder,
        node,
        output_columns.schema,
        output_columns.bindings,
        output_columns.mark_output_index,
    )?;
    if let Some(fetch) = join.fetch {
        let node = builder.add_limit(output.node, fetch)?;
        Ok(LoweredNativeInput::with_bindings(node, output.schema, output.bindings))
    } else {
        Ok(output)
    }
}

/// The floating-point keys of `join` that DataFusion made from an
/// `IS NOT DISTINCT FROM`, as it does when the join has no other equality.
///
/// A hash key treats every `NaN` as equal to every `NaN`, and the comparison
/// treats it as distinct from every value. Such a key must not match a `NaN`,
/// so that the join has the same rows as when DataFusion keeps the comparison
/// a condition.
fn keys_that_match_no_nan<'k>(join: &HashJoinExec, keys: &'k [NativeJoinKey]) -> Vec<&'k NativeJoinKey> {
    if join.null_equality() != NullEquality::NullEqualsNull || compares_whole_rows(join) {
        return Vec::new();
    }
    let schema = join.left().schema();
    let is_floating =
        |key: &Arc<dyn PhysicalExpr>| key.data_type(&schema).is_ok_and(|data_type| data_type.is_floating());
    join.on().iter().zip(keys).filter(|((left, _), _)| is_floating(left)).map(|(_, key)| key).collect()
}

fn conjunction(conditions: impl IntoIterator<Item = NativeExpr>) -> Option<NativeExpr> {
    conditions.into_iter().reduce(|left, right| NativeExpr::binary(left, NativeBinaryOp::And, right))
}

/// Whether `join` is a semi or anti join whose keys are all the columns of both
/// inputs, the plan of `INTERSECT` and `EXCEPT`. These treat every `NaN` as
/// equal, as `GROUP BY` does. An `EXISTS` that compares every column has the
/// same plan.
fn compares_whole_rows(join: &HashJoinExec) -> bool {
    let covers = |keys: BTreeSet<Option<usize>>, input: &dyn ExecutionPlan| {
        (0..input.schema().fields().len()).all(|index| keys.contains(&Some(index)))
    };
    let index = |key: &Arc<dyn PhysicalExpr>| key.downcast_ref::<Column>().map(Column::index);
    matches!(join.join_type(), JoinType::LeftSemi | JoinType::RightSemi | JoinType::LeftAnti | JoinType::RightAnti)
        && join.filter().is_none()
        && covers(join.on().iter().map(|(left, _)| index(left)).collect(), join.left().as_ref())
        && covers(join.on().iter().map(|(_, right)| index(right)).collect(), join.right().as_ref())
}

fn unique_lookup_bounded_side(
    builder: &NativeQueryPlanBuilder,
    join: &NormalizedNativeHashJoin<'_>,
    canonical: CanonicalJoin,
    left: &LoweredNativeInput,
    right: &LoweredNativeInput,
    keys: &[NativeJoinKey],
) -> Option<NativeJoinSide> {
    if join.join.filter().is_some() || join.join.on().is_empty() {
        return None;
    }
    let left_keys = keys.iter().map(|key| key.left.name().to_owned()).collect::<BTreeSet<_>>();
    let right_keys = keys.iter().map(|key| key.right.name().to_owned()).collect::<BTreeSet<_>>();
    if left_keys.len() != keys.len() || right_keys.len() != keys.len() {
        return None;
    }

    let left_unique = builder.output_is_unique_on(left.node, &left_keys);
    let right_unique = builder.output_is_unique_on(right.node, &right_keys);
    let bounded_datafusion_side = match join.join.join_type() {
        JoinType::Inner if right_unique => DataFusionJoinSide::Left,
        JoinType::Inner if left_unique => DataFusionJoinSide::Right,
        JoinType::Left if right_unique => DataFusionJoinSide::Left,
        JoinType::Right if left_unique => DataFusionJoinSide::Right,
        _ => return None,
    };
    canonical.native_side_for_datafusion_side(bounded_datafusion_side).ok()
}

pub(super) fn lower_nested_loop_join_input(
    join: &NormalizedNativeNestedLoopJoin<'_>,
    builder: &mut NativeQueryPlanBuilder,
    required_output_fields: &RequiredFields,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<LoweredNativeInput, LoweringFailure> {
    // Nested-loop lowering shares the residual/materialization path with hash
    // joins, but has no equality keys. Cross joins are represented as keyless
    // native joins without residual predicates.
    let canonical = nested_loop_join_canonical(join, required_output_fields)?;
    canonical.reject_unsupported_subquery(false, 0, join.join.filter())?;
    let residual = nested_loop_join_residual(join.join, canonical)?;
    let output_requests = nested_loop_join_output_requests(join, required_output_fields)?;
    let mut left_required = BTreeSet::<usize>::new();
    let mut right_required = BTreeSet::<usize>::new();
    extend_required_fields_from_residual(residual.as_ref(), &mut left_required, &mut right_required);
    let mut left_predicate_required = BTreeSet::<usize>::new();
    let mut right_predicate_required = BTreeSet::<usize>::new();
    extend_required_fields_from_join_outputs(
        &output_requests,
        &mut left_required,
        &mut right_required,
        &mut left_predicate_required,
        &mut right_predicate_required,
    );
    extend_required_fields_from_residual(
        residual.as_ref(),
        &mut left_predicate_required,
        &mut right_predicate_required,
    );
    let left = lower_native_input(
        &join.left,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(left_required, left_predicate_required)),
        source_reads,
    )?;
    let right = lower_native_input(
        &join.right,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(right_required, right_predicate_required)),
        source_reads,
    )?;
    let residual = match join.join.filter() {
        Some(filter) => {
            let left_schema = join.join.left().schema();
            let right_schema = join.join.right().schema();
            let contract = validate_join_residual(filter, &left_schema, &right_schema, None)?;
            Some(lower_join_filter(
                &contract,
                canonical,
                Some(super::join_residual::JoinResidualInputBindings { left: &left, right: &right }),
            )?)
        },
        None => residual,
    };
    let output_columns = output_requests.lower(&left, &right, canonical)?;
    let (left, right) = if let Some(residual) = &residual {
        add_join_residual_materializations_by_side(builder, left, right, residual)?
    } else {
        (left, right)
    };
    let (native_left, native_right) = canonical.order_inputs(left, right);
    let has_residual = residual.as_ref().is_some_and(|residual| residual.predicate.is_some());
    let build_side = native_join_build_side(canonical, 0, has_residual);
    let join_type = canonical.native_join_type(false, output_columns.mark_column_name.as_deref())?;
    let mut spec = NativeJoinSpec::new(join_type, Vec::new())
        .with_output_projection(output_columns.projection)
        .with_build_side(build_side);
    if let Some(statistics) = datafusion_join_advisory_output_statistics(join.join) {
        spec = spec.with_advisory_output_statistics(statistics);
    }
    if let Some(predicate) = residual.and_then(|residual| residual.predicate) {
        spec = spec.with_residual_predicate(predicate);
    }
    let node = builder.add_join(native_left.node, native_right.node, spec, Arc::clone(&output_columns.schema))?;
    native_join_output(builder, node, output_columns.schema, output_columns.bindings, output_columns.mark_output_index)
}

pub(super) fn lower_cross_join_input(
    join: &NormalizedNativeCrossJoin<'_>,
    builder: &mut NativeQueryPlanBuilder,
    required_output_fields: &RequiredFields,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<LoweredNativeInput, LoweringFailure> {
    let canonical = CanonicalJoin::new(CanonicalJoinKind::Cross, false);
    let output_requests = cross_join_output_requests(join, required_output_fields)?;
    let mut left_required = BTreeSet::<usize>::new();
    let mut right_required = BTreeSet::<usize>::new();
    let mut left_predicate_required = BTreeSet::<usize>::new();
    let mut right_predicate_required = BTreeSet::<usize>::new();
    extend_required_fields_from_join_outputs(
        &output_requests,
        &mut left_required,
        &mut right_required,
        &mut left_predicate_required,
        &mut right_predicate_required,
    );
    let left = lower_native_input(
        &join.left,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(left_required, left_predicate_required)),
        source_reads,
    )?;
    let right = lower_native_input(
        &join.right,
        builder,
        &Demand::fields(RequiredFields::only_with_predicates(right_required, right_predicate_required)),
        source_reads,
    )?;
    let output_columns = output_requests.lower(&left, &right, canonical)?;
    let mut spec = NativeJoinSpec::new(NativeJoinType::Cross, Vec::new())
        .with_output_projection(output_columns.projection)
        .with_build_side(NativeJoinSide::Left);
    if let Some(statistics) = datafusion_join_advisory_output_statistics(join.join) {
        spec = spec.with_advisory_output_statistics(statistics);
    }
    let node = builder.add_join(left.node, right.node, spec, Arc::clone(&output_columns.schema))?;
    Ok(LoweredNativeInput::with_bindings(node, output_columns.schema, output_columns.bindings))
}

/// Lowers DataFusion's own whole-output statistics for a join into the
/// backend-neutral advisory signal.
///
/// DataFusion's join estimate is inexact by construction (NDV from min/max
/// ranges, no skew or correlation model) and can be absent when a child scan
/// carries no statistics. Both cases map faithfully; an error while computing
/// statistics is the same as no estimate because the signal is advisory and
/// must never gate lowering.
fn datafusion_join_advisory_output_statistics(join: &dyn ExecutionPlan) -> Option<AdvisoryOutputStatistics> {
    super::advisory::output_statistics(join).filter(|statistics| !statistics.is_absent())
}

fn native_join_build_side(canonical: CanonicalJoin, key_count: usize, has_residual: bool) -> NativeJoinSide {
    // Keyless semi/anti joins with residuals need the preserved side as the
    // build side so the native executor can evaluate the condition without
    // emitting build-side rows.
    if key_count == 0
        && has_residual
        && matches!(
            canonical.kind,
            CanonicalJoinKind::LeftSemi | CanonicalJoinKind::LeftAnti | CanonicalJoinKind::LeftMark
        )
    {
        NativeJoinSide::Left
    } else {
        canonical.build_side()
    }
}

fn datafusion_hash_join_order_preserved_side(
    join: &NormalizedNativeHashJoin<'_>,
    build_side: NativeJoinSide,
) -> NativeJoinSide {
    match join.join.partition_mode() {
        PartitionMode::CollectLeft => opposite_native_side(build_side),
        PartitionMode::Partitioned | PartitionMode::Auto => NativeJoinSide::Right,
    }
}

const fn opposite_native_side(side: NativeJoinSide) -> NativeJoinSide {
    match side {
        NativeJoinSide::Left => NativeJoinSide::Right,
        NativeJoinSide::Right => NativeJoinSide::Left,
    }
}

fn nested_loop_join_canonical(
    join: &NormalizedNativeNestedLoopJoin<'_>,
    required_output_fields: &RequiredFields,
) -> Result<CanonicalJoin, LoweringFailure> {
    // Predicate-free inner nested-loop joins are native cross joins.
    // Predicate-free left/right joins are also native cross joins when the null-supplying
    // input is provably a scalar aggregate subtree. A scalar aggregate emits exactly one row,
    // which leaves no unmatched side to null-extend. Predicate inner joins may swap when
    // only DataFusion-right columns are required. The swap keeps the output compact and
    // preserves the DataFusion schema.
    if join.join.filter().is_none() && matches!(join.join.join_type(), JoinType::Inner) {
        return Ok(CanonicalJoin::new(CanonicalJoinKind::Cross, false));
    }
    if join.join.filter().is_none()
        && matches!(join.join.join_type(), JoinType::Left)
        && normalized_input_is_scalar_single_row(&join.right)
    {
        return Ok(CanonicalJoin::new(CanonicalJoinKind::Cross, false));
    }
    if join.join.filter().is_none()
        && matches!(join.join.join_type(), JoinType::Right)
        && normalized_input_is_scalar_single_row(&join.left)
    {
        return Ok(CanonicalJoin::new(CanonicalJoinKind::Cross, false));
    }
    let canonical = canonical_join(join.join.join_type())?;
    if matches!(join.join.join_type(), JoinType::Inner)
        && nested_loop_join_required_outputs_are_right_only(join, required_output_fields)?
    {
        Ok(CanonicalJoin::new(CanonicalJoinKind::Inner, true))
    } else {
        Ok(canonical)
    }
}

fn nested_loop_join_residual(
    join: &NestedLoopJoinExec,
    canonical: CanonicalJoin,
) -> Result<Option<LoweredJoinResidual>, LoweringFailure> {
    // Non-inner nested-loop joins require a residual predicate unless the
    // canonicalizer has proven that the predicate-free join is a cross join.
    if let Some(filter) = join.filter() {
        let left_schema = join.left().schema();
        let right_schema = join.right().schema();
        let contract = validate_join_residual(filter, &left_schema, &right_schema, None)?;
        let residual = lower_join_filter(&contract, canonical, None)?;
        return Ok(Some(residual));
    }
    if matches!(join.join_type(), JoinType::Inner)
        || matches!(canonical.kind, CanonicalJoinKind::Cross | CanonicalJoinKind::Left | CanonicalJoinKind::Full)
    {
        return Ok(None);
    }
    Err(CapabilityReason::UnsupportedOperator.into())
}

fn normalized_input_is_scalar_single_row(input: &NormalizedNativeInput<'_>) -> bool {
    match input {
        NormalizedNativeInput::Projection(projection) => normalized_input_is_scalar_single_row(&projection.input),
        NormalizedNativeInput::Limit(limit) => {
            limit.spec.skip == 0 && limit.spec.fetch != Some(0) && normalized_input_is_scalar_single_row(&limit.input)
        },
        NormalizedNativeInput::Aggregate(aggregate) => aggregate.aggregate.group_expr().expr().is_empty(),
        NormalizedNativeInput::GpuResidentSource(_) => false,
        NormalizedNativeInput::LiteralSource(source) => {
            matches!(
                source,
                NormalizedNativeLiteralSource::PlaceholderRow(_) | NormalizedNativeLiteralSource::ListLiteralRow(_)
            )
        },
        NormalizedNativeInput::Source(_)
        | NormalizedNativeInput::Filter(_)
        | NormalizedNativeInput::Sort(_)
        | NormalizedNativeInput::Window(_)
        | NormalizedNativeInput::HashJoin(_)
        | NormalizedNativeInput::CrossJoin(_)
        | NormalizedNativeInput::NestedLoopJoin(_)
        | NormalizedNativeInput::Union(_)
        | NormalizedNativeInput::Unnest(_) => false,
    }
}

fn nested_loop_join_required_outputs_are_right_only(
    join: &NormalizedNativeNestedLoopJoin<'_>,
    required_output_fields: &RequiredFields,
) -> Result<bool, LoweringFailure> {
    let mut saw_output = false;
    for output_index in required_output_fields.requested_indices(join.join.schema().fields().len())? {
        saw_output = true;
        let join_schema_index = match join.join.projection().as_deref() {
            Some(projection) => *projection.get(output_index).ok_or(CapabilityReason::UnsupportedExpression)?,
            None => output_index,
        };
        let (datafusion_side, _) = datafusion_join_output_side(
            join.join.join_type(),
            join_schema_index,
            &join.join.left().schema(),
            &join.join.right().schema(),
        )?;
        if datafusion_side != DataFusionJoinSide::Right {
            return Ok(false);
        }
    }
    Ok(saw_output)
}

fn canonical_join(join_type: &JoinType) -> Result<CanonicalJoin, LoweringFailure> {
    // Native join variants are left-oriented for right/semi/anti cases. Right
    // joins become left joins with swapped inputs, and right semi/anti become
    // left semi/anti with swapped inputs.
    match join_type {
        JoinType::Inner => Ok(CanonicalJoin::new(CanonicalJoinKind::Inner, false)),
        JoinType::Left => Ok(CanonicalJoin::new(CanonicalJoinKind::Left, false)),
        JoinType::Right => Ok(CanonicalJoin::new(CanonicalJoinKind::Left, true)),
        JoinType::Full => Ok(CanonicalJoin::new(CanonicalJoinKind::Full, false)),
        JoinType::LeftSemi => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftSemi, false)),
        JoinType::RightSemi => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftSemi, true)),
        JoinType::LeftAnti => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftAnti, false)),
        JoinType::RightAnti => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftAnti, true)),
        JoinType::LeftMark => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftMark, false)),
        JoinType::RightMark => Ok(CanonicalJoin::new(CanonicalJoinKind::LeftMark, true)),
    }
}

fn lower_join_null_equality(null_equality: NullEquality) -> NativeJoinNullEquality {
    match null_equality {
        NullEquality::NullEqualsNothing => NativeJoinNullEquality::NullsDoNotMatch,
        NullEquality::NullEqualsNull => NativeJoinNullEquality::NullsMatch,
    }
}
