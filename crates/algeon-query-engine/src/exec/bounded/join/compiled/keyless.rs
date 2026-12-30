//! Joins with a residual predicate and no equality keys (`KeylessConditional`).
//!
//! The planner sends inner joins, left joins that build their right side, full joins, and left semi
//! or anti joins that build their left side here. Both sides are resident `Prepared` frames and
//! nothing streams; the parent module concatenates a chunked probe input first.
//!
//! The cuDF primitive is the conditional join. The lowered residual is an AST expression evaluated
//! on left-right pairs, and no hash table exists. Inner, left, semi and anti joins run a
//! `conditional_*_join_size` pass that counts the output rows, then an `*_indices_with_output_size`
//! pass that must receive that count. A full join keeps the size-data object from
//! `conditional_full_join_size_data` and materializes the gather maps from it; its device size is
//! reported as `mixed_size_data_bytes`. The join metrics label the left side as build and the right
//! as probe for every join type here, because no side builds a table.

use std::time::Instant;

use cudf::ops::ast::AstExpression;

use super::{
    BoundedExecutionAttempt, BoundedJoinSideFrame, CompiledJoinIndices, CompiledJoinMaterializationRequest,
    CompiledKeylessWork, DataFrame, Exec, JoinNode, JoinSide, KeylessConditionalJoinKind, NodeId, ResidentGpuFrame,
    ResidualInput, Result, cudf_query_error, dataframe_predicate_join_options, join_index_error,
    lower_join_residual_predicate, materialize_compiled_indices_output, residual_input_columns,
};

/// Joins two resident sides under the lowered residual and gathers the output through the shared
/// index materializer, which takes ownership of both frames once the gather maps exist.
pub(super) fn execute_compiled_keyless_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    join_type: KeylessConditionalJoinKind,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
) -> Result<ResidentGpuFrame> {
    let residual_columns = residual_input_columns(node)?;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let inputs = [&left.frame, &right.frame].map(ResidualInput::Frame);
    let predicate = lower_join_residual_predicate(execution.context(), node, &residual_columns, inputs)?;
    let options = dataframe_predicate_join_options(&residual_columns);
    let timer = Instant::now();
    let (size_data_bytes, expected_output_rows, work) = if join_type == KeylessConditionalJoinKind::Full {
        let size_data = left
            .frame
            .on(overrides)
            .conditional_full_join_size_data(&right.frame, &predicate, options)
            .map_err(|error| join_index_error(error, node))?;
        let expected_output_rows = size_data.output_size() as u64;
        let size_data_bytes = size_data.device_allocated_size_bytes().map(|bytes| bytes as u64).map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.conditional_full_size_data_bytes",
                "failed to observe compiled conditional full join size-data memory",
                error,
            )
            .with_fact("join_type", &node.spec.join_type)
        })?;
        execution.metrics().record_mixed_join_size_data_bytes(size_data_bytes);
        (size_data_bytes, expected_output_rows, CompiledKeylessWork::Full { size_data: Box::new(size_data) })
    } else {
        let output_size = keyless_conditional_join_output_size(
            join_type,
            &left.frame,
            &right.frame,
            &predicate,
            options.clone(),
            overrides,
            node,
        )?;
        (0, output_size as u64, CompiledKeylessWork::Sized { output_size, options })
    };
    let indices = match work {
        CompiledKeylessWork::Full { size_data } => {
            let indices = (*size_data).materialize_indices(overrides);
            let indices = indices.map_err(|error| join_index_error(error, node))?;
            CompiledJoinIndices::Pair { left: indices.left().clone(), right: indices.right().clone() }
        },
        CompiledKeylessWork::Sized { output_size, options } => keyless_conditional_join_indices_with_output_size(
            join_type,
            &left.frame,
            &right.frame,
            &predicate,
            options,
            output_size,
            overrides,
            node,
        )?,
    };
    let gather_map_bytes = indices.device_allocated_size_bytes(node)?;
    materialize_compiled_indices_output(
        execution,
        node,
        CompiledJoinMaterializationRequest {
            node_id,
            execution_strategy: "bounded_keyless_conditional_join",
            key_count: 0,
            residual_predicate: true,
            build_side: JoinSide::Left,
            probe_side: JoinSide::Right,
            left,
            right,
            indices,
            mixed_size_data_bytes: size_data_bytes,
            filtered_probe_state_bytes: 0,
            expected_output_rows,
            gather_map_bytes,
            timer,
            one_shot_index_bytes: None,
        },
    )
}

/// Counts the rows the conditional join will produce. The result is the `output_size` argument of
/// `keyless_conditional_join_indices_with_output_size` for the same inputs, predicate and options.
/// Full joins never call it, because their size data is retained.
pub(super) fn keyless_conditional_join_output_size(
    join_type: KeylessConditionalJoinKind,
    left: &DataFrame,
    right: &DataFrame,
    predicate: &AstExpression,
    options: cudf::DataFramePredicateJoinOptions,
    overrides: Exec<'_>,
    node: &JoinNode,
) -> Result<usize> {
    let result = match join_type {
        KeylessConditionalJoinKind::Inner => left.on(overrides).conditional_inner_join_size(right, predicate, options),
        KeylessConditionalJoinKind::Left => left.on(overrides).conditional_left_join_size(right, predicate, options),
        KeylessConditionalJoinKind::Full => unreachable!("conditional full joins use retained size data"),
        KeylessConditionalJoinKind::LeftSemi => {
            left.on(overrides).conditional_left_semi_join_size(right, predicate, options)
        },
        KeylessConditionalJoinKind::LeftAnti => {
            left.on(overrides).conditional_left_anti_join_size(right, predicate, options)
        },
    };
    result.map_err(|error| join_index_error(error, node))
}

/// Produces the gather maps for a sized conditional join.
///
/// `output_size` must be the count `keyless_conditional_join_output_size` returned for the same
/// inputs. Semi and anti joins return left-row indices only (`CompiledJoinIndices::LeftOnly`);
/// inner and left joins return a left and a right gather map.
#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
pub(super) fn keyless_conditional_join_indices_with_output_size(
    join_type: KeylessConditionalJoinKind,
    left: &DataFrame,
    right: &DataFrame,
    predicate: &AstExpression,
    options: cudf::DataFramePredicateJoinOptions,
    output_size: usize,
    overrides: Exec<'_>,
    node: &JoinNode,
) -> Result<CompiledJoinIndices> {
    match join_type {
        KeylessConditionalJoinKind::Inner => {
            let indices = left
                .on(overrides)
                .conditional_inner_join_indices_with_output_size(right, predicate, options, output_size)
                .map_err(|error| join_index_error(error, node))?;
            Ok(CompiledJoinIndices::Pair { left: indices.left().clone(), right: indices.right().clone() })
        },
        KeylessConditionalJoinKind::Left => {
            let indices = left
                .on(overrides)
                .conditional_left_join_indices_with_output_size(right, predicate, options, output_size)
                .map_err(|error| join_index_error(error, node))?;
            Ok(CompiledJoinIndices::Pair { left: indices.left().clone(), right: indices.right().clone() })
        },
        KeylessConditionalJoinKind::Full => unreachable!("conditional full joins use retained size data"),
        KeylessConditionalJoinKind::LeftSemi => left
            .on(overrides)
            .conditional_left_semi_join_indices_with_output_size(right, predicate, options, output_size)
            .map(CompiledJoinIndices::LeftOnly)
            .map_err(|error| join_index_error(error, node)),
        KeylessConditionalJoinKind::LeftAnti => left
            .on(overrides)
            .conditional_left_anti_join_indices_with_output_size(right, predicate, options, output_size)
            .map(CompiledJoinIndices::LeftOnly)
            .map_err(|error| join_index_error(error, node)),
    }
}
