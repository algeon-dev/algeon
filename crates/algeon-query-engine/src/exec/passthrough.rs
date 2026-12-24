//! Input columns that the result of a GPU function repeats.

use cudf::{Series, TypeId};
use query_planning::{
    error::Result,
    plan::{NodeId, PassthroughColumns},
};
use query_runtime::{
    native_error::cudf_query_error,
    runtime::{ExecutionContext, resident::GpuDataFrame},
};

use super::dense_relation::{DenseRelationInputs, DenseRelationOperations, relation_input_for};

const ROLE: &str = "passthrough";

/// The columns of `part` in the row order of their relation.
pub(super) fn passthrough_series(
    ops: &DenseRelationOperations,
    inputs: DenseRelationInputs<'_>,
    node_id: NodeId,
    part: &PassthroughColumns,
) -> Result<Vec<(String, Series)>> {
    let relation = relation_input_for(ops, inputs, part.input, node_id, ROLE)?;
    part.columns
        .iter()
        .map(|column| {
            let series = relation.frame().series(column).map_err(|error| {
                cudf_query_error(ops.assemble, "failed to read a passthrough column", error)
                    .with_fact("node_id", node_id)
                    .with_fact("column", column)
            })?;
            Ok((column.clone(), series))
        })
        .collect()
}

/// Appends the columns of `parts` to `output`. The ordinal column of a part
/// must number the rows of its relation.
pub(super) fn append_passthrough_columns<'a>(
    context: &ExecutionContext,
    ops: &DenseRelationOperations,
    inputs: DenseRelationInputs<'_>,
    node_id: NodeId,
    parts: impl Iterator<Item = &'a PassthroughColumns>,
    mut output: GpuDataFrame,
) -> Result<GpuDataFrame> {
    let runtime = context.runtime()?;
    let execution = runtime.exec();
    for part in parts {
        context.check_cancellation(ops.assemble)?;
        let failed = |error| {
            cudf_query_error(ops.assemble, "failed to gather passthrough columns by their relation row", error)
                .with_fact("node_id", node_id)
                .with_fact("ordinal", part.ordinal)
        };
        let rows = output
            .frame()
            .series(part.ordinal)
            .and_then(|ordinal| ordinal.on(execution).astype(TypeId::Int32))
            .map_err(failed)?;
        let mut frame = output.frame().clone();
        for (name, series) in passthrough_series(ops, inputs, node_id, part)? {
            frame = series
                .on(execution)
                .gather(&rows)
                .and_then(|gathered| frame.with_column(&name, gathered))
                .map_err(failed)?;
        }
        output = GpuDataFrame::new(frame);
    }
    Ok(output)
}
