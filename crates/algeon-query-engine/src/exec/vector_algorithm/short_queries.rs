//! Completion of a search that found too few neighbors for some queries.
//!
//! An index search among part of the indexed rows can miss rows that lie far
//! from a query. Only the queries that it leaves short are searched again, and
//! their exact neighbors replace those of the first search.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use cudf::{
    DataFrame, Series, TypeId,
    ops::{col, lit},
};
use query_planning::error::Result;
use query_runtime::runtime::resident::{GpuDataFrame, GpuResultHandle};

use crate::exec::{ExecutionContext, cudf_query_error};

const OPERATION: &str = "query_engine.vector_algorithm.short_queries";
const QUERY_ORDINAL: &str = "query_ordinal";

/// The queries of a finished search that have too few neighbors.
pub struct ShortVectorQueries {
    /// The rows of these queries, in query order.
    pub queries: GpuResultHandle,
    /// The neighbors that the search found for all other queries.
    pub complete_neighbors: GpuResultHandle,
    /// Position of each row of `queries` among all queries.
    positions: Series,
}

impl ShortVectorQueries {
    /// Separates the queries for which `neighbors`, a kNN result over
    /// `queries`, has fewer than `promised` rows.
    pub fn select(
        context: &ExecutionContext,
        neighbors: &GpuResultHandle,
        queries: &GpuResultHandle,
        promised: u32,
    ) -> Result<Self> {
        let failed = |error| cudf_query_error(OPERATION, "failed to select queries with too few neighbors", error);
        let runtime = context.runtime()?;
        let execution = runtime.exec();
        let (found, query_rows) = (neighbors.read_on(context)?, queries.read_on(context)?);
        // Ranks count from one without a gap, so a query with enough neighbors
        // has exactly one row of the last promised rank.
        let select = || {
            let last = col("rank").eq(lit(promised)).eval_in(found.frame(), execution)?;
            let complete = found.frame().series(QUERY_ORDINAL)?.on(execution).filter(&last)?;
            let positions = runtime.sequence(0_u64, 1_u64, query_rows.num_rows())?;
            let is_short = positions.on(execution).isin(&complete)?.on(execution).logical_not()?;
            let is_complete = found.frame().series(QUERY_ORDINAL)?.on(execution).isin(&complete)?;
            Ok((
                query_rows.frame().on(execution).filter(&is_short)?,
                found.frame().on(execution).filter(&is_complete)?,
                positions.on(execution).filter(&is_short)?,
            ))
        };
        let (short, complete, positions): (DataFrame, DataFrame, Series) = select().map_err(failed)?;
        Ok(Self {
            queries: resident_result(context, short, queries.schema())?
                .with_producer_execution_identity(queries.producer_execution_identity()),
            complete_neighbors: resident_result(context, complete, neighbors.schema())?,
            positions,
        })
    }

    /// Numbers the queries of `neighbors`, a kNN result over
    /// [`Self::queries`], by their position among all queries.
    pub fn renumber(&self, context: &ExecutionContext, neighbors: &GpuResultHandle) -> Result<GpuResultHandle> {
        let runtime = context.runtime()?;
        let execution = runtime.exec();
        let relation = neighbors.read_on(context)?;
        let renumber = || {
            // The merge of dataset shards allocates its result in another scope,
            // and one frame cannot hold columns of both.
            let frame = relation.frame().copy_into_runtime(&runtime)?;
            let ordinals = frame.series(QUERY_ORDINAL)?.on(execution).astype(TypeId::Int32)?;
            let positions = self.positions.on(execution).gather(&ordinals)?;
            frame
                .with_column(QUERY_ORDINAL, positions)?
                .select(neighbors.schema().fields().iter().map(|field| field.name().as_str()))
        };
        let renumbered = renumber()
            .map_err(|error| cudf_query_error(OPERATION, "failed to number the queries of a repeated search", error))?;
        resident_result(context, renumbered, neighbors.schema())
    }
}

/// Binds a frame of this attempt as an input of its next plan, which requires
/// that the grant of the attempt retains the frame.
fn resident_result(context: &ExecutionContext, frame: DataFrame, schema: &SchemaRef) -> Result<GpuResultHandle> {
    let frame = GpuDataFrame::new(frame);
    let owner = context.retain_resident_output_owner(frame.device_allocated_size_bytes()?)?;
    GpuResultHandle::new_with_resident_owner(context, frame, Arc::clone(schema), owner)
}
