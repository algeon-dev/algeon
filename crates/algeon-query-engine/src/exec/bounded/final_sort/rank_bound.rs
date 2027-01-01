//! Reduction of a sorted frame to the rows whose window rank can still pass a bound.
//!
//! The planner takes the bound from a filter above the window that reads the sort
//! (`SortStrategy::PartitionRankBound`). A row's rank among some of its partition's rows is at
//! most its rank among all of them, so a row beyond the bound in any subset is beyond it in
//! the whole input. Every row within the bound survives each reduction, and with it every row
//! that sorts before it. The window therefore computes the same rank for those rows, and a
//! rank above the bound for any other row that is left, which the filter drops. For
//! `row_number`, whose order among ties is undefined, the result is that of one valid order.
//!
//! The reduction ranks with `execute_window`, so it finds the same ties as the window does.
//! RANK and DENSE_RANK keep every row tied at the bound. Many ties, or about as many
//! partitions as rows, can therefore leave the input as large as it was, and the merge then
//! needs the memory of a full sort.

use std::{sync::Arc, time::Instant};

use arrow::datatypes::{Schema, SchemaRef};
use cudf::ops::{col, lit};
use query_planning::{
    naming::unique_name_with_suffix_from,
    plan::{WindowFunction, WindowNode, WindowSpec},
};
use query_runtime::runtime::ExecutionContext;

use super::{
    CandidateBound, CommittedPartial, ExecutionBudgetToken, ExecutionMetrics, FinalSortExecutor, GpuDataFrame,
    QueryError, QueryErrorCode, ResidentFrameStreamPayload, Result, cudf_query_error, observe_device_memory_bytes,
};
use crate::exec::operators::{attach_budget_token_failure_facts, execute_window};

/// Names the reduction in budget events and errors, and its cancellation check.
pub(super) const RANK_BOUND_OPERATION: &str = "query_engine.final_sort.rank_bound";

/// A rank limit on the rows of a sort, with the window that computes the rank.
pub(in crate::exec::bounded) struct RankBound {
    /// The query's window with the bounded function alone, writing `rank_column`.
    window: WindowNode,
    input_schema: SchemaRef,
    ranked_schema: SchemaRef,
    rank_column: String,
    max_rank: u64,
}

impl RankBound {
    /// The bound `max_rank` on function `function` of `window`, over rows of `input_schema`.
    /// Fails with `InvalidPlan` when that function is not a ranking function.
    pub(in crate::exec::bounded) fn new(
        window: &WindowNode,
        function: usize,
        max_rank: u64,
        input_schema: &SchemaRef,
    ) -> Result<Self> {
        let rank_column = unique_name_with_suffix_from("__algeon_native_rank_bound", 0, |candidate| {
            input_schema.field_with_name(candidate).is_ok()
        });
        let rank = match window.spec.functions.get(function) {
            Some(WindowFunction::Rank { .. }) => WindowFunction::rank(&rank_column),
            Some(WindowFunction::DenseRank { .. }) => WindowFunction::dense_rank(&rank_column),
            Some(WindowFunction::RowNumber { .. }) => WindowFunction::row_number(&rank_column),
            _ => {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    RANK_BOUND_OPERATION,
                    "a rank-bounded sort must name a ranking function of its window",
                )
                .with_fact("window_function_index", function));
            },
        };
        let mut fields = input_schema.fields().iter().cloned().collect::<Vec<_>>();
        fields.push(Arc::new(rank.output().clone()));
        let spec = WindowSpec::new(window.spec.partition_by.clone(), window.spec.order_by.clone(), vec![rank]);
        Ok(Self {
            window: WindowNode { input: window.input, spec },
            input_schema: Arc::clone(input_schema),
            ranked_schema: Arc::new(Schema::new(fields)),
            rank_column,
            max_rank,
        })
    }

    /// The rows of `sorted` whose rank among `sorted` is within the bound, in the same order.
    /// `sorted` must be in the order of the query's sort.
    pub(super) fn retain(
        &self,
        context: &ExecutionContext,
        sorted: GpuDataFrame,
        token: &ExecutionBudgetToken,
        metrics: &ExecutionMetrics,
    ) -> Result<GpuDataFrame> {
        let ranked = execute_window(context, &self.window, &self.input_schema, sorted, &self.ranked_schema, metrics)?
            .into_frame();
        let timer = Instant::now();
        let kept = token
            .run("dataframe::rank_bound_filter", |exec| {
                ranked
                    .on(exec)
                    .filter_expr(col(self.rank_column.as_str()).le(lit(self.max_rank)))?
                    .without_columns([self.rank_column.as_str()])
            })
            .map_err(|error| {
                attach_budget_token_failure_facts(
                    cudf_query_error(
                        RANK_BOUND_OPERATION,
                        "failed to keep the rows within the rank bound of a native final sort",
                        error,
                    ),
                    token,
                )
            })?;
        metrics.record_budgeted_execution(RANK_BOUND_OPERATION, kept.report());
        metrics.add_operator_time(timer.elapsed());
        Ok(GpuDataFrame::new(kept.into_value()))
    }
}

impl FinalSortExecutor<'_, '_, '_> {
    /// Sorts the pulled frames under `bound` and merges them into one sorted frame.
    ///
    /// Each frame becomes one candidate on the coordinator, and the candidates merge as in
    /// `hierarchical_topk_stream`, with the same retries. A stream with no frame gives a
    /// zero-row output, as a full sort of that input would. Also returns the number of rows
    /// pulled.
    pub(super) fn rank_bound_stream(
        &mut self,
        bound: &RankBound,
        inputs: &mut ResidentFrameStreamPayload,
    ) -> Result<(CommittedPartial, u64)> {
        const ATTEMPT: usize = 1;
        let candidate_bound = CandidateBound::Rank(bound);
        let mut input_rows = 0;
        let initial = self.serial_stream_candidates(inputs, candidate_bound, ATTEMPT).map(|(candidates, rows)| {
            input_rows = rows;
            candidates
        });
        let candidate = self.merge_stream_candidates(
            initial,
            inputs,
            candidate_bound,
            ATTEMPT,
            "query_engine.exec.bounded.rank_bound_merge_retry",
        )?;
        if let Some(candidate) = candidate {
            return Ok((candidate, input_rows));
        }
        let empty = self.execution.context().runtime()?.empty_dataframe_from_arrow_schema(&bound.input_schema);
        let empty = GpuDataFrame::new(empty.map_err(|error| {
            cudf_query_error(RANK_BOUND_OPERATION, "failed to build the zero-row output of a native final sort", error)
                .with_fact("node_id", self.node_id)
        })?);
        let bytes = observe_device_memory_bytes(&empty, self.execution.metrics())?;
        Ok((CommittedPartial::with_device_bytes(empty, bytes), input_rows))
    }
}
