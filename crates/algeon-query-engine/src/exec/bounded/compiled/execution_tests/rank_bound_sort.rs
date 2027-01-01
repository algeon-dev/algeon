//! A sort that keeps only the rows whose window rank can pass a bound, over several input frames.

use std::{
    cmp::Ordering,
    thread::yield_now,
    time::{Duration, Instant},
};

use arrow::{
    array::{Float64Array, UInt64Array},
    compute::concat_batches,
};
use cudf::{DataFrame as CudfDataFrame, testing::run_named_cases};
use query_planning::plan::{SortNode, WindowNode};
use query_runtime::observability::{RuntimeObservationPayload, RuntimeOperatorStageKind, RuntimeOperatorStageState};

use super::*;
use crate::exec::{
    ExecutionMetrics,
    bounded::{
        BoundedExecutionAttempt, GpuDataFrame, RankBound, ResidentGpuFrame, compiled::ResidentFrameStreamPayload,
        execute_rank_bound_sort_from_stream_with_retry, observe_device_memory_bytes,
    },
    operators::execute_window,
};

/// Partition key and order key of one row.
type Row = (Option<i64>, Option<f64>);

fn window_input_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, true),
        Field::new("o", DataType::Float64, true),
        Field::new("id", DataType::Int64, false),
    ]))
}

/// One batch per frame, with a distinct `id` in every row.
fn frames(rows: &[&[Row]]) -> Vec<RecordBatch> {
    let mut next_id = 0;
    rows.iter()
        .map(|rows| {
            let ids = next_id..next_id + rows.len() as i64;
            next_id = ids.end;
            RecordBatch::try_new(
                window_input_schema(),
                vec![
                    Arc::new(rows.iter().map(|row| row.0).collect::<Int64Array>()),
                    Arc::new(rows.iter().map(|row| row.1).collect::<Float64Array>()),
                    Arc::new(ids.collect::<Int64Array>()),
                ],
            )
            .unwrap()
        })
        .collect()
}

fn upload(execution: &BoundedExecutionAttempt<'_>, batch: &RecordBatch) -> ResidentGpuFrame {
    let runtime = execution.context().runtime().unwrap();
    let frame = GpuDataFrame::new(CudfDataFrame::from_record_batch(&runtime, batch).unwrap());
    let bytes = observe_device_memory_bytes(&frame, execution.metrics()).unwrap();
    ResidentGpuFrame::with_device_bytes(frame, bytes)
}

fn window(partitioned: bool, order: &SortExpr, functions: Vec<WindowFunction>) -> WindowNode {
    let partition_by = if partitioned { vec![Expr::column("p")] } else { Vec::new() };
    WindowNode {
        input: NodeId::from_index_for_test(1),
        spec: WindowSpec::new(partition_by, vec![order.clone()], functions),
    }
}

fn sort(window: &WindowNode) -> SortNode {
    let keys = window.spec.partition_by.iter().map(|key| SortExpr::new(key.clone(), false, false));
    SortNode {
        input: NodeId::from_index_for_test(0),
        spec: SortSpec::new(keys.chain(window.spec.order_by.iter().cloned()).collect()),
    }
}

fn literal_plan() -> QueryPlan {
    let schema = window_input_schema();
    let mut builder = QueryPlanBuilder::new();
    let batch = RecordBatch::new_empty(Arc::clone(&schema));
    let source = builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(schema, vec![batch])));
    builder.finish_with_host_sink(source).unwrap()
}

fn literal_context(runtime: &Arc<suite_backend::Runtime>) -> PipelineTestContext {
    bounded_context(Arc::clone(runtime), &literal_plan())
}

/// Ranks computed on the host for each row, one column per window function.
fn host_ranks(rows: &[Row], window: &WindowNode) -> Vec<Vec<u64>> {
    let order = &window.spec.order_by[0];
    let compare = |left: Option<f64>, right: Option<f64>| {
        let nulls = |null_side: bool| if null_side == order.nulls_first { Ordering::Less } else { Ordering::Greater };
        match (left, right) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => nulls(true),
            (Some(_), None) => nulls(false),
            (Some(left), Some(right)) => {
                // NaN sorts after every number, all NaN are equal, and so are both zeros.
                let ascending = left.partial_cmp(&right).unwrap_or_else(|| left.is_nan().cmp(&right.is_nan()));
                if order.descending { ascending.reverse() } else { ascending }
            },
        }
    };
    let partitioned = !window.spec.partition_by.is_empty();
    rows.iter()
        .enumerate()
        .map(|(index, row)| {
            let peers = || rows.iter().enumerate().filter(|(_, other)| !partitioned || other.0 == row.0);
            let before = || peers().filter(|(_, other)| compare(other.1, row.1) == Ordering::Less);
            window
                .spec
                .functions
                .iter()
                .map(|function| match function {
                    WindowFunction::Rank { .. } => before().count() as u64 + 1,
                    WindowFunction::DenseRank { .. } => {
                        let mut keys = before().map(|(_, other)| other.1).collect::<Vec<_>>();
                        keys.sort_by(|left, right| compare(*left, *right));
                        keys.dedup_by(|left, right| compare(*left, *right) == Ordering::Equal);
                        keys.len() as u64 + 1
                    },
                    // Rows before it plus the tied rows before it in the input, one valid order.
                    WindowFunction::RowNumber { .. } => {
                        let tied = peers().filter(|(other_index, other)| {
                            *other_index < index && compare(other.1, row.1) == Ordering::Equal
                        });
                        (before().count() + tied.count()) as u64 + 1
                    },
                    _ => unreachable!("the cases use ranking functions"),
                })
                .collect()
        })
        .collect()
}

/// Sorts `rows` with the bound `max_rank` on `functions[function]`, runs the window over the
/// result and compares both with ranks computed on the host. Rows tied under `row_number` have no
/// defined order, so cases with that function leave the row id out of the comparison.
fn assert_rank_bound(
    label: &str,
    rows: &[&[Row]],
    window: WindowNode,
    function: usize,
    max_rank: u64,
    expected_rows: usize,
) {
    let runtime = shared_runtime(suite_backend::Runtime::new().expect("the rank bound needs a CUDA runtime"));
    let context = literal_context(&runtime);
    let metrics = ExecutionMetrics::detached("rank-bound-sort");
    let metrics_context = metrics.scope_context(&context).unwrap();
    let mut execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);

    let schema = window_input_schema();
    let batches = frames(rows);
    let uploaded = batches.iter().map(|batch| upload(&execution, batch)).collect();
    let bound = RankBound::new(&window, function, max_rank, &schema).unwrap();
    let sorted = execute_rank_bound_sort_from_stream_with_retry(
        &mut execution,
        NodeId::from_index_for_test(1),
        &sort(&window),
        &bound,
        ResidentFrameStreamPayload::new(uploaded),
    )
    .unwrap_or_else(|error| panic!("{label}: {error}"));
    assert_eq!(sorted.frame.num_columns(), schema.fields().len(), "{label}: the rank column is temporary");

    let mut fields = schema.fields().iter().cloned().collect::<Vec<_>>();
    fields.extend(window.spec.functions.iter().map(|function| Arc::new(function.output().clone())));
    let ranked =
        execute_window(&metrics_context, &window, &schema, sorted.frame, &Arc::new(Schema::new(fields)), &metrics)
            .unwrap()
            .into_frame()
            .to_record_batch()
            .unwrap();
    let expected_input = concat_batches(&schema, &batches).unwrap();
    let all_rows = rows.concat();
    let ranks = host_ranks(&all_rows, &window);
    let compare_ids =
        !window.spec.functions.iter().any(|function| matches!(function, WindowFunction::RowNumber { .. }));

    let render = |batch: &RecordBatch, row: usize, ranks: &[u64]| {
        let order = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
        // Both zeros are one key, so which of them `row_number` keeps is not defined either.
        let order = order.is_valid(row).then(|| order.value(row) + 0.0);
        let id = if compare_ids { int64_values(batch, 2)[row] } else { None };
        format!("p={:?} o={order:?} id={id:?} ranks={ranks:?}", int64_values(batch, 0)[row])
    };
    let mut actual = (0..ranked.num_rows())
        .map(|row| {
            let ranks = (0..window.spec.functions.len())
                .map(|index| {
                    ranked.column(3 + index).as_any().downcast_ref::<UInt64Array>().expect("UInt64 rank").value(row)
                })
                .collect::<Vec<_>>();
            render(&ranked, row, &ranks)
        })
        .collect::<Vec<_>>();
    let mut expected = (0..all_rows.len())
        .filter(|row| ranks[*row][function] <= max_rank)
        .map(|row| render(&expected_input, row, &ranks[row]))
        .collect::<Vec<_>>();
    actual.sort();
    expected.sort();
    assert_eq!(expected.len(), expected_rows, "{label}: rows within the bound");
    assert_eq!(actual, expected, "{label}");

    let snapshot = metrics.snapshot();
    for boundary in ["final_sort_topk_stream_chunk", "final_sort_topk_merge"] {
        assert!(
            snapshot
                .budgeted_execution_events
                .iter()
                .any(|event| event.operation == "query_engine.final_sort.rank_bound" && event.boundary == boundary),
            "{label}: the reduction runs at {boundary}"
        );
    }
}

fn ascending() -> SortExpr {
    SortExpr::new(Expr::column("o"), false, false)
}

fn ties_across_frames_at_the_bound() {
    let rows: &[&[Row]] = &[
        &[(Some(1), Some(1.0)), (Some(1), Some(2.0)), (Some(1), Some(2.0))],
        &[(Some(1), Some(2.0)), (Some(1), Some(3.0)), (Some(2), Some(5.0))],
        &[(Some(1), Some(2.0)), (Some(1), Some(1.0)), (Some(2), Some(5.0)), (Some(2), Some(5.0)), (Some(2), Some(6.0))],
    ];
    let rank = || vec![WindowFunction::rank("r")];
    let dense_rank = || vec![WindowFunction::dense_rank("r")];
    let row_number = || vec![WindowFunction::row_number("r")];
    let mixed = || vec![WindowFunction::row_number("rn"), WindowFunction::rank("r"), WindowFunction::dense_rank("d")];
    for (label, partitioned, functions, function, max_rank, expected_rows) in [
        ("rank", true, rank(), 0, 3, 9),
        ("dense_rank", true, dense_rank(), 0, 2, 10),
        ("row_number", true, row_number(), 0, 3, 6),
        ("rank without PARTITION BY", false, rank(), 0, 3, 6),
        ("mixed, bound on rank", true, mixed(), 1, 3, 9),
        ("mixed, bound on row_number", true, mixed(), 0, 3, 6),
        ("mixed, bound on dense_rank", true, mixed(), 2, 1, 5),
    ] {
        assert_rank_bound(label, rows, window(partitioned, &ascending(), functions), function, max_rank, expected_rows);
    }
}

fn null_partition_and_order_keys() {
    let rows: &[&[Row]] = &[
        &[(None, None), (None, Some(1.0)), (Some(1), None)],
        &[(None, None), (Some(1), Some(2.0)), (Some(1), None), (None, Some(3.0))],
        &[(None, Some(1.0))],
    ];
    for (label, nulls_first, max_rank, expected_rows) in
        [("nulls first", true, 1, 4), ("nulls first to rank 3", true, 3, 7), ("nulls last", false, 1, 3)]
    {
        let order = SortExpr::new(Expr::column("o"), false, nulls_first);
        assert_rank_bound(
            label,
            rows,
            window(true, &order, vec![WindowFunction::rank("r")]),
            0,
            max_rank,
            expected_rows,
        );
    }
}

fn nan_and_signed_zero_order_keys() {
    let rows: &[&[Row]] = &[
        &[(Some(1), Some(f64::NAN)), (Some(1), Some(-0.0))],
        &[(Some(1), Some(0.0)), (Some(1), Some(1.0))],
        &[(Some(1), Some(-f64::NAN)), (Some(1), Some(-0.0)), (Some(1), Some(5.0))],
    ];
    for (label, descending, function, max_rank, expected_rows) in [
        ("zeros tie at rank 1", false, WindowFunction::rank("r"), 1, 3),
        ("zeros are one dense rank", false, WindowFunction::dense_rank("r"), 2, 4),
        ("NaN tie at rank 1", true, WindowFunction::rank("r"), 1, 2),
        ("NaN are one dense rank", true, WindowFunction::dense_rank("r"), 2, 3),
        ("zeros tie at the bound", true, WindowFunction::rank("r"), 5, 7),
    ] {
        let order = SortExpr::new(Expr::column("o"), descending, false);
        assert_rank_bound(label, rows, window(true, &order, vec![function]), 0, max_rank, expected_rows);
    }
}

/// An aggregate can yield no frame. The window above still needs the input's columns.
fn stream_without_frames_gives_zero_rows() {
    let runtime = shared_runtime(suite_backend::Runtime::new().expect("the rank bound needs a CUDA runtime"));
    let context = literal_context(&runtime);
    let metrics = ExecutionMetrics::detached("rank-bound-sort");
    let metrics_context = metrics.scope_context(&context).unwrap();
    let mut execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let window = window(true, &ascending(), vec![WindowFunction::rank("r")]);
    let bound = RankBound::new(&window, 0, 1, &window_input_schema()).unwrap();
    let sorted = execute_rank_bound_sort_from_stream_with_retry(
        &mut execution,
        NodeId::from_index_for_test(1),
        &sort(&window),
        &bound,
        ResidentFrameStreamPayload::new(Vec::new()),
    )
    .unwrap();
    assert_eq!((sorted.frame.num_rows(), sorted.frame.num_columns()), (0, 3));
}

/// The input row count is known only after the last pull, so the stage reports it at its end.
fn stage_reports_pulled_and_kept_rows() {
    let runtime = shared_runtime(suite_backend::Runtime::new().expect("the rank bound needs a CUDA runtime"));
    let (context, observation) = bounded_observed_context(runtime, &literal_plan());
    let window = window(true, &ascending(), vec![WindowFunction::rank("r")]);
    let bound = RankBound::new(&window, 0, 1, &window_input_schema()).unwrap();
    {
        let metrics = ExecutionMetrics::detached("rank-bound-sort");
        let metrics_context = metrics.scope_context(&context).unwrap();
        let mut execution =
            BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
        let rows: &[&[Row]] = &[&[(Some(1), Some(1.0)), (Some(1), Some(2.0))], &[(Some(1), Some(3.0))]];
        let uploaded = frames(rows).iter().map(|batch| upload(&execution, batch)).collect();
        execute_rank_bound_sort_from_stream_with_retry(
            &mut execution,
            NodeId::from_index_for_test(1),
            &sort(&window),
            &bound,
            ResidentFrameStreamPayload::new(uploaded),
        )
        .unwrap();
    }
    drop(context);
    let deadline = Instant::now() + Duration::from_secs(10);
    let snapshot = loop {
        if let Some(snapshot) = observation.sealed_snapshot() {
            break snapshot;
        }
        assert!(Instant::now() < deadline, "the observation seals after cleanup");
        yield_now();
    };
    let finished = snapshot
        .events()
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeObservationPayload::OperatorStage(stage)
                if matches!(stage.lifecycle, RuntimeOperatorStageState::Finished)
                    && stage.stage_kind == RuntimeOperatorStageKind::FinalSort =>
            {
                Some((stage.strategy_label.as_deref(), stage.input_rows, stage.output_rows))
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(finished, [(Some("partition_rank_bound"), Some(3), Some(1))]);
}

fn cancellation_stops_before_the_next_frame() {
    let runtime = shared_runtime(suite_backend::Runtime::new().expect("the rank bound needs a CUDA runtime"));
    let context = literal_context(&runtime);
    let metrics = ExecutionMetrics::detached("rank-bound-sort");
    let window = window(true, &ascending(), vec![WindowFunction::rank("r")]);
    let bound = RankBound::new(&window, 0, 1, &window_input_schema()).unwrap();
    let error = {
        let metrics_context = metrics.scope_context(&context).unwrap();
        let mut execution =
            BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
        let row: &[Row] = &[(Some(1), Some(1.0))];
        let uploaded = frames(&[row, row]).iter().map(|batch| upload(&execution, batch)).collect();
        metrics_context.cancellation().cancel();
        execute_rank_bound_sort_from_stream_with_retry(
            &mut execution,
            NodeId::from_index_for_test(1),
            &sort(&window),
            &bound,
            ResidentFrameStreamPayload::new(uploaded),
        )
        .map(|_| ())
        .expect_err("a cancelled query stops")
    };
    assert_eq!((error.code(), error.operation()), (QueryErrorCode::Cancelled, "query_engine.final_sort.rank_bound"));
    let usage = context.attempt_allocation_domain_usage().unwrap().unwrap();
    assert_eq!((usage.current_bytes, usage.current_allocations), (0, 0), "{usage:?}");
}

#[test]
fn t_rank_bound_sort_cases() {
    run_named_cases(&[
        ("rank_bound_sort::ties_across_frames_at_the_bound", ties_across_frames_at_the_bound),
        ("rank_bound_sort::null_partition_and_order_keys", null_partition_and_order_keys),
        ("rank_bound_sort::nan_and_signed_zero_order_keys", nan_and_signed_zero_order_keys),
        ("rank_bound_sort::stream_without_frames_gives_zero_rows", stream_without_frames_gives_zero_rows),
        ("rank_bound_sort::stage_reports_pulled_and_kept_rows", stage_reports_pulled_and_kept_rows),
        ("rank_bound_sort::cancellation_stops_before_the_next_frame", cancellation_stops_before_the_next_frame),
    ]);
}
