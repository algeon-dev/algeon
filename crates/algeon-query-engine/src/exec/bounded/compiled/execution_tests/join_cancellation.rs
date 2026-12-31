//! Cancellation between the segments of one join task.
//!
//! The scheduler checks cancellation before each task, so these cases cancel inside a task. The
//! join's input stream fires the token on one chosen pull, after the previous segment finished. Where
//! no input pull separates two segments, the token fires as the checkpoint between them runs
//! (`cancel_at_checkpoint`).

use cudf::{DataFrame as CudfDataFrame, testing::run_named_cases};
use query_planning::{error::QueryError, plan::JoinNode};
use query_runtime::runtime::HoldShare;

use super::*;
use crate::exec::{
    ExecutionMetrics,
    bounded::{
        BoundedCompiledJoinMaterializeOutput, BoundedExecutionAttempt, BoundedJoinBuildInputStream, GpuDataFrame,
        JoinBuildInputMode, JoinOutputConsumer, ResidentGpuFrame,
        attempt::cancel_at_checkpoint,
        compiled::{ResidentFrameStreamPayload, ResidentFrameStreamSource},
        consume_bounded_join_build_input_stream, execute_bounded_compiled_join_build_from_resident_frame,
        execute_bounded_compiled_join_materialize, execute_bounded_compiled_join_materialize_preserving_stream,
        execute_bounded_compiled_join_probe_from_frame_stream, observe_device_memory_bytes,
        partitioned_join_build_commitment,
    },
};

const FRAME_ROWS: i64 = 4096;
const FRAMES: usize = 3;

/// Uploads one frame per pull and cancels the query on pull `cancel_at`, before that pull returns.
/// Pull `FRAMES` is the one that reports the end of the input.
struct CancellingFrames {
    pulls: usize,
    cancel_at: usize,
}

impl CancellingFrames {
    fn payload(cancel_at: usize) -> ResidentFrameStreamPayload {
        let rows = FRAMES as u64 * FRAME_ROWS as u64;
        ResidentFrameStreamPayload::from_producer(None, None, rows, 2, Box::new(Self { pulls: 0, cancel_at }))
    }
}

impl ResidentFrameStreamSource for CancellingFrames {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let pull = self.pulls;
        self.pulls += 1;
        assert!(pull <= self.cancel_at, "the join pulled its input after the cancelled pull {}", self.cancel_at);
        if pull == self.cancel_at {
            execution.context().cancellation().cancel();
        }
        (pull < FRAMES).then(|| upload(execution, &key_value_batch()))
    }
}

fn key_value_batch() -> RecordBatch {
    let values = || Arc::new((0..FRAME_ROWS).collect::<Int64Array>()) as ArrayRef;
    RecordBatch::try_from_iter([("k", values()), ("v", values())]).expect("key and value batch")
}

fn upload(execution: &BoundedExecutionAttempt<'_>, batch: &RecordBatch) -> Result<ResidentGpuFrame> {
    let runtime = execution.context().runtime()?;
    let frame = GpuDataFrame::new(CudfDataFrame::from_record_batch(&runtime, batch).expect("frame upload"));
    let bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
}

/// A join on `k` that builds its right side and outputs the left columns, or a cross join that also
/// outputs a right column.
fn join_node(join_type: JoinType) -> JoinNode {
    let mut keys = vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))];
    let mut output = vec![
        JoinOutputColumn::left(ColumnRef::input(0, "k", "k"), "k"),
        JoinOutputColumn::left(ColumnRef::input(0, "v", "v"), "v"),
    ];
    if join_type == JoinType::Cross {
        keys.clear();
        output.push(JoinOutputColumn::right(ColumnRef::input(1, "v", "v"), "right_v"));
    }
    JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(join_type, keys).with_build_side(JoinSide::Right).with_output_projection(output),
    }
}

/// A plan that reads one literal batch.
fn literal_plan() -> QueryPlan {
    let schema = key_value_batch().schema();
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(schema, vec![key_value_batch()])));
    builder.finish_with_host_sink(source).unwrap()
}

/// Asserts that `error` is a cancellation at `operation`, that everything the attempt of `context`
/// allocated is freed, and that the grant goes back: the backend has one attempt slot, so the next
/// admission succeeds only once this attempt returned it.
fn assert_stopped_and_released(
    operation: &str,
    error: QueryError,
    context: PipelineTestContext,
    runtime: Arc<suite_backend::Runtime>,
) {
    assert_eq!((error.code(), error.operation()), (QueryErrorCode::Cancelled, operation));
    let usage = context.attempt_allocation_domain_usage().unwrap().unwrap();
    assert!(usage.peak_bytes > 0, "the join ran in the attempt: {usage:?}");
    assert_eq!((usage.current_bytes, usage.current_allocations), (0, 0), "{usage:?}");

    drop(context);
    let plan = literal_plan();
    let next = bounded_context(runtime, &plan);
    execute_query_plan(&next, &plan).expect("the next query runs in the released slot");
}

fn cancellation_runtime() -> Arc<suite_backend::Runtime> {
    shared_runtime(suite_backend::Runtime::new().expect("join cancellation needs a CUDA runtime"))
}

/// Runs `join` in an admitted attempt and asserts that it stops at `operation` and releases what it
/// holds.
fn assert_join_stops(operation: &str, join: impl FnOnce(&mut BoundedExecutionAttempt<'_>) -> Result<()>) {
    let runtime = cancellation_runtime();
    let context = bounded_context(Arc::clone(&runtime), &literal_plan());
    let metrics = ExecutionMetrics::detached("join-cancellation");
    let error = {
        let metrics_context = metrics.scope_context(&context).expect("metrics scope applies");
        let mut execution =
            BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
        join(&mut execution).expect_err("the join stops at the next segment")
    };
    assert_stopped_and_released(operation, error, context, runtime);
}

/// Executes `plan` with a cancellation that arrives before the checkpoint `operation`.
fn assert_plan_stops(operation: &'static str, plan: &QueryPlan) {
    let runtime = cancellation_runtime();
    let context = bounded_context(Arc::clone(&runtime), plan);
    cancel_at_checkpoint(operation);
    let error = execute_query_plan(&context, plan).map(|_| ()).expect_err("the join stops at the next segment");
    assert_stopped_and_released(operation, error, context, runtime);
}

/// Probes a hash-partitioned build side, with more probe frames to follow, with a cancellation that
/// arrives before the checkpoint `operation`, and asserts that the probe stops there. With
/// `keeps_tables` false the case holds the attempt's whole retained-state share, so no partition
/// keeps a table and the probe rows of each partition are deferred.
fn assert_partitioned_probe_stops(operation: &'static str, keeps_tables: bool) {
    let node = join_node(JoinType::Inner);
    let node_id = NodeId::from_index_for_test(2);
    cancel_at_checkpoint(operation);
    assert_join_stops(operation, |execution| {
        let mut retained = execution.batches()?.charge(HoldShare::RetainedState);
        if !keeps_tables {
            assert!(retained.try_resize(retained.limit_bytes()), "the case holds the retained share");
        }
        let build_input = upload(execution, &key_value_batch())?;
        let build = execute_bounded_compiled_join_build_from_resident_frame(
            execution,
            node_id,
            &node,
            None,
            JoinStrategy::PartitionedHashEqui,
            PlanningPolicy::default().keyed_hash_join,
            build_input,
        )?;
        let inputs = CancellingFrames::payload(usize::MAX);
        let probe = execute_bounded_compiled_join_probe_from_frame_stream(
            execution,
            node_id,
            &node,
            build,
            inputs,
            JoinOutputConsumer::Stream,
            None,
        )?;
        let BoundedCompiledJoinMaterializeOutput::LazyStream(mut outputs) =
            execute_bounded_compiled_join_materialize_preserving_stream(execution, node_id, &node, probe)?
        else {
            panic!("a pulled probe keeps a lazy output");
        };
        let stopped = loop {
            match outputs.next_frame(execution) {
                Some(Ok(_)) => {},
                Some(Err(error)) => break Err(error),
                None => break Ok(()),
            }
        };
        outputs.release_all(execution);
        stopped
    });
}

/// Builds the join's right side from one frame, probes it with a stream that cancels on pull
/// `cancel_at`, and asserts that one output per earlier pull arrived before the stop. A cross join
/// builds one row, so each output has the rows of its probe frame.
fn assert_probe_stops(
    join_type: JoinType,
    strategy: JoinStrategy,
    output: JoinOutputConsumer,
    cancel_at: usize,
    operation: &str,
) {
    let node = join_node(join_type);
    let node_id = NodeId::from_index_for_test(2);
    let build_rows = if strategy == JoinStrategy::ProjectedCross { 1 } else { FRAME_ROWS as usize };
    assert_join_stops(operation, |execution| {
        let build_input = upload(execution, &key_value_batch().slice(0, build_rows))?;
        let build = execute_bounded_compiled_join_build_from_resident_frame(
            execution,
            node_id,
            &node,
            None,
            strategy,
            PlanningPolicy::default().keyed_hash_join,
            build_input,
        )?;
        let built_bytes = execution.context().attempt_allocation_domain_usage()?.unwrap().current_bytes;
        assert!(built_bytes > 0, "the build is resident while the probe runs");
        let inputs = CancellingFrames::payload(cancel_at);
        let probe = execute_bounded_compiled_join_probe_from_frame_stream(
            execution, node_id, &node, build, inputs, output, None,
        )?;
        if output == JoinOutputConsumer::Frame {
            return execute_bounded_compiled_join_materialize(execution, node_id, &node, probe, None).map(|_| ());
        }
        let BoundedCompiledJoinMaterializeOutput::LazyStream(mut outputs) =
            execute_bounded_compiled_join_materialize_preserving_stream(execution, node_id, &node, probe)?
        else {
            panic!("a pulled probe keeps a lazy output");
        };
        for _ in 0..cancel_at {
            let output = outputs.next_frame(execution).expect("a segment before the cancellation")?;
            assert_eq!(output.frame.num_rows() as i64, FRAME_ROWS);
        }
        let stopped = outputs.next_frame(execution).expect("the stream reports the cancellation").map(|_| ());
        outputs.release_all(execution);
        stopped
    });
}

fn hash_join_stops_between_probe_chunks() {
    let operation = "query_engine.bounded.join.hash_probe_chunk";
    for output in [JoinOutputConsumer::Stream, JoinOutputConsumer::Frame] {
        assert_probe_stops(JoinType::Inner, JoinStrategy::ReusableHashEqui, output, 1, operation);
    }
}

fn filtered_join_stops_between_probe_chunks() {
    let operation = "query_engine.bounded.join.filtered_probe_chunk";
    for output in [JoinOutputConsumer::Stream, JoinOutputConsumer::Frame] {
        assert_probe_stops(JoinType::LeftSemi, JoinStrategy::FilteredSemiAnti, output, 1, operation);
    }
}

fn one_shot_join_stops_between_probe_chunks() {
    let operation = "query_engine.bounded.join.one_shot_probe_chunk";
    assert_probe_stops(JoinType::Inner, JoinStrategy::OneShotEqui, JoinOutputConsumer::Stream, 1, operation);
}

fn cross_join_stops_between_probe_chunks() {
    let operation = "query_engine.bounded.join.cross_probe_chunk";
    for output in [JoinOutputConsumer::Stream, JoinOutputConsumer::Frame] {
        assert_probe_stops(JoinType::Cross, JoinStrategy::ProjectedCross, output, 1, operation);
    }
}

fn join_stops_before_it_concatenates_the_chunk_outputs() {
    let operation = "query_engine.bounded.join.streamed_hash_output_concat";
    assert_probe_stops(JoinType::Inner, JoinStrategy::ReusableHashEqui, JoinOutputConsumer::Frame, FRAMES, operation);
}

/// Reads the build side from a stream that cancels on pull `cancel_at`. With `partitioned`, the
/// first chunk commits the build to hash partitions.
fn assert_build_stops(partitioned: bool, cancel_at: usize, operation: &str) {
    let node = join_node(JoinType::Inner);
    assert_join_stops(operation, |execution| {
        let mut chunks = 0;
        let result = consume_bounded_join_build_input_stream(
            execution,
            NodeId::from_index_for_test(2),
            &node,
            BoundedJoinBuildInputStream::Frames(CancellingFrames::payload(cancel_at)),
            JoinBuildInputMode::KeyedHash,
            &mut |execution, observation| {
                chunks += 1;
                let options = PlanningPolicy::default().keyed_hash_join;
                Ok(partitioned.then(|| {
                    partitioned_join_build_commitment(execution, options, observation.rows, observation.bytes)
                }))
            },
        );
        assert_eq!(chunks, if partitioned { 1 } else { cancel_at }, "chunks accumulated before the stop");
        result.map(|_| ())
    });
}

fn partitioned_build_stops_before_it_partitions_the_next_chunk() {
    assert_build_stops(true, 1, "query_engine.bounded.join.hash_partition");
}

fn partitioned_build_stops_before_it_copies_a_partition_slice() {
    let operation = "query_engine.bounded.join.build_partition_slice";
    cancel_at_checkpoint(operation);
    assert_build_stops(true, usize::MAX, operation);
}

fn partitioned_build_stops_before_it_concatenates_a_partition() {
    assert_build_stops(true, FRAMES, "query_engine.bounded.join.build_partition_concat");
}

fn build_stops_before_it_concatenates_its_input() {
    assert_build_stops(false, FRAMES, "query_engine.bounded.join.build_input_concat");
}

fn partitioned_build_stops_before_it_splits_a_side() {
    assert_partitioned_probe_stops("query_engine.bounded.join.hash_partition_split", true);
}

fn partitioned_probe_stops_before_it_builds_a_partition_table() {
    assert_partitioned_probe_stops("query_engine.bounded.join.partition_hash_table_build", true);
}

fn partitioned_probe_stops_before_it_defers_a_partition_slice() {
    assert_partitioned_probe_stops("query_engine.bounded.join.deferred_probe_slice", false);
}

fn partitioned_probe_stops_before_it_concatenates_deferred_slices() {
    assert_partitioned_probe_stops("query_engine.bounded.join.deferred_probe_concat", false);
}

fn join_stops_before_it_builds_from_the_materialized_input() {
    let dir = unique_temp_dir("query-engine-join-cancel-build");
    let (left_path, right_path) = (dir.join("left.parquet"), dir.join("right.parquet"));
    write_join_parquets(&left_path, &right_path);
    assert_plan_stops("query_engine.bounded.join.build", &root_join_data_plan(&left_path, &right_path));
}

fn leaf_stream_join_stops_before_it_joins_a_mixed_probe_chunk() {
    let dir = unique_temp_dir("query-engine-join-cancel-mixed");
    let (a_path, b_path, c_path) = (dir.join("a.parquet"), dir.join("b.parquet"), dir.join("c.parquet"));
    write_residual_stream_join_parquets(&a_path, &b_path, &c_path);
    let plan = residual_one_shot_leaf_stream_join_plan(&a_path, &c_path);
    assert_plan_stops("query_engine.bounded.join.mixed_probe_chunk", &plan);
}

#[test]
fn join_cancellation_cases() {
    run_named_cases(&[
        ("hash_join_stops_between_probe_chunks", hash_join_stops_between_probe_chunks),
        ("filtered_join_stops_between_probe_chunks", filtered_join_stops_between_probe_chunks),
        ("one_shot_join_stops_between_probe_chunks", one_shot_join_stops_between_probe_chunks),
        ("cross_join_stops_between_probe_chunks", cross_join_stops_between_probe_chunks),
        ("join_stops_before_it_concatenates_the_chunk_outputs", join_stops_before_it_concatenates_the_chunk_outputs),
        (
            "partitioned_build_stops_before_it_partitions_the_next_chunk",
            partitioned_build_stops_before_it_partitions_the_next_chunk,
        ),
        (
            "partitioned_build_stops_before_it_copies_a_partition_slice",
            partitioned_build_stops_before_it_copies_a_partition_slice,
        ),
        (
            "partitioned_build_stops_before_it_concatenates_a_partition",
            partitioned_build_stops_before_it_concatenates_a_partition,
        ),
        ("build_stops_before_it_concatenates_its_input", build_stops_before_it_concatenates_its_input),
        ("partitioned_build_stops_before_it_splits_a_side", partitioned_build_stops_before_it_splits_a_side),
        (
            "partitioned_probe_stops_before_it_builds_a_partition_table",
            partitioned_probe_stops_before_it_builds_a_partition_table,
        ),
        (
            "partitioned_probe_stops_before_it_defers_a_partition_slice",
            partitioned_probe_stops_before_it_defers_a_partition_slice,
        ),
        (
            "partitioned_probe_stops_before_it_concatenates_deferred_slices",
            partitioned_probe_stops_before_it_concatenates_deferred_slices,
        ),
        (
            "join_stops_before_it_builds_from_the_materialized_input",
            join_stops_before_it_builds_from_the_materialized_input,
        ),
        (
            "leaf_stream_join_stops_before_it_joins_a_mixed_probe_chunk",
            leaf_stream_join_stops_before_it_joins_a_mixed_probe_chunk,
        ),
    ]);
}
