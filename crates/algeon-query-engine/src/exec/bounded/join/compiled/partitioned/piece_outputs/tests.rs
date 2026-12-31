//! Cases for the outputs of the lazy partitioned probe, under a real query cap: joined outputs
//! delivered in groups, and joins whose output is many times the cap.
//!
//! The consumer downloads each delivered frame and drops it before the next pull, so only what the
//! source holds counts against the cap.

use std::sync::Arc;

use arrow::{
    array::{Array, ArrayRef, Int64Array, StringArray},
    record_batch::RecordBatch,
};
use cudf::testing::run_named_cases;
use query_planning::{
    capability::JoinStrategy,
    expr::ColumnRef,
    plan::{JoinKey, JoinNode, JoinOutputColumn, JoinSide, JoinSpec, JoinType},
    policy::PlanningPolicy,
};
use query_runtime::runtime::HoldShare;

use super::*;
use crate::exec::bounded::{
    BoundedCompiledJoinMaterializeOutput, BoundedPartitionTargetPolicy, JoinOutputConsumer,
    compiled::ResidentFrameStreamPayload,
    execute_bounded_compiled_join_build_from_resident_frame,
    execute_bounded_compiled_join_materialize_preserving_stream, execute_bounded_compiled_join_probe_from_frame_stream,
    join::{
        cap_fixture::{CapFixture, upload},
        compiled::partitioned::streamed_probe_join_partition_count,
    },
};

const MIB: u64 = 1 << 20;
const CAP_BYTES: u64 = 32 * MIB;
/// Rows of a two-column Int64 output of 4.5 MB: four of them hold 18 MB, and their copy into one
/// frame would hold 36 MB.
const OUTPUT_ROWS: i64 = 280_000;

/// Rows `ids` with `id` and three times `id`.
fn id_rows(ids: std::ops::Range<i64>) -> RecordBatch {
    let tripled = Arc::new(ids.clone().map(|id| id * 3).collect::<Int64Array>()) as ArrayRef;
    let id = Arc::new(Int64Array::from_iter_values(ids)) as ArrayRef;
    RecordBatch::try_from_iter([("id", id), ("v", tripled)]).expect("id batch")
}

fn int64_column(batch: &RecordBatch, index: usize) -> &Int64Array {
    batch.column(index).as_any().downcast_ref().expect("Int64 column")
}

/// Uploads consecutive id ranges of `rows` rows each as one piece's partition outputs, delivers
/// them, and returns the row count of each delivered frame after checking that the ids arrive once
/// each and in order.
fn deliver(fixture: &CapFixture, rows: &[i64]) -> Vec<i64> {
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let mut start = 0;
    let outputs = rows
        .iter()
        .map(|rows| {
            let output = upload(&execution, &id_rows(start..start + rows));
            start += rows;
            output
        })
        .collect();
    let mut outputs = ProbePieceOutputs::new(outputs, false).expect("a piece with outputs");
    let node_id = NodeId::from_index_for_test(2);
    let mut delivered = Vec::new();
    let mut expected = 0..start;
    while let Some(frame) = outputs.next_frame(&mut execution, node_id) {
        let batch = frame.expect("delivered frame").frame.frame().to_record_batch().expect("output download");
        let (id, tripled) = (int64_column(&batch, 0), int64_column(&batch, 1));
        for row in 0..batch.num_rows() {
            assert_eq!(Some(id.value(row)), expected.next(), "ids are delivered once and in order");
            assert_eq!(tripled.value(row), id.value(row) * 3);
        }
        delivered.push(batch.num_rows() as i64);
    }
    assert_eq!(expected.next(), None, "every output row is delivered");
    assert!(outputs.is_drained());
    assert_eq!(fixture.held_bytes(), held_before, "delivered outputs are not kept");
    delivered
}

/// Outputs whose copy fits are one frame and a single output is delivered as it is, with nothing
/// rejected. Outputs whose copy the cap rejects are delivered as two groups. A group the cap still
/// rejects after the first group is delivered is cut down to its outputs.
fn outputs_the_cap_rejects_as_one_frame_are_delivered_in_groups() {
    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    assert_eq!(deliver(&fixture, &[100_000, 0, 100_001]), [200_001]);
    assert_eq!(deliver(&fixture, &[OUTPUT_ROWS]), [OUTPUT_ROWS]);
    assert_eq!(fixture.rejections_and_cuts(), (0, 0));

    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    assert_eq!(deliver(&fixture, &[OUTPUT_ROWS; 4]), [2 * OUTPUT_ROWS; 2]);
    assert_eq!(fixture.rejections_and_cuts(), (1, 1), "one rejection of the whole copy, cut once");

    // 27 MB of outputs: the first two are 1.6 MB and their copy fits beside the rest. The last
    // two are 25.6 MB, more than the cap leaves for their copy.
    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    assert_eq!(deliver(&fixture, &[50_000, 50_000, 800_000, 800_000]), [100_000, 800_000, 800_000]);
    assert_eq!(fixture.rejections_and_cuts(), (2, 2), "the whole copy and the second group are each cut once");
}

/// Probe rows of the join case. Each matches one build row, whose 200-byte text the output carries.
const PROBE_ROWS: i64 = 100_000;
const BUILD_ROWS: i64 = 64;
const TEXT_BYTES: usize = 200;

/// `probe JOIN build ON k`, building the right side, with the probe's `id` and the build's `text`.
fn text_join() -> JoinNode {
    JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(
            JoinType::Inner,
            vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
        )
        .with_build_side(JoinSide::Right)
        .with_output_projection(vec![
            JoinOutputColumn::left(ColumnRef::input(0, "id", "id"), "id"),
            JoinOutputColumn::right(ColumnRef::input(1, "text", "text"), "text"),
        ]),
    }
}

fn build_rows() -> RecordBatch {
    let text = (0..BUILD_ROWS).map(|k| Some(format!("{k:x>TEXT_BYTES$}"))).collect::<StringArray>();
    let k = Arc::new(Int64Array::from_iter_values(0..BUILD_ROWS)) as ArrayRef;
    RecordBatch::try_from_iter([("k", k), ("text", Arc::new(text) as ArrayRef)]).expect("build batch")
}

fn probe_rows() -> RecordBatch {
    let k = Arc::new((0..PROBE_ROWS).map(|id| id % BUILD_ROWS).collect::<Int64Array>()) as ArrayRef;
    let id = Arc::new(Int64Array::from_iter_values(0..PROBE_ROWS)) as ArrayRef;
    RecordBatch::try_from_iter([("k", k), ("id", id)]).expect("probe batch")
}

/// The lazy partitioned probe of `probes`, one frame each, against `build`.
fn lazy_outputs(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build: &RecordBatch,
    probes: &[RecordBatch],
) -> ResidentFrameStreamPayload {
    let node_id = NodeId::from_index_for_test(2);
    let build_input = upload(execution, build);
    let build = execute_bounded_compiled_join_build_from_resident_frame(
        execution,
        node_id,
        node,
        None,
        JoinStrategy::PartitionedHashEqui,
        PlanningPolicy::default().keyed_hash_join,
        build_input,
    )
    .expect("partitioned build");
    let inputs = ResidentFrameStreamPayload::new(probes.iter().map(|probe| upload(execution, probe)).collect());
    let probe = execute_bounded_compiled_join_probe_from_frame_stream(
        execution,
        node_id,
        node,
        build,
        inputs,
        JoinOutputConsumer::Stream,
        None,
    )
    .expect("lazy probe");
    let output = execute_bounded_compiled_join_materialize_preserving_stream(execution, node_id, node, probe)
        .expect("lazy join output");
    let BoundedCompiledJoinMaterializeOutput::LazyStream(outputs) = output else {
        panic!("a pulled probe keeps a lazy output");
    };
    outputs
}

/// One probe frame whose 20 MB of join output fits the cap once and not twice is delivered in
/// several frames with every probe row joined once and nothing rejected.
fn a_probe_piece_whose_output_does_not_fit_twice_is_delivered_in_several_frames() {
    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let mut outputs = lazy_outputs(&mut execution, &text_join(), &build_rows(), &[probe_rows()]);
    let mut ids = Vec::<i64>::new();
    let mut frames = 0;
    while let Some(frame) = outputs.next_frame(&mut execution) {
        let batch = frame.expect("join output").frame.frame().to_record_batch().expect("output download");
        let (id, text) = (int64_column(&batch, 0), batch.column(1));
        let text: &StringArray = text.as_any().downcast_ref().expect("text column");
        for row in 0..batch.num_rows() {
            assert_eq!(text.value(row), format!("{:x>TEXT_BYTES$}", id.value(row) % BUILD_ROWS));
        }
        ids.extend(id.values().iter());
        frames += 1;
    }
    outputs.release_all(&mut execution);
    ids.sort_unstable();
    assert!(ids.into_iter().eq(0..PROBE_ROWS), "every probe row is joined once");
    assert!(frames > 1, "the piece is delivered in {frames} frame");
    assert_eq!(fixture.rejections_and_cuts(), (0, 0));
    assert_eq!(fixture.held_bytes(), held_before);
}

/// The expanding join: probe rows on `KEYS` keys, each with `BUILD_ROWS_PER_KEY` build rows, so
/// 10M pairs with 160 MB of output. Every `ABSENT_EVERY`th probe row has a key the build does not
/// hold.
const EXPANDING_PROBE_ROWS: i64 = 20_000;
const KEYS: i64 = 4;
const BUILD_ROWS_PER_KEY: i64 = 500;
const EXPANDING_BUILD_ROWS: i64 = KEYS * BUILD_ROWS_PER_KEY;
const ABSENT_EVERY: i64 = 1000;
const ABSENT_KEY: i64 = 99;

fn expanding_key(id: i64) -> i64 {
    if id % ABSENT_EVERY == 0 { ABSENT_KEY } else { id % KEYS }
}

/// `probe JOIN build ON k`, building the right side, with the probe's `id` and the build's `v`.
fn expanding_join(join_type: JoinType) -> JoinNode {
    JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(
            join_type,
            vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
        )
        .with_build_side(JoinSide::Right)
        .with_output_projection(vec![
            JoinOutputColumn::left(ColumnRef::input(0, "id", "id"), "id"),
            JoinOutputColumn::right(ColumnRef::input(1, "v", "v"), "v"),
        ]),
    }
}

fn expanding_build() -> RecordBatch {
    let k = Arc::new((0..EXPANDING_BUILD_ROWS).map(|v| v % KEYS).collect::<Int64Array>()) as ArrayRef;
    let v = Arc::new(Int64Array::from_iter_values(0..EXPANDING_BUILD_ROWS)) as ArrayRef;
    RecordBatch::try_from_iter([("k", k), ("v", v)]).expect("build batch")
}

/// The probe rows as `frames` frames of equal length.
fn expanding_probes(frames: i64) -> Vec<RecordBatch> {
    let rows = EXPANDING_PROBE_ROWS / frames;
    (0..frames)
        .map(|frame| {
            let ids = frame * rows..(frame + 1) * rows;
            let k = Arc::new(ids.clone().map(expanding_key).collect::<Int64Array>()) as ArrayRef;
            let id = Arc::new(Int64Array::from_iter_values(ids)) as ArrayRef;
            RecordBatch::try_from_iter([("k", k), ("id", id)]).expect("probe batch")
        })
        .collect()
}

/// Pulls the expanding join to its end and asserts that every pair arrives once, that a left join
/// adds each unmatched probe row once, that no frame passes the output target, that the source holds
/// at most an output target and one leaf beside its inputs and one table, and that the cap rejected
/// nothing. `between_pulls` runs while the consumer has the control.
fn assert_expanding_join(
    fixture: &CapFixture,
    execution: &mut BoundedExecutionAttempt<'_>,
    join_type: JoinType,
    probe_frames: i64,
    mut between_pulls: impl FnMut(),
) {
    let output_target = BoundedPartitionTargetPolicy::default().partitioned_join_output_target_bytes(CAP_BYTES);
    let held_before = fixture.held_bytes();
    let mut outputs = lazy_outputs(
        execution,
        &expanding_join(join_type.clone()),
        &expanding_build(),
        &expanding_probes(probe_frames),
    );
    // The build and the probe rows are 0.4 MB. A second copy of each and a table fit in 1 MiB.
    let held_limit = fixture.held_bytes() + MIB + 2 * output_target;
    let mut seen = vec![false; (EXPANDING_PROBE_ROWS * EXPANDING_BUILD_ROWS) as usize];
    let mut unmatched = Vec::new();
    let mut pairs = 0;
    while let Some(frame) = outputs.next_frame(execution) {
        let frame = frame.expect("join output");
        assert!(frame.device_bytes() <= output_target, "a frame of {} bytes", frame.device_bytes());
        let batch = frame.frame.frame().to_record_batch().expect("output download");
        // The consumer is done with the frame. What stays is held by the source.
        drop(frame);
        let held = fixture.held_bytes();
        assert!(held <= held_limit, "{held} bytes held between pulls, over {held_limit}");
        let (id, v) = (int64_column(&batch, 0), int64_column(&batch, 1));
        for row in 0..batch.num_rows() {
            let id = id.value(row);
            if v.is_null(row) {
                unmatched.push(id);
                continue;
            }
            assert_eq!(v.value(row) % KEYS, expanding_key(id));
            let pair = &mut seen[(id * EXPANDING_BUILD_ROWS + v.value(row)) as usize];
            assert!(!std::mem::replace(pair, true), "a pair arrives once");
            pairs += 1;
        }
        between_pulls();
    }
    outputs.release_all(execution);
    let absent = EXPANDING_PROBE_ROWS / ABSENT_EVERY;
    assert_eq!(pairs, (EXPANDING_PROBE_ROWS - absent) * BUILD_ROWS_PER_KEY);
    unmatched.sort_unstable();
    let expected = if join_type == JoinType::Left { absent } else { 0 };
    assert!(unmatched.into_iter().eq((0..expected).map(|row| row * ABSENT_EVERY)), "unmatched rows arrive once");
    assert_eq!(fixture.rejections_and_cuts(), (0, 0));
    assert_eq!(fixture.held_bytes(), held_before);
}

/// A join whose output is five times the cap is joined in probe row ranges, one per pull, against
/// one table per partition. A consumer that stops after the first frame releases what the source
/// holds.
fn an_expanding_join_is_joined_in_ranges_as_its_consumer_pulls() {
    for join_type in [JoinType::Inner, JoinType::Left] {
        let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
        let mut execution = fixture.attempt();
        assert_expanding_join(&fixture, &mut execution, join_type, 1, || {});
        let build = expanding_build();
        let build_bytes = upload(&execution, &build).device_bytes();
        let partitions =
            streamed_probe_join_partition_count(execution.context(), build.num_rows() as u64, build_bytes, None);
        assert_eq!(fixture.metrics().snapshot().hash_join_build_count, partitions as u64);
    }

    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let mut outputs =
        lazy_outputs(&mut execution, &expanding_join(JoinType::Inner), &expanding_build(), &expanding_probes(1));
    outputs.next_frame(&mut execution).expect("a first frame").expect("join output");
    assert!(fixture.held_bytes() > held_before, "the source holds its inputs");
    outputs.release_all(&mut execution);
    assert_eq!(fixture.held_bytes(), held_before);
}

/// With no room to keep a table, the rows of several probe frames are deferred, and their batches
/// are joined in ranges as the consumer pulls. The second run leaves the join a part of the
/// deferred share, so a frame pushes some batches out while others stay deferred, and another join
/// takes the rest of the share between the pulls.
fn deferred_batches_of_an_expanding_join_are_joined_as_its_consumer_pulls() {
    for shares_deferral in [false, true] {
        let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
        let mut execution = fixture.attempt();
        let mut retained = execution.batches().expect("batch store").charge(HoldShare::RetainedState);
        assert!(retained.try_resize(retained.limit_bytes()), "the case holds the retained share");
        let mut other = execution.deferred_join_probe_charge().expect("a coordinator defers");
        if shares_deferral {
            assert!(other.try_resize(other.limit_bytes() - 50_000));
        }
        assert_expanding_join(&fixture, &mut execution, JoinType::Inner, 4, || {
            if shares_deferral {
                assert!(other.try_resize(other.limit_bytes()));
            }
        });
    }
}

#[test]
fn probe_piece_output_group_cases() {
    run_named_cases(&[
        (
            "exec::bounded::join::compiled::partitioned::piece_outputs::tests::outputs_the_cap_rejects_as_one_frame_are_delivered_in_groups",
            outputs_the_cap_rejects_as_one_frame_are_delivered_in_groups,
        ),
        (
            "exec::bounded::join::compiled::partitioned::piece_outputs::tests::a_probe_piece_whose_output_does_not_fit_twice_is_delivered_in_several_frames",
            a_probe_piece_whose_output_does_not_fit_twice_is_delivered_in_several_frames,
        ),
        (
            "exec::bounded::join::compiled::partitioned::piece_outputs::tests::an_expanding_join_is_joined_in_ranges_as_its_consumer_pulls",
            an_expanding_join_is_joined_in_ranges_as_its_consumer_pulls,
        ),
        (
            "exec::bounded::join::compiled::partitioned::piece_outputs::tests::deferred_batches_of_an_expanding_join_are_joined_as_its_consumer_pulls",
            deferred_batches_of_an_expanding_join_are_joined_as_its_consumer_pulls,
        ),
    ]);
}
