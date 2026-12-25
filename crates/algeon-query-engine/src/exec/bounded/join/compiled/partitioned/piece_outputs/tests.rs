//! Cases for partition outputs delivered in groups, under a real query cap.
//!
//! The consumer downloads each delivered frame and drops it before the next pull, so only the
//! undelivered outputs and the copy being built count against the cap.

use std::sync::Arc;

use arrow::{
    array::{ArrayRef, Int64Array, StringArray},
    record_batch::RecordBatch,
};
use cudf::testing::run_named_cases;
use query_planning::{
    capability::{JoinForm, JoinStrategy},
    expr::ColumnRef,
    plan::{JoinKey, JoinNode, JoinOutputColumn, JoinSide, JoinSpec, JoinType},
    policy::PlanningPolicy,
};

use super::*;
use crate::exec::bounded::{
    BoundedCompiledJoinMaterializeOutput, JoinOutputConsumer,
    compiled::ResidentFrameStreamPayload,
    execute_bounded_compiled_join_build_from_resident_frame,
    execute_bounded_compiled_join_materialize_preserving_stream, execute_bounded_compiled_join_probe_from_frame_stream,
    join::cap_fixture::{CapFixture, upload},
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
    let mut outputs = ProbePieceOutputs::new(outputs).expect("a piece with outputs");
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

/// The lazy partitioned probe of one frame under `fixture`'s cap.
fn text_join_outputs(fixture: &CapFixture, execution: &mut BoundedExecutionAttempt<'_>) -> ResidentFrameStreamPayload {
    let node = text_join();
    let node_id = NodeId::from_index_for_test(2);
    let build_input = upload(execution, &build_rows());
    let build = execute_bounded_compiled_join_build_from_resident_frame(
        execution,
        node_id,
        &node,
        JoinForm::KeyedEqui,
        JoinStrategy::PartitionedHashEqui,
        PlanningPolicy::default().keyed_hash_join,
        build_input,
    )
    .expect("partitioned build");
    let inputs = ResidentFrameStreamPayload::new(vec![upload(execution, &probe_rows())]);
    let probe = execute_bounded_compiled_join_probe_from_frame_stream(
        execution,
        node_id,
        &node,
        build,
        inputs,
        JoinOutputConsumer::Stream,
        None,
    )
    .expect("lazy probe");
    let output = execute_bounded_compiled_join_materialize_preserving_stream(execution, node_id, &node, probe)
        .expect("lazy join output");
    let BoundedCompiledJoinMaterializeOutput::LazyStream(outputs) = output else {
        panic!("a pulled probe keeps a lazy output");
    };
    assert!(fixture.held_bytes() > 0, "the build partitions are resident");
    outputs
}

/// One probe frame whose 20 MB of join output fits the cap once and not twice is delivered in
/// several frames with every probe row joined once. A consumer that stops after the first frame
/// releases the outputs it did not take.
fn a_probe_piece_whose_output_does_not_fit_twice_is_delivered_in_several_frames() {
    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let mut outputs = text_join_outputs(&fixture, &mut execution);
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
    let (rejections, cuts) = fixture.rejections_and_cuts();
    assert!(rejections >= 1 && cuts >= 1, "{rejections} rejections, {cuts} cuts");
    assert_eq!(fixture.held_bytes(), held_before);

    let fixture = CapFixture::new(CAP_BYTES, "partitioned_join_output_tests");
    let mut execution = fixture.attempt();
    let mut outputs = text_join_outputs(&fixture, &mut execution);
    let first = outputs.next_frame(&mut execution).expect("a first frame").expect("join output");
    assert!((first.frame.num_rows() as i64) < PROBE_ROWS, "the first frame is a part of the piece");
    // The frame leaves the device here, before the release whose effect the case measures.
    drop(first);
    outputs.release_all(&mut execution);
    assert_eq!(fixture.held_bytes(), held_before);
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
    ]);
}
