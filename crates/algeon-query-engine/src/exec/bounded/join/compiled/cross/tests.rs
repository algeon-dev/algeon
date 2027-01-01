//! Cases for a cross join or keyless left join that joins its probe side frame by frame, under a
//! real query cap.

use std::{ops::Range, sync::Arc};

use arrow::{
    array::{Array, ArrayRef, AsArray, Int64Array},
    datatypes::Int64Type,
    record_batch::RecordBatch,
};
use cudf::testing::run_named_cases;
use query_planning::{
    expr::ColumnRef,
    plan::{JoinOutputColumn, JoinSpec},
    policy::PlanningPolicy,
};

use super::*;
use crate::exec::bounded::{
    JoinOutputConsumer,
    join::{
        cap_fixture::{CapFixture, upload},
        compiled::{
            BoundedCompiledJoinMaterializeOutput, execute_bounded_compiled_join_build_from_resident_frame,
            execute_bounded_compiled_join_materialize_preserving_stream,
            execute_bounded_compiled_join_probe_from_frame_stream,
        },
    },
};

const MIB: u64 = 1 << 20;
const CAP_BYTES: u64 = 32 * MIB;

/// The row limit of a cuDF column.
const COLUMN_ROWS: u64 = i32::MAX as u64;

/// A join without keys that outputs the left `l` and the right `r`, or only the columns of `sides`.
fn keyless_node(join_type: JoinType, build_side: JoinSide, sides: &[JoinSide]) -> JoinNode {
    let projection = sides
        .iter()
        .map(|side| match side {
            JoinSide::Left => JoinOutputColumn::left(ColumnRef::input(0, "l", "l"), "l"),
            JoinSide::Right => JoinOutputColumn::right(ColumnRef::input(1, "r", "r"), "r"),
        })
        .collect();
    JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(join_type, vec![]).with_build_side(build_side).with_output_projection(projection),
    }
}

fn both_sides() -> [JoinSide; 2] {
    [JoinSide::Left, JoinSide::Right]
}

fn side_rows(side: JoinSide, rows: Range<i64>) -> RecordBatch {
    let name = if side == JoinSide::Left { "l" } else { "r" };
    RecordBatch::try_from_iter([(name, Arc::new(Int64Array::from_iter_values(rows)) as ArrayRef)]).expect("side batch")
}

/// The probe state of `node` over a build of `build_rows` rows and one probe frame per entry of
/// `probe_frame_rows`. Both sides count their rows from zero.
fn cross_probe(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build_rows: i64,
    probe_frame_rows: &[i64],
) -> BoundedCompiledJoinProbeState {
    let node_id = NodeId::from_index_for_test(2);
    let strategy = match node.spec.join_type {
        JoinType::Cross => JoinStrategy::ProjectedCross,
        _ => JoinStrategy::KeylessOuterCross,
    };
    let build_side = node.spec.build_side;
    let build_input = upload(execution, &side_rows(build_side, 0..build_rows));
    let build = execute_bounded_compiled_join_build_from_resident_frame(
        execution,
        node_id,
        node,
        None,
        strategy,
        PlanningPolicy::default().keyed_hash_join,
        build_input,
    )
    .expect("cross build");
    let mut start = 0;
    let mut frames = Vec::new();
    for rows in probe_frame_rows {
        frames.push(upload(execution, &side_rows(probe_side(build_side), start..start + rows)));
        start += rows;
    }
    execute_bounded_compiled_join_probe_from_frame_stream(
        execution,
        node_id,
        node,
        build,
        ResidentFrameStreamPayload::new(frames),
        JoinOutputConsumer::Stream,
        None,
    )
    .expect("cross probe")
}

/// The output stream of `cross_probe` with `row_limit` as the most rows of one output frame.
fn cross_output(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build_rows: i64,
    probe_frame_rows: &[i64],
    row_limit: u64,
    target_bytes: Option<u64>,
) -> ResidentFrameStreamPayload {
    let BoundedCompiledJoinProbeState::CrossLazyStream(mut probe) =
        cross_probe(execution, node, build_rows, probe_frame_rows)
    else {
        panic!("a cross join defers its probe frames");
    };
    probe.row_limit = row_limit;
    cross_join_frame_stream_probe_to_payload(NodeId::from_index_for_test(2), node, probe, target_bytes)
}

/// `(l, r)` of every row of a delivered frame, with `-1` for a null `r`.
fn frame_pairs(frame: &ResidentGpuFrame) -> Vec<(i64, i64)> {
    let batch = frame.frame.frame().to_record_batch().expect("output download");
    let column = |name: &str| batch.column_by_name(name).expect("output column").as_primitive::<Int64Type>().clone();
    let (left, right) = (column("l"), column("r"));
    (0..batch.num_rows()).map(|row| (left.value(row), if right.is_null(row) { -1 } else { right.value(row) })).collect()
}

fn product(left_rows: i64, right_rows: i64) -> Vec<(i64, i64)> {
    (0..left_rows).flat_map(|left| (0..right_rows).map(move |right| (left, right))).collect()
}

/// Pulls every frame: the rows of each frame and all pairs, sorted.
fn drain(
    execution: &mut BoundedExecutionAttempt<'_>,
    mut outputs: ResidentFrameStreamPayload,
) -> (Vec<usize>, Vec<(i64, i64)>) {
    let (mut frame_rows, mut pairs) = (Vec::new(), Vec::new());
    while let Some(frame) = outputs.next_frame(execution) {
        let frame = frame.expect("cross join output");
        frame_rows.push(frame.frame.num_rows());
        pairs.extend(frame_pairs(&frame));
    }
    outputs.release_all(execution);
    pairs.sort_unstable();
    (frame_rows, pairs)
}

/// Every probe row meets every build row once, whichever side builds, and no output frame passes
/// the row limit. An empty probe frame gives an empty output frame.
fn a_product_over_the_row_limit_is_joined_in_probe_row_ranges() {
    for build_side in both_sides() {
        let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let node = keyless_node(JoinType::Cross, build_side, &both_sides());
        let outputs = cross_output(&mut execution, &node, 7, &[100, 0, 33], 50, None);
        assert_eq!(outputs.num_rows(), 7 * 133);
        let (frame_rows, pairs) = drain(&mut execution, outputs);
        assert_eq!(frame_rows.len(), 15 + 1 + 5, "seven probe rows make 49 of the 50 rows: {frame_rows:?}");
        assert!(frame_rows.iter().all(|rows| *rows <= 50), "{frame_rows:?}");
        let expected = if build_side == JoinSide::Left { product(7, 133) } else { product(133, 7) };
        assert_eq!(pairs, expected, "build {build_side}");
        assert_eq!(fixture.held_bytes(), held_before);
    }
}

/// A build of one row, or of none, gives one output frame per probe frame at any row limit.
fn a_build_of_at_most_one_row_gives_one_frame_per_probe_frame() {
    for build_side in both_sides() {
        for build_rows in [0, 1] {
            let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
            let mut execution = fixture.attempt();
            let node = keyless_node(JoinType::Cross, build_side, &both_sides());
            let outputs = cross_output(&mut execution, &node, build_rows, &[100, 0, 33], 10, Some(1));
            let (frame_rows, pairs) = drain(&mut execution, outputs);
            assert_eq!(frame_rows, [100, 0, 33].map(|rows| rows * build_rows as usize));
            let expected =
                if build_side == JoinSide::Left { product(build_rows, 133) } else { product(133, build_rows) };
            assert_eq!(pairs, expected, "build {build_side}");
        }
    }
}

/// A side without an output column still multiplies the rows of the other side, as the build and as
/// a probe that is cut into ranges.
fn a_side_without_output_columns_keeps_its_row_count() {
    for build_side in both_sides() {
        for output_side in both_sides() {
            let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
            let mut execution = fixture.attempt();
            let node = keyless_node(JoinType::Cross, build_side, &[output_side]);
            let mut outputs = cross_output(&mut execution, &node, 7, &[100, 33], 50, None);
            let mut values = Vec::new();
            while let Some(frame) = outputs.next_frame(&mut execution) {
                let batch = frame.expect("output").frame.frame().to_record_batch().expect("output download");
                assert_eq!(batch.num_columns(), 1);
                values.extend(batch.column(0).as_primitive::<Int64Type>().values().iter().copied());
            }
            values.sort_unstable();
            let (rows, copies) = if output_side == build_side { (7, 133) } else { (133, 7) };
            let expected = (0..rows).flat_map(|row| std::iter::repeat_n(row, copies)).collect::<Vec<i64>>();
            assert_eq!(values, expected, "build {build_side}, output {output_side}");
        }
    }
}

/// The output of a consumer that pulls frames is cut at the target bytes before a product runs.
fn a_product_over_the_target_bytes_is_cut_before_it_runs() {
    let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
    let mut execution = fixture.attempt();
    let node = keyless_node(JoinType::Cross, JoinSide::Right, &both_sides());
    let mut outputs = cross_output(&mut execution, &node, 1_000, &[1_000], COLUMN_ROWS, Some(MIB));
    let (mut frames, mut rows) = (0, 0);
    while let Some(frame) = outputs.next_frame(&mut execution) {
        let frame = frame.expect("cross join output");
        assert!(frame.device_bytes() <= MIB, "{} bytes", frame.device_bytes());
        frames += 1;
        rows += frame.frame.num_rows();
    }
    assert_eq!(rows, 1_000_000);
    assert!((16..=32).contains(&frames), "16 MB of output in {frames} frames");
    assert_eq!(fixture.rejections_and_cuts(), (0, 0));
}

/// A 64 MB product under a 32 MiB cap is rejected, cut in halves and delivered whole.
fn a_product_over_the_cap_is_delivered_in_halved_ranges() {
    let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let node = keyless_node(JoinType::Cross, JoinSide::Right, &both_sides());
    let outputs = cross_output(&mut execution, &node, 1_000, &[4_000], COLUMN_ROWS, None);
    let (frame_rows, pairs) = drain(&mut execution, outputs);
    assert!(frame_rows.len() > 1, "{frame_rows:?}");
    assert!(pairs == product(4_000, 1_000), "{} pairs", pairs.len());
    let (rejections, cuts) = fixture.rejections_and_cuts();
    assert!(rejections > 0 && cuts > 0, "{rejections} rejections, {cuts} cuts");
    assert_eq!(fixture.held_bytes(), held_before);
}

/// The product of one probe row that does not fit ends the stream with the rejection, the facts of
/// the range and nothing held.
fn a_product_of_one_probe_row_over_the_cap_reports_the_range() {
    let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let node = keyless_node(JoinType::Cross, JoinSide::Right, &both_sides());
    let mut outputs = cross_output(&mut execution, &node, 2_000_000, &[2], COLUMN_ROWS, None);
    let error = outputs.next_frame(&mut execution).expect("the rejection").map(|_| ()).expect_err("over the cap");
    assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded, "{error}");
    let fact = |key: &str| error.facts().get(key);
    assert_eq!(fact("retry_action"), Some("cross_join_probe_min_rows_reached"));
    assert_eq!(fact("resume_boundary"), Some("cross_join_probe_rows"));
    assert_eq!(fact("cross_join_probe_rows"), Some("1"));
    assert_eq!(fact("cross_join_probe_row_offset"), Some("0"));
    assert_eq!(fact("retry_attempt"), Some("2"));
    assert!(outputs.next_frame(&mut execution).is_none(), "the stream ended with the error");
    assert_eq!(fixture.held_bytes(), held_before, "the failed pull released the join");
}

/// A keyless left join gives each left row once with nulls when the right side is empty, and the
/// product otherwise, without concatenating its probe frames.
fn a_keyless_left_join_streams_with_an_empty_and_a_filled_build() {
    for build_rows in [0, 3] {
        let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let node = keyless_node(JoinType::Left, JoinSide::Right, &both_sides());
        let probe = cross_probe(&mut execution, &node, build_rows, &[100, 0, 33]);
        let output = execute_bounded_compiled_join_materialize_preserving_stream(
            &mut execution,
            NodeId::from_index_for_test(2),
            &node,
            probe,
        )
        .expect("left join output");
        let BoundedCompiledJoinMaterializeOutput::LazyStream(outputs) = output else {
            panic!("a pulled left join keeps a lazy output");
        };
        assert_eq!(outputs.num_rows(), 133 * build_rows.max(1) as u64);
        let (frame_rows, pairs) = drain(&mut execution, outputs);
        assert_eq!(frame_rows.len(), 3, "one output frame per probe frame");
        let expected = if build_rows == 0 { (0..133).map(|row| (row, -1)).collect() } else { product(133, build_rows) };
        assert_eq!(pairs, expected, "{build_rows} build rows");
        assert_eq!(fixture.held_bytes(), held_before);
    }
}

/// A probe stream without a frame gives an output stream without a frame, and releases the build.
fn a_probe_without_frames_gives_no_output_frame() {
    let fixture = CapFixture::new(CAP_BYTES, "cross_join_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let node = keyless_node(JoinType::Cross, JoinSide::Right, &both_sides());
    let outputs = cross_output(&mut execution, &node, 3, &[], COLUMN_ROWS, Some(MIB));
    assert_eq!(outputs.num_rows(), 0);
    let (frame_rows, _) = drain(&mut execution, outputs);
    assert!(frame_rows.is_empty());
    assert_eq!(fixture.held_bytes(), held_before);
}

#[test]
fn cross_join_probe_stream_cases() {
    run_named_cases(&[
        (
            "a_product_over_the_row_limit_is_joined_in_probe_row_ranges",
            a_product_over_the_row_limit_is_joined_in_probe_row_ranges,
        ),
        (
            "a_build_of_at_most_one_row_gives_one_frame_per_probe_frame",
            a_build_of_at_most_one_row_gives_one_frame_per_probe_frame,
        ),
        ("a_side_without_output_columns_keeps_its_row_count", a_side_without_output_columns_keeps_its_row_count),
        (
            "a_product_over_the_target_bytes_is_cut_before_it_runs",
            a_product_over_the_target_bytes_is_cut_before_it_runs,
        ),
        ("a_product_over_the_cap_is_delivered_in_halved_ranges", a_product_over_the_cap_is_delivered_in_halved_ranges),
        (
            "a_product_of_one_probe_row_over_the_cap_reports_the_range",
            a_product_of_one_probe_row_over_the_cap_reports_the_range,
        ),
        (
            "a_keyless_left_join_streams_with_an_empty_and_a_filled_build",
            a_keyless_left_join_streams_with_an_empty_and_a_filled_build,
        ),
        ("a_probe_without_frames_gives_no_output_frame", a_probe_without_frames_gives_no_output_frame),
    ]);
}

/// Needs no device.
#[test]
fn a_range_holds_the_probe_rows_whose_product_fits_the_row_limit_and_the_target_bytes() {
    let rows = |build_rows, row_limit, target_bytes, bytes_per_row: Option<u64>| {
        cross_join_range_rows(build_rows, row_limit, target_bytes, |rows| Ok(bytes_per_row.map(|bytes| bytes * rows)))
            .expect("range rows")
    };
    // At most one output row per probe row: the frame stays whole.
    assert_eq!(rows(0, 100, Some(1), Some(8)), None);
    assert_eq!(rows(1, 100, Some(1), Some(8)), None);
    // The row limit cuts, and a build over the limit still runs one probe row.
    assert_eq!(rows(7, 100, None, Some(8)), Some(14));
    assert_eq!(rows(101, 100, None, Some(8)), Some(1));
    // The target cuts further, and an output without a byte bound is cut by the row limit alone.
    assert_eq!(rows(10, 1_000, Some(800), Some(8)), Some(10));
    assert_eq!(rows(10, 1_000, Some(1), Some(8)), Some(1));
    assert_eq!(rows(10, 1_000, Some(800), None), Some(100));
}
