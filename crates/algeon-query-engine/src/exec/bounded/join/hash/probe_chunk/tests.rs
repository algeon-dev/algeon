//! Cases for a hash join probe chunk joined in row ranges, under a real query cap.
//!
//! The consumer downloads each delivered frame and drops it before the next pull, so the build,
//! the probe chunk, the gather maps of one row range and the slice being gathered are what counts
//! against the cap. The case on how many ranges replace a range needs no device: it gives the
//! match counts that a size pass would return.

use std::{collections::VecDeque, sync::Arc};

use arrow::{
    array::{Array, ArrayRef, AsArray, Int64Array, ListBuilder, StringBuilder},
    datatypes::Int64Type,
    record_batch::RecordBatch,
};
use cudf::testing::run_named_cases;
use query_planning::{
    capability::{JoinForm, JoinStrategy},
    error::{QueryError, QueryErrorCode},
    expr::ColumnRef,
    plan::{JoinKey, JoinOutputColumn, JoinSpec, JoinType},
    policy::PlanningPolicy,
};

use super::*;
use crate::exec::bounded::{
    BoundedCompiledJoinMaterializeOutput, JoinOutputConsumer,
    compiled::ResidentFrameStreamPayload,
    execute_bounded_compiled_join_build_from_resident_frame,
    execute_bounded_compiled_join_materialize_preserving_stream,
    execute_bounded_compiled_join_probe_from_resident_frame,
    join::cap_fixture::{CapFixture, upload},
};

const MIB: u64 = 1 << 20;
const CAP_BYTES: u64 = 32 * MIB;

/// The hidden DataFusion order columns of a source frame: a major ordinal and the row position.
const ORDER_COLUMNS: [&str; 2] = ["__algeon_native_df_order_0", "__algeon_native_df_order_1"];

/// `probe JOIN build ON k`, or the left join with `left`, building the right side, with the probe's
/// `id` and the build's `val`.
fn join(left: bool) -> JoinNode {
    let join_type = if left { JoinType::Left } else { JoinType::Inner };
    JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(
            join_type,
            vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
        )
        .with_build_side(JoinSide::Right)
        .with_output_projection(vec![
            JoinOutputColumn::left(ColumnRef::input(0, "id", "id"), "id"),
            JoinOutputColumn::right(ColumnRef::input(1, "val", "val"), "val"),
        ]),
    }
}

/// A frame of keys with one more Int64 column, named `value_name`, that holds each row's position.
/// With `order_columns` the frame also carries the hidden order columns of a source read.
fn keyed_rows(keys: &[Option<i64>], value_name: &str, order_columns: bool) -> RecordBatch {
    let position = || Arc::new(Int64Array::from_iter_values(0..keys.len() as i64)) as ArrayRef;
    let mut columns = vec![("k", Arc::new(Int64Array::from(keys.to_vec())) as ArrayRef), (value_name, position())];
    if order_columns {
        let major = Arc::new(Int64Array::from_iter_values(keys.iter().map(|_| 0))) as ArrayRef;
        columns.extend([(ORDER_COLUMNS[0], major), (ORDER_COLUMNS[1], position())]);
    }
    RecordBatch::try_from_iter(columns).expect("keyed batch")
}

/// The pulled output of `probe JOIN build`, started from one resident probe frame.
fn pulled_join(
    fixture: &CapFixture,
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build: &RecordBatch,
    probe: &RecordBatch,
) -> ResidentFrameStreamPayload {
    let node_id = NodeId::from_index_for_test(2);
    let build_input = upload(execution, build);
    let build = execute_bounded_compiled_join_build_from_resident_frame(
        execution,
        node_id,
        node,
        JoinForm::KeyedEqui,
        JoinStrategy::ReusableHashEqui,
        PlanningPolicy::default().keyed_hash_join,
        build_input,
    )
    .expect("hash build");
    let probe_input = upload(execution, probe);
    let probe = execute_bounded_compiled_join_probe_from_resident_frame(
        execution,
        node_id,
        node,
        build,
        probe_input,
        JoinOutputConsumer::Stream,
    )
    .expect("the probe counts the matches within the cap");
    let output = execute_bounded_compiled_join_materialize_preserving_stream(execution, node_id, node, probe)
        .expect("lazy join output");
    let BoundedCompiledJoinMaterializeOutput::LazyStream(outputs) = output else {
        panic!("a pulled probe keeps a lazy output");
    };
    assert!(fixture.held_bytes() > 0, "the build and the probe chunk are resident");
    outputs
}

/// `(id, val)` of every row of a delivered frame, with `-1` for the `val` of an unmatched probe
/// row. With order columns the frame's four hidden columns must name the same probe and build rows.
fn frame_pairs(frame: &ResidentGpuFrame, left: bool, order_columns: bool) -> Vec<(i64, i64)> {
    let batch = frame.frame.frame().to_record_batch().expect("output download");
    let column = |name: &str| -> Int64Array {
        let column = batch.column_by_name(name).unwrap_or_else(|| panic!("output column {name}: {:?}", batch.schema()));
        column.as_any().downcast_ref::<Int64Array>().expect("Int64 column").clone()
    };
    let (id, val) = (column("id"), column("val"));
    let pairs = (0..batch.num_rows())
        .map(|row| (id.value(row), if val.is_null(row) { -1 } else { val.value(row) }))
        .collect::<Vec<_>>();
    if order_columns {
        // An inner join lists its preserved side, the right one by default, first; a left join
        // lists left, then right.
        let (probe_first, build_first) = if left { (0, 2) } else { (2, 0) };
        let hidden = |index: usize| column(&format!("__algeon_native_df_order_{index}"));
        let (probe_row, build_row) = (hidden(probe_first + 1), hidden(build_first + 1));
        for (row, (id, val)) in pairs.iter().enumerate() {
            assert_eq!(probe_row.value(row), *id, "the hidden probe position names the output's probe row");
            let build_position = if build_row.is_null(row) { -1 } else { build_row.value(row) };
            assert_eq!(build_position, *val, "the hidden build position names the output's build row");
        }
    } else {
        assert_eq!(batch.num_columns(), 2);
    }
    pairs
}

/// The pairs of `probe JOIN build`, or of the left join with `left`, sorted.
fn expected_pairs(left: bool, build: &[Option<i64>], probe: &[Option<i64>]) -> Vec<(i64, i64)> {
    let mut pairs = Vec::new();
    for (id, probe_key) in probe.iter().enumerate() {
        let matched = pairs.len();
        if probe_key.is_some() {
            pairs.extend(
                build.iter().enumerate().filter(|(_, key)| *key == probe_key).map(|(val, _)| (id as i64, val as i64)),
            );
        }
        if left && pairs.len() == matched {
            pairs.push((id as i64, -1));
        }
    }
    pairs
}

/// Build rows of the skewed case: 500 rows of key 0, one row of each key from 1 to 40, three of
/// key 41 and one without a key.
fn skewed_build_keys() -> Vec<Option<i64>> {
    let mut keys = vec![Some(0); 500];
    keys.extend((1..=40).map(Some));
    keys.extend([Some(41), None, Some(41), Some(41)]);
    keys
}

/// An odd number of probe rows: every 97th has no key, the other even rows have key 0, and the odd
/// rows have keys 1 to 60, of which 42 to 60 match nothing.
fn skewed_probe_keys() -> Vec<Option<i64>> {
    (0..20_001_i64)
        .map(|row| match row {
            row if row % 97 == 0 => None,
            row if row % 2 == 0 => Some(0),
            row => Some(row % 60 + 1),
        })
        .collect()
}

/// A probe frame whose 4.9 million matches need 39 MB of gather maps, more than the 32 MiB cap, is
/// joined in row ranges without a rejection. The first frame arrives while the attempt holds less
/// than half the cap, the output passes through the cap several times over, and every pair of the
/// join arrives once with the hidden order columns of its two rows. A left join also gives each
/// unmatched probe row once.
fn a_skewed_probe_whose_gather_maps_exceed_the_cap_is_joined_in_row_ranges() {
    let (build_keys, probe_keys) = (skewed_build_keys(), skewed_probe_keys());
    let (build, probe) = (keyed_rows(&build_keys, "val", true), keyed_rows(&probe_keys, "id", true));
    for left in [false, true] {
        let expected = expected_pairs(left, &build_keys, &probe_keys);
        assert!(expected.len() as u64 * 8 > CAP_BYTES, "the maps of the whole frame exceed the cap");

        let fixture = CapFixture::new(CAP_BYTES, "hash_join_probe_chunk_tests");
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let mut outputs = pulled_join(&fixture, &mut execution, &join(left), &build, &probe);
        assert_eq!(outputs.num_rows(), expected.len() as u64, "the stream reports the counted matches");

        let mut pairs = Vec::with_capacity(expected.len());
        let (mut frames, mut delivered_bytes) = (0, 0);
        while let Some(frame) = outputs.next_frame(&mut execution) {
            let frame = frame.expect("join output");
            if frames == 0 {
                let held = fixture.held_bytes();
                assert!(held < CAP_BYTES / 2, "{held} bytes are held when the first frame arrives");
            }
            frames += 1;
            delivered_bytes += frame.device_bytes();
            pairs.extend(frame_pairs(&frame, left, true));
        }
        outputs.release_all(&mut execution);

        pairs.sort_unstable();
        assert!(pairs == expected, "left={left}: {} pairs delivered, {} expected", pairs.len(), expected.len());
        assert!(delivered_bytes > 2 * CAP_BYTES, "{delivered_bytes} bytes in {frames} frames");
        assert_eq!(fixture.rejections_and_cuts(), (0, 0), "the ranges are cut before a map is allocated");
        assert_eq!(fixture.held_bytes(), held_before);

        let snapshot = fixture.metrics().snapshot();
        let joins = snapshot.operators.iter().filter_map(|operator| operator.join.as_ref()).collect::<Vec<_>>();
        let [join] = joins.as_slice() else {
            panic!("the chunk records one join row, not {}", joins.len());
        };
        assert_eq!((join.probe_rows, join.output_rows), (probe_keys.len() as u64, expected.len() as u64));
        let matches = expected.iter().filter(|(_, val)| *val >= 0).count() as u64;
        let unmatched = expected.len() as u64 - matches;
        // One map entry per pair on each side, four bytes each.
        assert_eq!(join.gather_map_bytes, 8 * (matches + unmatched));
    }
}

/// A probe frame without a match gives an inner join one empty frame with the output columns, and
/// a left join each probe row once. The single range needs no row copy and no cut, and the probe
/// chunk is freed before the consumer takes the frame.
fn a_probe_without_matches_gives_one_empty_frame_or_its_unmatched_rows() {
    let build_keys = skewed_build_keys();
    let probe_keys = (0..1_001_i64).map(|row| (row % 5 != 0).then_some(1_000 + row % 7)).collect::<Vec<_>>();
    let (build, probe) = (keyed_rows(&build_keys, "val", false), keyed_rows(&probe_keys, "id", false));
    for left in [false, true] {
        let fixture = CapFixture::new(CAP_BYTES, "hash_join_probe_chunk_tests");
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let mut outputs = pulled_join(&fixture, &mut execution, &join(left), &build, &probe);
        let held_with_probe_chunk = fixture.held_bytes();
        let frame = outputs.next_frame(&mut execution).expect("one frame").expect("join output");
        let held_beside_frame = fixture.held_bytes() - frame.device_bytes();
        assert!(held_beside_frame < held_with_probe_chunk, "the probe chunk is freed with its last frame gathered");
        let mut pairs = frame_pairs(&frame, left, false);
        pairs.sort_unstable();
        assert_eq!(pairs, expected_pairs(left, &build_keys, &probe_keys));
        assert_eq!(pairs.len(), if left { probe_keys.len() } else { 0 });
        // The frame leaves the device here, before the release whose effect the case measures.
        drop(frame);
        assert!(outputs.next_frame(&mut execution).is_none(), "the chunk has one frame");
        outputs.release_all(&mut execution);
        assert_eq!(fixture.rejections_and_cuts(), (0, 0));
        assert_eq!(fixture.held_bytes(), held_before);
    }
}

/// A consumer that stops after the first frame releases the maps, the probe chunk and the build. A
/// cancellation after the first frame ends the stream at the next pull, with the same release.
fn a_consumer_that_stops_or_is_cancelled_after_a_frame_releases_the_chunk() {
    let (build_keys, probe_keys) = (skewed_build_keys(), skewed_probe_keys());
    let (build, probe) = (keyed_rows(&build_keys, "val", false), keyed_rows(&probe_keys, "id", false));
    let expected = expected_pairs(false, &build_keys, &probe_keys);
    for cancel in [false, true] {
        let fixture = CapFixture::new(CAP_BYTES, "hash_join_probe_chunk_tests");
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let mut outputs = pulled_join(&fixture, &mut execution, &join(false), &build, &probe);
        let first = outputs.next_frame(&mut execution).expect("a first frame").expect("join output");
        let first_pairs = frame_pairs(&first, false, false);
        assert!(!first_pairs.is_empty() && first_pairs.len() < expected.len(), "the first frame is a part");
        assert!(first_pairs.iter().all(|pair| expected.binary_search(pair).is_ok()));
        // The frame leaves the device here, before the release whose effect the case measures.
        drop(first);
        if cancel {
            execution.context().cancellation().cancel();
            let stopped = outputs.next_frame(&mut execution).expect("the stream reports the cancellation");
            let error = stopped.map(|_| ()).expect_err("no frame after the cancellation");
            assert_eq!(error.code(), QueryErrorCode::Cancelled);
            assert!(outputs.next_frame(&mut execution).is_none(), "the stream ended");
            assert_eq!(fixture.held_bytes(), held_before, "the failed pull released the join");
        }
        outputs.release_all(&mut execution);
        assert_eq!(fixture.held_bytes(), held_before);
    }
}

/// The list of strings in one build row: three or four short tags, one of them NULL in some rows,
/// and in every 50th row no list or an empty one.
fn tags(row: usize) -> Option<Vec<Option<String>>> {
    match row % 100 {
        0 => None,
        50 => Some(Vec::new()),
        _ => Some(
            (0..3 + row % 2)
                .map(|tag| (tag != 1 || !row.is_multiple_of(9)).then(|| format!("tag-{:06}", row * 7 + tag)))
                .collect(),
        ),
    }
}

/// A join that carries a list of strings gives each probe row the list of its build row, under a cap
/// of which the output takes more than a quarter. The slices of short lists hold close to the
/// target bytes: a bound that grows with the rows of the build cuts this output into hundreds of
/// slices.
fn a_join_with_short_string_lists_is_cut_by_its_bytes() {
    const BUILD_ROWS: usize = 2_000;
    const PROBE_ROWS: usize = 300_000;
    let mut lists = ListBuilder::new(StringBuilder::new());
    for row in 0..BUILD_ROWS {
        lists.append_option(tags(row));
    }
    let build_keys = Arc::new(Int64Array::from_iter_values(0..BUILD_ROWS as i64)) as ArrayRef;
    let build = RecordBatch::try_from_iter([("k", build_keys), ("val", Arc::new(lists.finish()) as ArrayRef)])
        .expect("build batch");
    // Every 11th probe row has a key without a build row.
    let build_row = |id: usize| (!id.is_multiple_of(11)).then_some(id * 7 % BUILD_ROWS);
    let probe_keys = (0..PROBE_ROWS).map(|id| Some(build_row(id).map_or(-1, |row| row as i64))).collect::<Vec<_>>();
    let probe = keyed_rows(&probe_keys, "id", false);
    for left in [false, true] {
        let fixture = CapFixture::new(CAP_BYTES, "hash_join_probe_chunk_tests");
        let mut execution = fixture.attempt();
        let target_bytes = reusable_hash_join_stream_target_output_bytes(&execution);
        let mut outputs = pulled_join(&fixture, &mut execution, &join(left), &build, &probe);

        let mut seen = vec![false; PROBE_ROWS];
        let (mut slices, mut delivered_bytes) = (0, 0);
        while let Some(frame) = outputs.next_frame(&mut execution) {
            let frame = frame.expect("join output");
            slices += 1;
            delivered_bytes += frame.device_bytes();
            let batch = frame.frame.frame().to_record_batch().expect("output download");
            let ids = batch.column_by_name("id").expect("id").as_primitive::<Int64Type>();
            let lists = batch.column_by_name("val").expect("val").as_list::<i32>();
            for row in 0..batch.num_rows() {
                let id = ids.value(row) as usize;
                assert!(!std::mem::replace(&mut seen[id], true), "left={left}: probe row {id} arrives twice");
                let list = lists.is_valid(row).then(|| {
                    let list = lists.value(row);
                    list.as_string::<i32>().iter().map(|tag| tag.map(str::to_owned)).collect::<Vec<_>>()
                });
                assert_eq!(list, build_row(id).and_then(tags), "left={left}: the list of probe row {id}");
            }
        }
        outputs.release_all(&mut execution);

        for (id, seen) in seen.iter().enumerate() {
            assert_eq!(*seen, left || build_row(id).is_some(), "left={left}: probe row {id}");
        }
        assert_eq!(fixture.rejections_and_cuts(), (0, 0));
        assert!(delivered_bytes > CAP_BYTES / 4, "{delivered_bytes} bytes");
        let fewest = delivered_bytes.div_ceil(target_bytes);
        assert!((fewest..=2 * fewest).contains(&slices), "left={left}: {slices} slices, {fewest} full ones");
    }
}

/// Build rows of the two-key case: 100,000 rows of key 1, then 400,000 of key 2.
const LIGHT_MATCHES: usize = 100_000;
const HEAVY_MATCHES: usize = 400_000;

fn two_key_build_keys() -> Vec<Option<i64>> {
    let mut keys = vec![Some(1); LIGHT_MATCHES];
    keys.resize(LIGHT_MATCHES + HEAVY_MATCHES, Some(2));
    keys
}

/// What a consumer of the two-key join saw.
struct Pulled {
    pairs: Vec<(i64, i64)>,
    frames: u64,
    /// The error that ended the stream, if one did.
    error: Option<QueryError>,
    rejections: u64,
    cuts: u64,
}

/// Pulls the join of `probe_keys` with the two-key build while a filler frame leaves `free_bytes`
/// of the cap, after checking that an error is the last thing the stream gives and that the join's
/// allocations are released.
fn pull_with_free_bytes(probe_keys: &[Option<i64>], free_bytes: u64) -> Pulled {
    let build = keyed_rows(&two_key_build_keys(), "val", false);
    let probe = keyed_rows(probe_keys, "id", false);
    let fixture = CapFixture::new(CAP_BYTES, "hash_join_probe_chunk_tests");
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let mut outputs = pulled_join(&fixture, &mut execution, &join(false), &build, &probe);
    let filler_rows = (CAP_BYTES - fixture.held_bytes() - free_bytes).div_ceil(8);
    let filler_column = Arc::new(Int64Array::from_iter_values(0..filler_rows as i64)) as ArrayRef;
    let filler = upload(&execution, &RecordBatch::try_from_iter([("filler", filler_column)]).expect("filler batch"));
    assert!(CAP_BYTES - fixture.held_bytes() <= free_bytes, "the filler leaves at most {free_bytes} bytes");

    let (mut pairs, mut frames, mut error) = (Vec::new(), 0, None);
    while let Some(frame) = outputs.next_frame(&mut execution) {
        match frame {
            Ok(frame) => {
                frames += 1;
                pairs.extend(frame_pairs(&frame, false, false));
            },
            Err(failure) => {
                error = Some(failure);
                assert!(outputs.next_frame(&mut execution).is_none(), "the stream ended with the error");
                assert_eq!(
                    fixture.held_bytes(),
                    filler.device_bytes() + held_before,
                    "the failed pull released the join"
                );
            },
        }
    }
    outputs.release_all(&mut execution);
    // The filler leaves the device here, before the release whose effect the case measures.
    drop(filler);
    assert_eq!(fixture.held_bytes(), held_before);
    pairs.sort_unstable();
    let (rejections, cuts) = fixture.rejections_and_cuts();
    Pulled { pairs, frames, error, rejections, cuts }
}

/// Asserts that `error` is the cap's rejection of probe rows `offset..offset + rows`, ended by
/// `action` on try `attempt`.
fn assert_range_rejected(error: &QueryError, action: &str, attempt: usize, offset: usize, rows: usize) {
    assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded, "{error}");
    assert_eq!(error.fact_value("retry_action"), Some(action), "{error}");
    assert_eq!(error.fact_value("resume_boundary"), Some("hash_join_probe_rows"));
    let facts = ["retry_attempt", "probe_row_offset", "probe_rows"].map(|fact| error.fact_value(fact));
    let expected = [attempt, offset, rows].map(|value| value.to_string());
    assert_eq!(facts, expected.each_ref().map(|value| Some(value.as_str())));
}

/// Two probe rows with 0.8 MB and 3.2 MB of gather maps, and 1.6 MB and 6.4 MB of output.
///
/// With 3.7 MB free, the maps of both rows are rejected, the range is cut, and each row is joined
/// once. The second row's maps leave room for a part of its output only: its first slice is cut,
/// and the later slices keep that size without another rejection. With 2.4 MB free, the first
/// row's pairs are delivered and the second row, which cannot be cut, ends the stream. A probe of
/// 64 light rows with 0.5 MB free is cut until the retry limit.
fn a_rejected_range_is_cut_and_ends_at_one_row_or_the_retry_limit() {
    let two_rows = [Some(1), Some(2)];
    let expected = expected_pairs(false, &two_key_build_keys(), &two_rows);

    let pulled = pull_with_free_bytes(&two_rows, 3_700_000);
    assert!(pulled.error.is_none(), "{:?}", pulled.error);
    assert!(pulled.pairs == expected, "{} pairs delivered, {} expected", pulled.pairs.len(), expected.len());
    assert!(pulled.cuts >= 2, "the range and a slice are cut: {} cuts", pulled.cuts);
    assert_eq!(pulled.rejections, pulled.cuts, "every rejection ends in a cut");
    assert!(pulled.frames > 4 * pulled.rejections, "{} frames, {} rejections", pulled.frames, pulled.rejections);

    let pulled = pull_with_free_bytes(&two_rows, 2_400_000);
    assert_range_rejected(
        &pulled.error.expect("the heavy row does not fit"),
        "hash_join_probe_min_rows_reached",
        2,
        1,
        1,
    );
    assert!(pulled.pairs == expected[..LIGHT_MATCHES], "{} pairs delivered before the failure", pulled.pairs.len());
    assert_eq!(pulled.rejections, pulled.cuts + 1, "the rejection of the one-row range is not cut");

    let pulled = pull_with_free_bytes(&[Some(1); 64], 500_000);
    assert_range_rejected(&pulled.error.expect("no range fits"), "retry_attempts_exhausted", 3, 0, 1);
    assert_eq!(pulled.frames, 0);
    assert_eq!((pulled.rejections, pulled.cuts), (3, 2), "the first range is cut twice, then rejected again");
}

const GIB: u64 = 1 << 30;

/// Replaces the ranges of a chunk of `rows` probe rows as the chunk's driver does, until the gather
/// maps of every range fit `target_bytes` or the range is one row. `pairs` gives the matches of a
/// range, in place of the size pass. Returns the ranges that are left.
///
/// Checks every replacement: the range did not fit, its replacements are two or more non-empty
/// ranges that cover it in order, and their count follows its matches, not its rows.
fn replaced_until_the_maps_fit(
    rows: usize,
    target_bytes: u64,
    pairs: impl Fn(&Range<usize>) -> usize,
) -> Vec<Range<usize>> {
    // One match takes an INT32 entry in each of the two maps, and a map holds no more entries
    // than libcudf's row limit.
    let fitting_pairs = (target_bytes / 8).min(i32::MAX as u64);
    let mut pending = VecDeque::new();
    pending.push_back(0..rows);
    let mut left = Vec::new();
    while let Some(range) = pending.pop_front() {
        let range_pairs = pairs(&range);
        let unit = ProbeRows { rows: range.clone(), attempt: 1, pairs: None };
        let Some(replacements) = ranges_within_map_target(&unit, range_pairs, target_bytes) else {
            assert!(
                range_pairs as u64 <= fitting_pairs || range.len() == 1,
                "rows {range:?} with {range_pairs} matches are left, over {fitting_pairs} matches"
            );
            left.push(range);
            continue;
        };
        assert!(range_pairs as u64 > fitting_pairs, "rows {range:?} fit with {range_pairs} matches");
        // About two ranges for each pair of maps the matches would fill.
        let most = (range_pairs as u64).div_ceil(fitting_pairs.max(1)).saturating_mul(2).saturating_add(2);
        assert!(
            (2..=most).contains(&(replacements.len() as u64)),
            "{} ranges replace rows {range:?} with {range_pairs} matches; {fitting_pairs} matches fit",
            replacements.len()
        );
        let mut next = range.start;
        for replacement in &replacements {
            assert_eq!(replacement.rows.start, next, "the ranges that replace {range:?} are in order");
            assert!(!replacement.rows.is_empty(), "an empty range replaces {range:?}");
            next = replacement.rows.end;
        }
        assert_eq!(next, range.end, "the ranges that replace {range:?} cover it");
        for replacement in replacements.into_iter().rev() {
            pending.push_front(replacement.rows);
        }
    }
    assert_eq!(left.first().map(|range| range.start), Some(0));
    assert_eq!(left.last().map(|range| range.end), Some(rows));
    assert!(left.windows(2).all(|pair| pair[0].end == pair[1].start), "the ranges left cover the chunk in order");
    left
}

/// The number of ranges that replace a range follows its matches on both sides of the most matches
/// one pair of gather maps can hold, whether the byte target or libcudf's row limit is the smaller
/// bound, for matches spread over the rows and for matches on a few rows.
#[test]
fn the_ranges_that_replace_a_range_follow_its_matches_across_the_gather_map_row_limit() {
    const ROWS: usize = 4096;
    let row_limit = i32::MAX as usize;
    let spread = |total: usize| {
        let before = move |row: usize| (total as u128 * row as u128 / ROWS as u128) as usize;
        move |range: &Range<usize>| before(range.end) - before(range.start)
    };
    let on_leading_rows = |heavy_rows: usize, matches: usize| {
        move |range: &Range<usize>| range.end.min(heavy_rows).saturating_sub(range.start) * matches
    };

    // A quarter of a 12 GiB grant, where the bytes bound the matches of a range, and of a 90 GiB
    // grant, where the row limit does.
    for target_bytes in [3 * GIB, 45 * GIB / 2] {
        for total in [row_limit, row_limit + 1, 2 * row_limit, usize::MAX] {
            replaced_until_the_maps_fit(ROWS, target_bytes, spread(total));
        }
        // 32 leading rows of which several fit a range, then 32 rows that each pass the byte
        // target of the smaller grant and are left as one-row ranges.
        replaced_until_the_maps_fit(ROWS, target_bytes, on_leading_rows(32, 1 << 27));
        replaced_until_the_maps_fit(ROWS, target_bytes, on_leading_rows(32, 1 << 29));
    }

    // A target below one match still ends: at one-row ranges.
    let left = replaced_until_the_maps_fit(4, 1, |range| usize::from(range.contains(&2)));
    assert!(left.contains(&(2..3)));
}

#[test]
fn hash_join_probe_chunk_cases() {
    run_named_cases(&[
        (
            "exec::bounded::join::hash::probe_chunk::tests::a_skewed_probe_whose_gather_maps_exceed_the_cap_is_joined_in_row_ranges",
            a_skewed_probe_whose_gather_maps_exceed_the_cap_is_joined_in_row_ranges,
        ),
        (
            "exec::bounded::join::hash::probe_chunk::tests::a_probe_without_matches_gives_one_empty_frame_or_its_unmatched_rows",
            a_probe_without_matches_gives_one_empty_frame_or_its_unmatched_rows,
        ),
        (
            "exec::bounded::join::hash::probe_chunk::tests::a_consumer_that_stops_or_is_cancelled_after_a_frame_releases_the_chunk",
            a_consumer_that_stops_or_is_cancelled_after_a_frame_releases_the_chunk,
        ),
        (
            "exec::bounded::join::hash::probe_chunk::tests::a_join_with_short_string_lists_is_cut_by_its_bytes",
            a_join_with_short_string_lists_is_cut_by_its_bytes,
        ),
        (
            "exec::bounded::join::hash::probe_chunk::tests::a_rejected_range_is_cut_and_ends_at_one_row_or_the_retry_limit",
            a_rejected_range_is_cut_and_ends_at_one_row_or_the_retry_limit,
        ),
    ]);
}
