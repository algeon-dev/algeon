//! Cases for a streamed projection that delivers a frame in row ranges, under a real query cap.
//!
//! Each case projects frames that are uploaded one per pull. The consumer downloads an output
//! and drops it before the next pull, so only the input frame and the range being projected
//! count against the cap.

use std::{
    ops::Range,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow::{
    array::{Array, ArrayRef, Int64Array, StringArray},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::RecordBatch,
};
use cudf::{ExecutionBudgetRequest, testing::run_named_cases};
use query_planning::{
    error::QueryErrorCode,
    execution_contracts::MemoryControlPolicy,
    expr::{BinaryOp, Expr, LiteralValue},
    plan::{PlanNode, ProjectionOutput, QueryPlanBuilder},
    source::{GpuResidentSource, SourceNode},
};
use query_runtime::runtime::{ReadAheadRelease, StandaloneConfig};

use super::*;
use crate::exec::{ExecutionContext, ExecutionMetrics, bounded::observe_device_memory_bytes};

const MIB: u64 = 1 << 20;
const CAP_BYTES: u64 = 32 * MIB;
/// Sums the Int64 projection adds to its two input columns.
const SUMS: i64 = 24;
/// Rows of an Int64 frame whose whole projection needs 42 MB and each half 24 MB with the frame.
const WIDE_ROWS: i64 = 200_001;
/// Copies the string projection makes of its string column.
const COPIES: usize = 10;
const STRING_BYTES: usize = 250;
/// Rows of a string frame whose second half holds every string byte, 4 MB. The whole projection
/// needs 44 MB, the second half 48 MB with its copy, and a quarter 26 MB.
const SKEWED_ROWS: i64 = 32_000;

struct Fixture {
    context: ExecutionContext,
    metrics: ExecutionMetrics,
}

impl Fixture {
    fn new() -> Self {
        Self::with_retry_attempts(MemoryControlPolicy::DEFAULT_MAX_RETRY_ATTEMPTS)
    }

    fn with_retry_attempts(max_retry_attempts: usize) -> Self {
        let memory_control_policy = MemoryControlPolicy {
            device_budget_bytes: CAP_BYTES,
            max_retry_attempts,
            ..StandaloneConfig::default().memory_control_policy
        };
        let config = StandaloneConfig { memory_control_policy, ..StandaloneConfig::default() };
        Self {
            context: ExecutionContext::standalone(config).expect("standalone execution context"),
            metrics: ExecutionMetrics::detached("streamed_projection_tests"),
        }
    }

    fn attempt(&self) -> BoundedExecutionAttempt<'_> {
        BoundedExecutionAttempt::new(&self.context, CAP_BYTES, &self.metrics)
    }

    /// Device bytes the allocations of this context hold now.
    fn held_bytes(&self) -> u64 {
        let token = self.context.execution_budget_token(ExecutionBudgetRequest::new(1)).expect("budget token");
        token.reservation_usage().expect("reservation usage").current_bytes
    }

    /// Query-cap rejections, and the rejected units that were cut.
    fn rejections_and_cuts(&self) -> (u64, u64) {
        let snapshot = self.metrics.snapshot();
        (snapshot.retry_resource_exhausted_count, snapshot.retry_count)
    }
}

fn upload(execution: &BoundedExecutionAttempt<'_>, batch: &RecordBatch) -> Result<ResidentGpuFrame> {
    let runtime = execution.context().runtime()?;
    let frame = GpuDataFrame::new(DataFrame::from_record_batch(&runtime, batch).expect("frame upload"));
    let bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
}

/// Uploads one batch per pull and counts the releases the stream asks of it.
struct Uploads {
    batches: std::vec::IntoIter<RecordBatch>,
    releases: Arc<AtomicUsize>,
}

impl ResidentFrameStreamSource for Uploads {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let batch = self.batches.next()?;
        Some(upload(execution, &batch))
    }

    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {
        self.releases.fetch_add(1, Ordering::SeqCst);
    }

    fn alias(&self) -> Option<Box<dyn ResidentFrameStreamSource>> {
        Some(Box::new(Self { batches: self.batches.clone(), releases: Arc::clone(&self.releases) }))
    }
}

/// One projection with its input schema and the stream it maps.
struct Case {
    input_schema: SchemaRef,
    node_id: NodeId,
    projection: ProjectionNode,
}

impl Case {
    fn new(input: &[(&str, DataType, bool)], outputs: Vec<(Expr, &str, DataType)>) -> Self {
        let fields = input.iter().map(|(name, data_type, nullable)| Field::new(*name, data_type.clone(), *nullable));
        let input_schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        let outputs = outputs
            .into_iter()
            .map(|(expr, name, data_type)| ProjectionOutput::new(expr, Field::new(name, data_type, true)))
            .collect();
        let mut builder = QueryPlanBuilder::new();
        let source =
            builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", Arc::clone(&input_schema))));
        let node_id = builder.add_projection(source, outputs).expect("projection");
        let plan = builder.finish_gpu_resident(node_id).expect("plan");
        let PlanNode::Projection(projection) = &plan.node(node_id).expect("plan node").kind else {
            panic!("the plan has the projection it was built from");
        };
        Self { input_schema, node_id, projection: projection.clone() }
    }

    /// `id`, and [`SUMS`] columns `v + k` over a nullable `v`.
    fn sums() -> Self {
        let names = (0..SUMS).map(|k| format!("w{k}")).collect::<Vec<_>>();
        let mut outputs = vec![(Expr::column("id"), "id", DataType::Int64)];
        outputs.extend(names.iter().zip(0..).map(|(name, k)| {
            let sum = Expr::binary(Expr::column("v"), BinaryOp::Add, Expr::literal(LiteralValue::Int64(k)));
            (sum, name.as_str(), DataType::Int64)
        }));
        Self::new(&[("id", DataType::Int64, false), ("v", DataType::Int64, true)], outputs)
    }

    /// `id`, and [`COPIES`] upper-case copies of `s`.
    fn upper_copies() -> Self {
        let names = (0..COPIES).map(|k| format!("u{k}")).collect::<Vec<_>>();
        let mut outputs = vec![(Expr::column("id"), "id", DataType::Int64)];
        outputs
            .extend(names.iter().map(|name| (Expr::Upper(Box::new(Expr::column("s"))), name.as_str(), DataType::Utf8)));
        Self::new(&[("id", DataType::Int64, false), ("s", DataType::Utf8, false)], outputs)
    }

    /// Rows `ids` of the [`Self::sums`] input: `v` is three times `id`, and NULL on every seventh row.
    fn sum_rows(&self, ids: Range<i64>) -> RecordBatch {
        let v = ids.clone().map(|id| (id % 7 != 3).then_some(id * 3)).collect::<Int64Array>();
        let columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(ids)), Arc::new(v)];
        RecordBatch::try_new(Arc::clone(&self.input_schema), columns).expect("input batch")
    }

    /// Rows `ids` of the [`Self::upper_copies`] input, with a string of `bytes(id)` bytes each.
    fn string_rows(&self, ids: Range<i64>, bytes: impl Fn(i64) -> usize) -> RecordBatch {
        let padded = |id: i64| {
            let mut string = id.to_string();
            string.extend(std::iter::repeat_n('x', bytes(id).saturating_sub(string.len())));
            Some(string)
        };
        let s = ids.clone().map(padded).collect::<StringArray>();
        let columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(ids)), Arc::new(s)];
        RecordBatch::try_new(Arc::clone(&self.input_schema), columns).expect("input batch")
    }

    /// [`SKEWED_ROWS`] rows whose first half has one-byte strings and whose second half has the rest.
    fn skewed_rows(&self) -> RecordBatch {
        self.string_rows(0..SKEWED_ROWS, |id| if id < SKEWED_ROWS / 2 { 1 } else { STRING_BYTES })
    }

    /// The projection over `batches`, uploaded one per pull, with the count of input releases.
    fn stream(&self, batches: Vec<RecordBatch>) -> (ResidentFrameStreamPayload, Arc<AtomicUsize>) {
        let releases = Arc::new(AtomicUsize::new(0));
        let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>() as u64;
        let source = Uploads { batches: batches.into_iter(), releases: Arc::clone(&releases) };
        let input = ResidentFrameStreamPayload::from_producer(
            None,
            None,
            rows,
            self.input_schema.fields().len(),
            Box::new(source),
        );
        (map_projection_resident_frame_stream(self.node_id, input, self.projection.clone()), releases)
    }
}

/// The next output, downloaded and dropped from the device.
fn pull(
    stream: &mut ResidentFrameStreamPayload,
    execution: &mut BoundedExecutionAttempt<'_>,
) -> Option<Result<RecordBatch>> {
    let frame = stream.next_frame(execution)?;
    Some(frame.map(|frame| frame.frame.frame().to_record_batch().expect("output download")))
}

fn drain(stream: &mut ResidentFrameStreamPayload, execution: &mut BoundedExecutionAttempt<'_>) -> Vec<RecordBatch> {
    std::iter::from_fn(|| pull(stream, execution)).map(|output| output.expect("output frame")).collect()
}

fn rows(outputs: &[RecordBatch]) -> Vec<usize> {
    outputs.iter().map(RecordBatch::num_rows).collect()
}

fn int64_column(batch: &RecordBatch, index: usize) -> &Int64Array {
    batch.column(index).as_any().downcast_ref().expect("Int64 column")
}

/// Asserts that `outputs` hold the rows `ids` once each and in order, with every sum of the row.
fn assert_sums(outputs: &[RecordBatch], ids: Range<i64>) {
    let mut expected = ids.clone();
    for output in outputs {
        assert_eq!(output.num_columns(), 1 + SUMS as usize);
        let id = int64_column(output, 0);
        let sums = (0..SUMS).map(|k| int64_column(output, 1 + k as usize)).collect::<Vec<_>>();
        for row in 0..output.num_rows() {
            let row_id = id.value(row);
            assert_eq!(Some(row_id), expected.next(), "row ids are delivered once and in order");
            for (k, sum) in (0..).zip(&sums) {
                let value = (!sum.is_null(row)).then(|| sum.value(row));
                assert_eq!(value, (row_id % 7 != 3).then_some(row_id * 3 + k), "row {row_id}, sum {k}");
            }
        }
    }
    assert_eq!(expected.next(), None, "rows {ids:?} are all delivered");
}

/// Asserts that `outputs` hold the rows `ids` of `input` once each and in order, in upper case.
fn assert_upper_copies(outputs: &[RecordBatch], input: &RecordBatch, ids: Range<i64>) {
    let strings: &StringArray = input.column(1).as_any().downcast_ref().expect("string column");
    let first_id = int64_column(input, 0).value(0);
    let mut expected = ids.clone();
    for output in outputs {
        let id = int64_column(output, 0);
        for row in 0..output.num_rows() {
            let row_id = id.value(row);
            assert_eq!(Some(row_id), expected.next(), "row ids are delivered once and in order");
            let upper = strings.value((row_id - first_id) as usize).to_uppercase();
            for copy in 1..=COPIES {
                let copies: &StringArray = output.column(copy).as_any().downcast_ref().expect("string column");
                assert_eq!(copies.value(row), upper, "row {row_id}, copy {copy}");
            }
        }
    }
    assert_eq!(expected.next(), None, "rows {ids:?} are all delivered");
}

/// A frame whose whole projection the cap rejects is delivered as its two halves, an odd row count
/// and NULLs included. An empty frame and a frame that fits are one output each, and nothing is
/// rejected for them. The stream releases its input once, at exhaustion.
fn a_frame_the_cap_rejects_whole_is_delivered_in_halves() {
    let case = Case::sums();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let (mut stream, releases) =
        case.stream(vec![case.sum_rows(0..0), case.sum_rows(0..WIDE_ROWS), case.sum_rows(WIDE_ROWS..WIDE_ROWS + 1000)]);

    let outputs = drain(&mut stream, &mut execution);

    assert_eq!(rows(&outputs), [0, 100_000, 100_001, 1000]);
    assert_sums(&outputs, 0..WIDE_ROWS + 1000);
    assert_eq!(fixture.rejections_and_cuts(), (1, 1), "one rejection of the whole frame, cut once");
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    stream.release_all(&mut execution);
    assert_eq!(releases.load(Ordering::SeqCst), 1, "the release after exhaustion releases nothing twice");
    assert_eq!(fixture.held_bytes(), held_before);
}

/// The second half holds every long string, so it is rejected again after the first half is
/// delivered, and is delivered as two quarters.
fn a_half_the_cap_still_rejects_is_cut_again() {
    let case = Case::upper_copies();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let input = case.skewed_rows();
    let (mut stream, _releases) = case.stream(vec![input.clone()]);

    let outputs = drain(&mut stream, &mut execution);

    assert_eq!(rows(&outputs), [16_000, 8_000, 8_000]);
    assert_upper_copies(&outputs, &input, 0..SKEWED_ROWS);
    assert_eq!(fixture.rejections_and_cuts(), (2, 2), "the frame and its second half are each rejected and cut once");
}

/// A read ahead the attempt can release, holding a frame until it is asked to.
struct HeldReadAhead(Mutex<Option<ResidentGpuFrame>>);

impl ReadAheadRelease for HeldReadAhead {
    fn release(&self) -> bool {
        self.0.lock().expect("held read ahead").take().is_some()
    }
}

/// A projection that fits once the attempt's read ahead is released runs the same rows again and
/// delivers one frame: the rejection is counted, and nothing is cut.
fn a_rejection_that_releases_read_ahead_projects_the_whole_frame_again() {
    let case = Case::sums();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    // 25 MB for the whole projection of this frame, beside 16 MB that a read ahead holds.
    let rows_that_fit = 120_000;
    let read_ahead = upload(&execution, &case.sum_rows(0..1_000_000)).expect("read-ahead frame");
    let read_ahead = Arc::new(HeldReadAhead(Mutex::new(Some(read_ahead))));
    let entry: Weak<dyn ReadAheadRelease> = Arc::downgrade(&(Arc::clone(&read_ahead) as Arc<dyn ReadAheadRelease>));
    fixture.context.register_read_ahead(entry);
    let (mut stream, _releases) = case.stream(vec![case.sum_rows(0..rows_that_fit)]);

    let outputs = drain(&mut stream, &mut execution);

    assert_eq!(rows(&outputs), [rows_that_fit as usize]);
    assert_sums(&outputs, 0..rows_that_fit);
    assert!(read_ahead.0.lock().expect("held read ahead").is_none(), "the rejection released the read ahead");
    assert_eq!(fixture.rejections_and_cuts(), (1, 0));
}

/// A cancellation after the first half is delivered ends the frame with the cancellation, and a
/// consumer that stops after one half leaves the other unprojected. Both releases free the frame.
fn a_frame_abandoned_between_halves_is_released() {
    let case = Case::sums();
    for cancel in [true, false] {
        let fixture = Fixture::new();
        let mut execution = fixture.attempt();
        let held_before = fixture.held_bytes();
        let (mut stream, releases) = case.stream(vec![case.sum_rows(0..WIDE_ROWS), case.sum_rows(0..1000)]);

        let first = pull(&mut stream, &mut execution).expect("first half").expect("first half");
        assert_sums(&[first], 0..WIDE_ROWS / 2);
        assert!(fixture.held_bytes() >= held_before + 16 * WIDE_ROWS as u64, "the frame waits for its second half");
        if cancel {
            fixture.context.cancellation().cancel();
            let error = pull(&mut stream, &mut execution).expect("the frame has rows left").expect_err("cancelled");
            assert_eq!(error.code(), QueryErrorCode::Cancelled);
        }
        stream.release_all(&mut execution);

        assert_eq!(fixture.held_bytes(), held_before, "cancel {cancel}");
        assert_eq!(releases.load(Ordering::SeqCst), 1, "cancel {cancel}");
        assert_eq!(fixture.rejections_and_cuts(), (1, 1), "cancel {cancel}");
    }
}

/// A cursor taken between the halves of a frame starts at the second half, like the cursor it
/// was taken from.
fn an_alias_taken_between_halves_delivers_the_rows_not_yet_delivered() {
    let case = Case::sums();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let frames = [case.sum_rows(0..WIDE_ROWS), case.sum_rows(WIDE_ROWS..WIDE_ROWS + 1000)]
        .map(|batch| upload(&execution, &batch).expect("input frame"));
    let input = ResidentFrameStreamPayload::new(frames.into());
    let mut stream = map_projection_resident_frame_stream(case.node_id, input, case.projection);

    let first = pull(&mut stream, &mut execution).expect("first half").expect("first half");
    assert_eq!(first.num_rows(), 100_000);
    let mut alias = stream.try_alias().expect("resident frames can be read again");

    for cursor in [&mut alias, &mut stream] {
        let outputs = drain(cursor, &mut execution);
        assert_eq!(rows(&outputs), [100_001, 1000]);
        assert_sums(&outputs, WIDE_ROWS / 2..WIDE_ROWS + 1000);
    }
    alias.release_all(&mut execution);
    stream.release_all(&mut execution);
}

/// The cap's rejection is returned with the projection's node and the reason no smaller range
/// ran: one row is left, or the rows were already tried as often as the policy allows.
fn a_rejection_that_cannot_be_cut_is_returned_with_its_node() {
    let case = Case::upper_copies();
    let node_id = case.node_id.to_string();

    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let (mut stream, _releases) = case.stream(vec![case.string_rows(0..1, |_| 6 * MIB as usize)]);
    let error = pull(&mut stream, &mut execution).expect("one row").expect_err("ten copies of 6 MB exceed the cap");
    assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
    assert_eq!(error.fact_value("retry_action"), Some("projection_min_rows_reached"));
    assert_eq!(error.fact_value("resume_boundary"), Some("streamed_projection"));
    assert_eq!(error.fact_value("node_id"), Some(node_id.as_str()));
    assert_eq!(fixture.rejections_and_cuts(), (1, 0));
    stream.release_all(&mut execution);

    // Two attempts allow one cut, and the second half of the skewed frame needs two.
    let fixture = Fixture::with_retry_attempts(2);
    let mut execution = fixture.attempt();
    let (mut stream, _releases) = case.stream(vec![case.skewed_rows()]);
    let first = pull(&mut stream, &mut execution).expect("first half").expect("first half");
    assert_eq!(first.num_rows(), 16_000);
    let error = pull(&mut stream, &mut execution).expect("second half").expect_err("the second half is rejected");
    assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
    assert_eq!(error.fact_value("retry_action"), Some("retry_attempts_exhausted"));
    assert_eq!(error.fact_value("node_id"), Some(node_id.as_str()));
    assert_eq!(error.fact_value("projection_row_offset"), Some("16000"));
    assert_eq!(error.fact_value("projection_rows"), Some("16000"));
    assert_eq!(fixture.rejections_and_cuts(), (2, 1));
    stream.release_all(&mut execution);
}

/// After two frames in a row were rejected whole and cut, the later frames of the stream start at
/// the row range that ran, and are not rejected.
fn frames_after_two_cut_frames_start_at_the_row_range_that_ran() {
    let case = Case::sums();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let frames = 4;
    let (mut stream, _releases) =
        case.stream((0..frames).map(|frame| case.sum_rows(frame * WIDE_ROWS..(frame + 1) * WIDE_ROWS)).collect());

    let outputs = drain(&mut stream, &mut execution);

    // 100,000 rows ran in each cut frame, so a later frame is three equal ranges of at most that.
    assert_eq!(rows(&outputs), [100_000, 100_001, 100_000, 100_001, 66_667, 66_667, 66_667, 66_667, 66_667, 66_667]);
    assert_sums(&outputs, 0..frames * WIDE_ROWS);
    assert_eq!(fixture.rejections_and_cuts(), (2, 2), "only the first two frames are rejected");
}

/// Two frames of long strings lower the row cap to a quarter of a frame, and the frame of short
/// strings after them, which fits whole, starts as twenty ranges under that cap. A cursor taken
/// after the first range delivers the other nineteen, and the cursor it was taken from frees the
/// frame when its consumer stops there.
fn ranges_a_low_row_cap_leaves_unstarted_go_to_an_alias_and_are_freed_on_an_early_stop() {
    let case = Case::upper_copies();
    let fixture = Fixture::new();
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    let skewed = |first: i64| {
        case.string_rows(first..first + SKEWED_ROWS, |id| if id - first < SKEWED_ROWS / 2 { 1 } else { STRING_BYTES })
    };
    let narrow_ids = 2 * SKEWED_ROWS..2 * SKEWED_ROWS + 160_000;
    let narrow = case.string_rows(narrow_ids.clone(), |_| 1);
    let (mut stream, releases) = case.stream(vec![skewed(0), skewed(SKEWED_ROWS), narrow.clone()]);

    let long = (0..6).map(|_| pull(&mut stream, &mut execution).expect("range").expect("range")).collect::<Vec<_>>();
    assert_eq!(rows(&long), [16_000, 8_000, 8_000, 16_000, 8_000, 8_000]);
    let first = pull(&mut stream, &mut execution).expect("first range").expect("first range");
    assert_upper_copies(std::slice::from_ref(&first), &narrow, narrow_ids.start..narrow_ids.start + 8_000);

    let mut alias = stream.try_alias().expect("the uploads can be read again");
    let rest = drain(&mut alias, &mut execution);
    assert_eq!(rows(&rest), [8_000; 19]);
    assert_upper_copies(&rest, &narrow, narrow_ids.start + 8_000..narrow_ids.end);
    assert_eq!(fixture.rejections_and_cuts(), (4, 4), "the frame of short strings is not rejected");

    alias.release_all(&mut execution);
    stream.release_all(&mut execution);
    assert_eq!(releases.load(Ordering::SeqCst), 2, "the alias at exhaustion, and the cursor that stopped early");
    assert_eq!(fixture.held_bytes(), held_before);
}

/// Under a row cap a frame starts as three ranges, and the query cap rejects the second beyond
/// the retry limit. The rejection ends the frame: the third range, which fits, is not delivered
/// after it.
fn a_rejection_in_one_range_of_a_capped_frame_drops_the_ranges_behind_it() {
    let case = Case::upper_copies();
    let fixture = Fixture::with_retry_attempts(2);
    let mut execution = fixture.attempt();
    let held_before = fixture.held_bytes();
    // Half of a frame of these strings fits, so two of them put the cap at 8,000 rows.
    let long = |first: i64| case.string_rows(first..first + 16_000, |_| STRING_BYTES);
    // 8 MB of strings in the middle 8,000 rows: half of them is rejected with its ten copies.
    let dense_middle = case.string_rows(32_000..56_000, |id| if (40_000..48_000).contains(&id) { 1000 } else { 1 });
    let (mut stream, releases) = case.stream(vec![long(0), long(16_000), dense_middle.clone()]);

    let outputs = (0..5).map(|_| pull(&mut stream, &mut execution).expect("range").expect("range")).collect::<Vec<_>>();
    assert_eq!(rows(&outputs), [8_000; 5]);
    assert_upper_copies(&outputs[4..], &dense_middle, 32_000..40_000);
    let error = pull(&mut stream, &mut execution).expect("second range").expect_err("the second range is rejected");
    assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
    assert_eq!(error.fact_value("retry_action"), Some("retry_attempts_exhausted"));
    assert_eq!(error.fact_value("projection_row_offset"), Some("8000"));
    assert_eq!(error.fact_value("projection_rows"), Some("4000"));
    assert_eq!(fixture.rejections_and_cuts(), (4, 3), "each long frame once, and the second range and its half");

    assert!(pull(&mut stream, &mut execution).is_none(), "the third range is dropped with the frame");
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.held_bytes(), held_before);
}

#[test]
fn streamed_projection_row_range_cases() {
    run_named_cases(&[
        (
            "exec::bounded::compiled::frame_stream::tests::a_frame_the_cap_rejects_whole_is_delivered_in_halves",
            a_frame_the_cap_rejects_whole_is_delivered_in_halves,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::a_half_the_cap_still_rejects_is_cut_again",
            a_half_the_cap_still_rejects_is_cut_again,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::a_rejection_that_releases_read_ahead_projects_the_whole_frame_again",
            a_rejection_that_releases_read_ahead_projects_the_whole_frame_again,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::a_frame_abandoned_between_halves_is_released",
            a_frame_abandoned_between_halves_is_released,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::an_alias_taken_between_halves_delivers_the_rows_not_yet_delivered",
            an_alias_taken_between_halves_delivers_the_rows_not_yet_delivered,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::a_rejection_that_cannot_be_cut_is_returned_with_its_node",
            a_rejection_that_cannot_be_cut_is_returned_with_its_node,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::frames_after_two_cut_frames_start_at_the_row_range_that_ran",
            frames_after_two_cut_frames_start_at_the_row_range_that_ran,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::ranges_a_low_row_cap_leaves_unstarted_go_to_an_alias_and_are_freed_on_an_early_stop",
            ranges_a_low_row_cap_leaves_unstarted_go_to_an_alias_and_are_freed_on_an_early_stop,
        ),
        (
            "exec::bounded::compiled::frame_stream::tests::a_rejection_in_one_range_of_a_capped_frame_drops_the_ranges_behind_it",
            a_rejection_in_one_range_of_a_capped_frame_drops_the_ranges_behind_it,
        ),
    ]);
}
