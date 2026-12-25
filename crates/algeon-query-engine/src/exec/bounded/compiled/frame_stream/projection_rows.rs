//! Row ranges of one input frame of a streamed projection.
//!
//! A projection can widen a frame many times over, and nothing sizes its output before it runs.
//! When the query cap rejects the projection of a whole frame, the frame stays resident and its
//! rows are projected in ranges, one range per pull, so the consumer takes each output before the
//! next one is built. A projected row depends only on its own input row, so the outputs of the
//! ranges in order are the output of the frame.
//!
//! The first run shares the input's columns. A row range is copied first, because
//! `DataFrame::slice` copies every column, and the copy and its projection both count against the
//! query cap. A frame that fits therefore pays nothing for the retry boundary.
//!
//! Retry follows `RetryWork`: a query-cap rejection first releases the attempt's read-ahead and
//! moves stored batches to host memory, and runs the same rows again while that frees memory. Then
//! the range is cut in two, at most `max_retry_attempts - 1` times, and never below one row. Device
//! exhaustion and every other error return unchanged.
//!
//! A frame that starts under a row cap is delivered as equal ranges, and a low cap makes many of
//! them: one per row at the limit. The ranges behind the one being delivered are kept as their
//! bounds and produced one per pull, so the host memory of a frame's cursor depends on how often
//! the current range was cut and not on the frame's row count.

use std::ops::Range;

use query_planning::{
    error::Result,
    plan::{NodeId, ProjectionNode},
};
use query_runtime::{native_error::cudf_query_error, runtime::resident::GpuDataFrame};

use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, ResidentGpuFrame, RetryFacts, attach_budget_token_failure_facts,
        execute_bounded_projection, execution_budget_token_for_boundary, observe_device_memory_bytes,
    },
    retry::{RetryLimits, RetryWork},
};

const RETRY_STAGE: &str = "query_engine.exec.bounded.projection_rows_retry";
const PROJECTION_STAGE: &str = "compiled_projection";

/// One row range of the frame, and which try of its rows this is.
#[derive(Clone)]
struct ProjectionRows {
    rows: Range<usize>,
    attempt: usize,
}

/// The rows of a frame that are not delivered yet, in order.
///
/// `started` holds the range being delivered: one unit, or the units a query-cap rejection cut
/// it into, at most `max_retry_attempts` of them. The ranges behind it are `unstarted` and exist
/// only as their bounds until a pull starts the next one.
///
/// A clone is an independent cursor over the same rows.
#[derive(Clone)]
struct PendingRows {
    started: RetryWork<ProjectionRows>,
    unstarted: RowRanges,
}

impl PendingRows {
    /// The rows of a frame of `rows` rows as one range, or as equal ranges of at most `max_rows`.
    fn new(rows: usize, max_rows: Option<usize>) -> Self {
        Self { started: RetryWork::new(RETRY_STAGE, []), unstarted: row_ranges(rows, max_rows) }
    }

    fn is_empty(&self) -> bool {
        self.started.is_empty() && self.unstarted.is_empty()
    }

    /// Makes the next unstarted range the one being delivered, once the previous one is
    /// delivered. False when no rows are left.
    fn start_next(&mut self) -> bool {
        if self.started.is_empty() {
            let Some(rows) = self.unstarted.next() else { return false };
            self.started.push_front([ProjectionRows { rows, attempt: 1 }]);
        }
        true
    }

    /// Drops the ranges no pull has started. `RetryWork` drops the started one with its error.
    fn end(&mut self) {
        self.unstarted = RowRanges::default();
    }
}

/// The input frame a streamed projection is delivering, with the rows it has not delivered.
///
/// The frame is dropped with this value. Its owner drops it as soon as the last range is
/// delivered, so the input's columns do not outlive the output that replaces them.
pub(super) struct ProjectionInputFrame {
    input: ResidentGpuFrame,
    pending: PendingRows,
    /// Smallest row range that ran after the query cap rejected a larger one of this frame.
    smallest_split_rows: Option<usize>,
}

impl ProjectionInputFrame {
    /// Starts at the rows of `input` as one range, or as equal ranges of at most `max_rows` rows.
    pub(super) fn new(input: ResidentGpuFrame, max_rows: Option<usize>) -> Self {
        let pending = PendingRows::new(input.frame.num_rows(), max_rows);
        Self { input, pending, smallest_split_rows: None }
    }

    /// Whether every row was delivered, or an error ended the frame.
    pub(super) fn is_drained(&self) -> bool {
        self.pending.is_empty()
    }

    /// See [`ProjectionRowFeedback::observe`].
    pub(super) fn smallest_split_rows(&self) -> Option<usize> {
        self.smallest_split_rows
    }

    /// An independent cursor over the rows this one has not delivered, sharing the input's columns.
    pub(super) fn alias(&self) -> Self {
        Self {
            input: ResidentGpuFrame::with_device_bytes(self.input.frame.clone(), self.input.device_bytes()),
            pending: self.pending.clone(),
            smallest_split_rows: self.smallest_split_rows,
        }
    }

    /// Projects the next pending row range. `None` once the frame is drained.
    ///
    /// A range the query cap still rejects at one row or on its last attempt returns that
    /// rejection with `resume_boundary=streamed_projection`, and the rows after it are dropped.
    pub(super) fn next_output(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        projection: &ProjectionNode,
    ) -> Option<Result<ResidentGpuFrame>> {
        let RetryLimits { max_attempts, .. } = RetryLimits::of(execution.context());
        let Self { input, pending, smallest_split_rows } = self;
        if !pending.start_next() {
            return None;
        }
        let mut ran = None;
        let output = pending.started.next(
            execution,
            |execution, unit| {
                ran = Some(unit.clone());
                project_rows(execution, node_id, projection, input, unit.rows.clone())
            },
            |_, ProjectionRows { rows, attempt }, error| {
                let action = if attempt >= max_attempts {
                    "retry_attempts_exhausted"
                } else if rows.len() > 1 {
                    let middle = rows.start + rows.len() / 2;
                    return Ok(vec![
                        ProjectionRows { rows: rows.start..middle, attempt: attempt + 1 },
                        ProjectionRows { rows: middle..rows.end, attempt: attempt + 1 },
                    ]);
                } else {
                    "projection_min_rows_reached"
                };
                Err(RetryFacts::new()
                    .with_retry_action(action)
                    .with_resume_boundary("streamed_projection")
                    .attach_to_error(error)
                    .with_fact_if_absent("node_id", node_id)
                    .with_fact_if_absent("retry_attempt", attempt)
                    .with_fact_if_absent("max_retry_attempts", max_attempts)
                    .with_fact_if_absent("projection_rows", rows.len())
                    .with_fact_if_absent("projection_row_offset", rows.start))
            },
        );
        match (&output, ran) {
            (Some(Ok(_)), Some(ProjectionRows { rows, attempt })) if attempt > 1 => {
                *smallest_split_rows =
                    Some(smallest_split_rows.map_or(rows.len(), |smallest| smallest.min(rows.len())));
            },
            (Some(Err(_)), _) => pending.end(),
            _ => {},
        }
        output
    }
}

/// Equal row ranges of a frame, in order, produced one per call.
#[derive(Debug, Clone, Default)]
struct RowRanges {
    /// First row of the next range.
    start: usize,
    /// Rows of a range. The next `longer` ranges have one more.
    base: usize,
    longer: usize,
    remaining: usize,
}

impl RowRanges {
    fn is_empty(&self) -> bool {
        self.remaining == 0
    }
}

impl Iterator for RowRanges {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Range<usize>> {
        self.remaining = self.remaining.checked_sub(1)?;
        let end = self.start + self.base + usize::from(self.longer > 0);
        self.longer = self.longer.saturating_sub(1);
        let range = self.start..end;
        self.start = end;
        Some(range)
    }
}

/// `rows` rows in order as one range, or as the fewest equal ranges of at most `max_rows` rows.
/// A frame always gives a range, so its empty output still carries the schema.
fn row_ranges(rows: usize, max_rows: Option<usize>) -> RowRanges {
    let count = max_rows.map_or(1, |max_rows| rows.div_ceil(max_rows.max(1))).max(1);
    RowRanges { start: 0, base: rows / count, longer: rows % count, remaining: count }
}

fn project_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    projection: &ProjectionNode,
    input: &ResidentGpuFrame,
    rows: Range<usize>,
) -> Result<ResidentGpuFrame> {
    let input = if rows.len() == input.frame.num_rows() {
        ResidentGpuFrame::with_device_bytes(input.frame.clone(), input.device_bytes())
    } else {
        copy_rows(execution, node_id, &input.frame, rows)?
    };
    execute_bounded_projection(execution, node_id, PROJECTION_STAGE, projection, input)
}

fn copy_rows(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    input: &GpuDataFrame,
    rows: Range<usize>,
) -> Result<ResidentGpuFrame> {
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "compiled_projection_rows",
        "query_engine.bounded.projection.rows.budget_token",
        "failed to create the projection row range budget token",
    )
    .map_err(|error| error.with_fact_if_absent("node_id", node_id))?;
    let copy = input.frame().on(token.exec()).slice(rows.start, rows.len()).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error(
                "query_engine.bounded.projection.rows",
                "failed to copy a row range of a projection input",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("projection_rows", rows.len())
            .with_fact("projection_row_offset", rows.start),
            &token,
        )
    })?;
    let copy = GpuDataFrame::new(copy);
    let bytes = observe_device_memory_bytes(&copy, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(copy, bytes))
}

/// Row cap for the frames a streamed projection has not read yet, learned from the frames the
/// query cap made it split.
///
/// The frames of one stream come from equal source chunks through the same operators, so a frame
/// that had to be split predicts the next one. Each rejected whole-frame projection costs a failed
/// run and, the first time, the attempt's read-ahead. After two split frames in a row the later
/// frames start at the row range that ran, and can still be split further. One split frame alone
/// changes nothing, because a single dense frame or a pending read-ahead can cause it. The cap
/// belongs to one stream of one execution and only goes down.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ProjectionRowFeedback {
    consecutive_split_frames: u32,
    split_rows: Option<usize>,
}

impl ProjectionRowFeedback {
    const SPLIT_FRAMES_BEFORE_REUSE: u32 = 2;

    /// Rows the next frame's ranges start at, when the cap is in effect.
    pub(super) fn max_rows(self) -> Option<usize> {
        self.split_rows.filter(|_| self.consecutive_split_frames >= Self::SPLIT_FRAMES_BEFORE_REUSE)
    }

    /// Records one delivered frame: `smallest_split_rows` is the smallest row range that ran
    /// after the query cap rejected a larger one, or `None` when no range of the frame was cut.
    pub(super) fn observe(&mut self, smallest_split_rows: Option<usize>) {
        match smallest_split_rows {
            Some(rows) => {
                self.consecutive_split_frames = self.consecutive_split_frames.saturating_add(1);
                self.split_rows = Some(rows);
            },
            // A frame that fit under the cap in effect keeps it.
            None if self.max_rows().is_some() => {},
            None => *self = Self::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_ranges_cover_the_frame_in_order_within_the_cap() {
        let ranges = |rows, max_rows| row_ranges(rows, max_rows).collect::<Vec<_>>();
        let lengths = |rows, max_rows| ranges(rows, max_rows).iter().map(Range::len).collect::<Vec<_>>();
        assert_eq!(lengths(0, None), [0]);
        assert_eq!(lengths(0, Some(4)), [0]);
        assert_eq!(lengths(7, None), [7]);
        assert_eq!(lengths(7, Some(7)), [7]);
        assert_eq!(ranges(7, Some(3)), [0..3, 3..5, 5..7]);
        assert_eq!(ranges(8, Some(3)), [0..3, 3..6, 6..8]);
        assert_eq!(ranges(2, Some(0)), [0..1, 1..2]);
    }

    /// A cap of one row on a frame of more rows than a host can list: the cursor, its alias and
    /// its end hold the bounds of the rows and one started range.
    #[test]
    fn a_cursor_lists_no_range_before_a_pull_starts_it() {
        let mut pending = PendingRows::new(usize::MAX, Some(1));
        assert!(pending.start_next());
        assert!(pending.start_next(), "the started range stays until it is delivered");
        assert_eq!(pending.unstarted.clone().take(2).collect::<Vec<_>>(), [1..2, 2..3]);

        let alias = pending.clone();
        pending.started.clear();
        pending.end();
        assert!(pending.is_empty());
        assert!(!alias.is_empty(), "an alias keeps the rows its origin dropped");
        assert_eq!(alias.unstarted.remaining, usize::MAX - 1);
    }

    #[test]
    fn the_row_cap_starts_after_two_split_frames_in_a_row_and_only_goes_down() {
        let mut feedback = ProjectionRowFeedback::default();
        feedback.observe(Some(500));
        assert_eq!(feedback.max_rows(), None, "one split frame changes nothing");
        feedback.observe(None);
        feedback.observe(Some(400));
        assert_eq!(feedback.max_rows(), None, "a frame that fit whole ends the run of split frames");
        feedback.observe(Some(250));
        assert_eq!(feedback.max_rows(), Some(250));
        feedback.observe(None);
        assert_eq!(feedback.max_rows(), Some(250), "frames that fit under the cap keep it");
        feedback.observe(Some(125));
        assert_eq!(feedback.max_rows(), Some(125), "a range cut under the cap lowers it");
    }
}
