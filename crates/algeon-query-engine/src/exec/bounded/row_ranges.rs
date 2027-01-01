//! Row ranges of one resident input frame, run one per pull.
//!
//! An operator whose output rows depend only on their own input row can run a frame in row
//! ranges: the outputs of the ranges, in order, are the output of the frame. The frame stays
//! resident and the consumer takes each output before the next range runs.
//!
//! A range that is the whole frame shares the frame's columns. Any other range is copied first,
//! because `DataFrame::slice` copies every column, and the copy and its output both count against
//! the query cap. A frame that fits therefore pays nothing for the retry boundary.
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

use query_planning::{error::Result, plan::NodeId};
use query_runtime::{native_error::cudf_query_error, runtime::resident::GpuDataFrame};

use super::{
    BoundedExecutionAttempt, ResidentGpuFrame, RetryFacts, attach_budget_token_failure_facts,
    execution_budget_token_for_boundary, observe_device_memory_bytes,
};
use crate::exec::retry::{RetryLimits, RetryWork};

/// The names an operator gives its row ranges in cancellation checks, budget tokens and errors.
pub(super) struct RowRangeBoundary {
    pub(super) retry_stage: &'static str,
    /// `retry_action` of a rejection that a range of one row still gets.
    pub(super) min_rows_action: &'static str,
    pub(super) resume_boundary: &'static str,
    pub(super) rows_fact: &'static str,
    pub(super) row_offset_fact: &'static str,
    pub(super) copy_token_boundary: &'static str,
    pub(super) copy_token_operation: &'static str,
    pub(super) copy_token_message: &'static str,
    pub(super) copy_operation: &'static str,
    pub(super) copy_message: &'static str,
}

/// One row range of the frame, and which try of its rows this is.
#[derive(Clone)]
struct FrameRows {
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
    started: RetryWork<FrameRows>,
    unstarted: RowRanges,
}

impl PendingRows {
    /// The rows of a frame of `rows` rows as one range, or as equal ranges of at most `max_rows`.
    fn new(retry_stage: &'static str, rows: usize, max_rows: Option<usize>) -> Self {
        Self { started: RetryWork::new(retry_stage, []), unstarted: row_ranges(rows, max_rows) }
    }

    fn is_empty(&self) -> bool {
        self.started.is_empty() && self.unstarted.is_empty()
    }

    /// Makes the next unstarted range the one being delivered, once the previous one is
    /// delivered. False when no rows are left.
    fn start_next(&mut self) -> bool {
        if self.started.is_empty() {
            let Some(rows) = self.unstarted.next() else { return false };
            self.started.push_front([FrameRows { rows, attempt: 1 }]);
        }
        true
    }

    /// Drops the ranges no pull has started. `RetryWork` drops the started one with its error.
    fn end(&mut self) {
        self.unstarted = RowRanges::default();
    }
}

/// The rows of one input frame that are not delivered yet, and how the query cap cut them.
///
/// A clone is an independent cursor over the same rows.
#[derive(Clone)]
pub(super) struct RowRangeCursor {
    boundary: &'static RowRangeBoundary,
    pending: PendingRows,
    /// Smallest row range that ran after the query cap rejected a larger one of this frame.
    smallest_split_rows: Option<usize>,
}

impl RowRangeCursor {
    /// Starts at the rows of a frame of `rows` rows as one range, or as equal ranges of at most
    /// `max_rows` rows.
    pub(super) fn new(boundary: &'static RowRangeBoundary, rows: usize, max_rows: Option<usize>) -> Self {
        Self { boundary, pending: PendingRows::new(boundary.retry_stage, rows, max_rows), smallest_split_rows: None }
    }

    /// Whether every row was delivered, or an error ended the frame.
    pub(super) fn is_drained(&self) -> bool {
        self.pending.is_empty()
    }

    pub(super) fn smallest_split_rows(&self) -> Option<usize> {
        self.smallest_split_rows
    }

    /// Runs `run` on the next pending row range. `None` once the frame is drained.
    ///
    /// A range the query cap still rejects at one row or on its last attempt returns that
    /// rejection with the facts of the boundary, and the rows after it are dropped.
    pub(super) fn next_output(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        mut run: impl FnMut(&mut BoundedExecutionAttempt<'_>, Range<usize>) -> Result<ResidentGpuFrame>,
    ) -> Option<Result<ResidentGpuFrame>> {
        let RetryLimits { max_attempts, .. } = RetryLimits::of(execution.context());
        let Self { boundary, pending, smallest_split_rows } = self;
        if !pending.start_next() {
            return None;
        }
        let mut ran = None;
        let output = pending.started.next(
            execution,
            |execution, unit| {
                ran = Some(unit.clone());
                run(execution, unit.rows.clone())
            },
            |_, FrameRows { rows, attempt }, error| {
                let action = if attempt >= max_attempts {
                    "retry_attempts_exhausted"
                } else if rows.len() > 1 {
                    let middle = rows.start + rows.len() / 2;
                    return Ok(vec![
                        FrameRows { rows: rows.start..middle, attempt: attempt + 1 },
                        FrameRows { rows: middle..rows.end, attempt: attempt + 1 },
                    ]);
                } else {
                    boundary.min_rows_action
                };
                Err(RetryFacts::new()
                    .with_retry_action(action)
                    .with_resume_boundary(boundary.resume_boundary)
                    .attach_to_error(error)
                    .with_fact_if_absent("node_id", node_id)
                    .with_fact_if_absent("retry_attempt", attempt)
                    .with_fact_if_absent("max_retry_attempts", max_attempts)
                    .with_fact_if_absent(boundary.rows_fact, rows.len())
                    .with_fact_if_absent(boundary.row_offset_fact, rows.start))
            },
        );
        match (&output, ran) {
            (Some(Ok(_)), Some(FrameRows { rows, attempt })) if attempt > 1 => {
                *smallest_split_rows =
                    Some(smallest_split_rows.map_or(rows.len(), |smallest| smallest.min(rows.len())));
            },
            (Some(Err(_)), _) => pending.end(),
            _ => {},
        }
        output
    }
}

/// The rows `rows` of `input`: the frame's own columns when the range is the whole frame, and a
/// copy charged to the query cap otherwise. A frame without columns keeps the row count.
pub(super) fn frame_rows(
    execution: &BoundedExecutionAttempt<'_>,
    boundary: &RowRangeBoundary,
    node_id: NodeId,
    input: &ResidentGpuFrame,
    rows: Range<usize>,
) -> Result<ResidentGpuFrame> {
    if rows.len() == input.frame.num_rows() {
        return Ok(ResidentGpuFrame::with_device_bytes(input.frame.clone(), input.device_bytes()));
    }
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        boundary.copy_token_boundary,
        boundary.copy_token_operation,
        boundary.copy_token_message,
    )
    .map_err(|error| error.with_fact_if_absent("node_id", node_id))?;
    let copy = input.frame.frame().on(token.exec()).slice(rows.start, rows.len()).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error(boundary.copy_operation, boundary.copy_message, error)
                .with_fact("node_id", node_id)
                .with_fact(boundary.rows_fact, rows.len())
                .with_fact(boundary.row_offset_fact, rows.start),
            &token,
        )
    })?;
    let copy = GpuDataFrame::new(copy);
    let bytes = observe_device_memory_bytes(&copy, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(copy, bytes))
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
        let mut pending = PendingRows::new("row_range_test", usize::MAX, Some(1));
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
}
