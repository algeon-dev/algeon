//! Row ranges of one input frame of a streamed projection.
//!
//! A projection can widen a frame many times over, and nothing sizes its output before it runs.
//! When the query cap rejects the projection of a whole frame, the frame stays resident and its
//! rows are projected in ranges, one range per pull (`row_ranges`). A projected row depends only on
//! its own input row, so the outputs of the ranges in order are the output of the frame.

use query_planning::{
    error::Result,
    plan::{NodeId, ProjectionNode},
};

use crate::exec::bounded::{
    BoundedExecutionAttempt, ResidentGpuFrame, execute_bounded_projection,
    row_ranges::{RowRangeBoundary, RowRangeCursor, frame_rows},
};

const PROJECTION_STAGE: &str = "compiled_projection";

static PROJECTION_ROWS: RowRangeBoundary = RowRangeBoundary {
    retry_stage: "query_engine.exec.bounded.projection_rows_retry",
    min_rows_action: "projection_min_rows_reached",
    resume_boundary: "streamed_projection",
    rows_fact: "projection_rows",
    row_offset_fact: "projection_row_offset",
    copy_token_boundary: "compiled_projection_rows",
    copy_token_operation: "query_engine.bounded.projection.rows.budget_token",
    copy_token_message: "failed to create the projection row range budget token",
    copy_operation: "query_engine.bounded.projection.rows",
    copy_message: "failed to copy a row range of a projection input",
};

/// The input frame a streamed projection is delivering, with the rows it has not delivered.
///
/// The frame is dropped with this value. Its owner drops it as soon as the last range is
/// delivered, so the input's columns do not outlive the output that replaces them.
pub(super) struct ProjectionInputFrame {
    input: ResidentGpuFrame,
    rows: RowRangeCursor,
}

impl ProjectionInputFrame {
    /// Starts at the rows of `input` as one range, or as equal ranges of at most `max_rows` rows.
    pub(super) fn new(input: ResidentGpuFrame, max_rows: Option<usize>) -> Self {
        let rows = RowRangeCursor::new(&PROJECTION_ROWS, input.frame.num_rows(), max_rows);
        Self { input, rows }
    }

    /// Whether every row was delivered, or an error ended the frame.
    pub(super) fn is_drained(&self) -> bool {
        self.rows.is_drained()
    }

    /// See [`ProjectionRowFeedback::observe`].
    pub(super) fn smallest_split_rows(&self) -> Option<usize> {
        self.rows.smallest_split_rows()
    }

    /// An independent cursor over the rows this one has not delivered, sharing the input's columns.
    pub(super) fn alias(&self) -> Self {
        Self {
            input: ResidentGpuFrame::with_device_bytes(self.input.frame.clone(), self.input.device_bytes()),
            rows: self.rows.clone(),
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
        let Self { input, rows } = self;
        rows.next_output(execution, node_id, |execution, range| {
            let input = frame_rows(execution, &PROJECTION_ROWS, node_id, input, range)?;
            execute_bounded_projection(execution, node_id, PROJECTION_STAGE, projection, input)
        })
    }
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
