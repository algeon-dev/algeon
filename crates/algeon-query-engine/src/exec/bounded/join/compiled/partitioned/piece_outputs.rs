//! Joined partition outputs, as the lazy partitioned probe source delivers them.
//!
//! The source joins partitions until their outputs reach the output target or the probe piece ends,
//! and delivers those outputs as one frame. Building that frame copies the outputs, which holds
//! them twice. An output of a pair that is joined in probe row ranges is large already, so it is
//! delivered on its own, without a copy.
//!
//! When the query cap rejects the copy, the outputs are already joined and stay resident, and the
//! source delivers a group in two parts, one group per pull, each of which can be cut again. A
//! group of one output is delivered as it is and allocates nothing, so the cuts end. The groups
//! follow partition order, so the rows keep the order of the single frame.
//!
//! Retry follows `RetryWork`: a query-cap rejection first releases the attempt's read-ahead and
//! moves stored batches to host memory, and copies the same group again while that frees memory.
//! Then the group is cut in two. A cut does not count against `max_retry_attempts`, like the
//! two-way split of a multi-chunk leaf batch, because the number of outputs bounds the cuts.
//! Device exhaustion and every other error return unchanged.

use super::{
    BoundedExecutionAttempt, NodeId, ResidentGpuFrame, Result, VecDeque, concatenate_streamed_hash_join_output_copies,
};
use crate::exec::retry::RetryWork;

#[cfg(test)]
mod tests;

const RETRY_STAGE: &str = "query_engine.exec.bounded.partitioned_join_output_retry";

/// Joined partition outputs that the source has not delivered.
///
/// The outputs are dropped with this value. Its owner drops it once the last group is delivered
/// or an error ended the delivery.
pub(super) struct ProbePieceOutputs {
    /// Undelivered outputs, in partition order.
    outputs: VecDeque<ResidentGpuFrame>,
    /// How many of the front outputs each pending frame takes, in delivery order.
    groups: RetryWork<usize>,
}

impl ProbePieceOutputs {
    /// Queues `outputs` as one frame, or as two with the last output on its own when
    /// `last_on_its_own`. `None` when there is no output.
    pub(super) fn new(outputs: Vec<ResidentGpuFrame>, last_on_its_own: bool) -> Option<Self> {
        let last = usize::from(last_on_its_own).min(outputs.len());
        let groups = [outputs.len() - last, last].into_iter().filter(|group| *group > 0);
        (!outputs.is_empty()).then(|| Self { groups: RetryWork::new(RETRY_STAGE, groups), outputs: outputs.into() })
    }

    /// Whether every output was delivered, or an error ended the delivery.
    pub(super) fn is_drained(&self) -> bool {
        self.groups.is_empty()
    }

    /// Delivers the next group as one frame. `None` once the outputs are drained.
    pub(super) fn next_frame(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
    ) -> Option<Result<ResidentGpuFrame>> {
        let Self { outputs, groups } = self;
        groups.next(
            execution,
            |execution, &group| {
                if group == 1
                    && let Some(output) = outputs.pop_front()
                {
                    return Ok(output);
                }
                let frame =
                    concatenate_streamed_hash_join_output_copies(execution, node_id, outputs.iter().take(group))?;
                outputs.drain(..group);
                Ok(frame)
            },
            |_, group, error| if group > 1 { Ok(vec![group / 2, group - group / 2]) } else { Err(error) },
        )
    }
}
