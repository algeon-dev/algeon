//! Moving lane outputs onto the coordinator's stream at commit.
//!
//! A frame produced on an execution lane releases its columns on the lane's
//! leased stream. That stream returns to the service pool with the lane lease,
//! and another attempt may then run work on it. `AggregateLaneDispatch::
//! execute_work` therefore moves every committed output's lane frames into
//! the coordinator's runtime. The `LaneOutput` bound on its output type makes
//! each producer state which frames its output holds.

use cudf::{DataFrame, Runtime as CudfRuntime, runtime::CudaStream};
use query_planning::error::Result;
use query_runtime::native_error::cudf_query_error;

use crate::exec::bounded::{GpuDataFrame, ResidentGpuFrame};

/// The lane stream an output was produced on and the coordinator runtime it
/// moves into.
pub(in crate::exec::bounded) struct LaneHandoff<'a> {
    pub(super) lane: &'a CudaStream,
    pub(super) coordinator: &'a CudfRuntime,
}

impl LaneHandoff<'_> {
    /// Moves `frame` into the coordinator's runtime when its columns release
    /// on the lane's stream. A frame on any other stream, such as a resident
    /// input owned by another query or a coordinator frame a lane passed
    /// through, is returned unchanged.
    pub(in crate::exec::bounded) fn frame(&self, frame: GpuDataFrame) -> Result<GpuDataFrame> {
        if frame.frame().uses_stream(self.lane) { frame.move_into_runtime(self.coordinator) } else { Ok(frame) }
    }

    /// [`frame`](Self::frame) for a frame that carries no resident lifetimes.
    pub(in crate::exec::bounded) fn data_frame(&self, frame: DataFrame) -> Result<DataFrame> {
        if !frame.uses_stream(self.lane) {
            return Ok(frame);
        }
        frame.move_into_runtime(self.coordinator).map_err(|error| {
            cudf_query_error(
                "query_engine.lane_handoff.move_into_runtime",
                "failed to move a lane frame into the coordinator runtime",
                error,
            )
        })
    }

    /// [`frame`](Self::frame) for a frame with its observed device bytes; a
    /// move keeps the buffers, so the observation still holds.
    pub(in crate::exec::bounded) fn resident(&self, frame: ResidentGpuFrame) -> Result<ResidentGpuFrame> {
        let ResidentGpuFrame { frame, device_bytes } = frame;
        Ok(ResidentGpuFrame::with_device_bytes(self.frame(frame)?, device_bytes))
    }
}

/// Output of lane work that the coordinator takes into its own state.
pub(in crate::exec::bounded) trait LaneOutput: Sized {
    /// Moves every frame of this output that is bound to the lane's stream
    /// into the coordinator's runtime.
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self>;
}

impl LaneOutput for ResidentGpuFrame {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        handoff.resident(self)
    }
}

impl LaneOutput for GpuDataFrame {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        handoff.frame(self)
    }
}

impl<T: LaneOutput> LaneOutput for Vec<T> {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        self.into_iter().map(|output| output.move_to_coordinator(handoff)).collect()
    }
}

impl<T: LaneOutput> LaneOutput for Option<T> {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        self.map(|output| output.move_to_coordinator(handoff)).transpose()
    }
}

#[cfg(test)]
impl LaneOutput for () {
    fn move_to_coordinator(self, _: &LaneHandoff<'_>) -> Result<Self> {
        Ok(())
    }
}
