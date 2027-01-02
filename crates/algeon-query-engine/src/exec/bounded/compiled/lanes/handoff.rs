//! Moving frames between the coordinator's stream and a lane's stream.
//!
//! One thread at a time submits to a stream. The coordinator submits to its
//! own stream, and a lane's worker submits to the lane's stream from the
//! moment its job is submitted until the job returns. A frame orders its
//! reads and the release of its columns on the stream it is bound to, so a
//! frame that crosses between the two threads is rebound first, by the
//! coordinator, while the lane is idle and the coordinator may submit to both
//! streams.
//!
//! `AggregateLaneDispatch::execute_work` moves the frames a work item owns
//! onto the lane before it submits the job ([`LaneInput`]), and every
//! committed output's lane frames into the coordinator's runtime
//! ([`LaneOutput`]). A lane's stream returns to the service pool with the
//! lane lease, and another attempt may then run work on it. The two bounds
//! make each work and output type state which frames it holds.
//!
//! Data that every lane of a dispatch reads, such as a join build, stays on
//! the coordinator's stream. The coordinator publishes it once
//! ([`SharedReads`]) and gives each lane a read grant when it hands the lane
//! its work. A lane then reads the data without submitting anything to the
//! coordinator's stream, and the coordinator keeps the data until it has
//! seen that lane's work complete.

use std::cell::RefCell;

use cudf::{
    DataFrame, ReadGrant, ReadPublication, ReadPublicationBuilder, Runtime as CudfRuntime, runtime::CudaStream,
};
use query_planning::error::Result;
use query_runtime::native_error::cudf_query_error;

use crate::exec::bounded::{BoundedExecutionAttempt, GpuDataFrame, ResidentGpuFrame};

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

/// The coordinator's stream and the idle lane that a work item is about to
/// run on.
pub(in crate::exec::bounded) struct LaneDispatchHandoff<'a> {
    pub(super) coordinator: &'a CudaStream,
    pub(super) lane: &'a CudfRuntime,
    /// The read grants this work item's lane received. The dispatcher ends
    /// them when it has seen the lane's work complete.
    pub(super) reads: RefCell<Vec<ReadGrant>>,
}

impl LaneDispatchHandoff<'_> {
    /// Moves `frame` into the lane's runtime when it is bound to the
    /// coordinator's stream. A column the frame owns alone keeps its buffers;
    /// a column another owner shares is copied, and that owner keeps the
    /// original. A frame on any other stream, such as a resident input that
    /// another query owns, is returned unchanged.
    ///
    /// The lane takes a read grant on every resident output the frame's
    /// columns belong to, so it reads or copies them without submitting to
    /// the stream of the query that produced them.
    pub(in crate::exec::bounded) fn frame(&self, frame: GpuDataFrame) -> Result<GpuDataFrame> {
        self.reads.borrow_mut().extend(frame.read_grants(self.lane)?);
        if frame.frame().uses_stream(self.coordinator) { frame.move_into_runtime(self.lane) } else { Ok(frame) }
    }

    /// [`frame`](Self::frame) for a frame with its observed device bytes; a
    /// move keeps the buffers, and a copy holds as many bytes as its source.
    pub(in crate::exec::bounded) fn resident(&self, frame: ResidentGpuFrame) -> Result<ResidentGpuFrame> {
        let ResidentGpuFrame { frame, device_bytes } = frame;
        Ok(ResidentGpuFrame::with_device_bytes(self.frame(frame)?, device_bytes))
    }

    /// Lets the lane read `shared` in place: its stream waits for the data
    /// to be ready, and its reads of that data insert no event after that.
    /// The lane also takes the grants of [`frame`](Self::frame) on the
    /// resident outputs `shared` holds columns of.
    pub(in crate::exec::bounded) fn read(&self, shared: &SharedReads) -> Result<()> {
        let grant = shared.publication.grant(self.lane).map_err(|error| {
            cudf_query_error(
                "query_engine.lane_handoff.grant_shared_read",
                "failed to let a lane read data the coordinator shares",
                error,
            )
        })?;
        let mut reads = self.reads.borrow_mut();
        reads.push(grant);
        for frame in &shared.resident_frames {
            reads.extend(frame.read_grants(self.lane)?);
        }
        Ok(())
    }
}

/// Data that the lanes of one dispatch read in place: what the coordinator
/// publishes on its own stream, and columns of resident outputs that other
/// queries published on theirs. The coordinator keeps this value until the
/// dispatch has returned; it holds the data alive, and dropping it last frees
/// the coordinator's data on the coordinator's stream.
#[derive(Clone)]
pub(in crate::exec::bounded) struct SharedReads {
    publication: ReadPublication,
    /// Frames whose resident owners each lane takes a grant on.
    resident_frames: Vec<GpuDataFrame>,
}

impl SharedReads {
    /// Publishes what `cover` names, after the coordinator's last write to
    /// it. Columns on another stream stay out. A frame that can hold columns
    /// of another query's resident output is also passed to
    /// [`with_resident_frame`](Self::with_resident_frame), or each lane would
    /// order its reads of them on that query's stream.
    pub(in crate::exec::bounded) fn publish(
        execution: &BoundedExecutionAttempt<'_>,
        cover: impl for<'a> FnOnce(ReadPublicationBuilder<'a>) -> ReadPublicationBuilder<'a>,
    ) -> Result<Self> {
        let runtime = execution.context().runtime()?;
        let publication = cover(ReadPublication::builder(&runtime)).publish().map_err(|error| {
            cudf_query_error(
                "query_engine.lane_handoff.publish_shared_read",
                "failed to publish data the lanes of a dispatch read",
                error,
            )
        })?;
        Ok(Self { publication, resident_frames: Vec::new() })
    }

    /// Lets the lanes also read the columns of `frame` that belong to other
    /// queries' resident outputs, under a grant from each of those outputs.
    pub(in crate::exec::bounded) fn with_resident_frame(mut self, frame: GpuDataFrame) -> Self {
        self.resident_frames.push(frame);
        self
    }

    /// `work` for one lane, which reads this data while it runs.
    pub(in crate::exec::bounded) fn with<W>(&self, work: W) -> SharedReadWork<W> {
        SharedReadWork { work, reads: self.clone() }
    }
}

/// A work item whose lane also reads data the coordinator shares.
pub(in crate::exec::bounded) struct SharedReadWork<W> {
    pub(in crate::exec::bounded) work: W,
    reads: SharedReads,
}

impl<W: LaneInput> LaneInput for SharedReadWork<W> {
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self> {
        handoff.read(&self.reads)?;
        Ok(Self { work: self.work.move_to_lane(handoff)?, reads: self.reads })
    }
}

/// Input of lane work that the coordinator hands to one lane.
pub(in crate::exec::bounded) trait LaneInput: Sized {
    /// Moves every frame this work owns alone, and that is bound to the
    /// coordinator's stream, into the lane's runtime, and takes a read grant
    /// for the shared data the work reads. Runs on the coordinator before the
    /// job is submitted. Data that several lanes read stays with the
    /// coordinator.
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self>;
}

impl LaneInput for ResidentGpuFrame {
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self> {
        handoff.resident(self)
    }
}

impl<T: LaneInput> LaneInput for Vec<T> {
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self> {
        self.into_iter().map(|input| input.move_to_lane(handoff)).collect()
    }
}

#[cfg(test)]
impl LaneInput for () {
    fn move_to_lane(self, _: &LaneDispatchHandoff<'_>) -> Result<Self> {
        Ok(())
    }
}

/// A chunk ordinal, for tests whose work names no frame.
#[cfg(test)]
impl LaneInput for usize {
    fn move_to_lane(self, _: &LaneDispatchHandoff<'_>) -> Result<Self> {
        Ok(self)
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
