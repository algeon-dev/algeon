//! Test log of the calls that submit to a stream, by host thread.
//!
//! A stream takes submissions from one thread at a time. Tests start the log,
//! run the work under test and assert which thread recorded an event on,
//! queued a wait on, published or freed storage of, or copied to host on
//! which stream. Kernel launches and device copies of an operation are not
//! logged: they run on the stream the caller names.

use std::{
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, ThreadId},
};

use super::stream::CudaStream;

static LOG: Mutex<Option<Vec<StreamSubmission>>> = Mutex::new(None);
/// Whether a log is open. Keeps every thread that frees a column off the
/// log's mutex while no test reads it.
static LOGGING: AtomicBool = AtomicBool::new(false);
static LEASED_READS: AtomicUsize = AtomicUsize::new(0);

/// What a logged call submitted to its stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamSubmissionKind {
    /// An event was recorded on the stream.
    EventRecord,
    /// The stream was made to wait for an event.
    EventWait,
    /// Storage of the stream was published for readers on other streams.
    /// The ready event of the publication is the entry before this one.
    Publish,
    /// A column, a table or a join build that releases its memory on the
    /// stream was destroyed.
    Free,
    /// Column data was copied to host memory on the stream.
    HostCopy,
}

/// One logged call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSubmission {
    pub thread: ThreadId,
    pub kind: StreamSubmissionKind,
    /// [`CudaStream::identity`] of the stream submitted to.
    pub stream: usize,
}

pub(crate) fn record(kind: StreamSubmissionKind, stream: &CudaStream) {
    if !LOGGING.load(Ordering::Acquire) {
        return;
    }
    if let Some(log) = LOG.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        log.push(StreamSubmission { thread: thread::current().id(), kind, stream: stream.identity() });
    }
}

pub(crate) fn record_leased_read() {
    LEASED_READS.fetch_add(1, Ordering::AcqRel);
}

/// Starts logging, dropping what an earlier log held. The log is
/// process-wide, so a test that reads it must run in its own process.
pub fn start() {
    *LOG.lock().unwrap_or_else(PoisonError::into_inner) = Some(Vec::new());
    LOGGING.store(true, Ordering::Release);
}

/// Stops logging and returns the calls made since [`start`].
pub fn finish() -> Vec<StreamSubmission> {
    LOGGING.store(false, Ordering::Release);
    LOG.lock().unwrap_or_else(PoisonError::into_inner).take().unwrap_or_default()
}

/// How many cross-stream inputs were read under a lease, without an event,
/// since the process started.
pub fn leased_read_count() -> usize {
    LEASED_READS.load(Ordering::Acquire)
}
