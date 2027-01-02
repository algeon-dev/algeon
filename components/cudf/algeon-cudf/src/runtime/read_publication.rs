//! Read-only publication of one stream's columns to other streams.
//!
//! A cross-stream read normally orders itself with two events: the reader's
//! stream waits for the owner's stream, and the owner's stream waits for the
//! read (see [`ConsumerCompletionFence`]). Both touch the owner's stream from
//! the reader's thread. When several threads read one owner's columns at
//! once, each of them would submit to that stream, and a stream takes work
//! from one thread at a time.
//!
//! A publication moves both orderings to the owner:
//!
//! 1. The owner records one ready event after the last write of the columns
//!    it publishes ([`ReadPublicationBuilder::publish`]).
//! 2. While a reader stream is idle, the owner makes it wait for that event
//!    and registers it as a reader of each column ([`ReadPublication::grant`]).
//! 3. A read of a published column on a registered stream inserts no event.
//!    On a stream that is not registered, the read is ordered on the host
//!    instead: the owner's stream is drained before it and the reader's
//!    after it, so no reader ever submits to the owner's stream. Any other
//!    input of the same operation is ordered as before.
//! 4. The grant and the publication keep the columns alive. The owner ends a
//!    grant once the reader's work is known to be complete
//!    ([`ReadGrant::complete`]), or the reader leaves an event recorded after
//!    its last read ([`ReadGrant::complete_after`]) that the owner waits for
//!    before it frees the columns ([`ReadPublication::wait_for_readers`]). A
//!    grant dropped without either waits for the reader stream itself. If a
//!    wait fails, the columns are leaked.
//!
//! The lease is bound to the columns and tables named at publication, not to
//! the owner's stream: a column the owner creates later is ordered normally.
//!
//! [`ConsumerCompletionFence`]: super::execution_domain::ConsumerCompletionFence

use std::{
    any::Any,
    ffi::c_void,
    mem::{self, ManuallyDrop},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

#[cfg(any(test, feature = "test-hooks"))]
use super::stream_submissions::{self, StreamSubmissionKind};
use super::{
    device::DeviceId,
    device_health,
    event::CudaEvent,
    execution_domain::ExecutionDomain,
    owner::Runtime,
    stream::{CudaStream, StreamRetention},
};
use crate::{
    DataFrame, DataFrameFilteredJoin, DataFrameHashJoin, Series,
    core::{column::Column, error::Result, table::Table},
};

/// The streams that currently hold a read lease on one column or table.
#[derive(Default)]
pub(crate) struct ReadLeases {
    readers: Mutex<Vec<ReaderLease>>,
}

struct ReaderLease {
    stream: usize,
    /// The reader's `cudaStream_t`, by which an interop consumer names its
    /// stream. The grant keeps the stream alive, so no other stream has it.
    cuda_stream: usize,
    grants: usize,
}

impl ReadLeases {
    /// Whether `reader` holds a lease: it waited for the storage's ready
    /// event, and the storage stays alive until its reads complete.
    pub(crate) fn covers(&self, reader: &CudaStream) -> bool {
        let stream = reader.identity();
        self.readers.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|lease| lease.stream == stream)
    }

    /// [`Self::covers`] for a reader that is known by its `cudaStream_t`.
    pub(crate) fn covers_cuda_stream(&self, reader: *mut c_void) -> bool {
        self.readers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|lease| lease.cuda_stream == reader as usize)
    }

    fn add(&self, reader: &CudaStream) {
        let stream = reader.identity();
        let mut readers = self.readers.lock().unwrap_or_else(PoisonError::into_inner);
        match readers.iter_mut().find(|lease| lease.stream == stream) {
            Some(lease) => lease.grants += 1,
            None => readers.push(ReaderLease { stream, cuda_stream: reader.interop_raw_handle() as usize, grants: 1 }),
        }
    }

    fn remove(&self, reader: &CudaStream) {
        let stream = reader.identity();
        let mut readers = self.readers.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(index) = readers.iter().position(|lease| lease.stream == stream) {
            readers[index].grants -= 1;
            if readers[index].grants == 0 {
                readers.swap_remove(index);
            }
        }
    }
}

/// Where an owned column or table keeps the label its readers see once it
/// has been published. The label is created at the first publication and
/// stays: without a lease it orders reads exactly like the owner's own label.
#[derive(Default)]
pub(crate) struct ReadLeaseSlot {
    label: OnceLock<Arc<ExecutionDomain>>,
}

impl ReadLeaseSlot {
    /// The label reads of the owner go by: the published one if there is
    /// one, else `base`.
    pub(crate) fn read_domain<'a>(&'a self, base: &'a Arc<ExecutionDomain>) -> &'a Arc<ExecutionDomain> {
        self.label.get().unwrap_or(base)
    }

    fn leases(&self, base: &Arc<ExecutionDomain>) -> Arc<ReadLeases> {
        let label =
            self.label.get_or_init(|| ExecutionDomain::with_read_leases(base, [Arc::new(ReadLeases::default())]));
        Arc::clone(&label.read_leases()[0])
    }
}

/// The columns and tables one publication covers, with what keeps them alive.
pub(crate) struct ReadParts<'a> {
    owner: &'a CudaStream,
    leases: Vec<Arc<ReadLeases>>,
    owners: Vec<Arc<dyn Any + Send + Sync>>,
}

impl ReadParts<'_> {
    /// Adds `column` if the publishing stream owns it. A column of another
    /// stream stays out, and reads of it are ordered normally.
    pub(crate) fn column(&mut self, column: &Arc<Column>) {
        if let Some(leases) = column.read_leases_on(self.owner) {
            self.leases.push(leases);
            self.owners.push(Arc::clone(column) as _);
        }
    }

    /// Adds `table` if the publishing stream owns it.
    pub(crate) fn table(&mut self, table: &Arc<Table>) {
        if let Some(leases) = table.read_leases_on(self.owner) {
            self.leases.push(leases);
            self.owners.push(Arc::clone(table) as _);
        }
    }

    /// Keeps `owner` alive for as long as a reader may read it. For device
    /// memory that a published table's reads also touch, such as a hash table.
    pub(crate) fn keep(&mut self, owner: Arc<dyn Any + Send + Sync>) {
        self.owners.push(owner);
    }
}

impl ReadSlotOwner for Column {}
impl ReadSlotOwner for Table {}

/// An owned column or table that can be published.
pub(crate) trait ReadSlotOwner: ReadSlot {
    /// The lease registry of this owner when `stream` is the stream its
    /// storage is ordered on.
    fn read_leases_on(&self, stream: &CudaStream) -> Option<Arc<ReadLeases>> {
        let base = self.base_domain();
        (base.stream().identity() == stream.identity()).then(|| self.read_slot().leases(base))
    }
}

/// Access to the label slot of an owned column or table.
pub(crate) trait ReadSlot {
    fn base_domain(&self) -> &Arc<ExecutionDomain>;
    fn read_slot(&self) -> &ReadLeaseSlot;
}

/// Collects what one publication covers.
pub struct ReadPublicationBuilder<'a> {
    parts: ReadParts<'a>,
    device: DeviceId,
    outlives_lease: bool,
}

impl ReadPublicationBuilder<'_> {
    /// Covers every column of `frame` that the publishing runtime's stream owns.
    pub fn frame(mut self, frame: &DataFrame) -> Self {
        for column in frame.columns_map().values() {
            self.parts.column(column);
        }
        self
    }

    /// Covers the column of `series`.
    pub fn series(mut self, series: &Series) -> Self {
        self.parts.column(series.column_arc());
        self
    }

    /// Covers the build frame, the key table and the hash table of `join`.
    pub fn hash_join(mut self, join: &DataFrameHashJoin) -> Self {
        join.add_read_parts(&mut self.parts);
        self
    }

    /// Covers the build frame, the key table and the hash table of `join`.
    pub fn filtered_join(mut self, join: &DataFrameFilteredJoin) -> Self {
        join.add_read_parts(&mut self.parts);
        self
    }

    /// Keeps `owner` alive until the publication has freed what it covers,
    /// and drops it right after.
    pub fn keep(mut self, owner: Arc<dyn Any + Send + Sync>) -> Self {
        self.parts.keep(owner);
        self
    }

    /// The publication may outlive the lease of the publishing stream, as a
    /// result does that stays on the device after its query. What it covers
    /// is then freed through
    /// [`CudaStream::release_when_free`](crate::runtime::CudaStream::release_when_free),
    /// whichever thread drops the publication last, and the stream stays
    /// [retained](crate::runtime::CudaStream::retain_past_lease) until then.
    pub fn outlives_lease(mut self) -> Self {
        self.outlives_lease = true;
        self
    }

    /// Records the ready event on the publishing stream. Call it on the
    /// thread that submits to that stream, after the last write of what the
    /// publication covers.
    pub fn publish(self) -> Result<ReadPublication> {
        let ready = self.parts.owner.record_completion_event()?;
        #[cfg(any(test, feature = "test-hooks"))]
        stream_submissions::record(StreamSubmissionKind::Publish, self.parts.owner);
        Ok(self.finish(Some(ready)))
    }

    /// Publishes without a ready event. The caller has synchronized the
    /// publishing stream after the last write of what the publication covers,
    /// so a reader has nothing to wait for.
    pub fn publish_synchronized(self) -> ReadPublication {
        self.finish(None)
    }

    fn finish(self, ready: Option<CudaEvent>) -> ReadPublication {
        let Self { parts, device, outlives_lease } = self;
        let release = outlives_lease.then(|| (parts.owner.clone(), parts.owner.retain_past_lease()));
        ReadPublication {
            storage: Arc::new(PublishedStorage {
                device,
                ready,
                leases: parts.leases,
                completions: Mutex::new(Vec::new()),
                owners: ManuallyDrop::new(parts.owners),
                release,
            }),
        }
    }
}

struct PublishedStorage {
    device: DeviceId,
    ready: Option<CudaEvent>,
    leases: Vec<Arc<ReadLeases>>,
    /// Events readers recorded after their last read and that nobody has
    /// waited for yet.
    completions: Mutex<Vec<CudaEvent>>,
    owners: ManuallyDrop<Vec<Arc<dyn Any + Send + Sync>>>,
    /// The publishing stream and its retention, for a publication that may
    /// outlive the stream's lease.
    release: Option<(CudaStream, StreamRetention)>,
}

impl PublishedStorage {
    fn wait_for_readers(&self, operation: &'static str) -> Result<()> {
        loop {
            // The lock is released during the wait, so a reader that finishes
            // meanwhile can leave its event.
            let Some(completion) = self.completions.lock().unwrap_or_else(PoisonError::into_inner).pop() else {
                return Ok(());
            };
            if let Err(error) = completion.synchronize_for_teardown(operation) {
                self.completions.lock().unwrap_or_else(PoisonError::into_inner).push(completion);
                return Err(error);
            }
        }
    }
}

impl Drop for PublishedStorage {
    fn drop(&mut self) {
        const OPERATION: &str = "read_publication::release";
        match self.wait_for_readers(OPERATION) {
            Ok(()) => {
                // SAFETY: `owners` is taken here only, and never used again.
                let owners = unsafe { ManuallyDrop::take(&mut self.owners) };
                match self.release.take() {
                    // This thread may not be the one that submits to the
                    // publishing stream. The stream can be leased again once
                    // the columns are gone, so the retention ends after them.
                    Some((stream, retention)) => stream.release_when_free(move || drop((owners, retention))),
                    // Dropped by the thread that submits to the publishing stream.
                    None => drop(owners),
                }
            },
            // A read may still be running, so the columns never return to the pool.
            Err(error) => device_health::quarantine_device_resource(self.device, OPERATION, &error),
        }
    }
}

/// Columns of one stream that other streams may read without ordering each
/// read.
///
/// The owner publishes after its last write ([`ReadPublicationBuilder::publish`])
/// and gives each reader stream a [`ReadGrant`] while that stream is idle
/// ([`Self::grant`]). A read of a published column on a stream that holds a
/// grant inserts no event, so the reader's thread submits nothing to the
/// owner's stream. A column the owner creates later is ordered as usual.
///
/// The publication keeps what it covers alive. Drop it on the thread that
/// submits to the publishing stream, after every grant has ended.
#[derive(Clone)]
pub struct ReadPublication {
    storage: Arc<PublishedStorage>,
}

impl ReadPublication {
    /// Starts a publication of columns that `owner`'s stream owns.
    pub fn builder(owner: &Runtime) -> ReadPublicationBuilder<'_> {
        ReadPublicationBuilder {
            parts: ReadParts { owner: owner.stream(), leases: Vec::new(), owners: Vec::new() },
            device: owner.device(),
            outlives_lease: false,
        }
    }

    /// Lets work on `reader`'s stream read what this publication covers.
    ///
    /// The caller must be the only thread submitting to `reader`'s stream:
    /// the stream is made to wait for the ready event here, before its next
    /// work is submitted.
    pub fn grant(&self, reader: &Runtime) -> Result<ReadGrant> {
        let reader = reader.stream().clone();
        if let Some(ready) = &self.storage.ready {
            reader.wait_event(ready)?;
        }
        for leases in &self.storage.leases {
            leases.add(&reader);
        }
        Ok(ReadGrant { storage: Some(Arc::clone(&self.storage)), reader })
    }

    /// Blocks until every read that ended with [`ReadGrant::complete_after`]
    /// is complete. The owner calls it before it frees what the publication
    /// covers, without holding a lock that a reader needs. After an error the
    /// caller must keep the publication, and with it the columns, alive.
    pub fn wait_for_readers(&self) -> Result<()> {
        self.storage.wait_for_readers("read_publication::wait_for_readers")
    }
}

/// One reader stream's right to read a [`ReadPublication`].
///
/// The grant keeps the published columns alive. End it with
/// [`complete`](Self::complete) once the reads are known to be complete.
#[must_use = "a grant dropped before its reads are complete blocks on the reader's stream"]
pub struct ReadGrant {
    storage: Option<Arc<PublishedStorage>>,
    reader: CudaStream,
}

impl ReadGrant {
    /// Ends the grant. The caller has observed that all work submitted to the
    /// reader's stream under this grant is complete, for example by
    /// synchronizing an event recorded on that stream after the work.
    pub fn complete(mut self) {
        if let Some(storage) = self.storage.take() {
            Self::release(&storage, &self.reader);
        }
    }

    /// Ends the grant with `completion`, an event recorded on the reader's
    /// stream after its last read. The columns stay alive until the owner has
    /// waited for it, in [`ReadPublication::wait_for_readers`] or when the
    /// publication's last reference drops.
    pub fn complete_after(mut self, completion: CudaEvent) {
        if let Some(storage) = self.storage.take() {
            let mut completions = storage.completions.lock().unwrap_or_else(PoisonError::into_inner);
            // A long-lived publication keeps only the reads still running.
            completions.retain(|earlier| !earlier.is_ready().unwrap_or(false));
            completions.push(completion);
            // Released under the lock, so a waiter that sees no lease also sees the event.
            Self::release(&storage, &self.reader);
        }
    }

    fn release(storage: &PublishedStorage, reader: &CudaStream) {
        for leases in &storage.leases {
            leases.remove(reader);
        }
    }
}

impl Drop for ReadGrant {
    fn drop(&mut self) {
        let Some(storage) = self.storage.take() else {
            return;
        };
        Self::release(&storage, &self.reader);
        // Nothing has shown the reads complete, so the reader's stream is
        // drained here. If that fails, a read may still be running, and the
        // columns must never return to the pool.
        const OPERATION: &str = "read_publication::grant_dropped";
        if let Err(error) = self.reader.synchronize_for_teardown(OPERATION) {
            device_health::quarantine_device_resource(storage.device, OPERATION, &error);
            // Leaks this reference, so the storage and its columns stay.
            mem::forget(storage);
        }
    }
}
