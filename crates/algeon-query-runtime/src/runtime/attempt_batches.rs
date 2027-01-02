//! Batches one attempt keeps between the step that produced them and the step that consumes them.
//!
//! The store owns each waiting frame, and a [`StoredBatch`] names it. A batch leaves the store
//! when its handle drops, so an attempt that fails, is cancelled or unwinds leaves no batch behind
//! once its operators are dropped. The allocator of the query domain remains the only enforcer of
//! the attempt's grant; the store records what waits and for which consumer.
//!
//! A stored frame is read only under a pin ([`StoredBatch::pin`]), which keeps the batch in place
//! while it lives. A step that takes a frame out pins it, keeps the lent frame and then drops the
//! handle, so a failed pin leaves the batch stored.
//!
//! A batch is on the device, moving, or on the host. [`AttemptBatchStore::evict`] moves batches
//! that no reader holds into pinned host slabs, the batch whose next use ([`NextUse`]) is furthest
//! first, and a pin of a host batch copies it back on the pinning thread. The slab bytes of the
//! attempt's host batches, moves in progress included, stay within the attempt's HOST share, so the
//! device's pool never has to refuse. With a share of 0 no batch moves. No lock is held while a
//! frame is copied, synchronized, dropped or allocated: a moving batch is marked under the lock,
//! and a reader that needs it waits until the mover settles it, whatever happens to the mover.
//!
//! The store also owns the shares of the grant that bound what the attempt holds across input
//! pieces ([`HoldShare`], `website/docs/design/memory-and-query-lifetime.mdx#kept-join-tables`). Join hash tables
//! are not frames and cannot enter the store, so their owners charge a share with [`HoldCharge`],
//! as holders of stored batches do.
//!
//! An attempt has one store, which every fragment of the attempt reaches through its execution
//! context, so the shares bound the attempt as a whole. A coordinator inserts batches, pins them
//! and drops their handles. A batch is copied, restored and released on the stream its frame is
//! bound to, and one thread at a time submits to a stream, so an eviction moves only the batches
//! on the stream its caller submits to. A coordinator evicts its own batches. An execution lane
//! holds no handle and asks the coordinator that dispatched it to evict.

use std::{
    collections::{BTreeMap, HashSet},
    fmt, mem,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::Instant,
};

use cudf::{
    HostDataFrame, HostMoveError, PinnedSlabPool,
    runtime::{CudaStream, DeviceHealthStatus, device_health_snapshot},
};
use query_planning::{
    error::{QueryError, QueryErrorCode, Result},
    execution_contracts::MemoryControlPolicy,
};

use crate::{native_error::cudf_query_error, observability::MetricsRecorder, runtime::resident::GpuDataFrame};

/// A part of the attempt's grant that bounds one kind of held state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldShare {
    /// Kept join hash tables and the input grouped aggregates hold.
    RetainedState,
    /// Probe rows that partitioned joins defer for partitions without a kept table.
    DeferredJoinProbes,
}

/// When a stored batch will be read, relative to the other batches of the attempt: a later use
/// orders after an earlier one. The phase names the consumer's phase and `order` the order of use
/// inside it. Eviction moves the batch whose next use is furthest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct NextUse {
    phase: u8,
    order: u64,
}

impl NextUse {
    pub const fn new(phase: u8, order: u64) -> Self {
        Self { phase, order }
    }
}

/// A point in the order of the store's pins, from [`AttemptBatchStore::pin_epoch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinEpoch(u64);

/// The batches an eviction leaves on the device, besides those that cannot move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spare {
    /// The batches pinned at or after the epoch, which the work that recorded it read.
    PinnedSince(PinEpoch),
    /// The batches whose next use comes before this one.
    UsedBefore(NextUse),
}

impl Spare {
    fn spares(self, stored: &StoredFrame) -> bool {
        match self {
            Self::PinnedSince(PinEpoch(since)) => stored.last_pin >= since,
            Self::UsedBefore(next_use) => stored.next_use < next_use,
        }
    }
}

/// The batches of one attempt and the shares that bound what it holds.
#[derive(Clone)]
pub struct AttemptBatchStore {
    shared: Arc<StoreShared>,
}

struct StoreShared {
    state: Mutex<StoreState>,
    /// Signalled whenever a batch leaves a moving state.
    settled: Condvar,
    host_pool: PinnedSlabPool,
    host_share_bytes: u64,
}

struct StoreState {
    next_batch: u64,
    batches: BTreeMap<u64, StoredFrame>,
    /// Bytes of the batches whose frames are on the device, those moving out included.
    stored_bytes: u64,
    /// Slab bytes of the batches on the host, those moving in or out included.
    host_bytes: u64,
    pins: u64,
    pin_clock: u64,
    retained_state: ShareLedger,
    deferred_join_probes: ShareLedger,
    /// Pins and evictions waiting for a move to settle.
    #[cfg(test)]
    waiting: usize,
}

struct ShareLedger {
    cap_bytes: u64,
    held_bytes: u64,
}

impl StoreState {
    fn ledger(&mut self, share: HoldShare) -> &mut ShareLedger {
        match share {
            HoldShare::RetainedState => &mut self.retained_state,
            HoldShare::DeferredJoinProbes => &mut self.deferred_join_probes,
        }
    }

    fn entry(&mut self, batch: u64) -> &mut StoredFrame {
        self.batches.get_mut(&batch).expect("a live handle or a mover names a stored batch")
    }
}

struct StoredFrame {
    residence: Residence,
    device_bytes: u64,
    /// Slab bytes the batch holds or has reserved while it is not on the device.
    slab_bytes: u64,
    next_use: NextUse,
    pins: usize,
    last_pin: u64,
    /// The handle dropped while the batch was moving; the mover removes it.
    abandoned: bool,
}

enum Residence {
    Device(GpuDataFrame),
    MovingOut,
    Host(HostDataFrame),
    MovingIn,
    /// A move left the device quarantined; every pin reports the fault.
    Lost(QueryError),
}

/// What a settled move leaves to drop once the lock is released.
#[derive(Default)]
struct Leftovers {
    _device: Option<GpuDataFrame>,
    _host: Option<HostDataFrame>,
}

impl fmt::Debug for AttemptBatchStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_tuple("AttemptBatchStore").field(&self.usage()).finish()
    }
}

/// Batches and bytes the store holds, with the bytes charged to each share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptBatchUsage {
    /// Batches waiting for their consumer, wherever they are.
    pub batches: usize,
    /// Observed device bytes of the batches on the device, those moving out included.
    pub stored_bytes: u64,
    /// Slab bytes of the batches on the host, those moving in or out included.
    pub host_bytes: u64,
    /// Pins taken since the attempt began. Each one is a read of a stored frame.
    pub pins: u64,
    /// Bytes charged to [`HoldShare::RetainedState`].
    pub retained_state_bytes: u64,
    /// Bytes charged to [`HoldShare::DeferredJoinProbes`].
    pub deferred_join_probe_bytes: u64,
}

/// What one [`AttemptBatchStore::evict`] did.
#[derive(Debug, Default)]
pub struct Eviction {
    /// Device bytes freed, those of moves that other threads finished while the eviction waited
    /// included.
    pub freed_bytes: u64,
    /// The failure of a move that could not pin host memory. The eviction tried no further move.
    pub pin_failure: Option<QueryError>,
}

impl StoreShared {
    fn state(&self) -> MutexGuard<'_, StoreState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, mut state: MutexGuard<'a, StoreState>) -> MutexGuard<'a, StoreState> {
        #[cfg(test)]
        {
            state.waiting += 1;
        }
        state = self.settled.wait(state).unwrap_or_else(PoisonError::into_inner);
        #[cfg(test)]
        {
            state.waiting -= 1;
        }
        state
    }

    fn slab_bytes_for(&self, bytes: u64) -> u64 {
        let slab = self.host_pool.slab_bytes() as u64;
        bytes.div_ceil(slab) * slab
    }

    /// Ends a move out of `batch`, which reserved `reserved` slab bytes, with `outcome`.
    fn settle_move_out(&self, batch: u64, reserved: u64, outcome: MoveOutcome) -> Leftovers {
        let mut state = self.state();
        state.host_bytes -= reserved;
        let entry = state.entry(batch);
        let abandoned = entry.abandoned;
        let device_bytes = entry.device_bytes;
        entry.slab_bytes = 0;
        let mut leftovers = Leftovers::default();
        let on_device = match outcome {
            MoveOutcome::Moved(host) if abandoned => {
                leftovers._host = Some(host);
                false
            },
            MoveOutcome::Moved(host) => {
                entry.slab_bytes = host.slab_bytes() as u64;
                entry.residence = Residence::Host(host);
                false
            },
            MoveOutcome::Kept(frame) if abandoned => {
                leftovers._device = Some(frame);
                false
            },
            MoveOutcome::Kept(frame) => {
                entry.residence = Residence::Device(frame);
                true
            },
            MoveOutcome::Lost(error) => {
                entry.residence = Residence::Lost(error);
                false
            },
        };
        let slab_bytes = entry.slab_bytes;
        state.host_bytes += slab_bytes;
        if !on_device {
            state.stored_bytes -= device_bytes;
        }
        if abandoned {
            state.batches.remove(&batch);
        }
        self.settled.notify_all();
        leftovers
    }

    /// Ends a restore of `batch` with `outcome`. A restored batch comes back pinned for the
    /// restoring reader, so no eviction can take it before that reader sees it.
    fn settle_move_in(&self, batch: u64, outcome: RestoreOutcome) -> (Option<GpuDataFrame>, Leftovers) {
        let mut state = self.state();
        let clock = state.pin_clock;
        let entry = state.entry(batch);
        // The restoring reader borrows the handle, so the handle cannot drop during a restore.
        debug_assert!(!entry.abandoned);
        let (device_bytes, slab_bytes) = (entry.device_bytes, entry.slab_bytes);
        let mut leftovers = Leftovers::default();
        let pinned = match outcome {
            RestoreOutcome::Restored { frame, host } => {
                let frame = *frame;
                leftovers._host = Some(host);
                entry.slab_bytes = 0;
                entry.residence = Residence::Device(frame.clone());
                entry.pins += 1;
                entry.last_pin = clock;
                state.host_bytes -= slab_bytes;
                state.stored_bytes += device_bytes;
                state.pins += 1;
                state.pin_clock += 1;
                Some(frame)
            },
            RestoreOutcome::Kept(host) => {
                entry.residence = Residence::Host(host);
                None
            },
            RestoreOutcome::Lost { error, host } => {
                leftovers._host = Some(host);
                entry.slab_bytes = 0;
                entry.residence = Residence::Lost(error);
                state.host_bytes -= slab_bytes;
                None
            },
        };
        self.settled.notify_all();
        (pinned, leftovers)
    }
}

enum MoveOutcome {
    Moved(HostDataFrame),
    Kept(GpuDataFrame),
    Lost(QueryError),
}

enum RestoreOutcome {
    Restored { frame: Box<GpuDataFrame>, host: HostDataFrame },
    Kept(HostDataFrame),
    Lost { error: QueryError, host: HostDataFrame },
}

/// Settles a move out that unwinds before it reports an outcome: the frame was dropped with the
/// mover's stack, so the batch is lost.
struct MoveOutGuard<'a> {
    shared: &'a StoreShared,
    batch: u64,
    reserved: u64,
    armed: bool,
}

impl MoveOutGuard<'_> {
    fn settle(mut self, outcome: MoveOutcome) -> Leftovers {
        self.armed = false;
        self.shared.settle_move_out(self.batch, self.reserved, outcome)
    }
}

impl Drop for MoveOutGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let error = QueryError::new(
                QueryErrorCode::Internal,
                "query_engine.runtime.attempt_batches.move_to_host",
                "a move of a stored batch to host memory unwound",
            );
            self.shared.settle_move_out(self.batch, self.reserved, MoveOutcome::Lost(error));
        }
    }
}

/// Settles a restore that unwinds before it reports an outcome: the host frame is unchanged and
/// goes back to the store.
struct MoveInGuard<'a> {
    shared: &'a StoreShared,
    batch: u64,
    host: Option<HostDataFrame>,
}

impl MoveInGuard<'_> {
    fn host(&self) -> &HostDataFrame {
        self.host.as_ref().expect("the guard holds the host frame until it settles")
    }

    fn settle(mut self, outcome: impl FnOnce(HostDataFrame) -> RestoreOutcome) -> (Option<GpuDataFrame>, Leftovers) {
        let host = self.host.take().expect("the guard holds the host frame until it settles");
        self.shared.settle_move_in(self.batch, outcome(host))
    }
}

impl Drop for MoveInGuard<'_> {
    fn drop(&mut self) {
        if let Some(host) = self.host.take() {
            self.shared.settle_move_in(self.batch, RestoreOutcome::Kept(host));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Runs on the evicting thread once a batch is marked as moving out, before its copy.
    static BEFORE_MOVE: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    /// Runs on the unpinning thread once a pin count is returned.
    static AFTER_UNPIN: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    /// Runs on the evicting thread once it found nothing to move, before it waits for other moves.
    static BEFORE_WAIT: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

impl AttemptBatchStore {
    /// An empty store for an attempt whose grant is `device_budget_bytes` and whose batches may
    /// occupy `host_share_bytes` of `host_pool`. The retained-state share is
    /// [`MemoryControlPolicy::retained_state_share_bytes`] of the grant and the deferred-probe
    /// share [`MemoryControlPolicy::partitioned_join_target_bytes`].
    pub(crate) fn new(device_budget_bytes: u64, host_pool: PinnedSlabPool, host_share_bytes: u64) -> Self {
        Self::with_caps(
            MemoryControlPolicy::retained_state_share_bytes(device_budget_bytes),
            MemoryControlPolicy::partitioned_join_target_bytes(device_budget_bytes),
            host_pool,
            host_share_bytes,
        )
    }

    fn with_caps(
        retained_state_cap_bytes: u64,
        deferred_join_probe_cap_bytes: u64,
        host_pool: PinnedSlabPool,
        host_share_bytes: u64,
    ) -> Self {
        let ledger = |cap_bytes| ShareLedger { cap_bytes, held_bytes: 0 };
        let state = StoreState {
            next_batch: 0,
            batches: BTreeMap::new(),
            stored_bytes: 0,
            host_bytes: 0,
            pins: 0,
            // Pin times start at 1, so a batch never pinned (time 0) precedes every epoch.
            pin_clock: 1,
            retained_state: ledger(retained_state_cap_bytes),
            deferred_join_probes: ledger(deferred_join_probe_cap_bytes),
            #[cfg(test)]
            waiting: 0,
        };
        let shared = StoreShared { state: Mutex::new(state), settled: Condvar::new(), host_pool, host_share_bytes };
        Self { shared: Arc::new(shared) }
    }

    /// Takes ownership of `frame`, observed at `device_bytes` and read next at `next_use`, until
    /// the returned handle drops.
    pub fn insert(&self, frame: GpuDataFrame, device_bytes: u64, next_use: NextUse) -> StoredBatch {
        let rows = frame.num_rows();
        let mut state = self.shared.state();
        let batch = state.next_batch;
        state.next_batch += 1;
        state.stored_bytes += device_bytes;
        let stored = StoredFrame {
            residence: Residence::Device(frame),
            device_bytes,
            slab_bytes: 0,
            next_use,
            pins: 0,
            last_pin: 0,
            abandoned: false,
        };
        state.batches.insert(batch, stored);
        StoredBatch { shared: Arc::clone(&self.shared), batch, rows, device_bytes }
    }

    /// Changes when each of `batches` is read next, under one lock, so that an eviction sees the
    /// order of one moment.
    pub fn set_next_uses<'a>(&self, batches: impl IntoIterator<Item = (&'a StoredBatch, NextUse)>) {
        let mut state = self.shared.state();
        for (batch, next_use) in batches {
            debug_assert!(Arc::ptr_eq(&batch.shared, &self.shared), "the batch belongs to this store");
            state.entry(batch.batch).next_use = next_use;
        }
    }

    /// An empty charge against `share`.
    pub fn charge(&self, share: HoldShare) -> HoldCharge {
        HoldCharge { shared: Arc::clone(&self.shared), share, bytes: 0 }
    }

    /// What the store holds now. An attempt that has ended holds nothing.
    pub fn usage(&self) -> AttemptBatchUsage {
        let state = self.shared.state();
        AttemptBatchUsage {
            batches: state.batches.len(),
            stored_bytes: state.stored_bytes,
            host_bytes: state.host_bytes,
            pins: state.pins,
            retained_state_bytes: state.retained_state.held_bytes,
            deferred_join_probe_bytes: state.deferred_join_probes.held_bytes,
        }
    }

    /// The current point in the order of pins. A unit of work that records it before it runs can
    /// exclude its own pins from an eviction.
    pub fn pin_epoch(&self) -> PinEpoch {
        PinEpoch(self.shared.state().pin_clock)
    }

    /// Device bytes of the batches that an eviction sparing `spare` could move to the host now,
    /// each of which the HOST share has room for, up to the bytes the share has left.
    pub fn movable_bytes(&self, spare: Spare) -> u64 {
        let state = self.shared.state();
        let left = self.shared.host_share_bytes.saturating_sub(state.host_bytes);
        let movable = self
            .movable(&state)
            .filter(|stored| !spare.spares(stored) && self.shared.slab_bytes_for(stored.device_bytes) <= left);
        movable.map(|stored| stored.device_bytes).sum::<u64>().min(left)
    }

    /// Whether the HOST share has room for every batch that could move now plus `incoming_bytes`,
    /// so that holding them needs no device memory beyond what eviction can free.
    pub fn host_covers(&self, incoming_bytes: u64) -> bool {
        let state = self.shared.state();
        let left = self.shared.host_share_bytes.saturating_sub(state.host_bytes);
        let movable = self.movable(&state).map(|stored| self.shared.slab_bytes_for(stored.device_bytes)).sum::<u64>();
        left > 0 && movable.saturating_add(self.shared.slab_bytes_for(incoming_bytes)) <= left
    }

    /// The batches on the device that no reader holds and that may move.
    fn movable<'a>(&self, state: &'a StoreState) -> impl Iterator<Item = &'a StoredFrame> {
        state.batches.values().filter(|stored| {
            stored.pins == 0 && matches!(&stored.residence, Residence::Device(frame) if frame.is_host_movable())
        })
    }

    /// Moves batches to host memory until at least `bytes` of device memory are free, or no batch
    /// that can move is left. Only batches bound to `submitter` move: the copy and the release of
    /// a batch are submitted to its stream, and the caller is the thread that submits to
    /// `submitter`. Batches a reader holds, batches that `spare` names, batches whose columns
    /// another frame shares and batches the HOST share cannot hold stay. Each move is recorded in
    /// `metrics`.
    ///
    /// When no batch can move and nothing was freed while other threads are moving batches out,
    /// the eviction waits for those moves and reports the bytes they freed, so that two units
    /// rejected at once do not both shrink while one move is about to free memory.
    ///
    /// # Errors
    ///
    /// A move whose copy could not be proven quarantines the device; the batch is lost and the
    /// fault is returned.
    pub fn evict(
        &self,
        bytes: u64,
        spare: Spare,
        submitter: &CudaStream,
        metrics: &MetricsRecorder,
    ) -> Result<Eviction> {
        let mut eviction = Eviction::default();
        if self.shared.host_share_bytes == 0 {
            return Ok(eviction);
        }
        let mut refused = HashSet::new();
        while eviction.freed_bytes < bytes {
            let Victim { batch, device_bytes, reserved, frame } =
                match self.take_victim(bytes - eviction.freed_bytes, spare, submitter, &mut refused) {
                    Pick::Victim(victim) => *victim,
                    Pick::Nothing { moving_out } => {
                        if eviction.freed_bytes == 0 && eviction.pin_failure.is_none() {
                            #[cfg(test)]
                            if let Some(hook) = BEFORE_WAIT.with(|hook| hook.borrow_mut().take()) {
                                hook();
                            }
                            eviction.freed_bytes = self.wait_for_moves_out(&moving_out);
                        }
                        break;
                    },
                };
            let guard = MoveOutGuard { shared: &self.shared, batch, reserved, armed: true };
            #[cfg(test)]
            if let Some(hook) = BEFORE_MOVE.with(|hook| hook.borrow_mut().take()) {
                hook();
            }
            match frame.into_frame().move_to_host(&self.shared.host_pool) {
                Ok(host) => {
                    metrics.record_host_spill(host.host_bytes() as u64, host.copy_time(), host.pin_time());
                    eviction.freed_bytes += device_bytes;
                    guard.settle(MoveOutcome::Moved(host));
                },
                Err(HostMoveError::Refused { frame, .. }) => {
                    refused.insert(batch);
                    guard.settle(MoveOutcome::Kept(GpuDataFrame::new(*frame)));
                },
                Err(HostMoveError::Failed { frame, error }) => {
                    // Host memory could not be pinned; no further move would succeed.
                    guard.settle(MoveOutcome::Kept(GpuDataFrame::new(*frame)));
                    eviction.pin_failure = Some(cudf_query_error(
                        "query_engine.runtime.attempt_batches.pin_host_memory",
                        "failed to pin host memory for a stored batch",
                        error,
                    ));
                    break;
                },
                Err(HostMoveError::Quarantined(error)) => {
                    let error = cudf_query_error(
                        "query_engine.runtime.attempt_batches.move_to_host",
                        "the copy of a stored batch to host memory could not be proven",
                        error,
                    );
                    guard.settle(MoveOutcome::Lost(error.clone()));
                    return Err(error);
                },
            }
        }
        Ok(eviction)
    }

    /// Waits until the `moving` batches, which other threads were moving out, have settled, and
    /// returns the device bytes of those that left the device.
    fn wait_for_moves_out(&self, moving: &[(u64, u64)]) -> u64 {
        let mut state = self.shared.state();
        let still_moving = |state: &StoreState, batch: &u64| {
            state.batches.get(batch).is_some_and(|stored| matches!(stored.residence, Residence::MovingOut))
        };
        while moving.iter().any(|(batch, _)| still_moving(&state, batch)) {
            state = self.shared.wait(state);
        }
        let left_device = |batch: &u64| {
            state.batches.get(batch).is_none_or(|stored| !matches!(stored.residence, Residence::Device(_)))
        };
        moving.iter().filter(|(batch, _)| left_device(batch)).map(|(_, bytes)| bytes).sum()
    }

    /// Marks the batch to move next as moving and takes its frame. When no batch on `submitter`
    /// can move, returns the batches that other threads are moving out, found under the same
    /// lock, so that a move that settles before the caller waits still counts. `missing` is the
    /// device memory still to free.
    fn take_victim(&self, missing: u64, spare: Spare, submitter: &CudaStream, refused: &mut HashSet<u64>) -> Pick {
        let mut state = self.shared.state();
        loop {
            let nothing = |state: &StoreState| Pick::Nothing {
                moving_out: state
                    .batches
                    .iter()
                    .filter(|(_, stored)| matches!(stored.residence, Residence::MovingOut))
                    .map(|(&batch, stored)| (batch, stored.device_bytes))
                    .collect(),
            };
            let left = self.shared.host_share_bytes.saturating_sub(state.host_bytes);
            if left == 0 {
                return nothing(&state);
            }
            let candidates = state
                .batches
                .iter()
                .filter(|(batch, stored)| {
                    stored.pins == 0
                        && !refused.contains(*batch)
                        && !spare.spares(stored)
                        && matches!(
                            &stored.residence,
                            Residence::Device(frame) if frame.is_host_movable() && frame.frame().uses_stream(submitter)
                        )
                })
                .map(|(&batch, stored)| (stored.next_use, stored.device_bytes, batch))
                .collect::<Vec<_>>();
            let Some(furthest) = candidates.iter().map(|(next_use, ..)| *next_use).max() else {
                return nothing(&state);
            };
            let at_furthest = candidates.iter().filter(|(next_use, ..)| *next_use == furthest);
            let covering =
                at_furthest.clone().filter(|(_, bytes, _)| *bytes >= missing).min_by_key(|(_, bytes, _)| *bytes);
            let (_, _, batch) = *covering
                .or_else(|| at_furthest.max_by_key(|(_, bytes, _)| *bytes))
                .expect("a candidate is at the furthest next use");
            let entry = state.entry(batch);
            let Residence::Device(frame) = &entry.residence else { unreachable!("the candidate is on the device") };
            let reserved = match frame.frame().host_slab_bytes(&self.shared.host_pool) {
                Ok(bytes) if bytes as u64 <= left => bytes as u64,
                _ => {
                    refused.insert(batch);
                    continue;
                },
            };
            let Residence::Device(frame) = mem::replace(&mut entry.residence, Residence::MovingOut) else {
                unreachable!("the candidate is on the device")
            };
            entry.slab_bytes = reserved;
            let device_bytes = entry.device_bytes;
            state.host_bytes += reserved;
            return Pick::Victim(Box::new(Victim { batch, device_bytes, reserved, frame }));
        }
    }
}

/// What [`AttemptBatchStore::take_victim`] found.
enum Pick {
    Victim(Box<Victim>),
    /// The batches, with their device bytes, that other threads were moving out.
    Nothing {
        moving_out: Vec<(u64, u64)>,
    },
}

/// A batch marked as moving out, with the slab bytes reserved for it.
struct Victim {
    batch: u64,
    device_bytes: u64,
    reserved: u64,
    frame: GpuDataFrame,
}

/// One waiting batch. Dropping the handle releases the frame.
pub struct StoredBatch {
    shared: Arc<StoreShared>,
    batch: u64,
    rows: usize,
    device_bytes: u64,
}

impl StoredBatch {
    /// Rows of the batch.
    pub fn num_rows(&self) -> usize {
        self.rows
    }

    /// Device bytes observed when the batch entered the store.
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// Pins the batch for reading. A batch on the host is copied back to the device first, on
    /// this thread and in the batch's own execution domain, and the restore is recorded in
    /// `metrics`. A batch that another thread is moving is pinned once the move settles.
    ///
    /// # Errors
    ///
    /// A restore the query cap rejects leaves the batch on the host and returns the rejection, so
    /// the step that asked for it can run again once memory is free. After a fault that
    /// quarantined the device the batch is lost, and every pin reports the fault.
    pub fn pin(&self, metrics: &MetricsRecorder) -> Result<BatchPin<'_>> {
        let mut state = self.shared.state();
        let host = loop {
            let clock = state.pin_clock;
            let entry = state.entry(self.batch);
            match &entry.residence {
                Residence::Device(frame) => {
                    let frame = frame.clone();
                    entry.pins += 1;
                    entry.last_pin = clock;
                    state.pins += 1;
                    state.pin_clock += 1;
                    return Ok(BatchPin { frame, _pin: PinCount { batch: self } });
                },
                Residence::Lost(error) => return Err(error.clone()),
                Residence::MovingOut | Residence::MovingIn => state = self.shared.wait(state),
                Residence::Host(_) => {
                    let Residence::Host(host) = mem::replace(&mut entry.residence, Residence::MovingIn) else {
                        unreachable!("the batch is on the host")
                    };
                    break host;
                },
            }
        };
        drop(state); // The copy back runs without the store lock.
        self.restore(host, metrics).map(|frame| BatchPin { frame, _pin: PinCount { batch: self } })
    }

    /// Copies `host` back to the device and returns the batch pinned.
    fn restore(&self, host: HostDataFrame, metrics: &MetricsRecorder) -> Result<GpuDataFrame> {
        let guard = MoveInGuard { shared: &self.shared, batch: self.batch, host: Some(host) };
        let started = Instant::now();
        match guard.host().to_device() {
            Ok(frame) => {
                metrics.record_host_restore(guard.host().host_bytes() as u64, started.elapsed());
                let frame = GpuDataFrame::new(frame);
                let (pinned, _leftovers) =
                    guard.settle(|host| RestoreOutcome::Restored { frame: Box::new(frame), host });
                Ok(pinned.expect("a restored batch comes back pinned"))
            },
            Err(error) => {
                let unhealthy = device_health_snapshot(guard.host().device()).status() == DeviceHealthStatus::Unhealthy;
                let error = cudf_query_error(
                    "query_engine.runtime.attempt_batches.restore",
                    "failed to copy a stored batch back to device memory",
                    error,
                );
                if unhealthy {
                    let lost = error.clone();
                    guard.settle(|host| RestoreOutcome::Lost { error: lost, host });
                } else {
                    guard.settle(RestoreOutcome::Kept);
                }
                Err(error)
            },
        }
    }
}

impl Drop for StoredBatch {
    fn drop(&mut self) {
        let mut state = self.shared.state();
        let entry = state.entry(self.batch);
        if matches!(entry.residence, Residence::MovingOut | Residence::MovingIn) {
            entry.abandoned = true;
            return;
        }
        let stored = state.batches.remove(&self.batch).expect("the batch is stored");
        match &stored.residence {
            Residence::Device(_) => state.stored_bytes -= stored.device_bytes,
            Residence::Host(_) => state.host_bytes -= stored.slab_bytes,
            Residence::MovingOut | Residence::MovingIn | Residence::Lost(_) => {},
        }
        // Device buffers return to the query domain's allocator and slabs to the pool outside the lock.
        drop(state);
    }
}

/// A read of one stored batch. It borrows the handle, so the batch stays on the device while the
/// pin lives, and the frame it lends shares the batch's device buffers.
pub struct BatchPin<'a> {
    // Fields drop in declaration order: the lent frame goes before the pin count, so an eviction
    // never finds the batch unpinned while this frame still shares its columns.
    frame: GpuDataFrame,
    _pin: PinCount<'a>,
}

impl BatchPin<'_> {
    /// The pinned frame.
    pub fn frame(&self) -> &GpuDataFrame {
        &self.frame
    }
}

/// The pin a [`BatchPin`] holds, returned when it drops.
struct PinCount<'a> {
    batch: &'a StoredBatch,
}

impl Drop for PinCount<'_> {
    fn drop(&mut self) {
        self.batch.shared.state().entry(self.batch.batch).pins -= 1;
        #[cfg(test)]
        if let Some(hook) = AFTER_UNPIN.with(|hook| hook.borrow_mut().take()) {
            hook();
        }
    }
}

/// One holder's part of a share. It returns to the share when dropped.
pub struct HoldCharge {
    shared: Arc<StoreShared>,
    share: HoldShare,
    bytes: u64,
}

impl HoldCharge {
    /// The largest size this charge can take now: the cap less what other holders charge.
    pub fn limit_bytes(&self) -> u64 {
        let mut state = self.shared.state();
        let ledger = state.ledger(self.share);
        ledger.cap_bytes.saturating_sub(ledger.held_bytes - self.bytes)
    }

    /// Resizes the charge to `bytes`. Shrinking always succeeds. Growing past the cap fails and
    /// leaves the charge as it was.
    pub fn try_resize(&mut self, bytes: u64) -> bool {
        let mut state = self.shared.state();
        let ledger = state.ledger(self.share);
        let others = ledger.held_bytes - self.bytes;
        if bytes > self.bytes && bytes > ledger.cap_bytes.saturating_sub(others) {
            return false;
        }
        ledger.held_bytes = others + bytes;
        self.bytes = bytes;
        true
    }
}

impl Drop for HoldCharge {
    fn drop(&mut self) {
        self.shared.state().ledger(self.share).held_bytes -= self.bytes;
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        panic::{AssertUnwindSafe, catch_unwind},
        rc::Rc,
        sync::mpsc,
        thread,
    };

    use arrow::{array::Int64Array, record_batch::RecordBatch};
    use cudf::{DataFrame, Runtime, testing::device_safety::DeviceSafetyTestScope};
    use cudf_sys::test_support::{cudf_test_stream_allow_synchronize, cudf_test_stream_fail_synchronize};

    use super::*;
    use crate::{
        observability::{AdmissionRequestId, PlanExecutionId, RuntimeObservationHandle},
        runtime::gpu::ledger::DeviceLedger,
    };

    const SLAB: usize = 64 * 1024;
    /// Spares no batch: every next use comes at or after the first.
    const ANY: Spare = Spare::UsedBefore(NextUse::new(0, 0));

    fn pool(capacity_bytes: usize) -> PinnedSlabPool {
        PinnedSlabPool::new(SLAB, SLAB, capacity_bytes).expect("pool")
    }

    fn metrics() -> MetricsRecorder {
        MetricsRecorder::new(RuntimeObservationHandle::disabled(), PlanExecutionId::new("store"))
    }

    /// A frame of `rows` values starting at `first`.
    fn frame(runtime: &Runtime, first: i64, rows: i64) -> GpuDataFrame {
        let values = (first..first + rows).collect::<Vec<_>>();
        GpuDataFrame::new(DataFrame::from_series([("v", runtime.series(&values).unwrap())]).unwrap())
    }

    fn insert(store: &AttemptBatchStore, frame: GpuDataFrame, next_use: NextUse) -> StoredBatch {
        let bytes = frame.frame().host_layout_bytes().unwrap() as u64;
        store.insert(frame, bytes, next_use)
    }

    fn values(pin: &BatchPin<'_>) -> Vec<i64> {
        let batch: RecordBatch = pin.frame().frame().to_record_batch().unwrap();
        let column = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        column.values().to_vec()
    }

    fn on_host(batch: &StoredBatch) -> bool {
        matches!(batch.shared.state().batches[&batch.batch].residence, Residence::Host(_))
    }

    #[test]
    fn holders_of_one_share_compete_for_its_cap_and_return_it_on_drop() {
        let store = AttemptBatchStore::with_caps(100, 10, pool(0), 0);
        let mut tables = store.charge(HoldShare::RetainedState);
        let mut slices = store.charge(HoldShare::RetainedState);
        let mut probes = store.charge(HoldShare::DeferredJoinProbes);

        assert!(tables.try_resize(60));
        assert_eq!(slices.limit_bytes(), 40);
        assert!(!slices.try_resize(41), "two holders of one share compete for its cap");
        assert_eq!(store.usage().retained_state_bytes, 60, "a refused charge changes nothing");
        assert!(slices.try_resize(40));
        assert!(probes.try_resize(10), "the shares are independent");
        assert!(!probes.try_resize(u64::MAX));
        assert!(slices.try_resize(5), "a charge can always shrink");

        drop(tables);
        assert_eq!(slices.limit_bytes(), 100);
        drop(slices);
        drop(probes);
        let usage = store.usage();
        assert_eq!((usage.batches, usage.retained_state_bytes, usage.deferred_join_probe_bytes), (0, 0, 0));
    }

    #[test]
    fn a_pin_restores_a_moved_batch_and_returns_its_slabs() {
        let runtime = Runtime::new().unwrap();
        let pool = pool(1 << 20);
        let store = AttemptBatchStore::with_caps(0, 0, pool.clone(), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 10_000), NextUse::new(0, 0));

        assert_eq!(store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes, batch.device_bytes());
        let usage = store.usage();
        assert_eq!((usage.stored_bytes, usage.host_bytes), (0, 2 * SLAB as u64));
        let pin = batch.pin(&metrics).unwrap();
        assert_eq!(values(&pin), (0..10_000).collect::<Vec<_>>());
        let usage = store.usage();
        assert_eq!((usage.stored_bytes, usage.host_bytes), (batch.device_bytes(), 0));
        assert_eq!(pool.usage().leased_bytes, 0, "a restored batch keeps no slab");
        drop(pin);
        assert_eq!(
            store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes,
            batch.device_bytes(),
            "a restored batch moves again"
        );
        drop(batch);
        assert_eq!((store.usage().batches, store.usage().host_bytes, pool.usage().leased_bytes), (0, 0, 0));
    }

    #[test]
    fn eviction_moves_the_batch_used_last_first() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(16 << 20), 16 << 20);
        let metrics = metrics();
        let soon = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 7));
        let late_small = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(2, 1));
        let late_large = insert(&store, frame(&runtime, 0, 50_000), NextUse::new(2, 1));
        let later_pinned = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(3, 0));
        let middle = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(1, 0));
        let pin = later_pinned.pin(&metrics).unwrap();

        // Among the latest key, the smallest batch that covers one byte goes.
        assert_eq!(store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes, late_small.device_bytes());
        assert!(on_host(&late_small) && !on_host(&late_large), "a pinned batch never moves");
        late_small.pin(&metrics).unwrap();
        // Nothing of that key covers more than the largest, so the largest goes.
        let missing = late_large.device_bytes() + 1;
        let freed = store.evict(missing, ANY, runtime.stream(), &metrics).unwrap().freed_bytes;
        assert!(on_host(&late_large));
        assert!(freed >= missing && !on_host(&soon) && !on_host(&later_pinned));

        drop(pin);
        let since = store.pin_epoch();
        middle.pin(&metrics).unwrap();
        let freed = store.evict(u64::MAX, Spare::PinnedSince(since), runtime.stream(), &metrics).unwrap().freed_bytes;
        assert!(freed > 0 && on_host(&later_pinned) && on_host(&soon));
        assert!(!on_host(&middle), "a batch pinned since the epoch stays");
    }

    #[test]
    fn an_eviction_spares_the_batches_used_before_a_point() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(16 << 20), 16 << 20);
        let metrics = metrics();
        let soon = insert(&store, frame(&runtime, 0, 50_000), NextUse::new(0, 3));
        let late = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(1, 0));
        let spare = Spare::UsedBefore(NextUse::new(1, 0));

        assert_eq!(store.movable_bytes(spare), late.device_bytes());
        assert_eq!(store.evict(u64::MAX, spare, runtime.stream(), &metrics).unwrap().freed_bytes, late.device_bytes());
        assert!(on_host(&late) && !on_host(&soon));
    }

    #[test]
    fn a_changed_next_use_changes_what_moves_next() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(16 << 20), 16 << 20);
        let metrics = metrics();
        let soon = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let late = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(1, 0));

        store.set_next_uses([(&soon, NextUse::new(2, 0))]);
        assert_eq!(store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes, soon.device_bytes());
        assert!(on_host(&soon) && !on_host(&late));
    }

    /// A coordinator of another fragment submits to the other stream, so this eviction leaves
    /// that fragment's batch for it.
    #[test]
    fn an_eviction_moves_only_the_batches_on_its_callers_stream() {
        let runtime = Runtime::new().unwrap();
        let other = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(16 << 20), 16 << 20);
        let metrics = metrics();
        let own = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let foreign = insert(&store, frame(&other, 0, 1_000), NextUse::new(1, 0));

        let freed = store.evict(u64::MAX, ANY, runtime.stream(), &metrics).unwrap().freed_bytes;
        assert_eq!(freed, own.device_bytes());
        assert!(on_host(&own) && !on_host(&foreign));

        let freed = store.evict(u64::MAX, ANY, other.stream(), &metrics).unwrap().freed_bytes;
        assert_eq!(freed, foreign.device_bytes());
        assert!(on_host(&foreign));
    }

    #[test]
    fn leased_or_oversized_batches_stay_on_the_device() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), SLAB as u64);
        let metrics = metrics();
        let ledger = DeviceLedger::for_test(runtime.device().ordinal(), 1 << 20, 1);
        let grant = ledger
            .admit_with_configured_floor_and_soft_working_set_hint_for_test(AdmissionRequestId::new(1), 1, 1 << 20)
            .unwrap()
            .expect("grant fits");
        let owner = grant.retain_resident_owner(800).expect("owner is recorded");
        assert!(owner.is_some());
        let leased =
            insert(&store, frame(&runtime, 0, 100).with_retained_normalization_source(owner), NextUse::new(1, 0));
        let oversized = insert(&store, frame(&runtime, 0, 100_000), NextUse::new(1, 0));

        assert_eq!(store.evict(u64::MAX, ANY, runtime.stream(), &metrics).unwrap().freed_bytes, 0);
        assert!(!on_host(&leased) && !on_host(&oversized));
        assert_eq!(store.usage().host_bytes, 0);
        assert_eq!(store.movable_bytes(ANY), 0);
    }

    #[test]
    fn a_pin_waits_for_a_move_on_another_thread() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let (marked, on_marked) = mpsc::channel();
        let (release, on_release) = mpsc::channel::<()>();

        thread::scope(|scope| {
            let mover = scope.spawn(|| {
                BEFORE_MOVE.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        marked.send(()).unwrap();
                        on_release.recv().unwrap();
                    }));
                });
                store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes
            });
            on_marked.recv().unwrap();
            let reader = scope.spawn(|| values(&batch.pin(&metrics).unwrap()));
            while store.shared.state().waiting == 0 && !reader.is_finished() {
                thread::yield_now();
            }
            release.send(()).unwrap();
            assert_eq!(mover.join().unwrap(), batch.device_bytes());
            assert_eq!(reader.join().unwrap(), (0..1_000).collect::<Vec<_>>());
        });
        let usage = store.usage();
        assert_eq!((usage.stored_bytes, usage.host_bytes), (batch.device_bytes(), 0), "the reader restored it");
    }

    /// A pin returns its count only after the frame it lent has dropped, so an eviction that runs
    /// as soon as the batch is unpinned finds its columns unshared and moves it.
    #[test]
    fn a_batch_can_move_as_soon_as_its_last_pin_drops() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), 1 << 20);
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let freed = Rc::new(Cell::new(0));
        let freed_by_hook = Rc::clone(&freed);
        AFTER_UNPIN.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                freed_by_hook.set(store.evict(1, ANY, runtime.stream(), &metrics()).unwrap().freed_bytes)
            }));
        });

        drop(batch.pin(&metrics()).unwrap());
        assert_eq!(freed.get(), batch.device_bytes());
    }

    /// Two threads evict at once and only one batch can move. The thread that finds nothing to
    /// move waits for the other thread's move and reports the bytes it freed.
    #[test]
    fn an_eviction_with_nothing_to_move_waits_for_a_move_on_another_thread() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let (marked, on_marked) = mpsc::channel();
        let (release, on_release) = mpsc::channel::<()>();

        thread::scope(|scope| {
            let mover = scope.spawn(|| {
                BEFORE_MOVE.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        marked.send(()).unwrap();
                        on_release.recv().unwrap();
                    }));
                });
                store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes
            });
            on_marked.recv().unwrap();
            let second = scope.spawn(|| store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes);
            while store.shared.state().waiting == 0 && !second.is_finished() {
                thread::yield_now();
            }
            release.send(()).unwrap();
            assert_eq!(mover.join().unwrap(), batch.device_bytes());
            assert_eq!(
                second.join().unwrap(),
                batch.device_bytes(),
                "the second eviction counts the move it waited for"
            );
        });
    }

    /// The other thread's move settles after the second eviction found nothing to move and before
    /// it waits. The second eviction still counts the move it found in flight.
    #[test]
    fn an_eviction_counts_a_move_that_settles_before_it_waits() {
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        let (marked, on_marked) = mpsc::channel();
        let (release, on_release) = mpsc::channel::<()>();
        let (settled, on_settled) = mpsc::channel::<()>();

        thread::scope(|scope| {
            let mover = scope.spawn(|| {
                BEFORE_MOVE.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        marked.send(()).unwrap();
                        on_release.recv().unwrap();
                    }));
                });
                store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes
            });
            on_marked.recv().unwrap();
            let second = scope.spawn(|| {
                BEFORE_WAIT.with(|hook| {
                    *hook.borrow_mut() = Some(Box::new(move || {
                        release.send(()).unwrap();
                        on_settled.recv().unwrap();
                    }));
                });
                store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes
            });
            assert_eq!(mover.join().unwrap(), batch.device_bytes());
            settled.send(()).unwrap();
            assert_eq!(second.join().unwrap(), batch.device_bytes(), "the second eviction counts the settled move");
        });
    }

    /// A pool whose first region cannot be pinned keeps the batch on the device, and the eviction
    /// returns the failure instead of dropping it.
    #[test]
    fn an_eviction_returns_the_failure_to_pin_host_memory() {
        let runtime = Runtime::new().unwrap();
        // A 1 PiB region exceeds the process's address space, so pinning it fails at once.
        let unpinnable = PinnedSlabPool::new(1 << 20, 1 << 50, 1 << 50).unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, unpinnable, 1 << 50);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));

        let eviction = store.evict(1, ANY, runtime.stream(), &metrics).unwrap();
        assert_eq!(eviction.freed_bytes, 0);
        assert!(eviction.pin_failure.is_some(), "{eviction:?}");
        let usage = store.usage();
        assert_eq!((usage.stored_bytes, usage.host_bytes), (batch.device_bytes(), 0));
    }

    #[test]
    fn a_handle_dropped_during_a_move_leaves_nothing() {
        let runtime = Runtime::new().unwrap();
        let pool = pool(1 << 20);
        let store = AttemptBatchStore::with_caps(0, 0, pool.clone(), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        BEFORE_MOVE.with(|hook| *hook.borrow_mut() = Some(Box::new(move || drop(batch))));

        assert!(store.evict(1, ANY, runtime.stream(), &metrics).unwrap().freed_bytes > 0);
        let usage = store.usage();
        assert_eq!((usage.batches, usage.stored_bytes, usage.host_bytes), (0, 0, 0));
        assert_eq!(pool.usage().leased_bytes, 0);
    }

    #[test]
    fn a_move_that_unwinds_leaves_no_bytes_and_reports_the_batch_lost() {
        let runtime = Runtime::new().unwrap();
        let pool = pool(1 << 20);
        let store = AttemptBatchStore::with_caps(0, 0, pool.clone(), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));
        BEFORE_MOVE.with(|hook| *hook.borrow_mut() = Some(Box::new(|| panic!("injected unwind during a move"))));

        catch_unwind(AssertUnwindSafe(|| store.evict(1, ANY, runtime.stream(), &metrics)))
            .expect_err("the move unwinds");
        let usage = store.usage();
        assert_eq!((usage.batches, usage.stored_bytes, usage.host_bytes), (1, 0, 0));
        assert!(batch.pin(&metrics).is_err(), "a pin of a lost batch fails");
        drop(batch);
        assert_eq!((store.usage().batches, pool.usage().leased_bytes), (0, 0));
    }

    #[test]
    fn a_failed_synchronization_quarantines_the_device_and_loses_the_batch() {
        let scope = DeviceSafetyTestScope::install([]);
        let runtime = Runtime::new().unwrap();
        let store = AttemptBatchStore::with_caps(0, 0, pool(1 << 20), 1 << 20);
        let metrics = metrics();
        let batch = insert(&store, frame(&runtime, 0, 1_000), NextUse::new(0, 0));

        // SAFETY: the shim's test hooks only toggle a process-wide flag.
        unsafe { cudf_test_stream_fail_synchronize() };
        let moved = store.evict(1, ANY, runtime.stream(), &metrics);
        unsafe { cudf_test_stream_allow_synchronize() };
        let error = moved.expect_err("an unproven copy fails the eviction");
        assert_eq!(scope.health_snapshot(runtime.device()).status(), DeviceHealthStatus::Unhealthy);
        assert_eq!(batch.pin(&metrics).err().map(|error| error.code()), Some(error.code()));
        let usage = store.usage();
        assert_eq!((usage.stored_bytes, usage.host_bytes), (0, 0));
    }
}
