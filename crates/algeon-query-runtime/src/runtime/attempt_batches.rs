//! Device batches one attempt keeps between the step that produced them and the step that
//! consumes them.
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
//! The store also owns the shares of the grant that bound what the attempt holds across input
//! pieces ([`HoldShare`], `website/docs/design/admission.mdx#kept-join-tables`). Join hash tables
//! are not frames and cannot enter the store, so their owners charge a share with [`HoldCharge`],
//! as holders of stored batches do.
//!
//! An attempt has one store, which every fragment and execution lane of the attempt reaches
//! through its execution context, so the shares bound the attempt as a whole. Coordinators insert
//! batches. An execution lane pins the handles a coordinator gave it and inserts none. The lock
//! exists because handles move to lanes and a frame stream that owns batches can be dropped on
//! another thread.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use query_planning::{error::Result, execution_contracts::MemoryControlPolicy};

use crate::runtime::resident::GpuDataFrame;

/// A part of the attempt's grant that bounds one kind of held state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldShare {
    /// Kept join hash tables and the input grouped aggregates hold.
    RetainedState,
    /// Probe rows that partitioned joins defer for partitions without a kept table.
    DeferredJoinProbes,
}

/// The batches of one attempt and the shares that bound what it holds.
#[derive(Clone)]
pub struct AttemptBatchStore {
    shared: Arc<StoreShared>,
}

struct StoreShared {
    state: Mutex<StoreState>,
}

struct StoreState {
    next_batch: u64,
    batches: BTreeMap<u64, StoredFrame>,
    stored_bytes: u64,
    pins: u64,
    retained_state: ShareLedger,
    deferred_join_probes: ShareLedger,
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
}

struct StoredFrame {
    frame: GpuDataFrame,
    device_bytes: u64,
}

impl fmt::Debug for AttemptBatchStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_tuple("AttemptBatchStore").field(&self.usage()).finish()
    }
}

/// Batches and bytes the store holds, with the bytes charged to each share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptBatchUsage {
    /// Batches waiting for their consumer.
    pub batches: usize,
    /// Observed device bytes of those batches.
    pub stored_bytes: u64,
    /// Pins taken since the attempt began. Each one is a read of a stored frame.
    pub pins: u64,
    /// Bytes charged to [`HoldShare::RetainedState`].
    pub retained_state_bytes: u64,
    /// Bytes charged to [`HoldShare::DeferredJoinProbes`].
    pub deferred_join_probe_bytes: u64,
}

impl StoreShared {
    fn state(&self) -> MutexGuard<'_, StoreState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Removes a batch and returns its frame, which the caller drops after the lock is released:
    /// releasing device buffers calls into the query domain's allocator.
    fn remove(&self, batch: u64) -> Option<StoredFrame> {
        let mut state = self.state();
        let stored = state.batches.remove(&batch)?;
        state.stored_bytes -= stored.device_bytes;
        Some(stored)
    }
}

impl AttemptBatchStore {
    /// An empty store for an attempt whose grant is `device_budget_bytes`. The retained-state
    /// share is [`MemoryControlPolicy::retained_state_share_bytes`] of the grant and the
    /// deferred-probe share [`MemoryControlPolicy::partitioned_join_target_bytes`].
    pub(crate) fn for_device_budget(device_budget_bytes: u64) -> Self {
        Self::with_caps(
            MemoryControlPolicy::retained_state_share_bytes(device_budget_bytes),
            MemoryControlPolicy::partitioned_join_target_bytes(device_budget_bytes),
        )
    }

    fn with_caps(retained_state_cap_bytes: u64, deferred_join_probe_cap_bytes: u64) -> Self {
        let ledger = |cap_bytes| ShareLedger { cap_bytes, held_bytes: 0 };
        let state = StoreState {
            next_batch: 0,
            batches: BTreeMap::new(),
            stored_bytes: 0,
            pins: 0,
            retained_state: ledger(retained_state_cap_bytes),
            deferred_join_probes: ledger(deferred_join_probe_cap_bytes),
        };
        Self { shared: Arc::new(StoreShared { state: Mutex::new(state) }) }
    }

    /// Takes ownership of `frame`, observed at `device_bytes`, until the returned handle drops.
    pub fn insert(&self, frame: GpuDataFrame, device_bytes: u64) -> StoredBatch {
        let rows = frame.num_rows();
        let mut state = self.shared.state();
        let batch = state.next_batch;
        state.next_batch += 1;
        state.stored_bytes += device_bytes;
        state.batches.insert(batch, StoredFrame { frame, device_bytes });
        StoredBatch { shared: Arc::clone(&self.shared), batch, rows, device_bytes }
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
            pins: state.pins,
            retained_state_bytes: state.retained_state.held_bytes,
            deferred_join_probe_bytes: state.deferred_join_probes.held_bytes,
        }
    }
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

    /// Pins the batch for reading. A batch that cannot be made readable on the device fails the
    /// pin and stays stored, so the step that asked for it can run again.
    pub fn pin(&self) -> Result<BatchPin<'_>> {
        let mut state = self.shared.state();
        state.pins += 1;
        let frame = state.batches.get(&self.batch).expect("a live handle names a stored batch").frame.clone();
        Ok(BatchPin { _batch: self, frame })
    }
}

impl Drop for StoredBatch {
    fn drop(&mut self) {
        self.shared.remove(self.batch);
    }
}

/// A read of one stored batch. It borrows the handle, so the batch stays stored while the pin
/// lives, and the frame it lends shares the batch's device buffers.
pub struct BatchPin<'a> {
    _batch: &'a StoredBatch,
    frame: GpuDataFrame,
}

impl BatchPin<'_> {
    /// The pinned frame.
    pub fn frame(&self) -> &GpuDataFrame {
        &self.frame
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
    use super::*;

    #[test]
    fn holders_of_one_share_compete_for_its_cap_and_return_it_on_drop() {
        let store = AttemptBatchStore::with_caps(100, 10);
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
}
