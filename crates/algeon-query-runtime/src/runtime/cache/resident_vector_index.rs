//! Accounted cuVS index cache.
//!
//! An entry is one built index that owns its vectors and row identifiers. Its
//! bytes live in a private allocation scope of the device's shared
//! [`cudf::CacheAllocationDomain`] and carry one `CacheResidency` charge.
//!
//! Any number of queries can pin one entry and search it at the same time.
//! Only unpinned entries are evicted. One caller at a time builds a missing
//! key; the others wait for its outcome:
//!
//! - **Published.** The waiters pin the new entry.
//! - **Bypassed.** The index does not fit, so every waiter runs without the
//!   cache for the same reason.
//! - **Abandoned.** The builder failed or was cancelled. One waiter becomes the
//!   next builder, so an error of one query does not reach another.
//!
//! With an index directory configured, a caller that claims a missing key first
//! looks for the index there, and a built index is written to it.
//!
//! The index type is opaque here because `algeon-query-engine` owns the cuVS
//! dependency.

use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    fmt, mem,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak},
    time::Instant,
};

use cudf::{
    ReadGrant,
    runtime::{DeviceHealthStatus, device_health_snapshot, quarantine_device_resource},
};
use query_planning::{
    error::{QueryError, QueryErrorCode, Result},
    plan::{PlanFingerprint, ResidentVectorIndexKey, VectorIndexCacheBypass},
};
use tokio::sync::watch;

#[doc(hidden)]
pub use super::vector_index_store::{IndexFiles, StoredIndexContents, StoredVectorIndex};
use super::{
    CacheResidency, CacheResidencyChargeTransaction, CacheResidencyDestruction, CacheResidencyPin, CacheResidencyState,
    CacheVectorIndexActivity,
    reclaim::{
        CacheAccess, CacheEntryClass, CacheReclaimer, CacheReservationRequest, ReclaimableCache, ReservedCacheMemory,
    },
    scope_teardown::prove_scope_empty,
    vector_index_store::VectorIndexStore,
};
use crate::{
    native_error::cudf_query_error,
    runtime::{ExecutionCancellation, gpu::DeviceLedger},
};

const OPERATION: &str = "query_engine.runtime.cache.resident_vector_index";
/// Failed builds remembered per reason, so that a key which cannot be cached is
/// not rebuilt per query.
const MAX_REMEMBERED_FAILURES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildOutcome {
    Pending,
    Published,
    Bypassed(VectorIndexCacheBypass),
    Abandoned,
}

/// An index that the cache can retain and write to the index directory.
#[doc(hidden)]
pub trait RetainedVectorIndex: Any + Send + Sync {
    /// Lets `reader`'s stream read the cuDF columns of the index, or returns
    /// `None` for an index without any. The index has published them, so a
    /// search submits nothing to the stream of the cache scope.
    fn read_grant(&self, reader: &cudf::Runtime) -> Result<Option<ReadGrant>>;

    /// Writes the index files and describes them. Device reads use `reader`,
    /// on which the call allocates at most 16 MiB.
    fn write(&self, reader: &Arc<cudf::Runtime>, files: &IndexFiles<'_>) -> Result<StoredIndexContents>;
}

/// Device memory that writing an index to disk may use.
const INDEX_WRITE_DEVICE_BYTES: u64 = 16 << 20;

/// Result of looking up one key.
#[doc(hidden)]
pub enum ResidentVectorIndexLookup {
    Hit(ResidentVectorIndexLease),
    /// The caller must build the index or resolve the claim. Other callers wait.
    Build(ResidentVectorIndexBuildClaim),
    Bypass(VectorIndexCacheBypass),
}

/// Result of reserving cache memory for a claimed build.
#[doc(hidden)]
pub enum ResidentVectorIndexReservation {
    Reserved(ResidentVectorIndexInsertTransaction),
    Bypass(VectorIndexCacheBypass),
}

struct Entry {
    /// Taken once, by the caller that destroys the entry.
    index: Mutex<Option<Arc<dyn RetainedVectorIndex>>>,
    allocation_scope: cudf::CacheAllocationScope,
    residency: CacheResidency,
    /// Last lookup or release of a pin, so that a long use does not count as
    /// idle time.
    last_access: Mutex<CacheAccess>,
}

impl Entry {
    fn last_access(&self) -> CacheAccess {
        *self.last_access.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn record_access(&self, reclaimer: &CacheReclaimer) {
        let mut last_access = self.last_access.lock().unwrap_or_else(PoisonError::into_inner);
        *last_access = reclaimer.record_access();
    }
}

/// A relation of the indexed rows that a query could not read.
struct UnfitRead {
    key: ResidentVectorIndexKey,
    relation: PlanFingerprint,
    /// Unused query memory with which the read failed.
    free_bytes: u64,
}

#[derive(Default)]
struct State {
    entries: HashMap<ResidentVectorIndexKey, Arc<Entry>>,
    builds: HashMap<ResidentVectorIndexKey, watch::Receiver<BuildOutcome>>,
    /// Reservations that a build exhausted, most recent last.
    shortfalls: VecDeque<(ResidentVectorIndexKey, u64)>,
    /// Datasets with a row that no index can store, most recent last.
    unindexable: VecDeque<ResidentVectorIndexKey>,
    /// Reads that ran out of query memory, most recent last.
    unfit_reads: VecDeque<UnfitRead>,
    destructions_in_progress: usize,
    lookup_hits: u64,
    lookup_misses: u64,
    loads: u64,
    coalesced_builds: u64,
    insertions: u64,
    evictions: u64,
    closed: bool,
}

impl State {
    fn oldest_evictable_key(&self) -> Result<Option<ResidentVectorIndexKey>> {
        let mut oldest: Option<(&ResidentVectorIndexKey, CacheAccess)> = None;
        for (key, entry) in &self.entries {
            let last_access = entry.last_access();
            if entry.residency.state()? == CacheResidencyState::Evictable
                && oldest.is_none_or(|(_key, access)| last_access.is_before(access))
            {
                oldest = Some((key, last_access));
            }
        }
        Ok(oldest.map(|(key, _access)| key.clone()))
    }

    fn remember_unindexable(&mut self, key: &ResidentVectorIndexKey) {
        if self.unindexable.len() == MAX_REMEMBERED_FAILURES {
            self.unindexable.pop_front();
        }
        self.unindexable.push_back(key.clone());
    }
}

/// Replaces the value of `key`. The oldest key leaves a full list.
fn remember_bytes(list: &mut VecDeque<(ResidentVectorIndexKey, u64)>, key: &ResidentVectorIndexKey, bytes: u64) {
    list.retain(|(existing, _bytes)| existing != key);
    if list.len() == MAX_REMEMBERED_FAILURES {
        list.pop_front();
    }
    list.push_back((key.clone(), bytes));
}

fn remembered_bytes(list: &VecDeque<(ResidentVectorIndexKey, u64)>, key: &ResidentVectorIndexKey) -> u64 {
    list.iter().find(|(existing, _bytes)| existing == key).map_or(0, |(_key, bytes)| *bytes)
}

struct Inner {
    ledger: DeviceLedger,
    allocation_domain: cudf::CacheAllocationDomain,
    reclaimer: CacheReclaimer,
    /// Directory that keeps the built indexes, when one is configured.
    store: Option<Arc<VectorIndexStore>>,
    state: Mutex<State>,
    changed: Condvar,
}

/// Per-device cache of built cuVS indexes.
#[derive(Clone)]
#[doc(hidden)]
pub struct GpuResidentVectorIndexCache {
    inner: Arc<Inner>,
}

impl fmt::Debug for GpuResidentVectorIndexCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuResidentVectorIndexCache")
            .field("device_ordinal", &self.inner.ledger.device_ordinal())
            .field("activity", &self.activity().ok())
            .finish()
    }
}

impl GpuResidentVectorIndexCache {
    /// Attaches the index cache to the device's shared cache domain.
    pub(crate) fn new(
        ledger: DeviceLedger,
        allocation_domain: cudf::CacheAllocationDomain,
        reclaimer: CacheReclaimer,
        store: Option<Arc<VectorIndexStore>>,
    ) -> Result<Self> {
        if allocation_domain.device().ordinal() != ledger.device_ordinal()
            || allocation_domain.capacity_bytes() != ledger.profile().cache_cap_bytes
        {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                OPERATION,
                "vector-index cache allocation domain does not match its ledger",
            )
            .with_fact("reason", "vector_index_cache_domain_mismatch")
            .with_fact("ledger_device_ordinal", ledger.device_ordinal())
            .with_fact("domain_device_ordinal", allocation_domain.device().ordinal())
            .with_fact("ledger_cache_cap_bytes", ledger.profile().cache_cap_bytes)
            .with_fact("domain_capacity_bytes", allocation_domain.capacity_bytes()));
        }
        let inner = Arc::new(Inner {
            ledger,
            allocation_domain,
            reclaimer,
            store,
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let cache: Weak<Inner> = Arc::downgrade(&inner);
        inner.reclaimer.register(cache)?;
        Ok(Self { inner })
    }

    /// Pins the entry for `key`, claims its build, or waits for the caller that
    /// already builds it. `cancellation` ends the wait.
    #[doc(hidden)]
    pub async fn checkout_or_claim(
        &self,
        key: &ResidentVectorIndexKey,
        cancellation: &ExecutionCancellation,
    ) -> Result<ResidentVectorIndexLookup> {
        let mut waited = false;
        loop {
            cancellation.check(OPERATION)?;
            let mut build = {
                let mut state = self.inner.lock("checkout_or_claim")?;
                if state.closed {
                    return Err(cache_closed());
                }
                let state = &mut *state;
                if let Some(entry) = state.entries.get(key) {
                    let pin = entry.residency.try_pin()?.ok_or_else(|| {
                        invariant("a retained vector-index entry refused a pin", "vector_index_pin_refused")
                    })?;
                    entry.record_access(&self.inner.reclaimer);
                    let lease = ResidentVectorIndexLease::new(&self.inner, entry, pin, 0)?;
                    if !waited {
                        state.lookup_hits = state.lookup_hits.saturating_add(1);
                    }
                    return Ok(ResidentVectorIndexLookup::Hit(lease));
                }
                if !waited {
                    state.lookup_misses = state.lookup_misses.saturating_add(1);
                }
                if state.unindexable.contains(key) {
                    return Ok(ResidentVectorIndexLookup::Bypass(VectorIndexCacheBypass::UnindexableRows));
                }
                match state.builds.get(key) {
                    Some(build) => {
                        if !waited {
                            state.coalesced_builds = state.coalesced_builds.saturating_add(1);
                        }
                        build.clone()
                    },
                    None => {
                        let (outcome, receiver) = watch::channel(BuildOutcome::Pending);
                        state.builds.insert(key.clone(), receiver);
                        return Ok(ResidentVectorIndexLookup::Build(ResidentVectorIndexBuildClaim {
                            cache: Arc::clone(&self.inner),
                            key: key.clone(),
                            outcome: Some(outcome),
                        }));
                    },
                }
            };
            waited = true;
            loop {
                let outcome = *build.borrow_and_update();
                match outcome {
                    BuildOutcome::Pending => {},
                    BuildOutcome::Bypassed(reason) => return Ok(ResidentVectorIndexLookup::Bypass(reason)),
                    BuildOutcome::Published | BuildOutcome::Abandoned => break,
                }
                tokio::select! {
                    changed = build.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    },
                    () = cancellation.cancelled_or_expired() => {},
                }
                cancellation.check(OPERATION)?;
            }
        }
    }

    /// Device bytes of the entry for `key`, or `None` when it was evicted.
    pub(super) fn resident_bytes(&self, key: &ResidentVectorIndexKey) -> Result<Option<u64>> {
        Ok(self.inner.lock("resident_bytes")?.entries.get(key).map(|entry| entry.residency.bytes()))
    }

    /// Pins the entry for `key` without counting a lookup, or returns `None`
    /// when no entry is retained. A search over several indexes pins those that
    /// it will read and those that it has read, so that the build of one does
    /// not evict another.
    #[doc(hidden)]
    pub fn retain(&self, key: &ResidentVectorIndexKey) -> Result<Option<ResidentVectorIndexLease>> {
        let state = self.inner.lock("retain")?;
        let Some(entry) = state.entries.get(key) else {
            return Ok(None);
        };
        entry.residency.try_pin()?.map(|pin| ResidentVectorIndexLease::new(&self.inner, entry, pin, 0)).transpose()
    }

    /// Writes the files of the entry for `key`. Returns `None` when the entry
    /// was evicted, and `QueryBudgetUnavailable` when pinned entries leave no cache
    /// memory for the device reads.
    ///
    /// The entry stays pinned during the write, so searches of it continue
    /// and eviction waits.
    pub(super) fn write_entry(
        &self,
        key: &ResidentVectorIndexKey,
        files: &IndexFiles<'_>,
    ) -> Result<Option<StoredIndexContents>> {
        let Some(lease) = self.retain(key)? else {
            return Ok(None);
        };
        let reserved = CacheReservation::begin(&self.inner, INDEX_WRITE_DEVICE_BYTES, INDEX_WRITE_DEVICE_BYTES)?;
        let Some(mut reservation) = reserved else {
            return Err(QueryError::new(
                QueryErrorCode::QueryBudgetUnavailable,
                OPERATION,
                "the cache share has no memory left to read the index for its files",
            )
            .with_fact("required_bytes", INDEX_WRITE_DEVICE_BYTES)
            .with_fact("cache_cap_bytes", self.inner.ledger.profile().cache_cap_bytes));
        };
        let written = reservation.runtime().and_then(|reader| {
            lease.begin_read(&reader)?;
            lease.index()?.write(&reader, files)
        });
        // The lease waits for the reads of this runtime, whose scope must then be empty.
        drop(lease);
        reservation.release_after_teardown()?;
        written.map(Some)
    }

    /// Whether an earlier query with at least `free_bytes` of unused memory
    /// could not read `relation`, which has the rows that the index of `key`
    /// covers.
    #[doc(hidden)]
    pub fn is_known_not_to_fit(
        &self,
        key: &ResidentVectorIndexKey,
        relation: PlanFingerprint,
        free_bytes: u64,
    ) -> Result<bool> {
        let state = self.inner.lock("is_known_not_to_fit")?;
        Ok(state
            .unfit_reads
            .iter()
            .any(|read| read.relation == relation && read.free_bytes >= free_bytes && read.key == *key))
    }

    /// Remembers that a read of `relation` exhausted the `free_bytes` that the
    /// query had left before it. The next index of `key` makes the cache forget
    /// it.
    #[doc(hidden)]
    pub fn remember_unfit_read(
        &self,
        key: &ResidentVectorIndexKey,
        relation: PlanFingerprint,
        free_bytes: u64,
    ) -> Result<()> {
        let mut state = self.inner.lock("remember_unfit_read")?;
        let reads = &mut state.unfit_reads;
        let earlier = reads.iter().position(|read| read.relation == relation && read.key == *key);
        let earlier_bytes = earlier.and_then(|index| reads.remove(index)).map_or(0, |read| read.free_bytes);
        if reads.len() == MAX_REMEMBERED_FAILURES {
            reads.pop_front();
        }
        reads.push_back(UnfitRead { key: key.clone(), relation, free_bytes: free_bytes.max(earlier_bytes) });
        Ok(())
    }

    pub(crate) fn activity(&self) -> Result<CacheVectorIndexActivity> {
        let state = self.inner.lock("activity")?;
        let mut pinned_entries = 0;
        for entry in state.entries.values() {
            if entry.residency.state()? == CacheResidencyState::Pinned {
                pinned_entries += 1;
            }
        }
        Ok(CacheVectorIndexActivity {
            entries: state.entries.len(),
            pinned_entries,
            builds_in_progress: state.builds.len(),
            lookup_hits: state.lookup_hits,
            lookup_misses: state.lookup_misses,
            loads: state.loads,
            coalesced_builds: state.coalesced_builds,
            insertions: state.insertions,
            evictions: state.evictions,
        })
    }

    /// Rejects new lookups and insertions. Existing pins can finish.
    pub(crate) fn close(&self) -> Result<()> {
        self.inner.lock("close")?.closed = true;
        self.inner.changed.notify_all();
        Ok(())
    }

    /// Closes the cache and destroys every entry as its last pin drops. On
    /// timeout the remaining entries keep their charges.
    pub(crate) fn close_and_drain_until(&self, deadline: Instant) -> Result<()> {
        self.close()?;
        let mut primary_error = None;
        loop {
            while let Some(evicted) = self.inner.evict_oldest().transpose() {
                if let Err(error) = evicted {
                    primary_error.get_or_insert(error);
                }
            }
            let state = self.inner.lock("close_and_drain")?;
            if state.entries.is_empty() && state.builds.is_empty() && state.destructions_in_progress == 0 {
                return primary_error.map_or(Ok(()), Err);
            }
            if state.oldest_evictable_key()?.is_some() {
                continue;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(QueryError::new(
                    QueryErrorCode::ServiceOverloaded,
                    OPERATION,
                    "timed out draining the vector-index cache",
                )
                .with_fact("reason", "vector_index_cache_drain_timeout")
                .with_cleanup_deadline_elapsed());
            }
            // Discard the re-acquired guard; the next iteration locks the cache state again.
            drop(self.inner.changed.wait_timeout(state, remaining).map_err(|_error| poisoned("close_and_drain"))?);
        }
    }
}

impl Inner {
    fn lock(&self, action: &'static str) -> Result<MutexGuard<'_, State>> {
        self.state.lock().map_err(|_error| poisoned(action))
    }

    fn evict_oldest(&self) -> Result<Option<u64>> {
        let (entry, destruction) = {
            let mut state = self.lock("evict_oldest")?;
            let Some(key) = state.oldest_evictable_key()? else {
                return Ok(None);
            };
            let entry = state
                .entries
                .remove(&key)
                .ok_or_else(|| invariant("the selected vector-index entry disappeared", "vector_index_lru_missing"))?;
            let Some(destruction) = entry.residency.begin_eviction()? else {
                state.entries.insert(key, entry);
                return Ok(None);
            };
            state.destructions_in_progress += 1;
            state.evictions = state.evictions.saturating_add(1);
            (entry, destruction)
        };
        let bytes = entry.residency.bytes();
        let outcome = self.destroy_entry(&entry, destruction);
        self.lock("finish_destruction")?.destructions_in_progress -= 1;
        self.changed.notify_all();
        outcome.map(|()| Some(bytes))
    }

    /// Destroys an entry that has no pin and releases its charge once its
    /// scope is proved empty. Otherwise the charge stays and admission closes.
    fn destroy_entry(&self, entry: &Entry, destruction: CacheResidencyDestruction) -> Result<()> {
        let index = entry.index.lock().map_err(|_error| poisoned("destroy_entry"))?.take();
        let device = entry.allocation_scope.device();
        let before = device_health_snapshot(device);
        if before.status() != DeviceHealthStatus::Healthy {
            mem::forget(index);
            let reason = "device was unhealthy before vector-index teardown";
            quarantine_device_resource(device, OPERATION, &reason);
            destruction.retain_charge_after_failed_destruction()?;
            return Err(self.quarantine(entry.residency.bytes(), reason));
        }
        // Destroy the native index before its scope can be proved empty.
        drop(index);
        match prove_scope_empty(&entry.allocation_scope, &before) {
            Ok(()) => destruction.commit_after_destroy(),
            Err(fault) => {
                destruction.retain_charge_after_failed_destruction()?;
                Err(self
                    .quarantine(entry.residency.bytes(), "vector-index teardown was not proved complete")
                    .with_fact("teardown_fault", format!("{fault:?}")))
            },
        }
    }

    fn quarantine(&self, bytes: u64, reason: &'static str) -> QueryError {
        let error = QueryError::new(
            QueryErrorCode::CleanupFailed,
            OPERATION,
            "vector-index teardown was quarantined; the ledger charge remains retained",
        )
        .with_fact("reason", "vector_index_teardown_quarantined")
        .with_fact("device_ordinal", self.ledger.device_ordinal())
        .with_fact("retained_device_bytes", bytes);
        match self.ledger.close_admission(reason) {
            Ok(_) => error,
            Err(close_error) => error.with_source(close_error),
        }
    }
}

impl ReclaimableCache for Inner {
    fn entry_class(&self) -> CacheEntryClass {
        CacheEntryClass::BuiltObject
    }

    fn unpinned_entries(self: Arc<Self>) -> Result<Vec<(CacheAccess, u64)>> {
        let state = self.lock("unpinned_entries")?;
        let mut unpinned = Vec::new();
        for entry in state.entries.values() {
            if entry.residency.state()? == CacheResidencyState::Evictable {
                unpinned.push((entry.last_access(), entry.residency.bytes()));
            }
        }
        Ok(unpinned)
    }

    fn evict_one_lru(self: Arc<Self>) -> Result<Option<u64>> {
        self.evict_oldest()
    }
}

/// Exclusive right to build one missing key.
///
/// Dropping an unresolved claim abandons the build, and one waiting caller
/// becomes the next builder. A caller must resolve its claim before it waits
/// for another key, or two callers could wait for each other.
#[must_use = "dropping the claim abandons the build"]
#[doc(hidden)]
pub struct ResidentVectorIndexBuildClaim {
    cache: Arc<Inner>,
    key: ResidentVectorIndexKey,
    outcome: Option<watch::Sender<BuildOutcome>>,
}

impl ResidentVectorIndexBuildClaim {
    /// Cache memory of the device, which bounds the size of one entry.
    pub fn cache_share_bytes(&self) -> u64 {
        self.cache.ledger.profile().cache_cap_bytes
    }

    /// Finds the index of this key in the index directory.
    pub fn stored_index(&self, cancellation: &ExecutionCancellation) -> Result<Option<StoredVectorIndex>> {
        match &self.cache.store {
            Some(store) => store.find(&self.key, cancellation),
            None => Ok(None),
        }
    }

    /// Reserves cache memory for an index that is loaded instead of built:
    /// `load_bytes`, or what the share has left of them if that is not less
    /// than `resident_bytes`, the size of the loaded index. Returns the claim
    /// when it is less. Bytes that an earlier build exhausted do not count,
    /// because the size of a stored index is known.
    pub fn reserve_load(
        self,
        resident_bytes: u64,
        load_bytes: u64,
    ) -> Result<std::result::Result<ResidentVectorIndexInsertTransaction, Self>> {
        Ok(match CacheReservation::begin(&self.cache, resident_bytes, load_bytes)? {
            Some(reservation) => Ok(ResidentVectorIndexInsertTransaction { reservation, claim: self }),
            None => Err(self),
        })
    }

    /// Reserves cache memory for the build, evicting unpinned entries of the
    /// device's caches as the reclaimer allows.
    ///
    /// `minimum_bytes` is a lower bound on what the build holds at once and
    /// `build_bytes` its expected peak. The returned scope cannot
    /// allocate more than the reservation. A key whose earlier build exhausted
    /// its reservation gets twice that amount, up to the cache share. When
    /// pinned entries and other builds hold part of the share, the reservation
    /// shrinks to the rest, unless an earlier build already exhausted that much.
    /// A bypassed reservation evicted nothing.
    pub fn reserve(self, minimum_bytes: u64, build_bytes: u64) -> Result<ResidentVectorIndexReservation> {
        let cache_share = self.cache.ledger.profile().cache_cap_bytes;
        let shortfall = remembered_bytes(&self.cache.lock("reserve")?.shortfalls, &self.key);
        if minimum_bytes > cache_share || shortfall >= cache_share {
            return self
                .bypass(VectorIndexCacheBypass::EntryLargerThanCacheShare)
                .map(ResidentVectorIndexReservation::Bypass);
        }
        let wanted = build_bytes.max(minimum_bytes).max(shortfall.saturating_mul(2)).min(cache_share);
        match CacheReservation::begin(&self.cache, minimum_bytes.max(shortfall + 1), wanted)? {
            Some(reservation) => Ok(ResidentVectorIndexReservation::Reserved(ResidentVectorIndexInsertTransaction {
                reservation,
                claim: self,
            })),
            None => self.bypass(VectorIndexCacheBypass::CacheShareInUse).map(ResidentVectorIndexReservation::Bypass),
        }
    }

    /// Gives up the build for `reason`. Waiting callers run without the cache.
    pub fn bypass(mut self, reason: VectorIndexCacheBypass) -> Result<VectorIndexCacheBypass> {
        let cache = Arc::clone(&self.cache);
        let mut state = cache.lock("bypass_build")?;
        if reason == VectorIndexCacheBypass::UnindexableRows {
            state.remember_unindexable(&self.key);
        }
        self.resolve_locked(&mut state, BuildOutcome::Bypassed(reason));
        Ok(reason)
    }

    fn resolve(&mut self, outcome: BuildOutcome) -> Result<()> {
        let cache = Arc::clone(&self.cache);
        let mut state = cache.lock("resolve_build")?;
        self.resolve_locked(&mut state, outcome);
        Ok(())
    }

    fn resolve_locked(&mut self, state: &mut State, outcome: BuildOutcome) {
        if let Some(sender) = self.outcome.take() {
            state.builds.remove(&self.key);
            sender.send_replace(outcome);
            self.cache.changed.notify_all();
        }
    }
}

impl Drop for ResidentVectorIndexBuildClaim {
    fn drop(&mut self) {
        let _ = self.resolve(BuildOutcome::Abandoned);
    }
}

/// Charged cache memory with the scope that allocates it.
struct CacheReservation {
    cache: Arc<Inner>,
    /// `None` after the reservation was released or became an entry.
    held: Option<(cudf::CacheAllocationScope, CacheResidencyChargeTransaction)>,
    bytes: u64,
    /// Bytes of other entries that were evicted for the reservation.
    evicted_bytes: u64,
}

impl CacheReservation {
    /// Reserves `wanted_bytes`, or as much of them as the share can free but
    /// not less than `minimum_bytes`. Otherwise returns `None` and evicts nothing.
    fn begin(cache: &Arc<Inner>, minimum_bytes: u64, wanted_bytes: u64) -> Result<Option<Self>> {
        let request = CacheReservationRequest { class: CacheEntryClass::BuiltObject, minimum_bytes, wanted_bytes };
        let Some(ReservedCacheMemory { charge, bytes, evicted_bytes }) =
            cache.reclaimer.reserve(&cache.ledger, request)?
        else {
            return Ok(None);
        };
        let scope = cache.allocation_domain.allocation_scope_with_limit(bytes).map_err(|error| {
            cudf_query_error(OPERATION, "failed to create a vector-index allocation scope", error)
                .with_fact("device_ordinal", cache.ledger.device_ordinal())
                .with_fact("cache_allocation_domain_id", cache.allocation_domain.id())
        })?;
        Ok(Some(Self { cache: Arc::clone(cache), held: Some((scope, charge)), bytes, evicted_bytes }))
    }

    fn runtime(&self) -> Result<Arc<cudf::Runtime>> {
        let (scope, _charge) = self.held.as_ref().ok_or_else(consumed_reservation)?;
        Ok(Arc::new(scope.runtime().clone()))
    }

    fn release_after_teardown(&mut self) -> Result<()> {
        let Some((scope, charge)) = self.held.take() else {
            return Ok(());
        };
        // The build may have failed because the device did, so only a healthy
        // device with an empty scope can return the charge.
        let health = device_health_snapshot(scope.device());
        let proof = if health.status() == DeviceHealthStatus::Healthy {
            prove_scope_empty(&scope, &health).map_err(|fault| format!("{fault:?}"))
        } else {
            Err("DeviceUnhealthy".to_string())
        };
        match proof {
            Ok(()) => charge.release_after_proven_empty(),
            Err(fault) => {
                charge.retain_charge_after_unsafe_teardown();
                Err(self
                    .cache
                    .quarantine(self.bytes, "vector-index build teardown was not proved complete")
                    .with_fact("teardown_fault", fault))
            },
        }
    }
}

impl Drop for CacheReservation {
    fn drop(&mut self) {
        if let Err(error) = self.release_after_teardown() {
            eprintln!("[query-engine] warning: failed to release a vector-index reservation: {error}");
        }
    }
}

fn consumed_reservation() -> QueryError {
    invariant("the vector-index reservation was already consumed", "vector_index_consumed")
}

/// Cache memory reserved for one index build.
///
/// Finish it with [`commit`](Self::commit), or with [`abort`](Self::abort)
/// after every object allocated in [`runtime`](Self::runtime) is destroyed.
/// Dropping it runs the same teardown proof as `abort`.
#[must_use = "commit the built index or abort the reservation"]
#[doc(hidden)]
pub struct ResidentVectorIndexInsertTransaction {
    // Dropped before the claim, so that a waiting caller which becomes the
    // next builder finds the bytes of this one released.
    reservation: CacheReservation,
    claim: ResidentVectorIndexBuildClaim,
}

impl ResidentVectorIndexInsertTransaction {
    /// Runtime whose allocations belong to the prospective entry.
    pub fn runtime(&self) -> Result<Arc<cudf::Runtime>> {
        self.reservation.runtime()
    }

    /// Bytes of other cache entries that were evicted for this reservation.
    pub fn evicted_bytes(&self) -> u64 {
        self.reservation.evicted_bytes
    }

    /// Publishes the built `index` and returns a pin on it. `index` must own
    /// every allocation that remains in this reservation's scope.
    ///
    /// The reservation shrinks to the scope's live bytes. Waiting callers then
    /// pin the same entry. With an index directory configured, a background
    /// thread writes the entry to it.
    pub fn commit(self, index: Arc<dyn RetainedVectorIndex>) -> Result<ResidentVectorIndexLease> {
        let cache = Arc::clone(&self.claim.cache);
        let key = self.claim.key.clone();
        let lease = self.publish(index, false)?;
        if let Some(store) = &cache.store {
            store.submit(GpuResidentVectorIndexCache { inner: Arc::clone(&cache) }, key);
        }
        Ok(lease)
    }

    /// Publishes an `index` that was loaded from the index directory, under
    /// the contract of [`commit`](Self::commit).
    pub fn commit_loaded(self, index: Arc<dyn RetainedVectorIndex>) -> Result<ResidentVectorIndexLease> {
        self.publish(index, true)
    }

    fn publish(mut self, index: Arc<dyn RetainedVectorIndex>, loaded: bool) -> Result<ResidentVectorIndexLease> {
        let shrunk = match &mut self.reservation.held {
            Some((scope, charge)) => scope
                .synchronize()
                .and_then(|()| scope.usage())
                .map_err(|error| {
                    cudf_query_error(OPERATION, "failed to complete a vector index in its allocation scope", error)
                })
                .and_then(|usage| charge.shrink_to(usage.current_bytes)),
            None => Err(consumed_reservation()),
        }
        .and_then(|shrunk| {
            shrunk.then_some(()).ok_or_else(|| {
                invariant("a vector index exceeded its reservation", "vector_index_reservation_exceeded")
            })
        });
        if let Err(error) = shrunk {
            // Destroy the candidate before the transaction proves its scope empty.
            drop(index);
            self.reservation.release_after_teardown()?;
            return Err(error);
        }
        let cache = Arc::clone(&self.claim.cache);
        let mut state = cache.lock("commit")?;
        if state.closed {
            // Native teardown and the claim's abandonment must not run under the cache lock.
            drop(state);
            // Destroy the candidate before the transaction proves its scope empty.
            drop(index);
            self.reservation.release_after_teardown()?;
            return Err(cache_closed());
        }
        let (allocation_scope, charge) = self.reservation.held.take().ok_or_else(consumed_reservation)?;
        let residency = charge.commit_evictable()?;
        let last_access = Mutex::new(cache.reclaimer.record_access());
        let entry = Arc::new(Entry { index: Mutex::new(Some(index)), allocation_scope, residency, last_access });
        let pin = entry
            .residency
            .try_pin()?
            .ok_or_else(|| invariant("a new vector-index entry refused a pin", "vector_index_pin_refused"))?;
        let lease = ResidentVectorIndexLease::new(&cache, &entry, pin, self.reservation.evicted_bytes)?;
        state.entries.insert(self.claim.key.clone(), entry);
        state.shortfalls.retain(|(key, _bytes)| *key != self.claim.key);
        state.unfit_reads.retain(|read| read.key != self.claim.key);
        state.insertions = state.insertions.saturating_add(1);
        state.loads = state.loads.saturating_add(u64::from(loaded));
        self.claim.resolve_locked(&mut state, BuildOutcome::Published);
        Ok(lease)
    }

    /// Releases the reservation after a failed build and abandons the claim.
    pub fn abort(mut self) -> Result<()> {
        self.reservation.release_after_teardown()
    }

    /// Releases the reservation after the build ran out of cache memory.
    /// Waiting callers run without the cache, and the next build of this key
    /// reserves more.
    pub fn abort_exhausted(mut self) -> Result<VectorIndexCacheBypass> {
        self.reservation.release_after_teardown()?;
        let cache_share = self.claim.cache.ledger.profile().cache_cap_bytes;
        let reason = if self.reservation.bytes >= cache_share {
            VectorIndexCacheBypass::EntryLargerThanCacheShare
        } else {
            VectorIndexCacheBypass::BuildExceededReservation
        };
        let cache = Arc::clone(&self.claim.cache);
        let mut state = cache.lock("abort_exhausted")?;
        remember_bytes(&mut state.shortfalls, &self.claim.key, self.reservation.bytes);
        self.claim.resolve_locked(&mut state, BuildOutcome::Bypassed(reason));
        Ok(reason)
    }

    /// Releases the reservation after the build found a row that the index
    /// cannot store. Later lookups of this key bypass the cache.
    pub fn abort_unindexable(self) -> Result<VectorIndexCacheBypass> {
        self.release_claim()?.bypass(VectorIndexCacheBypass::UnindexableRows)
    }

    /// Releases the reservation and returns the claim, which still excludes
    /// other builders of the key.
    pub fn release_claim(mut self) -> Result<ResidentVectorIndexBuildClaim> {
        self.reservation.release_after_teardown()?;
        Ok(ResidentVectorIndexBuildClaim {
            cache: Arc::clone(&self.claim.cache),
            key: self.claim.key.clone(),
            outcome: self.claim.outcome.take(),
        })
    }
}

/// Shared pin on one resident index.
///
/// The drop waits for the reader's stream before it releases the pin, so
/// eviction never frees an index that submitted work still reads. No reader
/// submits to the stream of the cache scope: the thread that writes the index
/// to disk does while it holds a pin, and the thread that destroys the entry
/// does once no pin is left.
#[doc(hidden)]
pub struct ResidentVectorIndexLease {
    cache: Arc<Inner>,
    /// Weak, because the entry must be able to end when the pin is released.
    entry: Weak<Entry>,
    index: Option<Arc<dyn RetainedVectorIndex>>,
    reader: Mutex<Option<IndexReader>>,
    pin: Option<CacheResidencyPin>,
    /// Bytes of other entries that were evicted to insert this one.
    evicted_bytes: u64,
}

/// The runtime that reads a leased index, with its right to read the columns.
struct IndexReader {
    runtime: Arc<cudf::Runtime>,
    grant: Option<ReadGrant>,
}

impl ResidentVectorIndexLease {
    fn new(cache: &Arc<Inner>, entry: &Arc<Entry>, pin: CacheResidencyPin, evicted_bytes: u64) -> Result<Self> {
        let index = entry
            .index
            .lock()
            .map_err(|_error| poisoned("pin"))?
            .clone()
            .ok_or_else(|| invariant("a pinned vector-index entry has no index", "vector_index_missing"))?;
        Ok(Self {
            cache: Arc::clone(cache),
            entry: Arc::downgrade(entry),
            index: Some(index),
            reader: Mutex::new(None),
            pin: Some(pin),
            evicted_bytes,
        })
    }

    /// Bytes of other cache entries that were evicted to insert this index.
    /// Zero for an index that was already retained.
    pub fn evicted_bytes(&self) -> u64 {
        self.evicted_bytes
    }

    /// Returns the index for native work submitted on `reader`.
    ///
    /// Every use of one lease must pass the same runtime.
    pub fn read(&self, reader: &Arc<cudf::Runtime>) -> Result<&(dyn Any + Send + Sync)> {
        self.begin_read(reader)?;
        Ok(self.index()?)
    }

    fn begin_read(&self, reader: &Arc<cudf::Runtime>) -> Result<()> {
        let mut current = self.reader.lock().map_err(|_error| poisoned("read"))?;
        match &*current {
            Some(current) if current.runtime.binding_id() != reader.binding_id() => {
                Err(invariant("a vector-index lease was read from two runtimes", "vector_index_reader_changed"))
            },
            Some(_) => Ok(()),
            None => {
                let grant = self.index()?.read_grant(reader)?;
                *current = Some(IndexReader { runtime: Arc::clone(reader), grant });
                Ok(())
            },
        }
    }

    fn index(&self) -> Result<&dyn RetainedVectorIndex> {
        self.index.as_deref().ok_or_else(|| invariant("a released vector-index lease was read", "vector_index_missing"))
    }
}

impl fmt::Debug for ResidentVectorIndexLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidentVectorIndexLease")
            .field("device_ordinal", &self.cache.ledger.device_ordinal())
            .finish_non_exhaustive()
    }
}

impl Drop for ResidentVectorIndexLease {
    fn drop(&mut self) {
        let reader = match self.reader.get_mut() {
            Ok(reader) => reader.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(IndexReader { runtime, grant }) = reader {
            if let Err(error) = runtime.synchronize() {
                // Submitted work may still read the index, so the entry must stay pinned and charged.
                mem::forget(grant);
                mem::forget(self.index.take());
                mem::forget(self.pin.take());
                let _ = self.cache.ledger.close_admission("vector-index reader could not be synchronized");
                eprintln!("[query-engine] warning: failed to synchronize a vector-index reader: {error}");
                return;
            }
            // The grant keeps the columns alive, so it ends before the index can be destroyed.
            if let Some(grant) = grant {
                grant.complete();
            }
        }
        if let Some(entry) = self.entry.upgrade() {
            entry.record_access(&self.cache.reclaimer);
        }
        // An unpinned entry can be destroyed at once, so this reference must go first.
        drop(self.index.take());
        // The drain waiter checks for unpinned entries after the notification below.
        drop(self.pin.take());
        // Taking the lock orders the unpin before a drain waiter's check.
        drop(self.cache.lock("release_pin"));
        self.cache.changed.notify_all();
    }
}

fn invariant(message: &'static str, reason: &'static str) -> QueryError {
    QueryError::new(QueryErrorCode::InternalInvariantViolation, OPERATION, message).with_fact("reason", reason)
}

fn cache_closed() -> QueryError {
    QueryError::new(QueryErrorCode::Cancelled, OPERATION, "the vector-index cache is closed")
        .with_fact("reason", "vector_index_cache_closed")
}

fn poisoned(action: &'static str) -> QueryError {
    QueryError::new(QueryErrorCode::Internal, OPERATION, "vector-index cache mutex was poisoned")
        .with_fact("reason", "vector_index_cache_mutex_poisoned")
        .with_fact("action", action)
}

#[cfg(test)]
pub(super) mod tests {
    use std::{
        fs,
        panic::{AssertUnwindSafe, catch_unwind},
        sync::mpsc,
        thread,
        time::Duration,
    };

    use arrow::datatypes::{DataType, Field, Schema};
    use cudf::{ReadPublication, testing::stream_submissions};
    use query_planning::{
        plan::{
            QueryPlan, QueryPlanBuilder, VectorAlgorithmParams, VectorDistanceMetric, VectorIvfFlatParams,
            VectorRelationBinding, VectorRowIdBinding, vector_dataset_fingerprint,
        },
        source::{LocalParquetSource, SourceNode},
    };
    use tokio::{join, runtime::Builder as TestRuntimeBuilder, task::yield_now};

    use super::*;
    use crate::runtime::{
        backend_fault::BackendFaultSignal,
        cache::{
            VectorIndexStoreConfig,
            factory::DeviceCacheAllocationFactory,
            local_parquet::{
                GpuLocalParquetSourceCachePromotion,
                tests::{ledger, source_fixture},
            },
            vector_index_store::tests::private_directory,
        },
        gpu::LedgerTransitionKind,
    };

    const MIB: u64 = 1024 * 1024;
    const CACHE_CAP_BYTES: u64 = 8 * MIB;
    /// Leaves room for the device reads of a write.
    const WRITING_CACHE_CAP_BYTES: u64 = INDEX_WRITE_DEVICE_BYTES + CACHE_CAP_BYTES;

    /// A device buffer in place of a native index.
    struct StandInIndex {
        bytes: cudf::Series,
        reads: ReadPublication,
    }

    impl StandInIndex {
        fn new(scope: &cudf::Runtime, bytes: cudf::Series) -> Arc<Self> {
            scope.synchronize().expect("the index is complete");
            let reads = ReadPublication::builder(scope).series(&bytes).publish_synchronized();
            Arc::new(Self { bytes, reads })
        }
    }

    impl RetainedVectorIndex for StandInIndex {
        fn read_grant(&self, reader: &cudf::Runtime) -> Result<Option<ReadGrant>> {
            Ok(Some(self.reads.grant(reader).expect("read grant")))
        }

        fn write(&self, _reader: &Arc<cudf::Runtime>, files: &IndexFiles<'_>) -> Result<StoredIndexContents> {
            fs::write(files.index_path(), self.bytes.to_vec_strict::<u8>().expect("index bytes")).expect("index file");
            fs::write(files.row_ids_path(), b"row ids").expect("row id file");
            Ok(StoredIndexContents { element: "UInt8".into(), rows: self.bytes.len(), columns: 1 })
        }
    }

    /// Keys that differ only in their list count.
    pub(in crate::runtime::cache) fn key(n_lists: u32) -> ResidentVectorIndexKey {
        let binding =
            |input| VectorRelationBinding::new_vector_column(input, VectorRowIdBinding::Column("id".into()), "vector");
        let fingerprint =
            vector_dataset_fingerprint(&scan(&["id", "vector"]), &binding(0), |_| None).expect("keyable dataset");
        let params = VectorIvfFlatParams::new(binding(0), binding(1), 1, VectorDistanceMetric::SqEuclidean, n_lists);
        ResidentVectorIndexKey::new(fingerprint, &VectorAlgorithmParams::IvfFlat(params), (26, 12, 0))
            .expect("IVF-Flat builds an index")
    }

    /// A scan of `columns` of the indexed file.
    fn scan(columns: &[&str]) -> QueryPlan {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("vector", DataType::new_list(DataType::Float32, false), false),
        ]));
        let columns = columns.iter().map(|column| (*column).to_string()).collect();
        let mut source = LocalParquetSource::new("/tmp/algeon-vector-index.parquet", schema, columns);
        source.files[0].stable_id = "local:/tmp/algeon-vector-index.parquet:mtime=1:ctime=1:inode=1".into();
        source.files[0].file_size_bytes = Some(1);
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(source));
        builder.finish_gpu_resident(root).expect("dataset plan")
    }

    fn factory() -> (DeviceCacheAllocationFactory, DeviceLedger) {
        factory_with_share(CACHE_CAP_BYTES)
    }

    fn factory_with_share(cache_cap_bytes: u64) -> (DeviceCacheAllocationFactory, DeviceLedger) {
        let device = cudf::DeviceId::current().expect("test CUDA device");
        let ledger = ledger(device.ordinal(), cache_cap_bytes);
        let factory = DeviceCacheAllocationFactory::new(ledger.clone()).expect("cache factory").expect("cache share");
        (factory, ledger)
    }

    fn run<F: Future>(future: F) -> F::Output {
        TestRuntimeBuilder::new_current_thread().enable_all().build().expect("test runtime").block_on(future)
    }

    async fn claim(cache: &GpuResidentVectorIndexCache, key: &ResidentVectorIndexKey) -> ResidentVectorIndexBuildClaim {
        match cache.checkout_or_claim(key, &ExecutionCancellation::new()).await.expect("lookup") {
            ResidentVectorIndexLookup::Build(claim) => claim,
            ResidentVectorIndexLookup::Hit(_) => panic!("expected a missing key, found an entry"),
            ResidentVectorIndexLookup::Bypass(reason) => panic!("expected a missing key, bypassed: {reason}"),
        }
    }

    async fn hit(cache: &GpuResidentVectorIndexCache, key: &ResidentVectorIndexKey) -> ResidentVectorIndexLease {
        match cache.checkout_or_claim(key, &ExecutionCancellation::new()).await.expect("lookup") {
            ResidentVectorIndexLookup::Hit(lease) => lease,
            ResidentVectorIndexLookup::Build(_) => panic!("expected an entry, found a missing key"),
            ResidentVectorIndexLookup::Bypass(reason) => panic!("expected an entry, bypassed: {reason}"),
        }
    }

    fn reserve(claim: ResidentVectorIndexBuildClaim, bytes: u64) -> ResidentVectorIndexInsertTransaction {
        match claim.reserve(bytes, bytes).expect("reserve") {
            ResidentVectorIndexReservation::Reserved(transaction) => transaction,
            ResidentVectorIndexReservation::Bypass(reason) => panic!("expected a reservation, bypassed: {reason}"),
        }
    }

    fn reservation_bypass(claim: ResidentVectorIndexBuildClaim, minimum: u64, build: u64) -> VectorIndexCacheBypass {
        match claim.reserve(minimum, build).expect("reserve") {
            ResidentVectorIndexReservation::Reserved(_) => panic!("expected a bypass, got a reservation"),
            ResidentVectorIndexReservation::Bypass(reason) => reason,
        }
    }

    /// Publishes a stand-in index of `bytes` device bytes.
    fn publish(claim: ResidentVectorIndexBuildClaim, bytes: u64) -> ResidentVectorIndexLease {
        let transaction = reserve(claim, 2 * bytes);
        let runtime = transaction.runtime().expect("cache runtime");
        let index = runtime.series(&vec![1_u8; usize::try_from(bytes).expect("test size")]).expect("stand-in index");
        transaction.commit(StandInIndex::new(&runtime, index)).expect("publish")
    }

    async fn wait_for_coalesced(cache: &GpuResidentVectorIndexCache, builds: u64) {
        while cache.activity().expect("activity").coalesced_builds < builds {
            yield_now().await;
        }
    }

    #[test]
    fn concurrent_lookups_of_a_missing_key_build_once_and_share_the_pinned_entry() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);
        run(async {
            let builder = async {
                let claim = claim(&cache, &key).await;
                wait_for_coalesced(&cache, 2).await;
                publish(claim, MIB)
            };
            let leases = join!(builder, hit(&cache, &key), hit(&cache, &key));

            let activity = cache.activity().expect("activity");
            assert_eq!((activity.insertions, activity.lookup_misses, activity.coalesced_builds), (1, 3, 2));
            assert_eq!((activity.entries, activity.pinned_entries, activity.builds_in_progress), (1, 1, 0));
            let pinned = ledger.snapshot().expect("ledger");
            assert_eq!(pinned.cache_evictable_resident_bytes, 0);
            assert!((MIB..2 * MIB).contains(&pinned.cache_pinned_in_use_bytes), "{pinned:?}");
            assert_eq!(factory.report().expect("report").physical_current_bytes, pinned.cache_pinned_in_use_bytes);

            drop(leases);
            let unpinned = ledger.snapshot().expect("ledger");
            assert_eq!(unpinned.cache_pinned_in_use_bytes, 0);
            assert_eq!(unpinned.cache_evictable_resident_bytes, pinned.cache_pinned_in_use_bytes);
        });
        cache.close_and_drain_until(Instant::now() + Duration::from_secs(10)).expect("drain");
        assert_eq!(factory.report().expect("report").physical_current_bytes, 0);
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }

    /// Searches on two attempts read the columns of one index at once.
    #[test]
    fn readers_of_one_index_submit_nothing_to_the_cache_stream() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);
        run(async {
            let transaction = reserve(claim(&cache, &key).await, 2 * MIB);
            let scope = transaction.runtime().expect("cache runtime");
            let cache_stream = scope.stream().identity();
            let bytes = scope.series(&[7_u8; 1024]).expect("stand-in index");
            let leases =
                [transaction.commit(StandInIndex::new(&scope, bytes)).expect("publish"), hit(&cache, &key).await];
            drop(scope);

            let leased = stream_submissions::leased_read_count();
            stream_submissions::start();
            thread::scope(|threads| {
                for lease in leases {
                    threads.spawn(move || {
                        let reader = Arc::new(cudf::Runtime::builder().build().expect("reader runtime"));
                        let index = lease.read(&reader).expect("read").downcast_ref::<StandInIndex>().expect("index");
                        for offset in 0..10 {
                            let read = index.bytes.on(reader.exec()).slice(offset, 2).expect("slice");
                            assert_eq!(read.to_vec_strict::<u8>().expect("values"), [7, 7]);
                        }
                    });
                }
            });
            let log = stream_submissions::finish();
            assert_eq!(stream_submissions::leased_read_count() - leased, 20);
            let on_cache_stream = log.iter().filter(|entry| entry.stream == cache_stream).collect::<Vec<_>>();
            assert!(on_cache_stream.is_empty(), "a reader submitted to the cache stream: {on_cache_stream:?}");
        });
        // A grant that outlived its lease would keep the column allocated.
        cache.close_and_drain_until(Instant::now() + Duration::from_secs(10)).expect("drain");
        assert_eq!(factory.report().expect("report").physical_current_bytes, 0);
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }

    #[test]
    fn a_failed_builder_hands_the_build_to_one_waiter_and_a_cancelled_waiter_leaves() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);
        let cancelled = ExecutionCancellation::new();
        run(async {
            let failing_builder = async {
                let claim = claim(&cache, &key).await;
                wait_for_coalesced(&cache, 3).await;
                cancelled.cancel();
                yield_now().await;
                reserve(claim, MIB).abort().expect("abort");
            };
            let waiter = async {
                match cache.checkout_or_claim(&key, &ExecutionCancellation::new()).await.expect("lookup") {
                    ResidentVectorIndexLookup::Build(claim) => (true, publish(claim, MIB)),
                    ResidentVectorIndexLookup::Hit(lease) => (false, lease),
                    ResidentVectorIndexLookup::Bypass(reason) => panic!("unexpected bypass: {reason}"),
                }
            };
            let second_waiter = async {
                match cache.checkout_or_claim(&key, &ExecutionCancellation::new()).await.expect("lookup") {
                    ResidentVectorIndexLookup::Build(claim) => (true, publish(claim, MIB)),
                    ResidentVectorIndexLookup::Hit(lease) => (false, lease),
                    ResidentVectorIndexLookup::Bypass(reason) => panic!("unexpected bypass: {reason}"),
                }
            };
            let ((), first, second, stopped) =
                join!(failing_builder, waiter, second_waiter, cache.checkout_or_claim(&key, &cancelled));
            assert!(first.0 != second.0, "exactly one waiter rebuilds the abandoned key");
            let error = stopped.err().expect("the cancelled waiter must not get the index");
            assert_eq!(error.code(), QueryErrorCode::Cancelled);
            assert_eq!(cache.activity().expect("activity").insertions, 1);
        });
        assert_eq!(ledger.snapshot().expect("ledger").cache_pinned_in_use_bytes, 0);
    }

    #[test]
    fn reservations_evict_the_oldest_unpinned_entry_of_either_cache_and_never_a_pinned_one() {
        let (factory, ledger) = factory();
        let source_cache = factory.source_cache().expect("source cache");
        let cache = factory.vector_index_cache(None).expect("index cache");
        let (context, source, _schema, source_key, _bytes) = source_fixture();
        run(async {
            let pinned = publish(claim(&cache, &key(1)).await, 2 * MIB);
            assert_eq!(
                source_cache.promote(source_key, context.as_ref(), &source).expect("promote").outcome,
                GpuLocalParquetSourceCachePromotion::Inserted
            );
            drop(publish(claim(&cache, &key(2)).await, 2 * MIB));

            // The source entry is older than index 2, so it leaves first and index 2 stays.
            let held = ledger.snapshot().expect("ledger");
            let free = CACHE_CAP_BYTES - held.cache_pinned_in_use_bytes - held.cache_evictable_resident_bytes;
            reserve(claim(&cache, &key(3)).await, free + 1).abort().expect("abort");
            assert_eq!(source_cache.len().expect("source entries"), 0);
            assert_eq!(cache.activity().expect("activity").evictions, 0);

            // The next reservation needs the bytes of index 2.
            reserve(claim(&cache, &key(3)).await, 5 * MIB).abort().expect("abort");
            let activity = cache.activity().expect("activity");
            assert_eq!((activity.entries, activity.pinned_entries, activity.evictions), (1, 1, 1));

            // Only the pinned index is left. It is not evicted, and a build gets the rest of the share.
            assert_eq!(
                reservation_bypass(claim(&cache, &key(3)).await, CACHE_CAP_BYTES - MIB, CACHE_CAP_BYTES),
                VectorIndexCacheBypass::CacheShareInUse
            );
            let ResidentVectorIndexReservation::Reserved(rest) =
                claim(&cache, &key(3)).await.reserve(MIB, CACHE_CAP_BYTES).expect("reserve")
            else {
                panic!("the unpinned share admits the build");
            };
            assert_eq!(ledger.snapshot().expect("ledger").cache_pinned_in_use_bytes, CACHE_CAP_BYTES);
            rest.abort_exhausted().expect("abort");
            // The same amount is not tried again.
            assert_eq!(
                reservation_bypass(claim(&cache, &key(3)).await, MIB, CACHE_CAP_BYTES),
                VectorIndexCacheBypass::CacheShareInUse
            );
            drop(pinned);
            drop(hit(&cache, &key(1)).await);
        });
        cache.close_and_drain_until(Instant::now() + Duration::from_secs(10)).expect("drain");
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }

    #[test]
    fn a_reservation_evicts_nothing_unless_eviction_can_satisfy_it() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        run(async {
            for n_lists in [1, 2] {
                drop(publish(claim(&cache, &key(n_lists)).await, MIB));
            }
            let idle = ledger.snapshot().expect("ledger").cache_evictable_resident_bytes;
            let running = reserve(claim(&cache, &key(3)).await, CACHE_CAP_BYTES - idle - MIB);
            // One MiB is free, and both idle indexes hold more than two.
            assert_eq!(
                reservation_bypass(claim(&cache, &key(4)).await, idle + MIB + 1, CACHE_CAP_BYTES),
                VectorIndexCacheBypass::CacheShareInUse
            );
            assert_eq!(cache.activity().expect("activity").evictions, 0);

            // Less than the expected peak is left, but it covers the minimum.
            let ResidentVectorIndexReservation::Reserved(rest) =
                claim(&cache, &key(4)).await.reserve(2 * MIB, CACHE_CAP_BYTES).expect("reserve")
            else {
                panic!("the idle indexes make room for the minimum");
            };
            assert_eq!((rest.reservation.bytes, rest.evicted_bytes()), (idle + MIB, idle));
            assert_eq!(cache.activity().expect("activity").evictions, 2);
            running.abort().expect("abort");
            rest.abort().expect("abort");
        });
        assert_eq!(ledger.snapshot().expect("ledger").cache_pinned_in_use_bytes, 0);
    }

    /// A query can hold more memory beside the dataset, or read more of its
    /// columns, than the next one.
    #[test]
    fn a_failed_read_is_repeated_with_more_free_memory_and_after_the_next_index() {
        let (factory, _ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let [vectors, titles] = [&["id", "vector"][..], &["id"]].map(|columns| scan(columns).execution_fingerprint());
        let does_not_fit = |n_lists, relation, free_bytes| {
            cache.is_known_not_to_fit(&key(n_lists), relation, free_bytes).expect("remembered reads")
        };
        for free_bytes in [100, 60] {
            cache.remember_unfit_read(&key(1), vectors, free_bytes).expect("remember");
        }
        assert!(does_not_fit(1, vectors, 60) && does_not_fit(1, vectors, 100));
        assert!(!does_not_fit(1, vectors, 101), "more memory is free");
        assert!(!does_not_fit(1, titles, 60), "another relation of the same rows");
        assert!(!does_not_fit(2, vectors, 60), "another index");
        run(async { drop(publish(claim(&cache, &key(1)).await, MIB)) });
        assert!(!does_not_fit(1, vectors, 60), "the dataset was read");
    }

    #[test]
    fn a_column_copy_evicts_an_index_only_after_it_was_idle() {
        let (factory, ledger) = factory();
        let source_cache = factory.source_cache().expect("source cache");
        let cache = factory.vector_index_cache(None).expect("index cache");
        let (context, source, _schema, source_key, _bytes) = source_fixture();
        let promote = || source_cache.promote(source_key.clone(), context.as_ref(), &source).expect("promote").outcome;
        run(async {
            let lease = publish(claim(&cache, &key(1)).await, CACHE_CAP_BYTES / 2 - MIB);
            // The query that uses the index takes longer than the idle time.
            cache.inner.reclaimer.skip_idle_time();
            drop(lease);
            let held = ledger.snapshot().expect("ledger").cache_evictable_resident_bytes;
            let filler = reserve(claim(&cache, &key(2)).await, CACHE_CAP_BYTES - held);
            assert_eq!(promote(), GpuLocalParquetSourceCachePromotion::CapacitySkipped);
            assert_eq!(cache.activity().expect("activity").evictions, 0);
            cache.inner.reclaimer.skip_idle_time();
            assert_eq!(promote(), GpuLocalParquetSourceCachePromotion::Inserted);
            assert_eq!(cache.activity().expect("activity").evictions, 1);
            filler.abort().expect("abort");
        });
    }

    /// A waiter reserves as soon as it learns that the builder is gone.
    #[test]
    fn a_builder_that_unwinds_releases_its_memory_before_it_gives_up_the_claim() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let transaction = reserve(run(claim(&cache, &key(16))), MIB);
        let claimed_at_release = Arc::new(Mutex::new(Vec::new()));
        let (observed, claimed) = (cache.clone(), Arc::clone(&claimed_at_release));
        ledger
            .register_transition_observer(Arc::new(move |transition| {
                if transition.kind == LedgerTransitionKind::CacheReservationReleased {
                    let builds = observed.activity().expect("activity").builds_in_progress;
                    claimed.lock().expect("observations").push(builds);
                }
            }))
            .expect("observe the ledger");
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _transaction = transaction;
            panic!("the builder unwinds");
        }));
        assert!(unwound.is_err());
        assert_eq!(*claimed_at_release.lock().expect("observations"), [1]);
        assert_eq!(cache.activity().expect("activity").builds_in_progress, 0);
    }

    #[test]
    fn a_build_that_exhausts_its_reservation_bypasses_waiters_and_doubles_until_the_share_is_reached() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);
        run(async {
            assert_eq!(
                reservation_bypass(claim(&cache, &key).await, CACHE_CAP_BYTES + 1, CACHE_CAP_BYTES + 1),
                VectorIndexCacheBypass::EntryLargerThanCacheShare
            );
            let mut requested = 2 * MIB;
            while requested < CACHE_CAP_BYTES {
                let builder = async {
                    let claim = claim(&cache, &key).await;
                    let coalesced = cache.activity().expect("activity").coalesced_builds;
                    wait_for_coalesced(&cache, coalesced + 1).await;
                    // Every build asks for the same estimate; the cache raises it.
                    let transaction = reserve(claim, 2 * MIB);
                    let runtime = transaction.runtime().expect("cache runtime");
                    let fits = usize::try_from(requested - MIB).expect("test size");
                    drop(runtime.series(&vec![0_u8; fits]).expect("allocation inside the reservation"));
                    let exceeds = usize::try_from(requested + 1).expect("test size");
                    runtime.series(&vec![0_u8; exceeds]).expect_err("allocation beyond the reservation");
                    // The scope is proved empty only without its runtime.
                    drop(runtime);
                    transaction.abort_exhausted().expect("abort")
                };
                let waiter = async {
                    yield_now().await;
                    match cache.checkout_or_claim(&key, &ExecutionCancellation::new()).await.expect("lookup") {
                        ResidentVectorIndexLookup::Bypass(reason) => reason,
                        _ => panic!("a waiter of an exhausted build must bypass"),
                    }
                };
                let (built, waited) = join!(builder, waiter);
                assert_eq!((built, waited), (VectorIndexCacheBypass::BuildExceededReservation, built));
                requested *= 2;
            }
            assert_eq!(
                reserve(claim(&cache, &key).await, 2 * MIB).abort_exhausted().expect("abort"),
                VectorIndexCacheBypass::EntryLargerThanCacheShare
            );
            assert_eq!(
                reservation_bypass(claim(&cache, &key).await, MIB, 2 * MIB),
                VectorIndexCacheBypass::EntryLargerThanCacheShare
            );
        });
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }

    /// A closed ledger ends a server process, so a failed build may close it
    /// only when allocations of the build can still exist.
    #[test]
    fn a_failed_build_reports_a_backend_fault_only_when_its_memory_is_not_proved_free() {
        let (factory, ledger) = factory();
        let signal = BackendFaultSignal::new(1);
        signal.observe(&ledger).expect("observe");
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);

        reserve(run(claim(&cache, &key)), MIB).abort().expect("abort");
        reserve(run(claim(&cache, &key)), MIB).abort_exhausted().expect("abort");
        assert_eq!(signal.fault(), None);

        let transaction = reserve(run(claim(&cache, &key)), 2 * MIB);
        let retained = transaction.runtime().expect("cache runtime").series(&[1_u8; 64]).expect("allocation");
        let error = transaction.abort().expect_err("an allocation outlives the build");
        assert_eq!(error.code(), QueryErrorCode::CleanupFailed);
        let fault = signal.fault().expect("the only device closed admission");
        assert_eq!(fault.closures()[0].reason, "vector-index build teardown was not proved complete");
        drop(retained);
    }

    #[test]
    fn a_built_index_is_written_once_and_a_loaded_one_is_retained_without_a_build() {
        let directory = private_directory();
        let open = || Arc::new(VectorIndexStore::open(VectorIndexStoreConfig::new(directory.path())).expect("store"));
        let deadline = || Instant::now() + Duration::from_secs(10);
        let key = key(16);
        let (factory, ledger) = factory_with_share(WRITING_CACHE_CAP_BYTES);
        let store = open();
        let root = directory.path().join("algeon-vector-indexes");
        // What a process leaves that ended during a write.
        let abandoned = root.join("tmp-0123456789abcdef");
        fs::create_dir(&abandoned).expect("abandoned directory");
        fs::write(abandoned.join("index"), b"partial").expect("partial index");
        let cache = factory.vector_index_cache(Some(Arc::clone(&store))).expect("index cache");
        run(async {
            let claim = claim(&cache, &key).await;
            assert!(claim.stored_index(&ExecutionCancellation::new()).expect("find").is_none());
            drop(publish(claim, MIB));
        });
        store.finish_until(deadline()).expect("finish writes");
        assert!(!abandoned.exists(), "a write removes the remains of ended processes");
        cache.close_and_drain_until(deadline()).expect("drain");

        let store = open();
        let cache = factory.vector_index_cache(Some(Arc::clone(&store))).expect("index cache");
        run(async {
            let claim = claim(&cache, &key).await;
            let stored = claim.stored_index(&ExecutionCancellation::new()).expect("find").expect("written index");
            assert_eq!(
                stored.contents(),
                &StoredIndexContents { element: "UInt8".into(), rows: MIB as usize, columns: 1 }
            );
            assert_eq!(fs::read(stored.index_path()).expect("index file"), vec![1_u8; MIB as usize]);
            let bytes = stored.resident_bytes();
            let Ok(transaction) = claim.reserve_load(bytes, bytes).expect("reserve") else {
                panic!("the empty share admits the index");
            };
            // The recorded size is what the index held on the device.
            let runtime = transaction.runtime().expect("cache runtime");
            let index = runtime.series(&vec![1_u8; MIB as usize]).expect("the recorded size covers the index");
            let index = StandInIndex::new(&runtime, index);
            drop(runtime);
            stored.discard(&cache_closed());
            drop(transaction.commit_loaded(index).expect("publish"));
        });
        let activity = cache.activity().expect("activity");
        assert_eq!((activity.entries, activity.insertions, activity.loads), (1, 1, 1));
        store.finish_until(deadline()).expect("finish writes");
        assert_eq!(fs::read_dir(&root).expect("directory").count(), 1, "a loaded index is not written again");
        cache.close_and_drain_until(deadline()).expect("drain");
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }

    /// An index whose write reports its start and then waits.
    struct GatedIndex {
        started: mpsc::Sender<()>,
        finish: Mutex<mpsc::Receiver<()>>,
    }

    impl RetainedVectorIndex for GatedIndex {
        fn read_grant(&self, _reader: &cudf::Runtime) -> Result<Option<ReadGrant>> {
            Ok(None)
        }

        fn write(&self, _reader: &Arc<cudf::Runtime>, files: &IndexFiles<'_>) -> Result<StoredIndexContents> {
            self.started.send(()).expect("started");
            self.finish.lock().expect("gate").recv().expect("finish");
            fs::write(files.index_path(), b"index").expect("index file");
            fs::write(files.row_ids_path(), b"row ids").expect("row id file");
            Ok(StoredIndexContents { element: "UInt8".into(), rows: 1, columns: 1 })
        }
    }

    /// Runs `check` while the first of two submitted writes is in progress, and
    /// returns which of the two entries were written.
    fn write_two(check: impl FnOnce(&VectorIndexStore, mpsc::Sender<()>)) -> [bool; 2] {
        let directory = private_directory();
        let store = Arc::new(VectorIndexStore::open(VectorIndexStoreConfig::new(directory.path())).expect("store"));
        let (factory, _ledger) = factory_with_share(WRITING_CACHE_CAP_BYTES);
        let cache = factory.vector_index_cache(Some(Arc::clone(&store))).expect("index cache");
        let (started, has_started) = mpsc::channel();
        let (finish, gate) = mpsc::channel();
        run(async {
            let gated = GatedIndex { started, finish: Mutex::new(gate) };
            drop(reserve(claim(&cache, &key(1)).await, MIB).commit(Arc::new(gated)).expect("publish"));
            has_started.recv().expect("the first write starts");
            drop(publish(claim(&cache, &key(2)).await, MIB));
        });
        check(&store, finish);
        [1, 2].map(|n_lists| store.find(&key(n_lists), &ExecutionCancellation::new()).expect("find").is_some())
    }

    /// A backend closes in short slices, so an elapsed one must keep the writes.
    #[test]
    fn closing_continues_the_queued_writes_after_an_elapsed_deadline() {
        let written = write_two(|store, finish| {
            let error = store.finish_until(Instant::now()).expect_err("a write is in progress");
            assert!(error.is_cleanup_deadline_elapsed());
            finish.send(()).expect("finish");
            store.finish_until(Instant::now() + Duration::from_secs(10)).expect("finish writes");
        });
        assert_eq!(written, [true, true]);
    }

    /// Native static state is destroyed after the exit hook returns.
    #[test]
    fn process_exit_waits_for_the_write_in_progress_and_discards_the_queued_one() {
        let written = write_two(|store, finish| {
            thread::scope(|scope| {
                scope.spawn(|| store.shut_down_for_process_exit_in_test());
                store.wait_until_closing_in_test();
                finish.send(()).expect("finish");
            });
        });
        assert_eq!(written, [true, false]);
    }

    #[test]
    fn draining_waits_for_the_last_pin() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache(None).expect("index cache");
        let key = key(16);
        let lease = run(async { publish(claim(&cache, &key).await, MIB) });
        let error = cache.close_and_drain_until(Instant::now()).expect_err("a pinned entry blocks the drain");
        assert_eq!(error.code(), QueryErrorCode::ServiceOverloaded);
        assert!(ledger.snapshot().expect("ledger").cache_pinned_in_use_bytes >= MIB);
        assert!(run(cache.checkout_or_claim(&key, &ExecutionCancellation::new())).is_err());

        drop(lease);
        cache.close_and_drain_until(Instant::now() + Duration::from_secs(10)).expect("drain");
        assert_eq!(factory.report().expect("report").physical_current_bytes, 0);
        assert_eq!(ledger.snapshot().expect("ledger").cache_evictable_resident_bytes, 0);
    }
}
