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
//! The index type is opaque here because `algeon-query-engine` owns the cuVS
//! dependency.

use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    fmt, mem,
    sync::{Arc, Condvar, Mutex, MutexGuard, Weak},
    time::Instant,
};

use cudf::runtime::{DeviceHealthStatus, device_health_snapshot, quarantine_device_resource};
use query_planning::{
    error::{QueryError, QueryErrorCode, Result},
    plan::{ResidentVectorIndexKey, VectorIndexCacheBypass},
};
use tokio::sync::watch;

use super::{
    CacheResidency, CacheResidencyChargeTransaction, CacheResidencyDestruction, CacheResidencyPin, CacheResidencyState,
    CacheVectorIndexActivity,
    reclaim::{CacheReclaimer, ReclaimableCache},
    scope_teardown::prove_scope_empty,
};
use crate::{
    native_error::cudf_query_error,
    runtime::{ExecutionCancellation, gpu::DeviceLedger},
};

const OPERATION: &str = "query_engine.runtime.cache.resident_vector_index";
/// Failed reservations remembered so that a key which cannot fit is not rebuilt per query.
const MAX_REMEMBERED_SHORTFALLS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuildOutcome {
    Pending,
    Published,
    Bypassed(VectorIndexCacheBypass),
    Abandoned,
}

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
    index: Mutex<Option<Arc<dyn Any + Send + Sync>>>,
    allocation_scope: cudf::CacheAllocationScope,
    residency: CacheResidency,
}

struct CachedEntry {
    entry: Arc<Entry>,
    last_access_epoch: u64,
}

#[derive(Default)]
struct State {
    entries: HashMap<ResidentVectorIndexKey, CachedEntry>,
    builds: HashMap<ResidentVectorIndexKey, watch::Receiver<BuildOutcome>>,
    /// Reservations that a build exhausted, most recent last.
    shortfalls: VecDeque<(ResidentVectorIndexKey, u64)>,
    destructions_in_progress: usize,
    lookup_hits: u64,
    lookup_misses: u64,
    coalesced_builds: u64,
    insertions: u64,
    evictions: u64,
    closed: bool,
}

impl State {
    fn oldest_evictable_entry(&self) -> Result<Option<(ResidentVectorIndexKey, u64)>> {
        let mut oldest: Option<(&ResidentVectorIndexKey, u64)> = None;
        for (key, cached) in &self.entries {
            if cached.entry.residency.state()? == CacheResidencyState::Evictable
                && oldest.is_none_or(|(_key, oldest_epoch)| cached.last_access_epoch < oldest_epoch)
            {
                oldest = Some((key, cached.last_access_epoch));
            }
        }
        Ok(oldest.map(|(key, epoch)| (key.clone(), epoch)))
    }

    fn remember_shortfall(&mut self, key: &ResidentVectorIndexKey, bytes: u64) {
        self.shortfalls.retain(|(existing, _bytes)| existing != key);
        if self.shortfalls.len() == MAX_REMEMBERED_SHORTFALLS {
            self.shortfalls.pop_front();
        }
        self.shortfalls.push_back((key.clone(), bytes));
    }

    fn shortfall(&self, key: &ResidentVectorIndexKey) -> u64 {
        self.shortfalls.iter().find(|(existing, _bytes)| existing == key).map_or(0, |(_key, bytes)| *bytes)
    }
}

struct Inner {
    ledger: DeviceLedger,
    allocation_domain: cudf::CacheAllocationDomain,
    reclaimer: CacheReclaimer,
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
                if let Some(cached) = state.entries.get_mut(key) {
                    let pin = cached.entry.residency.try_pin()?.ok_or_else(|| {
                        invariant("a retained vector-index entry refused a pin", "vector_index_pin_refused")
                    })?;
                    cached.last_access_epoch = self.inner.reclaimer.next_epoch();
                    let lease = ResidentVectorIndexLease::new(&self.inner, &cached.entry, pin)?;
                    if !waited {
                        state.lookup_hits = state.lookup_hits.saturating_add(1);
                    }
                    return Ok(ResidentVectorIndexLookup::Hit(lease));
                }
                if !waited {
                    state.lookup_misses = state.lookup_misses.saturating_add(1);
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

    pub(crate) fn activity(&self) -> Result<CacheVectorIndexActivity> {
        let state = self.inner.lock("activity")?;
        let mut pinned_entries = 0;
        for cached in state.entries.values() {
            if cached.entry.residency.state()? == CacheResidencyState::Pinned {
                pinned_entries += 1;
            }
        }
        Ok(CacheVectorIndexActivity {
            entries: state.entries.len(),
            pinned_entries,
            builds_in_progress: state.builds.len(),
            lookup_hits: state.lookup_hits,
            lookup_misses: state.lookup_misses,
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
            if state.oldest_evictable_entry()?.is_some() {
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
            let Some((key, _epoch)) = state.oldest_evictable_entry()? else {
                return Ok(None);
            };
            let cached = state
                .entries
                .remove(&key)
                .ok_or_else(|| invariant("the selected vector-index entry disappeared", "vector_index_lru_missing"))?;
            let Some(destruction) = cached.entry.residency.begin_eviction()? else {
                state.entries.insert(key, cached);
                return Ok(None);
            };
            state.destructions_in_progress += 1;
            state.evictions = state.evictions.saturating_add(1);
            (cached.entry, destruction)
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
    fn oldest_evictable_epoch(self: Arc<Self>) -> Result<Option<u64>> {
        Ok(self.lock("oldest_evictable_epoch")?.oldest_evictable_entry()?.map(|(_key, epoch)| epoch))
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
    /// Reserves cache memory for the build, evicting unpinned entries of the
    /// device's caches in least-recently-used order.
    ///
    /// `minimum_bytes` is a lower bound on what the build holds at once and
    /// `build_bytes` its expected peak. The returned scope cannot
    /// allocate more than the reservation. A key whose earlier build exhausted
    /// its reservation gets twice that amount, up to the cache share. When
    /// pinned entries hold part of the share, the reservation shrinks to the
    /// rest, unless an earlier build already exhausted that much.
    pub fn reserve(self, minimum_bytes: u64, build_bytes: u64) -> Result<ResidentVectorIndexReservation> {
        let cache_share = self.cache.ledger.profile().cache_cap_bytes;
        let shortfall = self.cache.lock("reserve")?.shortfall(&self.key);
        if minimum_bytes > cache_share || shortfall >= cache_share {
            return self.bypass(VectorIndexCacheBypass::EntryLargerThanCacheShare);
        }
        let wanted = build_bytes.max(minimum_bytes).max(shortfall.saturating_mul(2)).min(cache_share);
        let (reservation, charge) = loop {
            // Evicting cannot help while pinned entries hold the bytes.
            let pinned = self.cache.ledger.snapshot()?.cache_pinned_in_use_bytes;
            let reservation = wanted.min(cache_share.saturating_sub(pinned));
            if reservation < minimum_bytes || reservation <= shortfall {
                return self.bypass(VectorIndexCacheBypass::CacheShareInUse);
            }
            if let Some(charge) = CacheResidency::begin_attempt_owned(self.cache.ledger.clone(), reservation)? {
                break (reservation, charge);
            }
            if self.cache.reclaimer.evict_one_lru()?.is_none() {
                return self.bypass(VectorIndexCacheBypass::CacheShareInUse);
            }
        };
        let allocation_scope =
            self.cache.allocation_domain.allocation_scope_with_limit(reservation).map_err(|error| {
                cudf_query_error(OPERATION, "failed to create a vector-index allocation scope", error)
                    .with_fact("device_ordinal", self.cache.ledger.device_ordinal())
                    .with_fact("cache_allocation_domain_id", self.cache.allocation_domain.id())
            })?;
        Ok(ResidentVectorIndexReservation::Reserved(ResidentVectorIndexInsertTransaction {
            claim: self,
            allocation_scope: Some(allocation_scope),
            reservation,
            charge: Some(charge),
        }))
    }

    fn bypass(mut self, reason: VectorIndexCacheBypass) -> Result<ResidentVectorIndexReservation> {
        self.resolve(BuildOutcome::Bypassed(reason))?;
        Ok(ResidentVectorIndexReservation::Bypass(reason))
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

/// Cache memory reserved for one index build.
///
/// Finish it with [`commit`](Self::commit), or with [`abort`](Self::abort)
/// after every object allocated in [`runtime`](Self::runtime) is destroyed.
/// Dropping it runs the same teardown proof as `abort`.
#[must_use = "commit the built index or abort the reservation"]
#[doc(hidden)]
pub struct ResidentVectorIndexInsertTransaction {
    claim: ResidentVectorIndexBuildClaim,
    allocation_scope: Option<cudf::CacheAllocationScope>,
    reservation: u64,
    charge: Option<CacheResidencyChargeTransaction>,
}

impl ResidentVectorIndexInsertTransaction {
    /// Runtime whose allocations belong to the prospective entry.
    pub fn runtime(&self) -> Result<Arc<cudf::Runtime>> {
        Ok(Arc::new(self.scope()?.runtime().clone()))
    }

    fn scope(&self) -> Result<&cudf::CacheAllocationScope> {
        self.allocation_scope
            .as_ref()
            .ok_or_else(|| invariant("the vector-index reservation was already consumed", "vector_index_consumed"))
    }

    /// Publishes `index` and returns a pin on it. `index` must own every
    /// allocation that remains in this reservation's scope.
    ///
    /// The reservation shrinks to the scope's live bytes. Waiting callers then
    /// pin the same entry.
    pub fn commit(mut self, index: Arc<dyn Any + Send + Sync>) -> Result<ResidentVectorIndexLease> {
        let usage = self.scope().and_then(|scope| {
            scope.synchronize().and_then(|()| scope.usage()).map_err(|error| {
                cudf_query_error(OPERATION, "failed to complete a vector index in its allocation scope", error)
            })
        });
        let shrunk = usage.and_then(|usage| {
            let charge = self
                .charge
                .as_mut()
                .ok_or_else(|| invariant("the vector-index charge was already consumed", "vector_index_consumed"))?;
            if charge.shrink_to(usage.current_bytes)? {
                return Ok(());
            }
            Err(invariant("a vector index exceeded its reservation", "vector_index_reservation_exceeded"))
        });
        if let Err(error) = shrunk {
            // Destroy the candidate before the transaction proves its scope empty.
            drop(index);
            self.release_after_teardown()?;
            return Err(error);
        }
        let cache = Arc::clone(&self.claim.cache);
        let mut state = cache.lock("commit")?;
        if state.closed {
            // Native teardown and the claim's abandonment must not run under the cache lock.
            drop(state);
            // Destroy the candidate before the transaction proves its scope empty.
            drop(index);
            self.release_after_teardown()?;
            return Err(cache_closed());
        }
        let (Some(allocation_scope), Some(charge)) = (self.allocation_scope.take(), self.charge.take()) else {
            return Err(invariant("the vector-index reservation was already consumed", "vector_index_consumed"));
        };
        let entry =
            Arc::new(Entry { index: Mutex::new(Some(index)), allocation_scope, residency: charge.commit_evictable() });
        let pin = entry
            .residency
            .try_pin()?
            .ok_or_else(|| invariant("a new vector-index entry refused a pin", "vector_index_pin_refused"))?;
        let lease = ResidentVectorIndexLease::new(&cache, &entry, pin)?;
        let last_access_epoch = cache.reclaimer.next_epoch();
        state.entries.insert(self.claim.key.clone(), CachedEntry { entry, last_access_epoch });
        state.shortfalls.retain(|(key, _bytes)| *key != self.claim.key);
        state.insertions = state.insertions.saturating_add(1);
        self.claim.resolve_locked(&mut state, BuildOutcome::Published);
        Ok(lease)
    }

    /// Releases the reservation after a failed build and abandons the claim.
    pub fn abort(mut self) -> Result<()> {
        self.release_after_teardown()
    }

    /// Releases the reservation after the build ran out of cache memory.
    /// Waiting callers run without the cache, and the next build of this key
    /// reserves more.
    pub fn abort_exhausted(mut self) -> Result<VectorIndexCacheBypass> {
        self.release_after_teardown()?;
        let cache_share = self.claim.cache.ledger.profile().cache_cap_bytes;
        let reason = if self.reservation >= cache_share {
            VectorIndexCacheBypass::EntryLargerThanCacheShare
        } else {
            VectorIndexCacheBypass::BuildExceededReservation
        };
        let cache = Arc::clone(&self.claim.cache);
        let mut state = cache.lock("abort_exhausted")?;
        state.remember_shortfall(&self.claim.key, self.reservation);
        self.claim.resolve_locked(&mut state, BuildOutcome::Bypassed(reason));
        Ok(reason)
    }

    fn release_after_teardown(&mut self) -> Result<()> {
        let (Some(scope), Some(charge)) = (self.allocation_scope.take(), self.charge.take()) else {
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
                let bytes = self.reservation;
                charge.retain_charge_after_unsafe_teardown();
                Err(self
                    .claim
                    .cache
                    .quarantine(bytes, "vector-index build teardown was not proved complete")
                    .with_fact("teardown_fault", fault))
            },
        }
    }
}

impl Drop for ResidentVectorIndexInsertTransaction {
    fn drop(&mut self) {
        if let Err(error) = self.release_after_teardown() {
            eprintln!("[query-engine] warning: failed to release a vector-index reservation: {error}");
        }
    }
}

/// Shared pin on one resident index.
///
/// The drop waits for the reader's stream before it releases the pin, so
/// eviction never frees an index that submitted work still reads.
#[doc(hidden)]
pub struct ResidentVectorIndexLease {
    cache: Arc<Inner>,
    index: Option<Arc<dyn Any + Send + Sync>>,
    reader: Mutex<Option<Arc<cudf::Runtime>>>,
    pin: Option<CacheResidencyPin>,
}

impl ResidentVectorIndexLease {
    fn new(cache: &Arc<Inner>, entry: &Arc<Entry>, pin: CacheResidencyPin) -> Result<Self> {
        let index = entry
            .index
            .lock()
            .map_err(|_error| poisoned("pin"))?
            .clone()
            .ok_or_else(|| invariant("a pinned vector-index entry has no index", "vector_index_missing"))?;
        Ok(Self { cache: Arc::clone(cache), index: Some(index), reader: Mutex::new(None), pin: Some(pin) })
    }

    /// Returns the index for native work submitted on `reader`.
    ///
    /// Every use of one lease must pass the same runtime.
    pub fn read(&self, reader: &Arc<cudf::Runtime>) -> Result<&(dyn Any + Send + Sync)> {
        let mut current = self.reader.lock().map_err(|_error| poisoned("read"))?;
        if current.as_ref().is_some_and(|current| current.binding_id() != reader.binding_id()) {
            return Err(invariant("a vector-index lease was read from two runtimes", "vector_index_reader_changed"));
        }
        *current = Some(Arc::clone(reader));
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
        if let Some(reader) = reader
            && let Err(error) = reader.synchronize()
        {
            // Submitted work may still read the index, so the entry must stay pinned and charged.
            mem::forget(self.index.take());
            mem::forget(self.pin.take());
            let _ = self.cache.ledger.close_admission("vector-index reader could not be synchronized");
            eprintln!("[query-engine] warning: failed to synchronize a vector-index reader: {error}");
            return;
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
mod tests {
    use std::time::Duration;

    use arrow::datatypes::{DataType, Field, Schema};
    use query_planning::{
        plan::{
            QueryPlanBuilder, VectorAlgorithmParams, VectorDistanceMetric, VectorIvfFlatParams, VectorRelationBinding,
            VectorRowIdBinding, vector_dataset_fingerprint,
        },
        source::{LocalParquetSource, SourceNode},
    };
    use tokio::{join, runtime::Builder as TestRuntimeBuilder, task::yield_now};

    use super::*;
    use crate::runtime::{
        backend_fault::BackendFaultSignal,
        cache::{
            factory::DeviceCacheAllocationFactory,
            local_parquet::{
                GpuLocalParquetSourceCachePromotion,
                tests::{ledger, source_fixture},
            },
        },
    };

    const MIB: u64 = 1024 * 1024;
    const CACHE_CAP_BYTES: u64 = 8 * MIB;

    /// Keys that differ only in their list count.
    fn key(n_lists: u32) -> ResidentVectorIndexKey {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("vector", DataType::new_list(DataType::Float32, false), false),
        ]));
        let mut source =
            LocalParquetSource::new("/tmp/algeon-vector-index.parquet", schema, vec!["id".into(), "vector".into()]);
        source.files[0].stable_id = "local:/tmp/algeon-vector-index.parquet:mtime=1".into();
        source.files[0].file_size_bytes = Some(1);
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(source));
        let plan = builder.finish_gpu_resident(root).expect("dataset plan");
        let binding =
            |input| VectorRelationBinding::new_vector_column(input, VectorRowIdBinding::Column("id".into()), "vector");
        let fingerprint = vector_dataset_fingerprint(&plan, &binding(0), |_| None).expect("keyable dataset");
        let params = VectorIvfFlatParams::new(binding(0), binding(1), 1, VectorDistanceMetric::SqEuclidean, n_lists);
        ResidentVectorIndexKey::new(fingerprint, &VectorAlgorithmParams::IvfFlat(params), (26, 12, 0))
            .expect("IVF-Flat builds an index")
    }

    fn factory() -> (DeviceCacheAllocationFactory, DeviceLedger) {
        let device = cudf::DeviceId::current().expect("test CUDA device");
        let ledger = ledger(device.ordinal(), CACHE_CAP_BYTES);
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
        let index = transaction
            .runtime()
            .expect("cache runtime")
            .series(&vec![1_u8; usize::try_from(bytes).expect("test size")])
            .expect("stand-in index");
        transaction.commit(Arc::new(index)).expect("publish")
    }

    async fn wait_for_coalesced(cache: &GpuResidentVectorIndexCache, builds: u64) {
        while cache.activity().expect("activity").coalesced_builds < builds {
            yield_now().await;
        }
    }

    #[test]
    fn concurrent_lookups_of_a_missing_key_build_once_and_share_the_pinned_entry() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache().expect("index cache");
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

    #[test]
    fn a_failed_builder_hands_the_build_to_one_waiter_and_a_cancelled_waiter_leaves() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache().expect("index cache");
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
        let cache = factory.vector_index_cache().expect("index cache");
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
            assert_eq!(
                rest.reservation,
                CACHE_CAP_BYTES - ledger.snapshot().expect("ledger").cache_pinned_in_use_bytes
            );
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
    fn a_build_that_exhausts_its_reservation_bypasses_waiters_and_doubles_until_the_share_is_reached() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache().expect("index cache");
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
        let cache = factory.vector_index_cache().expect("index cache");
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
    fn draining_waits_for_the_last_pin() {
        let (factory, ledger) = factory();
        let cache = factory.vector_index_cache().expect("index cache");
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
