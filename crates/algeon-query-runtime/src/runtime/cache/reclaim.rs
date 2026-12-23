//! One reservation and eviction policy for the resident caches of a device.
//!
//! The caches charge one ledger share, so an insertion can need bytes that
//! another cache holds. [`CacheReclaimer::reserve`] decides for all of them:
//!
//! - Pinned entries and the reservations of running builds are never evicted.
//! - Nothing is evicted unless the entries that may leave free enough for the
//!   smallest reservation that the caller accepts.
//! - Column copies leave before indexes and graphs, which take longer to make
//!   again than a column takes to read. Within a class, the least recently
//!   used entry leaves first.
//! - A column copy evicts an index or a graph only when that has not been used
//!   for [`IDLE_AFTER`]. Otherwise the scan of one search would evict the index
//!   of the next.
//!
//! A graph build reserves the free part of the share and evicts nothing. Its
//! idle entries leave under the rules above.

use std::{
    fmt,
    sync::{
        Arc, Mutex, MutexGuard, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use query_planning::error::{QueryError, QueryErrorCode, Result};

use super::{CacheResidency, CacheResidencyChargeTransaction};
use crate::runtime::gpu::DeviceLedger;

const OPERATION: &str = "query_engine.runtime.cache.reclaim";
/// Time without a use after which an index or a graph may make room for a column copy.
const IDLE_AFTER: Duration = Duration::from_secs(5 * 60);

/// What it takes to make an entry again. The cheapest class leaves first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CacheEntryClass {
    /// Decoded Parquet columns.
    ColumnCopy,
    /// A vector index or a graph.
    BuiltObject,
}

/// Last use of one entry.
#[derive(Debug, Clone, Copy)]
pub(super) struct CacheAccess {
    epoch: u64,
    at: Instant,
}

impl CacheAccess {
    pub(super) const fn is_before(self, other: Self) -> bool {
        self.epoch < other.epoch
    }
}

/// A resident cache whose unpinned entries can make room for another insertion.
///
/// Implementations take their own state lock in both methods, so callers must
/// not hold a cache lock while they reserve.
pub(super) trait ReclaimableCache: Send + Sync {
    fn entry_class(&self) -> CacheEntryClass;

    /// Last use and charged bytes of every entry that no caller pins.
    fn unpinned_entries(self: Arc<Self>) -> Result<Vec<(CacheAccess, u64)>>;

    /// Destroys the least recently used unpinned entry and returns its charged bytes.
    fn evict_one_lru(self: Arc<Self>) -> Result<Option<u64>>;
}

/// The cache memory that an insertion asks for.
#[derive(Debug, Clone, Copy)]
pub(super) struct CacheReservationRequest {
    pub(super) class: CacheEntryClass,
    /// Smallest reservation that the caller accepts.
    pub(super) minimum_bytes: u64,
    pub(super) wanted_bytes: u64,
}

/// Reserved cache memory and what was evicted for it.
pub(super) struct ReservedCacheMemory {
    pub(super) charge: CacheResidencyChargeTransaction,
    pub(super) bytes: u64,
    pub(super) evicted_bytes: u64,
}

#[derive(Default)]
struct CacheReclaimerInner {
    clock: AtomicU64,
    caches: Mutex<Vec<Weak<dyn ReclaimableCache>>>,
    /// Held while a reservation chooses and evicts entries, so that two of
    /// them do not count on the same bytes.
    reservation: Mutex<()>,
    #[cfg(test)]
    skipped_seconds: AtomicU64,
}

/// Access clock and reservation policy shared by one device's resident caches.
#[derive(Clone, Default)]
pub(crate) struct CacheReclaimer {
    inner: Arc<CacheReclaimerInner>,
}

impl fmt::Debug for CacheReclaimer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CacheReclaimer")
            .field("clock", &self.inner.clock.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CacheReclaimer {
    pub(super) fn record_access(&self) -> CacheAccess {
        CacheAccess { epoch: self.inner.clock.fetch_add(1, Ordering::Relaxed), at: self.now() }
    }

    pub(super) fn register(&self, cache: Weak<dyn ReclaimableCache>) -> Result<()> {
        lock(&self.inner.caches)?.push(cache);
        Ok(())
    }

    /// Reserves up to `request.wanted_bytes` in the cache share of `ledger`,
    /// which the registered caches charge, and evicts entries as far as the
    /// policy of this module allows. Returns `None`, without an eviction, when
    /// less than `request.minimum_bytes` can become free.
    pub(super) fn reserve(
        &self,
        ledger: &DeviceLedger,
        request: CacheReservationRequest,
    ) -> Result<Option<ReservedCacheMemory>> {
        let _reservation = lock(&self.inner.reservation)?;
        let mut evicted_bytes = 0_u64;
        loop {
            let snapshot = ledger.snapshot()?;
            let free = snapshot
                .cache_cap_bytes
                .saturating_sub(snapshot.cache_evictable_resident_bytes)
                .saturating_sub(snapshot.cache_pinned_in_use_bytes);
            let victims = self.victims(request.class)?;
            let reclaimable = victims.iter().map(|victim| victim.bytes).sum::<u64>();
            let bytes = request.wanted_bytes.min(free.saturating_add(reclaimable));
            if bytes < request.minimum_bytes {
                return Ok(None);
            }
            // A pin, or an insertion that evicts nothing, can change the share
            // after the snapshot. The next round then decides again.
            if bytes <= free {
                if let Some(charge) = CacheResidency::begin_attempt_owned(ledger.clone(), bytes)? {
                    return Ok(Some(ReservedCacheMemory { charge, bytes, evicted_bytes }));
                }
            } else if let Some(victim) = victims.into_iter().next() {
                evicted_bytes += victim.cache.evict_one_lru()?.unwrap_or(0);
            }
        }
    }

    /// The entries that an insertion of `class` may evict, in eviction order.
    fn victims(&self, class: CacheEntryClass) -> Result<Vec<Victim>> {
        let caches = lock(&self.inner.caches)?.iter().filter_map(Weak::upgrade).collect::<Vec<_>>();
        let now = self.now();
        let mut victims = Vec::new();
        for cache in caches {
            let entry_class = cache.entry_class();
            victims.extend(
                Arc::clone(&cache)
                    .unpinned_entries()?
                    .into_iter()
                    .filter(|(access, _bytes)| {
                        entry_class <= class || now.saturating_duration_since(access.at) >= IDLE_AFTER
                    })
                    .map(|(access, bytes)| Victim {
                        order: (entry_class, access.epoch),
                        bytes,
                        cache: Arc::clone(&cache),
                    }),
            );
        }
        victims.sort_by_key(|victim| victim.order);
        Ok(victims)
    }

    #[cfg(not(test))]
    fn now(&self) -> Instant {
        Instant::now()
    }

    #[cfg(test)]
    fn now(&self) -> Instant {
        Instant::now() + Duration::from_secs(self.inner.skipped_seconds.load(Ordering::Relaxed))
    }

    /// Lets every entry become idle.
    #[cfg(test)]
    pub(super) fn skip_idle_time(&self) {
        self.inner.skipped_seconds.fetch_add(IDLE_AFTER.as_secs(), Ordering::Relaxed);
    }
}

struct Victim {
    order: (CacheEntryClass, u64),
    bytes: u64,
    cache: Arc<dyn ReclaimableCache>,
}

fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex.lock().map_err(|_error| {
        QueryError::new(QueryErrorCode::Internal, OPERATION, "resident-cache reclaimer mutex was poisoned")
            .with_fact("reason", "cache_reclaimer_mutex_poisoned")
    })
}
