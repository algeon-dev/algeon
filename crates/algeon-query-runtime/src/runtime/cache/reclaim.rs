//! Shared eviction order of one device's resident caches.
//!
//! The caches charge one ledger share, so an insertion can need bytes that
//! another cache holds. Every participating cache stamps its entries from one
//! access clock and evicts only its own unpinned entries. The reclaimer picks
//! the cache whose oldest entry is least recently used.

use std::{
    fmt,
    sync::{
        Arc, Mutex, MutexGuard, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use query_planning::error::{QueryError, QueryErrorCode, Result};

const OPERATION: &str = "query_engine.runtime.cache.reclaim";

/// A resident cache whose unpinned entries can make room for another insertion.
///
/// Implementations take their own state lock in both methods, so callers must
/// not hold a cache lock while they reclaim.
pub(super) trait ReclaimableCache: Send + Sync {
    /// Access epoch of the least recently used entry that no caller pins.
    fn oldest_evictable_epoch(self: Arc<Self>) -> Result<Option<u64>>;

    /// Destroys the least recently used unpinned entry and returns its charged bytes.
    fn evict_one_lru(self: Arc<Self>) -> Result<Option<u64>>;
}

#[derive(Default)]
struct CacheReclaimerInner {
    clock: AtomicU64,
    caches: Mutex<Vec<Weak<dyn ReclaimableCache>>>,
}

/// Access clock and eviction order shared by one device's resident caches.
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
    pub(super) fn next_epoch(&self) -> u64 {
        self.inner.clock.fetch_add(1, Ordering::Relaxed)
    }

    pub(super) fn register(&self, cache: Weak<dyn ReclaimableCache>) -> Result<()> {
        self.lock()?.push(cache);
        Ok(())
    }

    /// Evicts one entry in least-recently-used order across the registered
    /// caches. Returns `None` when every remaining entry is pinned.
    pub(super) fn evict_one_lru(&self) -> Result<Option<u64>> {
        loop {
            let caches = self.lock()?.iter().filter_map(Weak::upgrade).collect::<Vec<_>>();
            let mut oldest: Option<(u64, Arc<dyn ReclaimableCache>)> = None;
            for cache in caches {
                if let Some(epoch) = Arc::clone(&cache).oldest_evictable_epoch()?
                    && oldest.as_ref().is_none_or(|(oldest_epoch, _)| epoch < *oldest_epoch)
                {
                    oldest = Some((epoch, cache));
                }
            }
            let Some((_, cache)) = oldest else {
                return Ok(None);
            };
            // A concurrent pin or eviction can take the selected entry first; select again.
            if let Some(bytes) = cache.evict_one_lru()? {
                return Ok(Some(bytes));
            }
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, Vec<Weak<dyn ReclaimableCache>>>> {
        self.inner.caches.lock().map_err(|_error| {
            QueryError::new(QueryErrorCode::Internal, OPERATION, "resident-cache reclaimer mutex was poisoned")
                .with_fact("reason", "cache_reclaimer_mutex_poisoned")
        })
    }
}
