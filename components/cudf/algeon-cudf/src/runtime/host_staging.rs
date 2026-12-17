//! Pools of page-locked (pinned) host slabs, for batched host-to-device
//! uploads and for device frames moved to host memory.
//!
//! Pinned host memory enables asynchronous DMA via `cudaMemcpyAsync`.
//! Pageable sources are staged through a driver-internal locked ring that
//! serializes concurrent copies process-wide, which reduces multi-query
//! throughput. Pinning costs page-table work that grows with the bytes
//! pinned, so a pool pins regions lazily, outside its lock, carves them into
//! fixed-size slabs, and keeps every region until the pool and all of its
//! leases are gone.
//!
//! Sizing settings of the process-wide upload pool, read once at first use:
//! - `CUDF_HOST_STAGING_SLAB_BYTES`: bytes per slab (default 16 MiB).
//! - `CUDF_HOST_STAGING_SLAB_COUNT`: maximum retained slabs (default 8).

use std::{
    collections::BTreeSet,
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock},
    time::{Duration, Instant},
};

use crate::core::error::{self, Error, ErrorCode, Result};

const DEFAULT_SLAB_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_SLAB_COUNT: usize = 8;
const MIN_SLAB_BYTES: usize = 1024 * 1024;
const MIN_SLAB_COUNT: usize = 2;

/// One pinned host allocation that slabs are carved from.
struct PinnedRegion {
    ptr: NonNull<u8>,
    bytes: usize,
    /// A quarantined slab may still be the target or source of a DMA whose
    /// completion was not proven, so its region is never freed.
    quarantined: bool,
}

// SAFETY: the region exclusively owns a process-wide pinned host allocation
// with no thread affinity; the pool lock serializes access to its bookkeeping.
unsafe impl Send for PinnedRegion {}

impl PinnedRegion {
    fn alloc(bytes: usize) -> Result<Self> {
        let mut out: *mut c_void = std::ptr::null_mut();
        error::check_status_in(
            unsafe { cudf_sys::cudf_pinned_host_alloc(bytes, &mut out) },
            "host_staging::pinned_region_alloc",
        )?;
        Ok(Self {
            ptr: error::require_non_null(out, "host_staging::pinned_region_alloc", "pinned host region")?.cast(),
            bytes,
            quarantined: false,
        })
    }
}

/// A slab by region index and slab index within the region. The derived
/// order is address order within a region.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SlabId {
    region: usize,
    slab: usize,
}

struct PoolState {
    regions: Vec<PinnedRegion>,
    free: BTreeSet<SlabId>,
    pinned_bytes: usize,
    /// Bytes of regions being pinned outside the lock.
    pinning_bytes: usize,
    leased_bytes: usize,
    quarantined_bytes: usize,
}

impl PoolState {
    /// Pinned bytes that count against the capacity. Quarantined slabs do
    /// not, so a fault on one device leaves the pool usable on others.
    fn charged_bytes(&self) -> usize {
        self.pinned_bytes + self.pinning_bytes - self.quarantined_bytes
    }
}

struct PoolInner {
    slab_bytes: usize,
    region_bytes: usize,
    capacity_bytes: usize,
    state: Mutex<PoolState>,
    available: Condvar,
}

impl PoolInner {
    fn lock(&self, operation: &'static str) -> Result<MutexGuard<'_, PoolState>> {
        self.state.lock().map_err(|_poisoned| {
            Error::new_with(ErrorCode::InvariantViolation, operation, "pinned slab pool mutex was poisoned")
        })
    }
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        for region in state.regions.drain(..) {
            if !region.quarantined {
                // SAFETY: the region came from cudf_pinned_host_alloc, every
                // lease holds this pool, so no lease reads the region now, and
                // it is freed exactly once.
                unsafe {
                    let _ = cudf_sys::cudf_pinned_host_free(region.ptr.as_ptr().cast());
                }
            }
        }
    }
}

/// Regions an acquire pins outside the pool lock, and the slabs it already
/// took from the free list.
struct PendingAcquire {
    slabs: Vec<SlabId>,
    missing_slabs: usize,
    region_bytes: Vec<usize>,
}

/// Byte counts of one [`PinnedSlabPool`] at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedSlabPoolUsage {
    /// Pinned bytes the pool may hold, a whole number of slabs.
    pub capacity_bytes: usize,
    /// Bytes of all pinned regions, quarantined slabs included.
    pub pinned_bytes: usize,
    /// Bytes of slabs that leases hold.
    pub leased_bytes: usize,
    /// Bytes of quarantined slabs, which are never reused or freed.
    pub quarantined_bytes: usize,
}

/// A pool of fixed-size pinned host slabs carved from larger pinned regions.
///
/// The pool pins a region when its free slabs do not cover an acquire and
/// its capacity allows, without holding its lock during the pinning. Regions
/// stay pinned for the pool's lifetime and are freed when the pool and every
/// lease are gone. Cloning shares the pool.
#[derive(Clone)]
pub struct PinnedSlabPool {
    inner: Arc<PoolInner>,
}

impl std::fmt::Debug for PinnedSlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedSlabPool")
            .field("slab_bytes", &self.inner.slab_bytes)
            .field("region_bytes", &self.inner.region_bytes)
            .field("capacity_bytes", &self.inner.capacity_bytes)
            .finish()
    }
}

impl PinnedSlabPool {
    /// A pool of `slab_bytes` slabs, pinned in regions of `region_bytes`,
    /// holding at most `capacity_bytes` rounded down to whole slabs. The last
    /// region is smaller when the capacity left is smaller than a region.
    ///
    /// # Errors
    ///
    /// `ValueOutOfRange` when `slab_bytes` is 0 or `region_bytes` is not a
    /// positive multiple of `slab_bytes`.
    pub fn new(slab_bytes: usize, region_bytes: usize, capacity_bytes: usize) -> Result<Self> {
        let operation = "host_staging::pinned_slab_pool_new";
        if slab_bytes == 0 || region_bytes == 0 || !region_bytes.is_multiple_of(slab_bytes) {
            return Err(Error::new_with(
                ErrorCode::ValueOutOfRange,
                operation,
                "a pinned slab pool needs a positive slab size and a region size that is a multiple of it",
            )
            .with_detail("slab_bytes", slab_bytes.to_string())
            .with_detail("region_bytes", region_bytes.to_string()));
        }
        Ok(Self {
            inner: Arc::new(PoolInner {
                slab_bytes,
                region_bytes,
                capacity_bytes: capacity_bytes - capacity_bytes % slab_bytes,
                state: Mutex::new(PoolState {
                    regions: Vec::new(),
                    free: BTreeSet::new(),
                    pinned_bytes: 0,
                    pinning_bytes: 0,
                    leased_bytes: 0,
                    quarantined_bytes: 0,
                }),
                available: Condvar::new(),
            }),
        })
    }

    /// Bytes of one slab.
    pub fn slab_bytes(&self) -> usize {
        self.inner.slab_bytes
    }

    /// Number of slabs that hold `bytes`.
    pub(crate) fn slabs_for(&self, bytes: usize) -> usize {
        bytes.div_ceil(self.inner.slab_bytes)
    }

    /// Current byte counts.
    pub fn usage(&self) -> PinnedSlabPoolUsage {
        let state = self.inner.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        PinnedSlabPoolUsage {
            capacity_bytes: self.inner.capacity_bytes,
            pinned_bytes: state.pinned_bytes,
            leased_bytes: state.leased_bytes,
            quarantined_bytes: state.quarantined_bytes,
        }
    }

    /// Lease `slabs` slabs at once, or none: `Ok(None)` when the free slabs
    /// and the capacity left do not cover them. Never waits for another
    /// lease. Pinning a region happens inside this call, and the lease
    /// reports how long it took.
    ///
    /// # Errors
    ///
    /// A failed `cudaHostAlloc`. The slabs this call had taken return to the
    /// pool, and regions it pinned before the failure stay in the pool.
    pub(crate) fn try_acquire(&self, slabs: usize) -> Result<Option<PinnedSlabLease>> {
        let operation = "host_staging::try_acquire";
        let mut state = self.inner.lock(operation)?;
        let Some(pending) = self.reserve(&mut state, slabs) else {
            return Ok(None);
        };
        // Release the pool lock before the pinned allocation.
        drop(state);
        self.complete(pending, operation).map(Some)
    }

    /// Lease one slab, pinning a region when the capacity allows, and wait
    /// while every slab is leased.
    pub(crate) fn acquire(&self) -> Result<PinnedSlabLease> {
        let operation = "host_staging::acquire";
        let mut state = self.inner.lock(operation)?;
        loop {
            if let Some(pending) = self.reserve(&mut state, 1) {
                // Release the pool lock before the pinned allocation.
                drop(state);
                return self.complete(pending, operation);
            }
            state = self.inner.available.wait(state).map_err(|_poisoned| {
                Error::new_with(ErrorCode::InvariantViolation, operation, "pinned slab pool mutex was poisoned")
            })?;
        }
    }

    /// Takes `slabs` slabs from the free list and plans the regions that
    /// cover the rest, or returns `None` and changes nothing.
    fn reserve(&self, state: &mut PoolState, slabs: usize) -> Option<PendingAcquire> {
        let slab_bytes = self.inner.slab_bytes;
        let missing_slabs = slabs.saturating_sub(state.free.len());
        let headroom = self.inner.capacity_bytes.saturating_sub(state.charged_bytes());
        if missing_slabs.checked_mul(slab_bytes)? > headroom {
            return None;
        }
        let mut region_bytes = Vec::new();
        let mut planned = 0usize;
        while planned < missing_slabs * slab_bytes {
            let bytes = self.inner.region_bytes.min(headroom - planned);
            region_bytes.push(bytes);
            planned += bytes;
        }
        let taken = slabs - missing_slabs;
        let slabs = (0..taken).filter_map(|_| state.free.pop_first()).collect();
        state.pinning_bytes += planned;
        state.leased_bytes += (taken + missing_slabs) * slab_bytes;
        Some(PendingAcquire { slabs, missing_slabs, region_bytes })
    }

    /// Pins the planned regions without the lock, then hands their first
    /// slabs to the lease and frees the rest.
    fn complete(&self, pending: PendingAcquire, operation: &'static str) -> Result<PinnedSlabLease> {
        let PendingAcquire { mut slabs, missing_slabs, region_bytes } = pending;
        let slab_bytes = self.inner.slab_bytes;
        let planned: usize = region_bytes.iter().sum();
        let started = Instant::now();
        let mut regions = Vec::with_capacity(region_bytes.len());
        let mut failure = None;
        for bytes in region_bytes {
            match PinnedRegion::alloc(bytes) {
                Ok(region) => regions.push(region),
                Err(error) => {
                    failure = Some(error.reanchor(operation));
                    break;
                },
            }
        }
        let pin_time = if regions.is_empty() && failure.is_none() { Duration::ZERO } else { started.elapsed() };

        let mut state = self.inner.lock(operation)?;
        state.pinning_bytes -= planned;
        let mut missing = if failure.is_none() { missing_slabs } else { 0 };
        for region in regions {
            let index = state.regions.len();
            state.pinned_bytes += region.bytes;
            for slab in 0..region.bytes / slab_bytes {
                let id = SlabId { region: index, slab };
                if missing > 0 {
                    slabs.push(id);
                    missing -= 1;
                } else {
                    state.free.insert(id);
                }
            }
            state.regions.push(region);
        }
        if let Some(error) = failure {
            state.leased_bytes -= (slabs.len() + missing_slabs) * slab_bytes;
            state.free.extend(slabs);
            // Release the pool lock before notify_all; woken acquirers re-lock it.
            drop(state);
            self.inner.available.notify_all();
            return Err(error);
        }
        slabs.sort_unstable();
        let segments = coalesce(&state, &slabs, slab_bytes);
        Ok(PinnedSlabLease { pool: Arc::clone(&self.inner), slabs, segments, pin_time })
    }
}

/// Address ranges of `slabs`, which are sorted, with neighbors of one region
/// merged into one range.
fn coalesce(state: &PoolState, slabs: &[SlabId], slab_bytes: usize) -> Vec<HostSegment> {
    let mut segments: Vec<HostSegment> = Vec::new();
    let mut previous: Option<SlabId> = None;
    for &id in slabs {
        let contiguous = previous.is_some_and(|previous| previous.region == id.region && previous.slab + 1 == id.slab);
        if contiguous {
            segments.last_mut().expect("a contiguous slab follows a segment").bytes += slab_bytes;
        } else {
            // SAFETY: the slab lies inside its region by construction.
            let ptr = unsafe { state.regions[id.region].ptr.add(id.slab * slab_bytes) };
            segments.push(HostSegment { ptr, bytes: slab_bytes });
        }
        previous = Some(id);
    }
    segments
}

/// One contiguous pinned range of a lease.
#[derive(Clone, Copy)]
pub(crate) struct HostSegment {
    pub(crate) ptr: NonNull<u8>,
    pub(crate) bytes: usize,
}

/// Slabs leased from a [`PinnedSlabPool`]. Dropping the lease returns them.
pub(crate) struct PinnedSlabLease {
    pool: Arc<PoolInner>,
    slabs: Vec<SlabId>,
    segments: Vec<HostSegment>,
    pin_time: Duration,
}

// SAFETY: the lease exclusively owns its slabs, which are process-wide pinned
// host memory with no thread affinity. Shared access only reads the segment
// list; writes to slab memory go through `&mut self` or through callers that
// hold the lease exclusively.
unsafe impl Send for PinnedSlabLease {}
unsafe impl Sync for PinnedSlabLease {}

impl std::fmt::Debug for PinnedSlabLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedSlabLease")
            .field("bytes", &self.bytes())
            .field("segments", &self.segments.len())
            .field("pin_time", &self.pin_time)
            .finish()
    }
}

impl PinnedSlabLease {
    /// Bytes of the leased slabs.
    pub(crate) fn bytes(&self) -> usize {
        self.segments.iter().map(|segment| segment.bytes).sum()
    }

    /// Time the acquire spent pinning new regions; zero when it reused slabs.
    pub(crate) fn pin_time(&self) -> Duration {
        self.pin_time
    }

    /// The leased memory as address-ordered ranges, neighbors merged.
    pub(crate) fn segments(&self) -> &[HostSegment] {
        &self.segments
    }

    /// Never reuse or free these slabs, because a CUDA copy that reads or
    /// writes them could not be proven complete. Their bytes stop counting
    /// against the pool's capacity.
    pub(crate) fn quarantine(&mut self) {
        if self.slabs.is_empty() {
            return;
        }
        let slab_bytes = self.pool.slab_bytes;
        let mut state = self.pool.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for id in self.slabs.drain(..) {
            state.regions[id.region].quarantined = true;
            state.quarantined_bytes += slab_bytes;
            state.leased_bytes -= slab_bytes;
        }
        self.segments.clear();
        // Release the pool lock before notify_all; woken acquirers re-lock it.
        drop(state);
        self.pool.available.notify_all();
    }

    /// Start of a one-slab lease.
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.single_segment().ptr.as_ptr()
    }

    /// Copy `src` into a one-slab lease at byte `offset`.
    ///
    /// Callers must ensure no device copy issued from the slab is still
    /// pending (the lease plus a CUDA event provides that).
    pub(crate) fn write_at(&mut self, offset: usize, src: &[u8]) {
        let segment = self.single_segment();
        assert!(
            offset.checked_add(src.len()).is_some_and(|end| end <= segment.bytes),
            "pinned slab write out of bounds"
        );
        // SAFETY: bounds asserted above; `&mut self` holds the lease
        // exclusively, so no other host access aliases this range.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), segment.ptr.as_ptr().add(offset), src.len());
        }
    }

    fn single_segment(&self) -> HostSegment {
        assert_eq!(self.segments.len(), 1, "byte access needs a lease of one contiguous slab");
        self.segments[0]
    }
}

impl Drop for PinnedSlabLease {
    fn drop(&mut self) {
        if self.slabs.is_empty() {
            return;
        }
        let slab_bytes = self.pool.slab_bytes;
        {
            let mut state = self.pool.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            state.leased_bytes -= self.slabs.len() * slab_bytes;
            state.free.extend(self.slabs.drain(..));
        }
        self.pool.available.notify_all();
    }
}

fn env_usize(name: &str, default: usize, minimum: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .map_or(default, |value| value.max(minimum))
}

/// Process-wide pinned staging pool for uploads: one slab per region, so
/// each slab is pinned only when an upload first needs it.
pub(crate) fn pinned_staging_pool() -> &'static PinnedSlabPool {
    static POOL: OnceLock<PinnedSlabPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let slab_bytes = env_usize("CUDF_HOST_STAGING_SLAB_BYTES", DEFAULT_SLAB_BYTES, MIN_SLAB_BYTES);
        let max_slabs = env_usize("CUDF_HOST_STAGING_SLAB_COUNT", DEFAULT_SLAB_COUNT, MIN_SLAB_COUNT);
        PinnedSlabPool::new(slab_bytes, slab_bytes, slab_bytes.saturating_mul(max_slabs))
            .expect("the upload pool's slab size is at least MIN_SLAB_BYTES and its region is one slab")
    })
}

#[cfg(test)]
mod tests {
    use super::PinnedSlabPool;

    #[test]
    fn quarantined_source_does_not_consume_pool_capacity() {
        let pool = PinnedSlabPool::new(1024, 1024, 2048).unwrap();
        let mut first = pool.acquire().unwrap();
        let second = pool.acquire().unwrap();
        first.quarantine();
        let replacement = pool.acquire().unwrap();
        assert_eq!(pool.usage().pinned_bytes, 3072);
        assert_eq!(pool.usage().quarantined_bytes, 1024);
        drop(replacement);
        drop(second);
        drop(first);
        assert_eq!(pool.usage().leased_bytes, 0);
        assert_eq!(pool.inner.state.lock().unwrap().free.len(), 2);
    }

    #[test]
    fn try_acquire_is_all_or_nothing_and_merges_neighbor_slabs() {
        let pool = PinnedSlabPool::new(1024, 4096, 6 * 1024).unwrap();
        let lease = pool.try_acquire(5).unwrap().expect("five slabs fit in the capacity");
        assert_eq!(pool.usage().pinned_bytes, 6 * 1024, "a 4-slab region and a 2-slab region");
        assert_eq!(lease.segments().len(), 2, "slabs of one region form one segment");
        assert_eq!(lease.bytes(), 5 * 1024);
        assert!(pool.try_acquire(2).unwrap().is_none(), "one free slab cannot cover two");
        assert_eq!(pool.usage().leased_bytes, 5 * 1024, "a refused acquire takes nothing");
        drop(lease);
        assert_eq!(pool.usage().leased_bytes, 0);
        let reused = pool.try_acquire(6).unwrap().expect("every slab is free again");
        assert_eq!(reused.pin_time(), std::time::Duration::ZERO, "reused slabs need no pinning");
        assert_eq!(reused.segments().len(), 2);
    }
}
