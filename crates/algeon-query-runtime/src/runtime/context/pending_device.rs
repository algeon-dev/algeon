//! Device bytes that work of an attempt has decided to allocate and has not allocated yet.
//!
//! Work that sizes itself to the attempt's free device bytes reads the allocator's usage, which
//! does not show state another operator is about to build, such as the hash tables a join keeps
//! from its first probe piece on. That operator announces the bytes here until they are allocated
//! or given up. The total only informs sizing: nothing is reserved, and the query domain's
//! allocator still enforces the grant. Design owner:
//! `website/docs/design/memory-and-query-lifetime.mdx`.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// The attempt's announced bytes.
#[derive(Debug, Default)]
pub(in crate::runtime) struct PendingDeviceBytes(Arc<AtomicU64>);

impl PendingDeviceBytes {
    pub(super) fn announce(&self, bytes: u64) -> PendingDeviceAllocation {
        self.0.fetch_add(bytes, Ordering::Relaxed);
        PendingDeviceAllocation { total: Arc::clone(&self.0), bytes }
    }

    pub(super) fn total(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Bytes announced with `ExecutionContext::announce_pending_device_bytes`. Dropping it withdraws
/// them, which the announcer does once the bytes are allocated or will not be.
#[derive(Debug)]
pub struct PendingDeviceAllocation {
    total: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for PendingDeviceAllocation {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn announced_bytes_count_until_their_announcement_drops() {
        let pending = PendingDeviceBytes::default();
        let tables = pending.announce(300);
        let sort = pending.announce(50);
        assert_eq!(pending.total(), 350);
        drop(tables);
        assert_eq!(pending.total(), 50);
        drop(sort);
        assert_eq!(pending.total(), 0);
    }
}
