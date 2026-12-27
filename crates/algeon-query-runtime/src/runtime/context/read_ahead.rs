//! Source reads an attempt started ahead of their consumer.
//!
//! The attempt keeps a weak reference to each one so that a query-cap retry
//! anywhere in the attempt can release them first: a retry then runs with the
//! memory it would have had with no read ahead. Design owner:
//! `website/docs/design/data-path.mdx`.

use std::{
    fmt,
    sync::{Mutex, PoisonError, Weak},
};

/// One optional read an attempt started ahead of its consumer.
pub trait ReadAheadRelease: Send + Sync {
    /// Joins and discards the read if it is still outstanding, and keeps its
    /// owner from starting another until the owner's consumer has made
    /// progress. Returns whether a pending read was released. A call that
    /// finds none returns `false`.
    fn release(&self) -> bool;
}

/// The attempt's registered reads. An entry stays for the life of its owner,
/// which may start reads again after a release. Entries are weak, so an owner
/// that drops its read ahead leaves only a dead entry behind, pruned on the
/// next registration or release.
#[derive(Default)]
pub(in crate::runtime) struct ReadAheadRegistry {
    entries: Mutex<Vec<Weak<dyn ReadAheadRelease>>>,
}

impl fmt::Debug for ReadAheadRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner).len();
        formatter.debug_struct("ReadAheadRegistry").field("entries", &entries).finish()
    }
}

impl ReadAheadRegistry {
    pub(super) fn register(&self, entry: Weak<dyn ReadAheadRelease>) {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.retain(|entry| entry.strong_count() > 0);
        entries.push(entry);
    }

    /// Releases every live entry and returns whether any entry released an
    /// active read. The entries are copied out of the lock first, because a
    /// release joins a worker and records observations.
    pub(super) fn release_all(&self) -> bool {
        let live = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            entries.retain(|entry| entry.strong_count() > 0);
            entries.clone()
        };
        let mut released_any = false;
        for entry in live {
            if let Some(entry) = entry.upgrade() {
                released_any |= entry.release();
            }
        }
        released_any
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    /// An owner with one pending read, which each release takes.
    struct CountingRelease(AtomicUsize);

    impl ReadAheadRelease for CountingRelease {
        fn release(&self) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed) == 0
        }
    }

    #[test]
    fn release_reaches_live_entries_every_time_and_skips_dropped_ones() {
        let registry = ReadAheadRegistry::default();
        let live = Arc::new(CountingRelease(AtomicUsize::new(0)));
        let dropped = Arc::new(CountingRelease(AtomicUsize::new(0)));
        registry.register(Arc::downgrade(&live) as Weak<dyn ReadAheadRelease>);
        registry.register(Arc::downgrade(&dropped) as Weak<dyn ReadAheadRelease>);
        let dropped_weak = Arc::downgrade(&dropped);
        drop(dropped);

        assert!(registry.release_all());
        assert!(!registry.release_all());

        assert_eq!(live.0.load(Ordering::Relaxed), 2, "an owner that may read again stays registered");
        assert!(dropped_weak.upgrade().is_none());
    }
}
