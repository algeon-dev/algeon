//! Who may submit to a stream.
//!
//! One host thread at a time submits work to a stream. While a stream is
//! leased, that thread is the lessee's, by the lessee's own discipline, and
//! the state here only records that the lease exists. A caller outside the
//! lessee's threads, such as the reader of a result on the result's stream,
//! enters during the lease as a guest, one guest at a time: the lessee hands
//! a result out after its own last submission. After the lease a caller
//! takes the right for each submission.
//!
//! A release never waits. When another caller is inside the stream, the
//! release is left for that caller, which runs it as it leaves. Nothing is
//! left for the lease itself: what a release frees can hold resources the
//! end of the lease waits for.
//!
//! A release that panics still gives its entry back. The stream would
//! otherwise stay entered, and every later lease and caller would wait for
//! good.

use std::{
    mem,
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
};

type DeferredRelease = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(crate) struct SubmitRight {
    state: Mutex<SubmitState>,
    changed: Condvar,
}

#[derive(Default)]
struct SubmitState {
    /// A lease owns the stream.
    leased: bool,
    /// A guest of the lease is submitting.
    guest: bool,
    /// A caller outside a lease owns the stream.
    held: bool,
    /// Releases that the guest or holder inside the stream runs as it leaves.
    deferred: Vec<DeferredRelease>,
    /// Owners that keep freeing on the stream after its lease.
    retained: usize,
}

/// How a caller entered a submission.
#[derive(Clone, Copy)]
pub(crate) enum Submitter {
    /// During a lease, as its guest.
    Guest,
    /// Outside a lease, holding the right.
    Holder,
}

/// An entry that leaves when it drops, which includes the unwind of a
/// release that panicked.
struct Entered<'a> {
    right: &'a SubmitRight,
    submitter: Submitter,
}

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        self.right.leave(self.submitter);
    }
}

impl SubmitState {
    /// Enters as the lease's guest or as the holder, if nobody is inside.
    fn try_enter(&mut self) -> Option<Submitter> {
        if self.leased && !self.guest {
            self.guest = true;
            return Some(Submitter::Guest);
        }
        if !self.leased && !self.held {
            self.held = true;
            return Some(Submitter::Holder);
        }
        None
    }
}

impl SubmitRight {
    fn lock(&self) -> MutexGuard<'_, SubmitState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, state: MutexGuard<'a, SubmitState>) -> MutexGuard<'a, SubmitState> {
        self.changed.wait(state).unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts a lease once no other lease and no holder owns the stream.
    pub(crate) fn begin_lease(&self) {
        let mut state = self.lock();
        while state.leased || state.held {
            state = self.wait(state);
        }
        state.leased = true;
    }

    /// Ends the lease after its last guest has left.
    pub(crate) fn end_lease(&self) {
        let mut state = self.lock();
        while state.guest {
            state = self.wait(state);
        }
        state.leased = false;
        // Released before the wake-up so a waiter can take the lock at once.
        drop(state);
        self.changed.notify_all();
    }

    /// Enters one submission: as the lease's guest while a lease exists,
    /// otherwise by taking the right.
    pub(crate) fn enter(&self) -> Submitter {
        let mut state = self.lock();
        loop {
            if let Some(submitter) = state.try_enter() {
                return submitter;
            }
            state = self.wait(state);
        }
    }

    /// Leaves a submission after running the releases that arrived during
    /// it. A release that arrives while others run is picked up by this
    /// call, so none is left behind.
    pub(crate) fn leave(&self, submitter: Submitter) {
        let mut state = self.lock();
        if state.deferred.is_empty() {
            match submitter {
                Submitter::Guest => state.guest = false,
                Submitter::Holder => state.held = false,
            }
            // Released before the wake-up so a waiter can take the lock at once.
            drop(state);
            self.changed.notify_all();
            return;
        }
        let deferred = mem::take(&mut state.deferred);
        // A release can reach this stream's state again, so it runs unlocked.
        drop(state);
        // Leaves again after this batch, for the releases that arrived
        // meanwhile. It does so as well when a release panics. The releases
        // behind that one are then dropped without being called, which frees
        // what they own while this caller is still inside.
        let _entered = Entered { right: self, submitter };
        deferred.into_iter().for_each(|release| release());
    }

    /// Runs `release` now as one submission, or leaves it for the caller
    /// that is inside the stream to run as it leaves.
    pub(crate) fn release(&self, release: DeferredRelease) {
        let mut state = self.lock();
        let Some(submitter) = state.try_enter() else {
            state.deferred.push(release);
            return;
        };
        // A release can reach this stream's state again, so it runs unlocked.
        drop(state);
        let _entered = Entered { right: self, submitter };
        release();
    }

    pub(crate) fn retain(&self) {
        self.lock().retained += 1;
    }

    pub(crate) fn unretain(&self) {
        let mut state = self.lock();
        state.retained = state.retained.saturating_sub(1);
    }

    pub(crate) fn is_retained(&self) -> bool {
        self.lock().retained > 0
    }
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
    };

    use super::{SubmitRight, Submitter};

    fn flag_release(flag: &Arc<AtomicBool>) -> Box<dyn FnOnce() + Send> {
        let flag = Arc::clone(flag);
        Box::new(move || flag.store(true, Ordering::SeqCst))
    }

    #[test]
    fn a_release_during_a_lease_runs_as_its_guest_and_waits_for_no_lease_end() {
        let right = SubmitRight::default();
        let released = Arc::new(AtomicBool::new(false));

        right.begin_lease();
        right.release(flag_release(&released));
        assert!(released.load(Ordering::SeqCst), "what a release frees can hold what the lease end waits for");

        let released = Arc::new(AtomicBool::new(false));
        let guest = right.enter();
        assert!(matches!(guest, Submitter::Guest));
        right.release(flag_release(&released));
        assert!(!released.load(Ordering::SeqCst), "one caller at a time is inside the stream");
        right.leave(guest);
        assert!(released.load(Ordering::SeqCst));
        right.end_lease();
    }

    #[test]
    fn a_release_that_arrives_while_a_holder_submits_runs_when_the_holder_leaves() {
        let right = SubmitRight::default();
        let released = Arc::new(AtomicBool::new(false));

        let holder = right.enter();
        assert!(matches!(holder, Submitter::Holder));
        right.release(flag_release(&released));
        assert!(!released.load(Ordering::SeqCst));
        right.leave(holder);
        assert!(released.load(Ordering::SeqCst));
    }

    /// Sets its flag when it is dropped, like an owner that frees on drop.
    struct Owned(Arc<AtomicBool>);

    impl Drop for Owned {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn a_release_that_panics_gives_its_entry_back() {
        let right = SubmitRight::default();
        let failing = || -> Box<dyn FnOnce() + Send> { Box::new(|| panic!("the release failed")) };

        // Run at once, as the holder.
        assert!(catch_unwind(AssertUnwindSafe(|| right.release(failing()))).is_err());
        assert!(!right.lock().held, "the next caller can enter");

        // Left for the guest of a lease, ahead of another release.
        right.begin_lease();
        let guest = right.enter();
        let freed = Arc::new(AtomicBool::new(false));
        right.release(failing());
        right.release({
            let owned = Owned(Arc::clone(&freed));
            Box::new(move || drop(owned))
        });
        assert!(catch_unwind(AssertUnwindSafe(|| right.leave(guest))).is_err());
        assert!(!right.lock().guest, "the lease can end");
        assert!(right.lock().deferred.is_empty());
        assert!(freed.load(Ordering::SeqCst), "the release behind the failed one still freed what it owned");
        right.end_lease();
    }

    #[test]
    fn a_lease_ends_only_after_its_guest_has_left() {
        let right = Arc::new(SubmitRight::default());
        right.begin_lease();
        let guest = right.enter();
        assert!(matches!(guest, Submitter::Guest));

        let (ended, end) = mpsc::channel();
        let ending = {
            let right = Arc::clone(&right);
            thread::spawn(move || {
                right.end_lease();
                ended.send(()).unwrap();
            })
        };
        // The lease cannot have ended: its guest is still inside.
        assert!(end.try_recv().is_err());
        assert!(right.lock().leased);
        right.leave(guest);
        end.recv().unwrap();
        ending.join().unwrap();
        assert!(matches!(right.enter(), Submitter::Holder));
    }

    #[test]
    fn the_next_lease_waits_for_a_holder() {
        let right = Arc::new(SubmitRight::default());
        let holder = right.enter();

        let (leased, lease) = mpsc::channel();
        let leasing = {
            let right = Arc::clone(&right);
            thread::spawn(move || {
                right.begin_lease();
                leased.send(()).unwrap();
            })
        };
        assert!(lease.try_recv().is_err());
        assert!(!right.lock().leased);
        right.leave(holder);
        lease.recv().unwrap();
        leasing.join().unwrap();
    }
}
