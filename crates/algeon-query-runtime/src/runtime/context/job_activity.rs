//! Attempt-scoped record of the lane and source-read jobs that are running.

use std::{
    pin::pin,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use query_planning::error::Result;
use tokio::sync::Notify;

use super::ExecutionCancellation;
use crate::runtime::deadline::block_until;

/// The jobs of one attempt that run beside its coordinator: lane chunk jobs
/// and source reads submitted to the device executor. Within one attempt only
/// a running job can return memory to the attempt's cap, so a bounded retry
/// that hit the cap waits here for one of them to end.
///
/// A waiter waits only while at least one other job is counted running, and a
/// job that waits is not counted until it resumes. Two jobs that fail together
/// therefore do not wait for each other: whichever reaches the record second
/// finds no running peer and retries at once, as does the last running job.
/// While a waiter is blocked, some job is counted and is not blocked here:
/// the count falls only when a job ends, which wakes every waiter, or when
/// another waiter starts, which requires a counted peer besides itself. A
/// counted job does not wait on a waiter. Lane and source-read jobs read no
/// coordinator state, take no second auxiliary permit of their attempt and
/// submit no nested jobs, and a waiter holds no lock while it waits. That job
/// ends, or cancellation or the deadline ends the wait.
///
/// No wakeup is lost. A waiter creates its `Notified` before it reads `ended`
/// under the lock, and an ending job increments `ended` under the lock before
/// it calls `notify_waiters`, which wakes every `Notified` created before the
/// call. The waiter either reads the new count or is woken by that call.
///
/// Each admitted attempt and each standalone query owns its own record, so a
/// waiter never waits for another attempt's jobs.
#[derive(Debug, Default)]
pub(crate) struct AttemptJobActivity {
    counts: Mutex<JobCounts>,
    job_ended: Notify,
}

#[derive(Debug, Default)]
struct JobCounts {
    /// Jobs that hold an [`AttemptJob`] and are not waiting.
    running: usize,
    /// Jobs ended since the record was created.
    ended: u64,
}

/// A point in an attempt's record of ended jobs. A wait given this point
/// returns at once when a job ended after it, so a job that returned memory
/// while the caller ran a step is not missed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptJobsEnded(u64);

/// Counts one lane or source-read job of an attempt as running until it drops.
///
/// Dropping it ends the job, so a job that returns an error, panics or is
/// discarded is no longer waited for.
#[derive(Debug)]
pub struct AttemptJob {
    activity: Arc<AttemptJobActivity>,
}

impl AttemptJobActivity {
    pub(crate) fn new() -> Arc<Self> {
        Arc::default()
    }

    pub(crate) fn begin(self: &Arc<Self>) -> AttemptJob {
        self.counts().running += 1;
        AttemptJob { activity: Arc::clone(self) }
    }

    pub(crate) fn jobs_ended(&self) -> AttemptJobsEnded {
        AttemptJobsEnded(self.counts().ended)
    }

    /// Returns whether a job other than `waiter` ended after `since`, or after
    /// the call began without `since`. Returns `true` at once when one already
    /// ended after `since` and `false` at once when none did and no other job
    /// is running; otherwise blocks until a running job ends. `waiter` is the
    /// caller's own job, if it runs as one, which cannot end while it waits.
    /// Cancellation or the deadline ends the wait with the error
    /// [`ExecutionCancellation::check`] reports.
    pub(crate) fn wait_for_job_end(
        &self,
        waiter: Option<&AttemptJob>,
        since: Option<AttemptJobsEnded>,
        cancellation: &ExecutionCancellation,
        operation: &'static str,
    ) -> Result<bool> {
        debug_assert!(waiter.is_none_or(|job| std::ptr::eq(Arc::as_ptr(&job.activity), self)));
        let own = usize::from(waiter.is_some());
        let seen = {
            let mut counts = self.counts();
            if since.is_some_and(|AttemptJobsEnded(since)| counts.ended != since) {
                return Ok(true);
            }
            if counts.running <= own {
                return Ok(false);
            }
            counts.running -= own;
            counts.ended
        };
        let _resume = waiter.map(|_| ResumeOnDrop(self));
        loop {
            let ended = pin!(self.job_ended.notified());
            if self.counts().ended != seen {
                return Ok(true);
            }
            block_until(
                async {
                    tokio::select! {
                        biased;
                        () = ended => {},
                        () = cancellation.cancel_requested() => {},
                    }
                },
                cancellation.deadline(),
            );
            cancellation.check(operation)?;
        }
    }

    /// Returns whether a job other than `waiter` ended after `since` or is running now, without
    /// waiting. `false` means no job of the attempt has returned memory since that point and none
    /// can.
    pub(crate) fn job_ended_or_running(&self, waiter: Option<&AttemptJob>, since: AttemptJobsEnded) -> bool {
        debug_assert!(waiter.is_none_or(|job| std::ptr::eq(Arc::as_ptr(&job.activity), self)));
        let counts = self.counts();
        counts.ended != since.0 || counts.running > usize::from(waiter.is_some())
    }

    fn counts(&self) -> MutexGuard<'_, JobCounts> {
        // The counts change in single arithmetic steps, so a poisoned guard
        // still holds consistent values.
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Counts a waiting job as running again when its wait ends.
struct ResumeOnDrop<'a>(&'a AttemptJobActivity);

impl Drop for ResumeOnDrop<'_> {
    fn drop(&mut self) {
        self.0.counts().running += 1;
    }
}

impl Drop for AttemptJob {
    fn drop(&mut self) {
        {
            let mut counts = self.activity.counts();
            counts.running -= 1;
            counts.ended += 1;
        }
        self.activity.job_ended.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use query_planning::error::QueryErrorCode;

    use super::*;

    const OPERATION: &str = "query_engine.test.attempt_job_activity";

    /// Bounds a wait that would otherwise hang on a broken wakeup, without
    /// timing anything the test asserts.
    fn guarded() -> ExecutionCancellation {
        ExecutionCancellation::with_deadline(Some(Instant::now() + Duration::from_secs(60)))
    }

    fn running(activity: &AttemptJobActivity) -> usize {
        activity.counts().running
    }

    /// Spins until `count` jobs are counted running. A job waiter stops being
    /// counted once it blocks, so this observes that it is waiting. The bound
    /// only ends a test whose waiter never blocks.
    fn wait_until_running(activity: &AttemptJobActivity, count: usize) {
        let started = Instant::now();
        while running(activity) != count {
            assert!(started.elapsed() < Duration::from_secs(30), "the count never reached {count}");
            thread::yield_now();
        }
    }

    #[test]
    fn a_waiter_without_running_peers_returns_at_once() {
        let activity = AttemptJobActivity::new();
        let other_attempt = AttemptJobActivity::new();
        let _other_job = other_attempt.begin();
        // A wait would end with the cancellation error, so `Ok` shows that none started.
        let cancelled = ExecutionCancellation::new();
        cancelled.cancel();
        let ended = activity.wait_for_job_end(None, None, &cancelled, OPERATION).expect("no job runs in this attempt");
        assert!(!ended);

        let job = activity.begin();
        let ended = activity
            .wait_for_job_end(Some(&job), None, &cancelled, OPERATION)
            .expect("the last running job retries at once");
        assert!(!ended);
        assert_eq!(running(&activity), 1);
    }

    #[test]
    fn a_job_that_ended_after_the_given_point_answers_at_once() {
        let activity = AttemptJobActivity::new();
        let cancelled = ExecutionCancellation::new();
        cancelled.cancel();
        let peer = activity.begin();
        let since = activity.jobs_ended();
        drop(peer);
        // No job runs any more, and a wait would end with the cancellation error.
        let ended = activity.wait_for_job_end(None, Some(since), &cancelled, OPERATION).expect("a job already ended");
        assert!(ended, "the peer ended after `since`");
        let ended = activity
            .wait_for_job_end(None, Some(activity.jobs_ended()), &cancelled, OPERATION)
            .expect("no job runs in this attempt");
        assert!(!ended, "no job ended after the later point");
    }

    #[test]
    fn the_end_of_a_running_peer_wakes_the_waiter() {
        let activity = AttemptJobActivity::new();
        let peer = activity.begin();
        let waiter = activity.begin();
        let waiting = {
            let activity = Arc::clone(&activity);
            thread::spawn(move || {
                let cancellation = guarded();
                let result = activity.wait_for_job_end(Some(&waiter), None, &cancellation, OPERATION);
                (result, waiter)
            })
        };
        wait_until_running(&activity, 1);
        drop(peer);
        let (result, waiter) = waiting.join().unwrap();
        assert!(result.expect("the peer's end wakes the waiter before the deadline"));
        assert_eq!(running(&activity), 1, "the waiter counts as running again");
        drop(waiter);
        assert_eq!(running(&activity), 0);
    }

    #[test]
    fn jobs_failing_together_do_not_wait_for_each_other() {
        let activity = AttemptJobActivity::new();
        let first = activity.begin();
        let second = activity.begin();
        let (resumed, first_resumed) = mpsc::channel();
        let waiting = {
            let activity = Arc::clone(&activity);
            thread::spawn(move || {
                let cancellation = guarded();
                let result = activity.wait_for_job_end(Some(&first), None, &cancellation, OPERATION);
                resumed.send(()).unwrap();
                result
            })
        };
        wait_until_running(&activity, 1);
        // The first job waits on the second, so the second sees no running
        // peer and must not wait for the first.
        let ended = activity
            .wait_for_job_end(Some(&second), None, &guarded(), OPERATION)
            .expect("the second job retries at once");
        assert!(!ended);
        assert!(first_resumed.try_recv().is_err(), "the first job still waits for the second to end");
        drop(second);
        assert!(waiting.join().unwrap().expect("the second job's end wakes the first"));
    }

    #[test]
    fn cancellation_and_the_deadline_end_the_wait() {
        let activity = AttemptJobActivity::new();
        let _peer = activity.begin();
        let waiter = activity.begin();
        let cancellation = ExecutionCancellation::new();
        let waiting = {
            let activity = Arc::clone(&activity);
            let cancellation = cancellation.clone();
            thread::spawn(move || {
                activity.wait_for_job_end(Some(&waiter), None, &cancellation, OPERATION).map(|_| waiter)
            })
        };
        wait_until_running(&activity, 1);
        cancellation.cancel();
        let error = waiting.join().unwrap().expect_err("cancellation ends the wait");
        assert_eq!(error.code(), QueryErrorCode::Cancelled);
        assert_eq!(error.operation(), OPERATION);
        assert_eq!(error.fact_value("reason"), None);
        assert_eq!(running(&activity), 1, "the waiter's job ended with its thread");

        let job = activity.begin();
        let expired = ExecutionCancellation::with_deadline(Some(Instant::now()));
        let error =
            activity.wait_for_job_end(Some(&job), None, &expired, OPERATION).expect_err("the deadline has passed");
        assert_eq!(error.code(), QueryErrorCode::Cancelled);
        assert_eq!(error.fact_value("reason"), Some("deadline_expired"));
        assert_eq!(running(&activity), 2, "a job whose wait failed counts as running again");
    }

    #[test]
    fn a_panicking_job_releases_its_count_and_wakes_the_waiter() {
        let activity = AttemptJobActivity::new();
        let waiter = activity.begin();
        let (started, peer_started) = mpsc::channel();
        let (panic_now, peer_may_panic) = mpsc::channel::<()>();
        let peer = {
            let activity = Arc::clone(&activity);
            thread::spawn(move || {
                catch_unwind(AssertUnwindSafe(|| {
                    let _job = activity.begin();
                    started.send(()).unwrap();
                    peer_may_panic.recv().unwrap();
                    panic!("lane job panics while counted");
                }))
            })
        };
        peer_started.recv().unwrap();
        let waiting = {
            let activity = Arc::clone(&activity);
            thread::spawn(move || {
                let cancellation = guarded();
                let result = activity.wait_for_job_end(Some(&waiter), None, &cancellation, OPERATION);
                (result, waiter)
            })
        };
        wait_until_running(&activity, 1);
        panic_now.send(()).unwrap();
        assert!(peer.join().unwrap().is_err());
        let (result, waiter) = waiting.join().unwrap();
        assert!(result.expect("the panicking job's end wakes the waiter"));
        drop(waiter);
        assert_eq!(running(&activity), 0);
    }
}
