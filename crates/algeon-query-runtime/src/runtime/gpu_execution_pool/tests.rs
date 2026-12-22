use std::{
    sync::{
        Arc, Barrier, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    task::{Context, Poll},
    thread,
    time::{Duration, Instant},
};

use futures::task::{ArcWake, waker_ref};
use query_planning::error::{QueryErrorKind, QueryErrorStatus};
use tokio::{
    sync::{Semaphore, oneshot},
    task::yield_now,
};

use super::*;
use crate::{
    observability::{
        RuntimeObservationConfig, RuntimeObservationHandle, RuntimeObservationOwner, RuntimeObservationPayload,
        RuntimeTopologyRecord, assert_live_topology_references_resolve,
    },
    runtime::{
        context::{QueryResourceEpoch, QueryServiceEpoch, QueryServiceResourceEpoch},
        gpu_execution_pool::supervisor::{SUPERVISOR_JOINED, SUPERVISOR_NOT_JOINED},
    },
};

#[derive(Default)]
struct BlockingGate {
    released: Mutex<bool>,
    wake: Condvar,
}

impl BlockingGate {
    fn wait(&self) {
        let mut released = self.released.lock().unwrap();
        while !*released {
            released = self.wake.wait(released).unwrap();
        }
    }

    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.wake.notify_all();
    }
}

struct DropProbe(Arc<AtomicBool>);

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct WakeFlag(AtomicBool);

impl ArcWake for WakeFlag {
    fn wake_by_ref(flag: &Arc<Self>) {
        flag.0.store(true, Ordering::Release);
    }
}

async fn wait_until(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !predicate() {
        assert!(Instant::now() < deadline, "condition was not satisfied before the test deadline");
        yield_now().await;
    }
}

fn observed_job_states(owner: &RuntimeObservationOwner) -> Vec<GpuJobLifecycleState> {
    owner
        .live_snapshot()
        .expect("observation remains live")
        .events()
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeObservationPayload::GpuJob(observation) => Some(observation.lifecycle.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn process_exit_joins_an_orphaned_gpu_execution_supervisor() {
    let pool = GpuExecutionPool::new(usize::MAX - 4, 2).unwrap();
    let supervisor = Arc::clone(&pool.inner.supervisor);

    drop(pool);
    supervisor.join_for_process_exit();

    assert_eq!(supervisor.join_disposition.load(Ordering::Acquire), SUPERVISOR_JOINED);
}

#[tokio::test(flavor = "current_thread")]
async fn observed_job_defines_worker_and_records_host_lifecycle() {
    let pool = GpuExecutionPool::new(0, 2).unwrap();
    let owner = RuntimeObservationOwner::new("gpu-job-success", None, RuntimeObservationConfig::bounded(32, 32 * 1024));

    let value = pool.run_observed(GpuExecutionJobKind::QueryExecution, owner.handle(), async { 7_u8 }).await.unwrap();

    assert_eq!(value, 7);
    assert_eq!(
        observed_job_states(&owner),
        vec![GpuJobLifecycleState::Enqueued, GpuJobLifecycleState::Started, GpuJobLifecycleState::Finished]
    );
    let snapshot = owner.live_snapshot().unwrap();
    assert_live_topology_references_resolve(&snapshot);
    assert_eq!(snapshot.topology().filter(|row| matches!(row, RuntimeTopologyRecord::JobDefinition(_))).count(), 1);
    assert_eq!(snapshot.topology().filter(|row| matches!(row, RuntimeTopologyRecord::WorkerDefinition(_))).count(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn execution_context_setup_uses_execution_capacity_without_changing_its_observation_kind() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(usize::MAX - 8, 3, 1, 1, GpuExecutionQueryTracker::new())
        .unwrap();
    let release = Arc::new(Semaphore::new(0));
    let task_release = Arc::clone(&release);
    let (started_sender, started_receiver) = oneshot::channel();
    let first = {
        let pool = pool.clone();
        tokio::spawn(async move {
            pool.run_observed_scoped_in_class(
                GpuExecutionJobKind::ContextSetup,
                GpuExecutionJobClass::Execution,
                RuntimeObservationHandle::disabled(),
                move |_scope| async move {
                    let _ = started_sender.send(());
                    let _permit = task_release.acquire_owned().await.expect("test release semaphore remains open");
                },
            )
            .await
        })
    };
    started_receiver.await.expect("first execution context setup starts");

    let saturated = pool
        .clone()
        .run_observed_scoped_in_class(
            GpuExecutionJobKind::ContextSetup,
            GpuExecutionJobClass::Execution,
            RuntimeObservationHandle::disabled(),
            |_scope| async {},
        )
        .await
        .expect_err("second execution setup must respect execution capacity");
    assert_eq!(saturated.code(), QueryErrorCode::ServiceOverloaded);
    assert_eq!(saturated.fact_value("job_kind"), Some("context_setup"));
    assert_eq!(saturated.fact_value("job_class"), Some("auxiliary"));

    pool.run_observed_scoped_in_class(
        GpuExecutionJobKind::ContextSetup,
        GpuExecutionJobClass::Lifecycle,
        RuntimeObservationHandle::disabled(),
        |_scope| async {},
    )
    .await
    .expect("lifecycle setup stays admissible while execution capacity is full");

    release.add_permits(1);
    first.await.expect("execution setup task must not panic").expect("execution setup completes after release");
}

#[tokio::test(flavor = "current_thread")]
async fn opaque_executor_lease_forwards_only_awaited_execution() {
    let pool = GpuExecutionPool::new(18, 2).unwrap();
    let lease = GpuExecutorLease::from_pool(pool);
    assert_eq!(lease.run(GpuExecutionJobKind::QueryExecution, async { 7_u8 }).await.unwrap(), 7);

    let owner =
        RuntimeObservationOwner::new("gpu-executor-lease", None, RuntimeObservationConfig::bounded(32, 32 * 1024));
    let scope_has_worker = lease
        .run_observed_scoped(GpuExecutionJobKind::QueryExecution, owner.handle(), |scope| async move {
            scope.gpu_job_id.is_some() && scope.gpu_worker_id.is_some()
        })
        .await
        .unwrap();
    assert!(scope_has_worker);
}

#[tokio::test(flavor = "current_thread")]
async fn observed_job_abort_records_one_cancel_terminal() {
    let pool = GpuExecutionPool::new(0, 2).unwrap();
    let owner = RuntimeObservationOwner::new("gpu-job-cancel", None, RuntimeObservationConfig::bounded(32, 32 * 1024));
    let task = {
        let pool = pool.clone();
        let observation = owner.handle();
        tokio::spawn(async move {
            pool.run_observed(GpuExecutionJobKind::QueryExecution, observation, std::future::pending::<()>()).await
        })
    };
    wait_until(|| pool.snapshot().active_jobs == 1).await;

    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    wait_until(|| pool.snapshot().active_jobs == 0).await;

    let states = observed_job_states(&owner);
    assert_eq!(
        states,
        vec![
            GpuJobLifecycleState::Enqueued,
            GpuJobLifecycleState::Started,
            GpuJobLifecycleState::CancellationRequested,
            GpuJobLifecycleState::Cancelled,
        ]
    );
    assert_eq!(
        states
            .iter()
            .filter(|state| matches!(state, GpuJobLifecycleState::Cancelled | GpuJobLifecycleState::Dropped))
            .count(),
        1
    );
}

#[test]
fn dropping_woken_outer_after_child_finished_emits_no_post_terminal_cancel() {
    let pool = GpuExecutionPool::new(0, 2).unwrap();
    let owner = RuntimeObservationOwner::new(
        "gpu-job-finished-before-outer-drop",
        None,
        RuntimeObservationConfig::bounded(32, 32 * 1024),
    );
    let gate = Arc::new(BlockingGate::default());
    let child_gate = Arc::clone(&gate);
    let (started_sender, started_receiver) = mpsc::sync_channel(0);
    let mut outer = Box::pin(pool.run_observed(GpuExecutionJobKind::QueryExecution, owner.handle(), async move {
        started_sender.send(()).unwrap();
        child_gate.wait();
        7_u8
    }));
    let wake_flag = Arc::new(WakeFlag(AtomicBool::new(false)));
    let waker = waker_ref(&wake_flag);
    let mut context = Context::from_waker(&waker);

    assert!(matches!(outer.as_mut().poll(&mut context), Poll::Pending));
    started_receiver.recv().unwrap();
    wake_flag.0.store(false, Ordering::Release);
    gate.release();

    let deadline = Instant::now() + Duration::from_secs(5);
    while !wake_flag.0.load(Ordering::Acquire)
        || !observed_job_states(&owner).iter().any(|state| matches!(state, GpuJobLifecycleState::Finished))
    {
        assert!(Instant::now() < deadline, "child did not finish and wake the outer future");
        thread::yield_now();
    }
    drop(outer);

    assert_eq!(
        observed_job_states(&owner),
        vec![GpuJobLifecycleState::Enqueued, GpuJobLifecycleState::Started, GpuJobLifecycleState::Finished]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_polled_reentrant_job_records_one_observed_cancellation() {
    let pool = GpuExecutionPool::new(0, 2).unwrap();
    let owner =
        RuntimeObservationOwner::new("gpu-inline-cancel", None, RuntimeObservationConfig::bounded(64, 64 * 1024));
    let (started_tx, started_rx) = oneshot::channel();
    let task = {
        let outer_pool = pool.clone();
        let nested_pool = pool.clone();
        let outer_observation = owner.handle();
        let nested_observation = owner.handle();
        tokio::spawn(async move {
            outer_pool
                .run_observed(GpuExecutionJobKind::QueryExecution, outer_observation, async move {
                    nested_pool
                        .run_observed(GpuExecutionJobKind::AttemptWork, nested_observation, async move {
                            let _ = started_tx.send(());
                            std::future::pending::<()>().await;
                        })
                        .await
                })
                .await
        })
    };
    started_rx.await.unwrap();

    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    wait_until(|| pool.snapshot().active_jobs == 0).await;

    let states = owner
        .live_snapshot()
        .unwrap()
        .events()
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeObservationPayload::GpuJob(observation)
                if observation.job_kind == GpuExecutionJobKind::AttemptWork.as_str() =>
            {
                Some(observation.lifecycle.clone())
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        states,
        vec![
            GpuJobLifecycleState::Enqueued,
            GpuJobLifecycleState::Started,
            GpuJobLifecycleState::CancellationRequested,
            GpuJobLifecycleState::Cancelled,
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn panicking_reentrant_job_records_exactly_one_panic_terminal() {
    let pool = GpuExecutionPool::new(0, 2).unwrap();
    let owner =
        RuntimeObservationOwner::new("gpu-inline-panic", None, RuntimeObservationConfig::bounded(64, 64 * 1024));
    let nested_pool = pool.clone();
    let nested_observation = owner.handle();
    let nested = pool
        .run(GpuExecutionJobKind::QueryExecution, async move {
            nested_pool
                .run_observed(GpuExecutionJobKind::AttemptWork, nested_observation, async move {
                    panic!("inline job panic")
                })
                .await
        })
        .await
        .unwrap();
    assert_eq!(nested.unwrap_err().code(), QueryErrorCode::Internal);

    let terminals = owner
        .live_snapshot()
        .unwrap()
        .events()
        .iter()
        .filter(|event| {
            matches!(
                &event.payload,
                RuntimeObservationPayload::GpuJob(observation)
                    if observation.job_kind == GpuExecutionJobKind::AttemptWork.as_str()
                        && observation.lifecycle == GpuJobLifecycleState::Panicked
            )
        })
        .count();
    assert_eq!(terminals, 1);
}

#[test]
fn a_pool_without_a_worker_outside_the_lifecycle_reserve_is_structured() {
    let error = GpuExecutionPool::new(7, RESERVED_LIFECYCLE_WORKERS).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
    assert_eq!(error.fact_value("device_ordinal"), Some("7"));
    assert_eq!(error.fact_value("worker_count"), Some("1"));
    assert_eq!(error.fact_value("reserved_lifecycle_workers"), Some("1"));
    assert_eq!(error.fact_value("reason"), Some("below_lifecycle_reserve"));
}

#[tokio::test(flavor = "current_thread")]
async fn fixed_width_tracks_peaks_without_starving_serving_runtime() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 3, 2, 4, GpuExecutionQueryTracker::new()).unwrap();
    let gate = Arc::new(BlockingGate::default());
    let heartbeat = Arc::new(AtomicUsize::new(0));
    let stop_heartbeat = Arc::new(AtomicBool::new(false));

    let heartbeat_task = {
        let heartbeat = Arc::clone(&heartbeat);
        let stop_heartbeat = Arc::clone(&stop_heartbeat);
        tokio::spawn(async move {
            while !stop_heartbeat.load(Ordering::Acquire) {
                heartbeat.fetch_add(1, Ordering::Relaxed);
                yield_now().await;
            }
        })
    };

    let mut jobs = Vec::new();
    for value in 0..4 {
        let pool = pool.clone();
        let gate = Arc::clone(&gate);
        jobs.push(tokio::spawn(async move {
            pool.run(GpuExecutionJobKind::AttemptWork, async move {
                gate.wait();
                value
            })
            .await
        }));
    }

    wait_until(|| pool.snapshot().aux_jobs_available == 0).await;

    let saturated = pool
        .run(GpuExecutionJobKind::AttemptWork, async {})
        .await
        .expect_err("the fifth awaited job must not join an unbounded class waiter queue");
    assert_eq!(saturated.fact_value("reason"), Some("gpu_execution_pool_class_saturated"));

    wait_until(|| {
        let snapshot = pool.snapshot();
        snapshot.active_jobs == 2 && snapshot.queued_jobs == 2
    })
    .await;
    assert!(heartbeat.load(Ordering::Relaxed) > 0);
    let snapshot = pool.snapshot();
    assert_eq!(snapshot.peak_active_jobs, 2);
    assert_eq!(
        snapshot.active_query_jobs, 0,
        "the query counter counts root query jobs, never the auxiliary work they issue"
    );

    gate.release();
    for job in jobs {
        job.await.unwrap().unwrap();
    }
    stop_heartbeat.store(true, Ordering::Release);
    heartbeat_task.await.unwrap();

    let complete = pool.snapshot();
    assert_eq!(complete.active_jobs, 0);
    assert_eq!(complete.queued_jobs, 0);
    assert_eq!(complete.peak_active_jobs, 2);
    assert!(complete.peak_queued_jobs >= 2);
    assert_eq!(complete.peak_active_query_jobs, 0);
    assert_eq!(pool.query_tracker().snapshot().peak_active_query_jobs, 0);
}

/// The device query counter tracks root query jobs only: the auxiliary work a
/// root job issues underneath itself must not inflate the service's view of
/// how many queries are executing.
#[tokio::test(flavor = "current_thread")]
async fn query_counters_track_root_query_jobs_and_not_the_auxiliary_work_they_issue() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 3, 2, 4, GpuExecutionQueryTracker::new()).unwrap();
    let nested_pool = pool.clone();
    let observed = pool
        .run(GpuExecutionJobKind::QueryExecution, async move {
            let inside_root = pool_query_counts(&nested_pool);
            let inside_auxiliary = nested_pool
                .run(GpuExecutionJobKind::AttemptWork, {
                    let nested_pool = nested_pool.clone();
                    async move { pool_query_counts(&nested_pool) }
                })
                .await
                .expect("auxiliary work runs under the root job");
            (inside_root, inside_auxiliary)
        })
        .await
        .expect("root query job runs");

    assert_eq!(observed.0, (1, 1), "the root query job is counted once while it runs");
    assert_eq!(observed.1, (1, 1), "auxiliary work under it adds nothing to the query counters");
    let complete = pool.snapshot();
    assert_eq!(complete.active_query_jobs, 0);
    assert_eq!(complete.peak_active_query_jobs, 1);
    assert_eq!(pool.query_tracker().snapshot().peak_active_query_jobs, 1);
}

fn pool_query_counts(pool: &GpuExecutionPool) -> (usize, usize) {
    let snapshot = pool.snapshot();
    (snapshot.active_query_jobs, pool.query_tracker().snapshot().active_query_jobs)
}

fn wait_until_sync(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !predicate() {
        assert!(Instant::now() < deadline, "condition was not satisfied before the test deadline");
        thread::yield_now();
    }
}

#[test]
fn blocking_submit_saturates_fast_with_typed_error_on_min_pool() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 2, 1, 1, GpuExecutionQueryTracker::new()).unwrap();
    let gate = Arc::new(BlockingGate::default());
    let first = pool
        .submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), {
            let gate = Arc::clone(&gate);
            move || {
                gate.wait();
                7_u8
            }
        })
        .expect("first blocking worker is admitted");
    assert_eq!(pool.snapshot().aux_jobs_available, 0, "the running worker holds the only execution slot");

    let saturated = pool
        .submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), || 9_u8)
        .expect_err("saturation must fail fast, never queue an unbounded waiter");
    assert_eq!(saturated.code(), QueryErrorCode::ServiceOverloaded);
    assert_eq!(saturated.fact_value("reason"), Some("gpu_execution_pool_class_saturated"));

    gate.release();
    assert_eq!(first.join().expect("blocking worker completes"), 7_u8);
    let drained = pool.snapshot();
    assert_eq!(drained.aux_jobs_available, 1, "a resolved join implies the slot is reusable");
    assert_eq!(drained.active_jobs, 0);
}

/// A resolved join implies the worker's class slot is already reusable: the
/// worker releases its class permit and job counters before it delivers the
/// completion, so a caller that joins and immediately resubmits is admitted
/// and does not fail on a slot the finished worker still holds.
#[test]
fn blocking_join_resolves_only_after_the_class_slot_is_released() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 2, 1, 1, GpuExecutionQueryTracker::new()).unwrap();
    let gate = Arc::new(BlockingGate::default());
    let worker = pool
        .submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), {
            let gate = Arc::clone(&gate);
            move || {
                gate.wait();
                7_u8
            }
        })
        .expect("blocking worker is admitted");
    wait_until_sync(|| pool.snapshot().active_jobs == 1);
    gate.release();

    assert_eq!(worker.join().expect("a started worker is drained and hands back its value"), 7_u8);
    assert_eq!(pool.snapshot().active_jobs, 0, "the joined worker no longer counts as active");
    pool.submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), || 9_u8)
        .expect("the only class slot is reusable the moment the previous join resolves")
        .join()
        .expect("the resubmitted worker completes");
}

#[test]
fn blocking_completion_notifies_in_finish_order_after_releasing_capacity() {
    let pool =
        GpuExecutionPool::new_with_tracker_and_classes(usize::MAX - 12, 3, 1, 2, GpuExecutionQueryTracker::new())
            .unwrap();
    let gate = Arc::new(BlockingGate::default());
    let (entered_sender, entered_receiver) = mpsc::channel();
    let (completed_sender, completed_receiver) = mpsc::channel();
    let first_gate = Arc::clone(&gate);
    let first_completion = completed_sender.clone();
    let first = pool
        .submit_blocking_with_completion(
            GpuExecutionJobKind::AttemptWork,
            RuntimeObservationHandle::disabled(),
            move || {
                entered_sender.send(()).unwrap();
                first_gate.wait();
                1_u8
            },
            move || {
                first_completion.send(1_u8).unwrap();
            },
        )
        .unwrap();
    entered_receiver.recv_timeout(Duration::from_secs(5)).unwrap();

    let second_completion = completed_sender.clone();
    let second = pool
        .submit_blocking_with_completion(
            GpuExecutionJobKind::AttemptWork,
            RuntimeObservationHandle::disabled(),
            || 2_u8,
            move || {
                second_completion.send(2_u8).unwrap();
            },
        )
        .unwrap();
    assert_eq!(completed_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
    assert_eq!(pool.snapshot().aux_jobs_available, 1);
    assert_eq!(second.join().unwrap(), 2);

    gate.release();
    assert_eq!(completed_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
    assert_eq!(pool.snapshot().aux_jobs_available, 2);
    assert_eq!(first.join().unwrap(), 1);

    let panic_completion = completed_sender;
    let panicked = pool
        .submit_blocking_with_completion(
            GpuExecutionJobKind::AttemptWork,
            RuntimeObservationHandle::disabled(),
            || -> u8 { panic!("worker panic") },
            move || {
                panic_completion.send(3_u8).unwrap();
            },
        )
        .unwrap();
    assert_eq!(completed_receiver.recv_timeout(Duration::from_secs(5)).unwrap(), 3);
    assert_eq!(pool.snapshot().aux_jobs_available, 2);
    assert!(panicked.join().is_err());
}

/// `submit_blocking` must hold the pool's resource epoch clone inside the
/// worker closure as well as across submission. The closure runs on a
/// `spawn_blocking` thread outside the async paths that already move their
/// epoch clone into the task. If the epoch clone were dropped at submission
/// time, the epoch would go idle and a concurrent close could complete while
/// the worker is still parked.
#[test]
fn blocking_worker_holds_the_resource_epoch_until_the_job_finishes() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 2, 1, 1, GpuExecutionQueryTracker::new()).unwrap();
    let service_epoch = QueryServiceEpoch::new(None);
    let query_epoch = QueryResourceEpoch::new(None);
    let anchor =
        query_epoch.acquire(Arc::new(()), "test.gpu_execution_pool.resource_epoch").expect("query anchor acquires");
    let resource_epoch =
        QueryServiceResourceEpoch::acquire(&service_epoch, Some(&anchor), "test.gpu_execution_pool.resource_epoch")
            .expect("resource epoch acquires");
    let pool = pool.with_resource_epoch(resource_epoch);

    let gate = Arc::new(BlockingGate::default());
    let worker = pool
        .submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), {
            let gate = Arc::clone(&gate);
            move || {
                gate.wait();
                7_u8
            }
        })
        .expect("blocking worker is admitted");
    wait_until_sync(|| pool.snapshot().active_jobs == 1);

    // Drop every external handle to the pool and its query anchor, then close
    // the service epoch, while the worker is still parked on the gate. The
    // task's own epoch clone must be the only thing keeping the epoch's user
    // count above zero. `wait_for_idle_until` always reports the live user
    // count on a non-completing wait, so checking that fact deterministically
    // distinguishes a held epoch from an idle one. An immediate deadline can
    // expire either way, so the error alone does not distinguish the two cases.
    drop(pool);
    drop(anchor);
    service_epoch.invalidate();
    let immediate = Instant::now();
    let still_held = service_epoch
        .wait_for_idle_until(immediate, "test.gpu_execution_pool.resource_epoch")
        .expect_err("the closing epoch cannot complete while the worker's clone is live");
    assert_eq!(
        still_held.fact_value("active_resource_users"),
        Some("1"),
        "the parked worker's resource epoch clone must keep the closing service epoch busy"
    );

    gate.release();
    assert_eq!(worker.join().expect("blocking worker completes"), 7_u8);

    let released_deadline = Instant::now() + Duration::from_secs(5);
    service_epoch
        .wait_for_idle_until(released_deadline, "test.gpu_execution_pool.resource_epoch")
        .expect("the resource epoch becomes idle once the worker's task-local clone drops after the job finishes");
}

#[tokio::test(flavor = "current_thread")]
async fn blocking_completion_survives_release_cleanup_saturation() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(0, 2, 1, 1, GpuExecutionQueryTracker::new()).unwrap();
    let (release_sender, release_receiver) = oneshot::channel::<()>();
    pool.spawn_release_cleanup_observed_with_completion(
        RuntimeObservationHandle::disabled(),
        async move {
            let _ = release_receiver.await;
        },
        || {},
    )
    .expect("first release cleanup occupies the dedicated slot");
    wait_until(|| pool.snapshot().active_jobs == 1).await;

    let saturated = pool
        .spawn_release_cleanup_observed_with_completion(RuntimeObservationHandle::disabled(), async {}, || {})
        .expect_err("cleanup saturation is typed, not a second waiter queue");
    assert_eq!(saturated.fact_value("reason"), Some("gpu_execution_pool_release_cleanup_saturated"));

    let worker = pool
        .submit_blocking(GpuExecutionJobKind::AttemptWork, RuntimeObservationHandle::disabled(), || 7_u8)
        .expect("blocking completion uses its own class slot");
    assert_eq!(worker.join().expect("blocking worker completes during cleanup saturation"), 7_u8);

    let _ = release_sender.send(());
    wait_until(|| pool.snapshot().active_jobs == 0).await;
}

#[tokio::test(flavor = "current_thread")]
async fn width_one_spawned_child_reentrant_run_stays_on_the_same_thread() {
    let pool = GpuExecutionPool::new(1, 2).unwrap();
    let nested_pool = pool.clone();
    let (outer_thread, inner_thread) = pool
        .run(GpuExecutionJobKind::QueryExecution, async move {
            let outer_thread = thread::current().id();
            let inner_thread = tokio::spawn(async move {
                nested_pool.run(GpuExecutionJobKind::AttemptWork, async { thread::current().id() }).await
            })
            .await
            .unwrap()
            .unwrap();
            (outer_thread, inner_thread)
        })
        .await
        .unwrap();

    assert_eq!(outer_thread, inner_thread);
    assert_eq!(pool.snapshot().peak_active_jobs, 1);
    assert_eq!(pool.snapshot().peak_active_query_jobs, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn reentrant_same_class_submission_is_bounded_instead_of_bypassing_the_pool() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(1, 2, 1, 1, GpuExecutionQueryTracker::new()).unwrap();
    let nested_pool = pool.clone();

    let nested = pool
        .run(GpuExecutionJobKind::AttemptWork, async move {
            nested_pool.run(GpuExecutionJobKind::AttemptWork, async { 7_u8 }).await
        })
        .await
        .expect("outer job runs");

    let error = nested.expect_err("nested execution work cannot bypass the outer class permit");
    assert_eq!(error.code(), QueryErrorCode::ServiceOverloaded);
    assert_eq!(error.fact_value("reason"), Some("gpu_execution_pool_class_saturated"));
    assert_eq!(pool.snapshot().peak_active_jobs, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_run_aborts_job_and_releases_counters_and_resources() {
    let pool = GpuExecutionPool::new(2, 2).unwrap();
    let dropped = Arc::new(AtomicBool::new(false));
    let task = {
        let pool = pool.clone();
        let dropped = Arc::clone(&dropped);
        tokio::spawn(async move {
            pool.run(GpuExecutionJobKind::QueryExecution, async move {
                let _probe = DropProbe(dropped);
                std::future::pending::<()>().await;
            })
            .await
        })
    };

    wait_until(|| pool.snapshot().active_jobs == 1).await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    wait_until(|| dropped.load(Ordering::Acquire) && pool.snapshot().active_jobs == 0).await;

    let snapshot = pool.snapshot();
    assert_eq!(snapshot.queued_jobs, 0);
    assert_eq!(snapshot.active_query_jobs, 0);
    assert_eq!(pool.query_tracker().snapshot().active_query_jobs, 0);
}

#[test]
fn completion_runs_without_drain_lock_and_precedes_zero_counter_transition() {
    let pool = GpuExecutionPool::new(28, 2).unwrap();
    let drain = Arc::clone(&pool.inner.drain);
    let completion_gate = Arc::new(BlockingGate::default());
    let completion_gate_for_job = Arc::clone(&completion_gate);
    let completion_can_lock_drain = Arc::new(AtomicBool::new(false));
    let completion_can_lock_drain_for_job = Arc::clone(&completion_can_lock_drain);
    let completion_finished = Arc::new(AtomicBool::new(false));
    let completion_finished_for_job = Arc::clone(&completion_finished);
    let (entered_sender, entered_receiver) = mpsc::sync_channel(0);

    pool.spawn_observed_with_completion(
        GpuExecutionJobKind::Cleanup,
        RuntimeObservationHandle::disabled(),
        async {},
        move || {
            let can_lock_drain = {
                let _drain_state = drain.changed.try_lock();
                _drain_state.is_ok()
            };
            completion_can_lock_drain_for_job.store(can_lock_drain, Ordering::Release);
            entered_sender.send(()).expect("test receives completion entry");
            completion_gate_for_job.wait();
            completion_finished_for_job.store(true, Ordering::Release);
        },
    )
    .unwrap();

    entered_receiver.recv_timeout(Duration::from_secs(5)).expect("completion starts");
    let active_during_completion = pool.snapshot().active_jobs;

    completion_gate.release();
    pool.wait_for_drain_until(Instant::now() + Duration::from_secs(5)).unwrap();

    assert!(completion_can_lock_drain.load(Ordering::Acquire));
    assert_eq!(active_during_completion, 1);
    assert!(completion_finished.load(Ordering::Acquire));
}

/// A seat freed before its job leaves the active count lets the next job start
/// while both are counted, which pushes the peaks above the worker count.
#[tokio::test(flavor = "current_thread")]
async fn finished_job_leaves_the_active_count_before_its_seat_is_free() {
    let pool = GpuExecutionPool::new(32, 2).unwrap();
    let kind = GpuExecutionJobKind::QueryExecution;
    let occupancy = |pool: &GpuExecutionPool| {
        let free_workers = pool.inner.concurrency.available_permits();
        let free_execution_workers = pool.inner.execution_workers.available_permits();
        (pool.snapshot().active_jobs, free_workers, free_execution_workers)
    };

    for scoped in [false, true] {
        // The completion hook runs in the guard's drop, just before the
        // counters are released, so a seat freed too early is visible here.
        let (sender, receiver) = mpsc::channel();
        let hook_pool = pool.clone();
        let guard = JobCounterGuard::new_with_completion(
            kind,
            Arc::clone(&pool.inner.counters),
            Arc::clone(&pool.inner.drain),
            pool.inner.query_tracker.clone(),
            pool.new_job_observation(kind, RuntimeObservationHandle::disabled()),
            Box::new(move || sender.send(occupancy(&hook_pool)).expect("test receives the occupancy")),
        );
        let seat = pool.inner.worker_seats().occupy(kind).await;
        if scoped {
            run_counted_job_scoped(seat, guard, |_scope| async {}).await.expect("scoped job completes");
        } else {
            run_counted_job(seat, guard, async {}).await.expect("job completes");
        }

        assert_eq!(receiver.recv().unwrap(), (1, 1, 0), "a counted job still holds its seat (scoped: {scoped})");
        assert_eq!(occupancy(&pool), (0, 2, 1), "a finished job returns its count and seat (scoped: {scoped})");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn final_pool_drop_is_safe_inside_current_thread_runtime() {
    let pool = GpuExecutionPool::new(3, 2).unwrap();
    pool.run(GpuExecutionJobKind::Cleanup, async {}).await.unwrap();
    drop(pool);
}

#[test]
fn composed_cleanup_closes_drains_exits_and_joins() {
    let pool = GpuExecutionPool::new(29, 2).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    pool.close_and_wait_until(deadline).unwrap();
    pool.join_supervisor().unwrap();
    let closed = pool.spawn(GpuExecutionJobKind::Cleanup, async {}).unwrap_err();
    assert_eq!(closed.fact_value("reason"), Some("gpu_execution_pool_closing"));
}

#[test]
fn supervisor_shutdown_closes_cancels_drains_and_joins() {
    let pool = GpuExecutionPool::new(30, 2).unwrap();
    let dropped = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let future_started = Arc::clone(&started);
    let future_dropped = Arc::clone(&dropped);
    pool.spawn(GpuExecutionJobKind::Cleanup, async move {
        let _probe = DropProbe(future_dropped);
        future_started.store(true, Ordering::Release);
        std::future::pending::<()>().await;
    })
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !started.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "pool job did not start");
        thread::yield_now();
    }

    pool.close_submissions().unwrap();
    let closed = pool.spawn(GpuExecutionJobKind::Cleanup, async {}).unwrap_err();
    assert_eq!(closed.code(), QueryErrorCode::Cancelled);
    assert_eq!(closed.fact_value("reason"), Some("gpu_execution_pool_closing"));
    pool.request_supervisor_exit().unwrap();
    pool.wait_for_drain_until(deadline).unwrap();
    pool.wait_for_supervisor_exit_until(deadline).unwrap();
    pool.join_supervisor().unwrap();
    pool.join_supervisor().unwrap();
    assert!(dropped.load(Ordering::Acquire));
}

#[test]
fn blocked_worker_times_out_then_supervisor_joins_after_late_success() {
    let pool = GpuExecutionPool::new(31, 2).unwrap();
    let gate = Arc::new(BlockingGate::default());
    let job_gate = Arc::clone(&gate);
    let (started_sender, started_receiver) = mpsc::sync_channel(0);
    pool.spawn(GpuExecutionJobKind::Cleanup, async move {
        started_sender.send(()).unwrap();
        job_gate.wait();
    })
    .unwrap();
    started_receiver.recv().unwrap();

    pool.close_submissions().unwrap();
    pool.request_supervisor_exit().unwrap();
    let timeout = pool.wait_for_drain_until(Instant::now() + Duration::from_millis(10)).unwrap_err();
    assert!(timeout.is_cleanup_deadline_elapsed());
    assert_eq!(timeout.fact_value("reason"), Some("gpu_execution_pool_drain_timeout"));
    let timeout = pool.wait_for_supervisor_exit_until(Instant::now() + Duration::from_millis(10)).unwrap_err();
    assert!(timeout.is_cleanup_deadline_elapsed());
    assert_eq!(timeout.fact_value("reason"), Some("runtime_supervisor_exit_timeout"));

    gate.release();
    let deadline = Instant::now() + Duration::from_secs(5);
    pool.wait_for_drain_until(deadline).unwrap();
    pool.wait_for_supervisor_exit_until(deadline).unwrap();
    pool.join_supervisor().unwrap();
}

#[test]
fn supervisor_teardown_panic_is_permanent_and_still_joinable() {
    let pool = GpuExecutionPool::new(32, 2).unwrap();
    pool.inner.supervisor.control.panic_during_teardown.store(true, Ordering::Release);
    let deadline = Instant::now() + Duration::from_secs(5);
    let error = pool.close_and_wait_until(deadline).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::Internal);
    assert_eq!(error.status(), QueryErrorStatus::Permanent);
    assert_eq!(error.fact_value("reason"), Some("runtime_supervisor_panicked"));
    assert_eq!(error.fact_value("supervisor_stage"), Some("runtime_teardown"));
    pool.join_supervisor().unwrap();
}

#[test]
fn observed_join_panic_wins_after_an_earlier_cleanup_deadline() {
    let pool = GpuExecutionPool::new(33, 2).unwrap();
    let gate = Arc::new(BlockingGate::default());
    let job_gate = Arc::clone(&gate);
    let (started_sender, started_receiver) = mpsc::sync_channel(0);
    pool.spawn(GpuExecutionJobKind::Cleanup, async move {
        started_sender.send(()).unwrap();
        job_gate.wait();
    })
    .unwrap();
    started_receiver.recv().unwrap();
    pool.inner.supervisor.control.panic_after_exit.store(true, Ordering::Release);
    pool.close_submissions().unwrap();
    pool.request_supervisor_exit().unwrap();
    let deadline = pool.close_and_wait_until(Instant::now() + Duration::from_millis(10)).unwrap_err();
    assert!(deadline.is_cleanup_deadline_elapsed());
    assert_eq!(deadline.fact_value("reason"), Some("gpu_execution_pool_drain_timeout"));
    assert_eq!(pool.inner.supervisor.join_disposition.load(Ordering::Acquire), SUPERVISOR_NOT_JOINED);

    gate.release();
    let deadline = Instant::now() + Duration::from_secs(5);
    let error = pool.close_and_wait_until(deadline).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::Internal);
    assert_eq!(error.status(), QueryErrorStatus::Permanent);
    assert_eq!(error.fact_value("reason"), Some("runtime_supervisor_panicked"));
    assert_eq!(error.fact_value("supervisor_stage"), Some("thread_join"));
    let repeated = pool.join_supervisor().unwrap_err();
    assert_eq!(repeated.fact_value("reason"), Some("runtime_supervisor_join_failed"));
}

#[tokio::test(flavor = "current_thread")]
async fn panicked_jobs_are_structured_permanent_internal_errors() {
    let pool = GpuExecutionPool::new(6, 2).unwrap();
    let error = pool.run(GpuExecutionJobKind::QueryExecution, async { panic!("test panic") }).await.unwrap_err();

    assert_eq!(error.code(), QueryErrorCode::Internal);
    assert_eq!(error.kind(), QueryErrorKind::Internal);
    assert_eq!(error.status(), QueryErrorStatus::Permanent);
    assert_eq!(error.fact_value("device_ordinal"), Some("6"));
    assert_eq!(error.fact_value("job_kind"), Some("query_execution"));
    assert_eq!(error.fact_value("reason"), Some("job_panicked"));
}

#[tokio::test(flavor = "current_thread")]
async fn shared_tracker_records_exact_cross_device_peak() {
    let tracker = GpuExecutionQueryTracker::new();
    let first = GpuExecutionPool::new_with_tracker(4, 2, tracker.clone()).unwrap();
    let second = GpuExecutionPool::new_with_tracker(5, 2, tracker.clone()).unwrap();
    let gate = Arc::new(BlockingGate::default());

    let first_job = {
        let first = first.clone();
        let gate = Arc::clone(&gate);
        tokio::spawn(async move { first.run(GpuExecutionJobKind::QueryExecution, async move { gate.wait() }).await })
    };
    let second_job = {
        let second = second.clone();
        let gate = Arc::clone(&gate);
        tokio::spawn(async move { second.run(GpuExecutionJobKind::QueryExecution, async move { gate.wait() }).await })
    };

    wait_until(|| tracker.snapshot().active_query_jobs == 2).await;
    assert_eq!(tracker.snapshot().peak_active_query_jobs, 2);
    gate.release();
    first_job.await.unwrap().unwrap();
    second_job.await.unwrap().unwrap();
    assert_eq!(tracker.snapshot().active_query_jobs, 0);
    assert_eq!(tracker.snapshot().peak_active_query_jobs, 2);
}

#[test]
fn execution_spawn_is_rejected_when_its_class_is_saturated() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(
        cudf::DeviceId::DEFAULT.ordinal(),
        3,
        1,
        1,
        GpuExecutionQueryTracker::new(),
    )
    .unwrap();
    let barrier = std::sync::Arc::new(Barrier::new(2));
    let (entered_sender, entered_receiver) = mpsc::channel();
    let running_barrier = std::sync::Arc::clone(&barrier);
    pool.spawn(GpuExecutionJobKind::AttemptWork, async move {
        let _ = entered_sender.send(());
        running_barrier.wait();
    })
    .unwrap();
    entered_receiver.recv_timeout(std::time::Duration::from_secs(5)).unwrap();

    let error = pool.spawn(GpuExecutionJobKind::AttemptWork, async {}).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::ServiceOverloaded);
    assert_eq!(error.fact_value("reason"), Some("gpu_execution_pool_class_saturated"));
    assert_eq!(error.fact_value("job_class"), Some("auxiliary"));

    // Lifecycle work still admits: the lifecycle class is untouched.
    pool.spawn(GpuExecutionJobKind::Cleanup, async {}).unwrap();
    barrier.wait();
}

#[test]
fn class_capacities_are_reported_and_release_on_completion() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(
        cudf::DeviceId::DEFAULT.ordinal(),
        5,
        2,
        6,
        GpuExecutionQueryTracker::new(),
    )
    .unwrap();
    let snapshot = pool.snapshot();
    assert_eq!(snapshot.root_job_capacity, 2);
    assert_eq!(snapshot.aux_job_capacity, 6);
    assert_eq!(snapshot.root_jobs_available, 2);
    assert_eq!(snapshot.aux_jobs_available, 6);
    pool.spawn(GpuExecutionJobKind::Cleanup, async {}).unwrap();
    pool.spawn(GpuExecutionJobKind::AttemptWork, async {}).unwrap();
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    pool.wait_for_drain_until(deadline).unwrap();
    // The class permit drops after the job counters, so the permits can still
    // be held when the drain wait returns. Poll until they come back.
    while Instant::now() < deadline {
        let snapshot = pool.snapshot();
        if snapshot.root_jobs_available == 2 && snapshot.aux_jobs_available == 6 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let snapshot = pool.snapshot();
    assert_eq!(snapshot.root_jobs_available, 2);
    assert_eq!(snapshot.aux_jobs_available, 6);
}

/// An attempt's root execution job is root-class work, one per attempt, but a
/// second native island of the same attempt executes on an auxiliary fragment
/// context that already owns an attempt auxiliary permit. Its execution job is
/// therefore auxiliary work backed by that permit: charging the root class
/// instead would fail the second island wherever root capacity is one job per
/// admitted attempt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_second_island_execution_job_charges_the_class_its_context_owns() {
    let pool = GpuExecutionPool::new_with_tracker_and_classes(
        cudf::DeviceId::DEFAULT.ordinal(),
        5,
        1,
        1,
        GpuExecutionQueryTracker::new(),
    )
    .unwrap();
    let root = GpuExecutorLease::from_pool(pool.clone());
    let second_island = GpuExecutorLease::from_pool_for_auxiliary_fragment(pool.clone());

    let (entered_sender, entered_receiver) = oneshot::channel();
    let (release_sender, release_receiver) = oneshot::channel();
    let root_job = tokio::spawn(root.run_observed_scoped(
        GpuExecutionJobKind::QueryExecution,
        RuntimeObservationHandle::disabled(),
        move |_scope| async move {
            let _ = entered_sender.send(());
            let _ = release_receiver.await;
        },
    ));
    entered_receiver.await.expect("the root execution job starts");
    assert_eq!(pool.snapshot().root_jobs_available, 0, "the root job holds the attempt's only root slot");

    second_island
        .run_observed_scoped(
            GpuExecutionJobKind::QueryExecution,
            RuntimeObservationHandle::disabled(),
            move |_scope| async move {},
        )
        .await
        .expect("the second island runs on the auxiliary slot its context's permit reserves");

    let _ = release_sender.send(());
    root_job.await.expect("the root job joins").expect("the root job completes");
}
