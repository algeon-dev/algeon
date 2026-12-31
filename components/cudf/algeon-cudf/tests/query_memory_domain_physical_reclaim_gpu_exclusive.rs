//! Allocations from the async pool while a block's free is still pending on
//! another stream. One test occupies most of the device, so the target runs
//! alone.

use std::{
    ffi::c_void,
    hint,
    sync::{Arc, Barrier, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

use cudf::{
    DeviceId, DeviceMemoryManager, InstallSpec, QueryMemoryDomainOptions, Runtime, interop::cuda_stream_handle,
};
use cudf_sys::test_support;

const ALIGNMENT: usize = 2 * 1024 * 1024;

#[derive(Default)]
struct StreamGate {
    released: Mutex<bool>,
    condition: Condvar,
}

impl StreamGate {
    fn release(&self) {
        *self.released.lock().unwrap_or_else(|error| error.into_inner()) = true;
        self.condition.notify_all();
    }
}

extern "C" fn wait_for_release(raw: *mut c_void) {
    // SAFETY: submission transfers exactly one Arc reference to this callback.
    let gate = unsafe { Arc::from_raw(raw.cast::<StreamGate>()) };
    let mut released = gate.released.lock().unwrap_or_else(|error| error.into_inner());
    while !*released {
        released = gate.condition.wait(released).unwrap_or_else(|error| error.into_inner());
    }
}

/// Holds `runtime`'s stream at a host callback until `gate` is released.
fn hold_stream(runtime: &Runtime, gate: &Arc<StreamGate>) {
    let stream = cuda_stream_handle(runtime.stream()).unwrap();
    let raw = Arc::into_raw(Arc::clone(gate));
    // SAFETY: the callback owns its Arc and makes no CUDA calls.
    let status = unsafe {
        test_support::cudf_test_cuda_launch_host_function(
            stream.as_raw(),
            Some(wait_for_release),
            raw.cast_mut().cast(),
        )
    };
    if status != cudf_sys::CUDF_SUCCESS {
        // SAFETY: a failed launch did not consume the callback's Arc.
        drop(unsafe { Arc::from_raw(raw) });
        panic!("CUDA callback launch failed with {status}");
    }
}

#[test]
fn admitted_allocation_waits_for_frees_pending_on_another_stream() {
    let device = DeviceId::current().unwrap();
    let manager = DeviceMemoryManager::install(device, InstallSpec::default()).unwrap().0;
    let lane = || Runtime::builder().with_device(device).with_memory_resource(manager.resource().clone()).build();
    let (freeing, allocating) = (lane().unwrap(), lane().unwrap());
    manager.trim_to(0).unwrap();

    let free = usize::try_from(device.available_memory().unwrap().free_bytes).unwrap();
    let block = free / 8 / ALIGNMENT * ALIGNMENT;
    let domain = manager.query_memory_domain(93_001, QueryMemoryDomainOptions::new(free)).unwrap();
    let _freeing_lease = domain.reserve_stream(freeing.stream(), 93_101, free).unwrap();
    let _allocating_lease = domain.reserve_stream(allocating.stream(), 93_102, free).unwrap();

    // Seven blocks fill all but about one block of the device. Every other
    // one is freed behind a held stream, as a lane frees its chunk behind
    // work the device has not run yet.
    let mut blocks = (0..7).map(|_| Some(freeing.device_buffer(block).unwrap())).collect::<Vec<_>>();
    freeing.synchronize().unwrap();
    let gate = Arc::new(StreamGate::default());
    hold_stream(&freeing, &gate);
    for freed in blocks.iter_mut().step_by(2) {
        *freed = None;
    }
    let idle = manager.pool_usage().unwrap();
    assert_eq!(idle.used_current_bytes, 3 * block as u64);

    // The ledger admits two blocks, but their pages are held by frees that
    // complete only when the other stream runs. A pool reclaim waits for the
    // device, so the gate opens while the allocation is blocked in it; an
    // allocator that does not reclaim fails long before the gate opens.
    let releaser = {
        let gate = Arc::clone(&gate);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            gate.release();
        })
    };
    let wide = allocating.device_buffer(2 * block);
    gate.release();
    releaser.join().unwrap();
    let wide = wide.expect("the grant admits the request and the pending frees release its pages");
    allocating.synchronize().unwrap();

    let after = manager.pool_usage().unwrap();
    assert!(
        after.reserved_current_bytes < idle.reserved_current_bytes,
        "the allocation must have released idle pool blocks: idle={idle:?} after={after:?}"
    );
    drop(wide);
    drop(blocks);
    freeing.synchronize().unwrap();
}

/// The driver can hand `next` the owner's block when the record on `relay`
/// overlaps the wait on `relay`, unless the two calls are serialized.
#[test]
fn overlapping_event_record_and_wait_do_not_hand_over_a_block_in_use() {
    const BLOCK: usize = 4096;
    const RUN: Duration = Duration::from_secs(3);
    // `next` completes within this time unless it is ordered after the owner.
    const SETTLE: Duration = Duration::from_micros(200);
    let device = DeviceId::current().unwrap();
    let manager = DeviceMemoryManager::install(device, InstallSpec::default()).unwrap().0;
    let lane = || Runtime::builder().with_device(device).with_memory_resource(manager.resource().clone()).build();
    let (owner, relay, next) = (lane().unwrap(), lane().unwrap(), lane().unwrap());

    let started = Instant::now();
    let (mut rounds, mut reused) = (0_u32, 0_u32);
    while started.elapsed() < RUN {
        rounds += 1;
        let gate = Arc::new(StreamGate::default());
        let block = owner.device_buffer(BLOCK).unwrap();
        let address = block.as_ptr().unwrap();
        hold_stream(&owner, &gate);
        drop(block);
        let freed = owner.stream().record_completion_event().unwrap();

        let start = Barrier::new(2);
        let recorded = thread::scope(|scope| {
            let recorder = scope.spawn(|| {
                start.wait();
                relay.stream().record_completion_event()
            });
            start.wait();
            // Move the wait across the record, which first creates its event.
            for _ in 0..rounds % 64 * 32 {
                hint::spin_loop();
            }
            relay.stream().wait_event(&freed).unwrap();
            recorder.join().unwrap().unwrap()
        });
        next.stream().wait_event(&recorded).unwrap();

        let buffer = next.device_buffer(BLOCK).unwrap();
        let mut in_use = false;
        if buffer.as_ptr().unwrap() == address {
            reused += 1;
            let reached = next.stream().record_completion_event().unwrap();
            let polled = Instant::now();
            while !in_use && polled.elapsed() < SETTLE {
                in_use = reached.is_ready().unwrap();
            }
        }
        gate.release();
        assert!(!in_use, "round {rounds}: the pool handed over a block while its owner was still running");
        drop(buffer);
        for runtime in [&owner, &relay, &next] {
            runtime.synchronize().unwrap();
        }
    }
    assert!(reused > 0, "no round reused the block, so the test checked nothing");
}
