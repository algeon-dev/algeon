//! Contract tests for reads under a `ReadPublication`.
//!
//! Each test reads the process-wide submission log, blocks a stream or
//! injects a process-wide fault, so the tests serialize on the event
//! observation lock when they share a process.
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use arrow::{
    array::{FixedSizeListArray, Float32Array, ListArray, RecordBatch},
    buffer::{OffsetBuffer, ScalarBuffer},
    datatypes::{DataType, Field, Schema},
};
use cudf::{
    AggSpec, DataFrame, DataFrameCrossJoinOptions, DataFrameFilteredJoinOptions, DataFrameHashJoinOptions,
    DenseMatrixLayout, GroupByAgg, MergeOptions, ReadPublication, Runtime, Series, ShiftSpec, SortOptions, TypeId,
    frame::{
        dataframe::{DropDuplicatesOptions, DropNaOptions, GpuRecordBatch, ParquetWriteOptions},
        factorization::Codebook,
    },
    interop::cuda_stream_handle,
    ops::expr::col,
    runtime::DeviceHealthStatus,
    testing::{
        device_safety::DeviceSafetyTestScope,
        event::{EventSynchronizeFault, event_synchronize_count_for_test, reset_event_observation_for_test},
        prelude::*,
        run_named_cases,
        stream::{StreamSynchronizeFault, stream_synchronize_count_for_test},
        stream_gate::HeldStream,
        stream_submissions::{self, StreamSubmission, StreamSubmissionKind},
    },
};
use rapids_interop::{CompletionAuthority, ReadStartAuthority};
use tempfile::TempDir;

use crate::common::{lock_event_observation, sample_runtime};

/// Rows of an `i64` column that fills one MiB.
const ROWS: usize = 1 << 17;
const COLUMN_BYTES: usize = ROWS * size_of::<i64>();
/// Bound on a wait for something that must happen.
const LIMIT: Duration = Duration::from_secs(20);
/// How long something that must not happen is watched.
const WATCH: Duration = Duration::from_millis(50);

/// Waits until `condition` holds and reports whether it did within `limit`.
fn holds_within(limit: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    loop {
        if condition() {
            return true;
        }
        if started.elapsed() > limit {
            return false;
        }
        thread::yield_now();
    }
}

fn host_i64(series: &Series) -> Vec<i64> {
    series.to_vec_strict::<i64>().unwrap()
}

fn column(frame: &DataFrame, name: &str) -> Vec<i64> {
    host_i64(&frame.series(name).unwrap())
}

/// Two one-MiB columns on `owner`: `k` counts up from zero and `v` is `2 * k`.
fn wide_frame(owner: &Runtime) -> DataFrame {
    let keys = (0..ROWS as i64).collect::<Vec<_>>();
    let values = keys.iter().map(|key| key * 2).collect::<Vec<_>>();
    DataFrame::from_series([("k", owner.series(&keys).unwrap()), ("v", owner.series(&values).unwrap())]).unwrap()
}

/// 100 rows on `owner`: `k` counts up from zero, `v` is `2 * k`, and `g` is `k / 10`.
fn small_frame(owner: &Runtime) -> DataFrame {
    let keys = (0..100i64).collect::<Vec<_>>();
    let values = keys.iter().map(|key| key * 2).collect::<Vec<_>>();
    let groups = keys.iter().map(|key| key / 10).collect::<Vec<_>>();
    DataFrame::from_series([
        ("k", owner.series(&keys).unwrap()),
        ("v", owner.series(&values).unwrap()),
        ("g", owner.series(&groups).unwrap()),
    ])
    .unwrap()
}

/// Whether the owner's pool hands out one of `published` again.
fn owner_reuses(owner: &Runtime, published: &[usize]) -> bool {
    let buffers = (0..8).map(|_| owner.device_buffer(COLUMN_BYTES).unwrap()).collect::<Vec<_>>();
    buffers.iter().any(|buffer| published.contains(&(buffer.as_ptr().unwrap() as usize)))
}

/// Runs `read` and returns its result, the event submissions it made, and how
/// many inputs it read under a lease.
fn submissions<T>(read: impl FnOnce() -> T) -> (T, Vec<StreamSubmission>, usize) {
    let leased = stream_submissions::leased_read_count();
    stream_submissions::start();
    let output = read();
    let log = stream_submissions::finish();
    (output, log, stream_submissions::leased_read_count() - leased)
}

fn steps(log: &[StreamSubmission]) -> Vec<(StreamSubmissionKind, usize)> {
    log.iter().map(|entry| (entry.kind, entry.stream)).collect()
}

/// The two-way fence of a read of `input`'s storage on `reader`.
fn fence(input: &Runtime, reader: &Runtime) -> Vec<(StreamSubmissionKind, usize)> {
    let (input, reader) = (input.stream().identity(), reader.stream().identity());
    vec![
        (StreamSubmissionKind::EventRecord, input),
        (StreamSubmissionKind::EventWait, reader),
        (StreamSubmissionKind::EventRecord, reader),
        (StreamSubmissionKind::EventWait, input),
    ]
}

#[track_caller]
fn assert_leased<T>(read: impl FnOnce() -> T) -> T {
    let (output, log, leased) = submissions(read);
    assert_eq!(steps(&log), [], "a leased read submits no event");
    assert!(leased > 0, "the read goes through the lease check");
    output
}

/// A read of published storage by a stream without a lease: the host waits
/// for the owner's stream and then for the reader's, and no event is
/// submitted to either.
#[track_caller]
fn assert_ordered_on_the_host<T>(read: impl FnOnce() -> T) -> T {
    let waits = stream_synchronize_count_for_test();
    let (output, log, leased) = submissions(read);
    assert_eq!(steps(&log), [], "a reader without a lease submits no event");
    assert_eq!(leased, 0, "no lease covers the read");
    assert!(stream_synchronize_count_for_test() >= waits + 2, "the host waits before and after the read");
    output
}

#[track_caller]
fn assert_fenced<T>(input: &Runtime, reader: &Runtime, read: impl FnOnce() -> T) -> T {
    let (output, log, leased) = submissions(read);
    assert_eq!(steps(&log), fence(input, reader), "the read is ordered by the two-way fence");
    assert_eq!(leased, 0, "no lease covers the read");
    output
}

#[test]
fn readers_wait_for_the_published_write() {
    let _observation = lock_event_observation();
    let owner = sample_runtime();
    let readers = [sample_runtime(), sample_runtime()];
    let input = wide_frame(&owner);
    let add = || input.series("k").unwrap().on(owner.exec()).add(&input.series("v").unwrap()).unwrap();
    // The first launch of a kernel loads its code, which can wait for every
    // stream of the context.
    drop(add());
    owner.synchronize().unwrap();

    let held = HeldStream::new(&owner);
    let sum = add();
    let frame = DataFrame::from_series([("sum", sum)]).unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grants = readers.each_ref().map(|reader| publication.grant(reader).unwrap());

    thread::scope(|scope| {
        let (events, enqueued) = mpsc::channel();
        let (values, read) = mpsc::channel();
        let mut host_reads = Vec::new();
        for (index, reader) in readers.iter().enumerate() {
            let (events, values, frame) = (events.clone(), values.clone(), &frame);
            let (start_host_read, started) = mpsc::channel();
            host_reads.push(start_host_read);
            scope.spawn(move || {
                let offset = 1_000 * (index + 1);
                let slice = frame.on(reader.exec()).slice(offset, 3).unwrap();
                events.send(reader.record_completion_event().unwrap()).unwrap();
                started.recv().unwrap();
                values.send((offset as i64, column(&slice, "sum"))).unwrap();
            });
        }
        let events = [enqueued.recv_timeout(LIMIT).unwrap(), enqueued.recv_timeout(LIMIT).unwrap()];
        assert!(
            !holds_within(WATCH, || events.iter().any(|event| event.is_ready().unwrap())),
            "no read completes before the published write"
        );
        // A copy to pageable host memory blocks inside the driver and can hold
        // a lock that other CUDA calls need, so the host reads start after the
        // last of those calls.
        host_reads.iter().for_each(|start| start.send(()).unwrap());
        assert_eq!(
            read.recv_timeout(WATCH).unwrap_err(),
            RecvTimeoutError::Timeout,
            "no value reaches the host before the published write"
        );

        held.release();
        for _ in &readers {
            let (offset, values) = read.recv_timeout(LIMIT).unwrap();
            assert_eq!(values, [3 * offset, 3 * (offset + 1), 3 * (offset + 2)]);
        }
    });
    // Each thread read its values on the host, so the reads are complete.
    grants.into_iter().for_each(|grant| grant.complete());
}

#[test]
fn a_reader_completes_while_another_reader_is_held() {
    let _observation = lock_event_observation();
    let owner = sample_runtime();
    let (slow, fast) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grants = [&slow, &fast].map(|reader| publication.grant(reader).unwrap());

    let held = HeldStream::new(&slow);
    let blocked = frame.on(slow.exec()).slice(10, 2).unwrap();
    let blocked_done = slow.record_completion_event().unwrap();
    thread::scope(|scope| {
        let (values, read) = mpsc::channel();
        let (frame, fast) = (&frame, &fast);
        scope.spawn(move || values.send(column(&frame.on(fast.exec()).slice(20, 2).unwrap(), "v")).unwrap());
        assert_eq!(read.recv_timeout(LIMIT).unwrap(), [40, 42]);
        assert!(!blocked_done.is_ready().unwrap(), "the first reader is still held");
        held.release();
    });
    assert_eq!(column(&blocked, "v"), [20, 22]);
    grants.into_iter().for_each(|grant| grant.complete());
}

#[test]
fn published_storage_outlives_the_callers_frame_until_reads_complete() {
    let _observation = lock_event_observation();
    let owner = sample_runtime();
    let reader = sample_runtime();
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let held = HeldStream::new(&reader);
    let slice = frame.on(reader.exec()).slice(5, 2).unwrap();
    drop(frame);
    drop(publication);
    assert!(!owner_reuses(&owner, &published), "the grant keeps the storage while the read is held");

    held.release();
    assert_eq!(column(&slice, "v"), [10, 12]);
    grant.complete();
    assert!(owner_reuses(&owner, &published), "the storage returns to the owner's pool after the last reference");
}

fn an_alias_of_a_published_frame_is_read_under_the_lease() {
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let alias = frame.select(["v"]).unwrap();
    let read = assert_leased(|| alias.on(reader.exec()).slice(3, 2).unwrap());
    assert_eq!(column(&read, "v"), [6, 8]);
    grant.complete();
}

fn storage_created_after_publication_is_fenced() {
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let slice = frame.on(owner.exec()).slice(50, 10).unwrap();
    let read = assert_fenced(&owner, &reader, || slice.on(reader.exec()).slice(1, 2).unwrap());
    assert_eq!(column(&read, "v"), [102, 104]);

    // The codes are a new column that takes its label from the published keys.
    let codebook = Codebook::from_keys(frame.series("k").unwrap()).unwrap();
    let codes = codebook.codes().as_series();
    let read = assert_fenced(&owner, &reader, || codes.on(reader.exec()).slice(7, 2).unwrap());
    assert_eq!(read.to_vec_strict::<i32>().unwrap(), [7, 8]);
    grant.complete();
}

fn a_frame_with_one_new_column_is_fenced_as_a_whole() {
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let added = owner.series(&(0..100i64).map(|row| -row).collect::<Vec<_>>()).unwrap();
    let mixed = frame.select(["k"]).unwrap().with_column("new", added).unwrap();
    let read = assert_fenced(&owner, &reader, || mixed.on(reader.exec()).slice(4, 2).unwrap());
    assert_eq!(column(&read, "new"), [-4, -5]);

    let published = mixed.series("k").unwrap();
    let read = assert_leased(|| published.on(reader.exec()).slice(4, 2).unwrap());
    assert_eq!(host_i64(&read), [4, 5]);
    grant.complete();
}

fn a_grant_covers_only_its_own_publication() {
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let (first, second) = (small_frame(&owner), small_frame(&owner));
    let first_publication = ReadPublication::builder(&owner).frame(&first).publish().unwrap();
    let _second_publication = ReadPublication::builder(&owner).frame(&second).publish().unwrap();
    let grant = first_publication.grant(&reader).unwrap();

    assert_leased(|| first.on(reader.exec()).slice(0, 2).unwrap());
    let read = assert_ordered_on_the_host(|| second.on(reader.exec()).slice(8, 2).unwrap());
    assert_eq!(column(&read, "v"), [16, 18]);
    reader.synchronize().unwrap();
    grant.complete();
}

fn a_read_after_the_grant_ends_waits_on_the_host() {
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let (first, second) = (publication.grant(&reader).unwrap(), publication.grant(&reader).unwrap());
    reader.synchronize().unwrap();
    first.complete();
    assert_leased(|| frame.on(reader.exec()).slice(0, 2).unwrap());
    reader.synchronize().unwrap();
    second.complete();

    let read = assert_ordered_on_the_host(|| frame.on(reader.exec()).slice(2, 2).unwrap());
    assert_eq!(column(&read, "v"), [4, 6]);
}

fn the_output_of_a_leased_read_carries_no_lease() {
    let (owner, reader, third) = (sample_runtime(), sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grants = [&reader, &third].map(|runtime| publication.grant(runtime).unwrap());

    let output = assert_leased(|| frame.on(reader.exec()).slice(10, 10).unwrap());
    assert_eq!(output.placement().stream_debug, reader.stream().testing_raw_handle_value());
    let read = assert_fenced(&reader, &third, || output.on(third.exec()).slice(1, 2).unwrap());
    assert_eq!(column(&read, "v"), [22, 24]);
    reader.synchronize().unwrap();
    grants.into_iter().for_each(|grant| grant.complete());
}

#[test]
fn leases_bind_to_the_published_columns() {
    let _observation = lock_event_observation();
    run_named_cases(&[
        (
            "an_alias_of_a_published_frame_is_read_under_the_lease",
            an_alias_of_a_published_frame_is_read_under_the_lease,
        ),
        ("storage_created_after_publication_is_fenced", storage_created_after_publication_is_fenced),
        ("a_frame_with_one_new_column_is_fenced_as_a_whole", a_frame_with_one_new_column_is_fenced_as_a_whole),
        ("a_grant_covers_only_its_own_publication", a_grant_covers_only_its_own_publication),
        ("a_read_after_the_grant_ends_waits_on_the_host", a_read_after_the_grant_ends_waits_on_the_host),
        ("the_output_of_a_leased_read_carries_no_lease", the_output_of_a_leased_read_carries_no_lease),
    ]);
}

#[test]
fn concurrent_leased_reads_leave_the_owner_stream_to_its_owner() {
    let _observation = lock_event_observation();
    let owner = sample_runtime();
    let readers = [sample_runtime(), sample_runtime()];
    let frame = small_frame(&owner);
    let words = (0..100).map(|row| "x".repeat(row % 4)).collect::<Vec<_>>();
    let words = owner.series(&words.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
    let hash_join = frame.on(owner.exec()).build_hash_join(["k"], DataFrameHashJoinOptions::new()).unwrap();
    let filtered_join = frame.on(owner.exec()).build_filtered_join(["k"], DataFrameFilteredJoinOptions::new()).unwrap();

    stream_submissions::start();
    let publication = ReadPublication::builder(&owner)
        .frame(&frame)
        .series(&words)
        .hash_join(&hash_join)
        .filtered_join(&filtered_join)
        .publish()
        .unwrap();
    let grants = readers.each_ref().map(|reader| publication.grant(reader).unwrap());
    thread::scope(|scope| {
        for reader in &readers {
            scope.spawn(|| {
                let exec = reader.exec();
                let probe = DataFrame::from_series([("p", reader.series(&[7i64, 500, 42]).unwrap())]).unwrap();
                let rows = reader.series(&[3i32, 1]).unwrap();
                let wanted = reader.series(&["xx"]).unwrap();
                for _ in 0..10 {
                    assert_eq!(column(&frame.on(exec).slice(20, 2).unwrap(), "v"), [40, 42]);
                    assert_eq!(column(&frame.on(exec).gather(&rows).unwrap(), "v"), [6, 2]);

                    let pairs = hash_join.inner_probe(&probe, ["p"], exec).unwrap();
                    let mut matched = column(&hash_join.materialize_build(&pairs, ["v"], exec).unwrap(), "v");
                    matched.sort_unstable();
                    assert_eq!(matched, [14, 84]);

                    let semi = filtered_join.begin_left_semi_probe(&probe, ["p"], exec).unwrap();
                    assert_eq!(semi.output_size(), 2);
                    assert_eq!(semi.materialize_indices(exec).unwrap().len(), 2);

                    let bytes = words.on(exec).str().byte_count().unwrap().to_vec_strict::<i32>().unwrap();
                    assert_eq!(bytes[..5], [0, 1, 2, 3, 0]);
                    let found = words.on(exec).isin(&wanted).unwrap().to_vec_strict::<bool>().unwrap();
                    assert_eq!(found[..5], [false, false, true, false, false]);
                }
                reader.synchronize().unwrap();
            });
        }
    });
    let log = stream_submissions::finish();
    grants.into_iter().for_each(|grant| grant.complete());

    let owner_stream = owner.stream().identity();
    let on_owner = log.into_iter().filter(|entry| entry.stream == owner_stream).collect::<Vec<_>>();
    let by_owner = |kind| StreamSubmission { thread: thread::current().id(), kind, stream: owner_stream };
    assert_eq!(
        on_owner,
        [by_owner(StreamSubmissionKind::EventRecord), by_owner(StreamSubmissionKind::Publish)],
        "the owner's publication is the only submission to its stream"
    );
}

/// Operations that name the whole frame as their input.
#[test]
fn whole_frame_operations_read_under_the_lease() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let exec = reader.exec();
    let rows = reader.series(&[3i32, 1]).unwrap();
    let wanted = reader.series(&[3i64, 1]).unwrap();
    let mask = reader.series(&[true; 100]).unwrap();
    let right = DataFrame::from_series([("k", reader.series(&[5i64, 6]).unwrap())]).unwrap();
    let shifts = [ShiftSpec::new("v", 1, reader.scalar(-1i64).unwrap())];
    let directory = TempDir::new().unwrap();
    let path = directory.path().join("published.parquet");

    type Operation<'a> = (&'a str, Box<dyn Fn() + 'a>);
    let operations: Vec<Operation<'_>> = vec![
        ("gather", Box::new(|| drop(frame.on(exec).gather(&rows).unwrap()))),
        ("filter", Box::new(|| drop(frame.on(exec).filter(&mask).unwrap()))),
        ("filter_expr", Box::new(|| drop(frame.on(exec).filter_expr(col("k").gt(50i64)).unwrap()))),
        ("filter_isin", Box::new(|| drop(frame.on(exec).filter_isin("k", &wanted).unwrap()))),
        ("sort_values", Box::new(|| drop(frame.on(exec).sort_values(["v"], SortOptions::new()).unwrap()))),
        ("concat", Box::new(|| drop(frame.on(exec).concat(&frame).unwrap()))),
        ("merge", Box::new(|| drop(frame.on(exec).merge(&right, MergeOptions::new().on(["k"])).unwrap()))),
        ("dropna", Box::new(|| drop(frame.on(exec).dropna(DropNaOptions::builder().build()).unwrap()))),
        (
            "drop_duplicates",
            Box::new(|| drop(frame.on(exec).drop_duplicates(DropDuplicatesOptions::builder().build()).unwrap())),
        ),
        ("hash_partition_by", Box::new(|| drop(frame.on(exec).hash_partition_by(["k"], 2).unwrap()))),
        (
            "groupby_agg",
            Box::new(|| drop(frame.groupby(["g"]).on(exec).agg(&[AggSpec::new("v", GroupByAgg::Sum)]).unwrap())),
        ),
        ("groupby_shift", Box::new(|| drop(frame.groupby(["g"]).on(exec).shift(&shifts).unwrap()))),
        (
            "cross_join_left",
            Box::new(|| {
                let options = DataFrameCrossJoinOptions::new().left_columns(["v"]);
                drop(frame.on(exec).cross_join_projected(&right, options).unwrap());
            }),
        ),
        (
            "cross_join_right",
            Box::new(|| {
                let options = DataFrameCrossJoinOptions::new().right_columns(["v"]);
                drop(right.on(exec).cross_join_projected(&frame, options).unwrap());
            }),
        ),
        (
            "cross_join_both",
            Box::new(|| {
                let options = DataFrameCrossJoinOptions::new().left_columns(["v"]).right_projection([("k", "right_k")]);
                drop(frame.on(exec).cross_join_projected(&right, options).unwrap());
            }),
        ),
        ("copy_into_runtime", Box::new(|| drop(frame.copy_into_runtime(&reader).unwrap()))),
        (
            "write_parquet",
            Box::new(|| {
                let options = ParquetWriteOptions::builder().filepath(&path).with_runtime(&reader).build();
                frame.write_parquet_with_options(options).unwrap();
            }),
        ),
    ];
    let owner_stream = owner.stream().identity();
    let fenced = operations
        .iter()
        .filter_map(|(name, operation)| {
            let ((), log, leased) = submissions(operation);
            (leased == 0 || log.iter().any(|entry| entry.stream == owner_stream)).then_some(*name)
        })
        .collect::<Vec<_>>();
    assert!(fenced.is_empty(), "these operations submit to the owner's stream: {fenced:?}");
    reader.synchronize().unwrap();
    grant.complete();
}

/// A consumer outside this crate reads an export on a stream that it names.
#[test]
fn exports_are_read_under_the_lease_of_the_consumer_stream() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = small_frame(&owner);
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let stream = || cuda_stream_handle(reader.stream()).unwrap();
    let authorities = || {
        (
            ReadStartAuthority::ConsumerStream { stream: stream() },
            CompletionAuthority::SameDeviceStream { stream: stream() },
        )
    };
    let read_column = || {
        let series = frame.series("v").unwrap();
        let export = series.try_prepare_device_column_export().unwrap();
        let (start, completion) = authorities();
        drop(export.try_activate_read_lease(start, completion).unwrap().complete().unwrap());
    };
    let read_table = || {
        let export = frame.try_prepare_device_table_export().unwrap();
        let (start, completion) = authorities();
        drop(export.try_activate_read_lease(start, completion).unwrap().complete().unwrap());
    };
    let owner_stream = owner.stream().identity();
    let owner_records = |log: &[StreamSubmission]| {
        log.iter().filter(|entry| entry.stream == owner_stream).map(|entry| entry.kind).collect::<Vec<_>>()
    };
    for (name, read) in [("column", &read_column as &dyn Fn()), ("table", &read_table)] {
        let ((), log, leased) = submissions(read);
        assert_eq!(owner_records(&log), [], "{name}");
        assert_eq!(leased, 1, "{name}");
    }

    // Without a grant the reader waits on the host for the owner's stream
    // and still submits nothing to it.
    reader.synchronize().unwrap();
    grant.complete();
    for (name, read) in [("column", &read_column as &dyn Fn()), ("table", &read_table)] {
        let host_waits = stream_synchronize_count_for_test();
        let ((), log, leased) = submissions(read);
        assert_eq!(owner_records(&log), [], "{name}");
        assert_eq!(leased, 0, "{name}");
        assert!(stream_synchronize_count_for_test() > host_waits, "{name}");
    }

    // Storage that was never published belongs to the thread that submits to
    // its stream. Its export records an event there, as one submission: it
    // waits while another caller is inside that stream.
    let private = small_frame(&owner);
    let read_private = || {
        let series = private.series("v").unwrap();
        let export = series.try_prepare_device_column_export().unwrap();
        let (start, completion) = authorities();
        drop(export.try_activate_read_lease(start, completion).unwrap().complete().unwrap());
    };
    let ((), log, _) = submissions(read_private);
    assert_eq!(owner_records(&log), [StreamSubmissionKind::EventRecord]);
    let inside = owner.stream().enter_submission();
    let recorded = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            read_private();
            recorded.store(true, Ordering::Release);
        });
        assert!(
            !holds_within(WATCH, || recorded.load(Ordering::Acquire)),
            "the export recorded on the owner's stream while another caller submitted to it"
        );
        drop(inside);
        assert!(
            holds_within(LIMIT, || recorded.load(Ordering::Acquire)),
            "the export proceeds once the stream is free"
        );
    });
    reader.synchronize().unwrap();
}

/// The host waits for the scans of a list column. They run on the reader's
/// stream, so they finish while the owner's stream is blocked.
#[test]
fn list_validation_runs_on_the_readers_stream() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let values = || Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let fixed = FixedSizeListArray::new(Arc::clone(&item), 2, values(), None);
    let uniform =
        ListArray::new(Arc::clone(&item), OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 4, 6])), values(), None);
    let schema = Arc::new(Schema::new(vec![
        Field::new("fixed", DataType::FixedSizeList(Arc::clone(&item), 2), false),
        Field::new("uniform", DataType::List(item), false),
    ]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(fixed), Arc::new(uniform)]).unwrap();
    let frame = DataFrame::from_record_batch(&owner, &batch).unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let read = || {
        let batch = GpuRecordBatch::new_on(frame.clone(), Arc::clone(&schema), reader.exec()).unwrap();
        let fixed = batch.try_prepare_fixed_size_list_export_on(0, reader.exec()).unwrap();
        let uniform = batch.try_prepare_uniform_list_export_on(1, reader.exec()).unwrap();
        assert_eq!((fixed.dimension(), fixed.rows()), (2, 3));
        assert_eq!((uniform.dimension(), uniform.rows()), (2, 3));
        // The witnesses describe the owner's column, which the scans only read.
        assert_eq!([fixed.binding_id(), uniform.binding_id()], [owner.binding_id(); 2]);
        let packed = [
            fixed.pack_active_child_into_runtime(&reader, DenseMatrixLayout::RowMajor).unwrap(),
            uniform.pack_active_child_into_runtime(&reader, DenseMatrixLayout::RowMajor).unwrap(),
            batch.pack_list_nulls_as_nan(&reader, 0, TypeId::Float32).unwrap(),
            batch.pack_list_nulls_as_nan(&reader, 1, TypeId::Float32).unwrap(),
        ];
        for matrix in packed {
            assert_eq!(matrix.into_column().to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
    };
    // The first launch of a kernel loads its code, which can wait for every
    // stream of the context.
    read();

    let held = HeldStream::new(&owner);
    let ((), log, leased) = submissions(read);
    held.release();
    let owner_stream = owner.stream().identity();
    assert!(!log.iter().any(|entry| entry.stream == owner_stream), "the owner's stream is left alone: {log:?}");
    assert!(leased > 0);
    reader.synchronize().unwrap();
    grant.complete();
}

/// Runs `wait` on its own thread and checks that it blocks on `reader`'s
/// stream until `held` is released. `waits` counts the host waits made so far.
fn assert_blocks_until_released(held: HeldStream, waits: fn() -> i32, wait: impl FnOnce() + Send) {
    let before = waits();
    thread::scope(|scope| {
        let (done, finished) = mpsc::channel();
        scope.spawn(move || {
            wait();
            done.send(()).unwrap();
        });
        assert!(holds_within(LIMIT, || waits() > before), "the call waits for the reader's work");
        assert_eq!(
            finished.recv_timeout(WATCH),
            Err(RecvTimeoutError::Timeout),
            "the call returns only after the reader's work"
        );
        held.release();
        finished.recv_timeout(LIMIT).unwrap();
    });
}

#[test]
fn a_dropped_grant_drains_the_reader_before_the_storage_is_released() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();

    let held = HeldStream::new(&reader);
    let slice = frame.on(reader.exec()).slice(5, 2).unwrap();
    drop(frame);
    drop(publication);
    assert_blocks_until_released(held, stream_synchronize_count_for_test, move || drop(grant));

    assert!(owner_reuses(&owner, &published), "the drained grant releases the storage");
    assert_eq!(column(&slice, "v"), [10, 12]);
}

#[test]
fn the_owner_waits_for_the_event_a_reader_leaves() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let held_read = || {
        let grant = publication.grant(&reader).unwrap();
        let held = HeldStream::new(&reader);
        let slice = frame.on(reader.exec()).slice(5, 2).unwrap();
        grant.complete_after(reader.record_completion_event().unwrap());
        (held, slice)
    };

    reset_event_observation_for_test();
    let (held, slice) = held_read();
    assert_blocks_until_released(held, event_synchronize_count_for_test, || publication.wait_for_readers().unwrap());
    assert_eq!(column(&slice, "v"), [10, 12]);

    // Without the explicit wait, the last reference waits before it releases.
    let (held, slice) = held_read();
    drop(frame);
    assert_blocks_until_released(held, event_synchronize_count_for_test, move || drop(publication));
    assert!(owner_reuses(&owner, &published));
    assert_eq!(column(&slice, "v"), [10, 12]);
}

#[test]
fn a_grant_that_cannot_drain_its_reader_leaks_the_storage() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();
    let held = HeldStream::new(&reader);
    let slice = frame.on(reader.exec()).slice(5, 2).unwrap();

    // The scope keeps the device fault out of the process-wide health state.
    let scope = DeviceSafetyTestScope::install([]);
    let fault = StreamSynchronizeFault::inject();
    drop(grant);
    drop(fault);
    let health = scope.health_snapshot(owner.device());
    assert_eq!(health.status(), DeviceHealthStatus::Unhealthy);
    assert_eq!(health.quarantined_teardown_count(), 1);
    drop(publication);
    drop(frame);
    drop(scope);

    assert!(!owner_reuses(&owner, &published), "a read may still be running, so the storage stays allocated");
    held.release();
    assert_eq!(column(&slice, "v"), [10, 12]);
}

#[test]
fn a_publication_that_cannot_wait_for_its_readers_leaks_the_storage() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();
    let held = HeldStream::new(&reader);
    let slice = frame.on(reader.exec()).slice(5, 2).unwrap();
    grant.complete_after(reader.record_completion_event().unwrap());
    drop(frame);

    let scope = DeviceSafetyTestScope::install([]);
    let fault = EventSynchronizeFault::inject();
    publication.wait_for_readers().unwrap_err();
    drop(publication);
    drop(fault);
    let health = scope.health_snapshot(owner.device());
    assert_eq!(health.status(), DeviceHealthStatus::Unhealthy);
    assert_eq!(health.quarantined_teardown_count(), 1);
    drop(scope);

    assert!(!owner_reuses(&owner, &published), "a read may still be running, so the storage stays allocated");
    held.release();
    assert_eq!(column(&slice, "v"), [10, 12]);
}

#[test]
fn a_panicked_readers_storage_is_released_after_its_stream_drains() {
    let _observation = lock_event_observation();
    let (owner, reader) = (sample_runtime(), sample_runtime());
    let frame = wide_frame(&owner);
    let published = frame.backing_allocation_pointers().unwrap();
    let publication = ReadPublication::builder(&owner).frame(&frame).publish().unwrap();
    let grant = publication.grant(&reader).unwrap();
    let held = HeldStream::new(&reader);

    let panic = thread::scope(|scope| {
        let reader = &reader;
        let worker = scope.spawn(move || {
            let _slice = frame.on(reader.exec()).slice(5, 2).unwrap();
            panic!("injected reader panic");
        });
        worker.join().unwrap_err()
    });
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"injected reader panic"));
    drop(publication);
    assert!(!owner_reuses(&owner, &published), "the grant keeps the storage of the abandoned read");

    assert_blocks_until_released(held, stream_synchronize_count_for_test, move || drop(grant));
    assert!(owner_reuses(&owner, &published));
}
