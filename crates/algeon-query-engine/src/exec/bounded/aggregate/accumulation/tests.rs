//! Cases for the accumulation over resident frames and for the merges of its states.
//!
//! Frames are staged in order on the calling thread, so partition counts, partial aggregates and
//! merges are exact here. The source driver has the same accumulation behind execution lanes and
//! is covered by the native execution tests; the cases here that read a Parquet source check only
//! which states it moves to host memory ahead of a batch.

use std::{
    fs::File,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use arrow::{
    array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, UInt8Array},
    datatypes::{DataType as ArrowDataType, Field, Schema},
    record_batch::RecordBatch,
};
use cudf::testing::{device_copy::device_to_device_copy_count_for_test, run_named_cases};
use parquet::{
    arrow::ArrowWriter,
    file::properties::{EnabledStatistics, WriterProperties},
};
use query_planning::{
    error::{QueryError, QueryErrorCode},
    expr::{AggregateExpr, AggregateFunction, AggregateSpec, Expr, GroupingSetsSpec},
    pipeline::AggregateInputHints,
    source::LocalParquetSource,
};
use query_runtime::runtime::StandaloneConfig;

use super::*;
use crate::exec::bounded::{
    BoundedPartitionTargetPolicy, DataFrame, ExecutionContext, ExecutionMetrics, GpuDataFrame, MemoryControlPolicy,
    aggregate::{
        execute_compiled_bounded_aggregate_from_frame, execute_compiled_bounded_aggregate_from_source_stream,
        execute_compiled_bounded_aggregate_from_stream, final_merge::finalize_merged_state,
    },
    compiled::{
        ResidentFrameStreamPayload, ResidentFrameStreamSource,
        execution_tests::fixtures_parquet::fixture_local_parquet_file, lanes::AggregateLaneDispatch,
    },
    observe_device_memory_bytes, plan_bounded_aggregate_input_local_parquet_source_stream,
};

const MERGE_AGGREGATE_OPERATION: &str = "query_engine.final_merge.aggregate";
const MIB: u64 = 1 << 20;
/// Every budget up to this one gives the smallest aggregate partition target, 128 MiB.
const DEVICE_BUDGET_BYTES: u64 = 4096 * MIB;
const FRAME_ROWS: i64 = 1_000_000;

struct Fixture {
    context: ExecutionContext,
    metrics: ExecutionMetrics,
    device_budget_bytes: u64,
}

impl Fixture {
    fn new(device_budget_bytes: u64) -> Self {
        Self::with_host_spill_limit(device_budget_bytes, 0)
    }

    /// A fixture whose stored batches may take `host_spill_limit_bytes` of host memory.
    fn with_host_spill_limit(device_budget_bytes: u64, host_spill_limit_bytes: u64) -> Self {
        let memory_control_policy =
            MemoryControlPolicy { device_budget_bytes, ..StandaloneConfig::default().memory_control_policy };
        let config = StandaloneConfig { memory_control_policy, host_spill_limit_bytes, ..StandaloneConfig::default() };
        Self {
            context: ExecutionContext::standalone(config).expect("standalone execution context"),
            metrics: ExecutionMetrics::detached("aggregate_accumulation_tests"),
            device_budget_bytes,
        }
    }

    fn attempt(&self) -> BoundedExecutionAttempt<'_> {
        BoundedExecutionAttempt::new(&self.context, self.device_budget_bytes, &self.metrics)
    }

    fn upload(&self, batch: &RecordBatch) -> ResidentGpuFrame {
        upload(&self.context, &self.metrics, batch).expect("frame upload")
    }

    fn merge_aggregate_count(&self) -> usize {
        self.metrics
            .snapshot()
            .budgeted_execution_events
            .iter()
            .filter(|event| event.operation == MERGE_AGGREGATE_OPERATION)
            .count()
    }

    /// Values of `fact` in the recorded strategy decisions whose partition strategy is `strategy`.
    fn partial_facts(&self, strategy: &str, fact: &str) -> Vec<String> {
        self.metrics
            .snapshot()
            .aggregate_strategy_decisions
            .iter()
            .filter(|decision| {
                decision.facts.get("source_adjacent_partition_strategy").map(String::as_str) == Some(strategy)
            })
            .filter_map(|decision| decision.facts.get(fact).cloned())
            .collect()
    }
}

fn upload(context: &ExecutionContext, metrics: &ExecutionMetrics, batch: &RecordBatch) -> Result<ResidentGpuFrame> {
    let runtime = context.runtime()?;
    let frame = GpuDataFrame::new(DataFrame::from_record_batch(&runtime, batch).expect("frame upload"));
    let bytes = observe_device_memory_bytes(&frame, metrics)?;
    Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
}

/// An aggregate over nullable Int64 columns, with SUM, COUNT, MIN and MAX as Int64 and AVG as
/// Float64.
struct Case {
    aggregate: AggregateNode,
    input_schema: ArrowSchemaRef,
    output_schema: ArrowSchemaRef,
}

impl Case {
    /// Every key and every `(function, argument, alias)` argument is an input column.
    fn new(input: &[&str], keys: &[&str], aggregates: &[(AggregateFunction, &str, &str)]) -> Self {
        let int64 = |name: &str| Field::new(name, ArrowDataType::Int64, true);
        let output = keys.iter().map(|key| int64(key)).chain(aggregates.iter().map(|(function, _, alias)| {
            let data_type =
                if *function == AggregateFunction::Avg { ArrowDataType::Float64 } else { ArrowDataType::Int64 };
            Field::new(*alias, data_type, true)
        }));
        let spec = AggregateSpec::new(
            keys.iter().map(|key| Expr::column(*key)).collect(),
            aggregates
                .iter()
                .map(|(function, argument, alias)| AggregateExpr::new(*function, Expr::column(*argument), *alias))
                .collect(),
        );
        Self {
            aggregate: AggregateNode { input: NodeId::from_index_for_test(0), spec },
            input_schema: Arc::new(Schema::new(input.iter().map(|name| int64(name)).collect::<Vec<_>>())),
            output_schema: Arc::new(Schema::new(output.collect::<Vec<_>>())),
        }
    }

    /// `SELECT DISTINCT src, dst`.
    fn distinct_pairs() -> Self {
        Self::new(&["src", "dst"], &["src", "dst"], &[])
    }

    /// SUM, MIN, MAX and COUNT of `v` per `k`, whose partial states are all integers.
    fn states() -> Self {
        Self::new(
            &["k", "v"],
            &["k"],
            &[
                (AggregateFunction::Sum, "v", "total"),
                (AggregateFunction::Min, "v", "low"),
                (AggregateFunction::Max, "v", "high"),
                (AggregateFunction::Count, "v", "n"),
            ],
        )
    }

    fn target(&self) -> Arc<AggregateTarget> {
        AggregateTarget::new(NodeId::from_index_for_test(1), &self.aggregate, &self.input_schema, &self.output_schema)
            .expect("aggregate target")
    }

    fn batch(&self, columns: Vec<ArrayRef>) -> RecordBatch {
        RecordBatch::try_new(Arc::clone(&self.input_schema), columns).expect("input batch")
    }

    /// Aggregates `batches`, uploaded one per pull, from a producer that declares `declared_rows`.
    fn aggregate_stream(
        &self,
        execution: &mut BoundedExecutionAttempt<'_>,
        batches: Vec<RecordBatch>,
        declared_rows: i64,
    ) -> Vec<RecordBatch> {
        let inputs = ResidentFrameStreamPayload::from_producer(
            None,
            None,
            declared_rows as u64,
            self.input_schema.fields().len(),
            Box::new(UploadedFrames(batches.into_iter())),
        );
        let output = execute_compiled_bounded_aggregate_from_stream(
            execution,
            NodeId::from_index_for_test(1),
            &self.aggregate,
            &self.input_schema,
            &self.output_schema,
            inputs,
            false,
        )
        .expect("aggregate");
        download(execution, output)
    }
}

struct UploadedFrames(std::vec::IntoIter<RecordBatch>);

impl ResidentFrameStreamSource for UploadedFrames {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let batch = self.0.next()?;
        Some(upload(execution.context(), execution.metrics(), &batch))
    }
}

fn download(execution: &mut BoundedExecutionAttempt<'_>, output: CompiledGpuResource) -> Vec<RecordBatch> {
    output
        .into_resident_frames(execution)
        .expect("output frames")
        .into_iter()
        .map(|frame| frame.frame.frame().to_record_batch().expect("output download"))
        .collect()
}

fn int64(values: impl Iterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}

fn int64_column<'batch>(batch: &'batch RecordBatch, name: &str) -> &'batch Int64Array {
    let column = batch.column_by_name(name).expect("output column");
    column.as_any().downcast_ref::<Int64Array>().expect("int64 output")
}

fn non_null_rows<const WIDTH: usize>(batch: &RecordBatch, names: [&str; WIDTH]) -> impl Iterator<Item = [i64; WIDTH]> {
    let columns = names.map(|name| {
        let column = int64_column(batch, name);
        assert_eq!(column.null_count(), 0, "NULL in {name}");
        column.values()
    });
    (0..batch.num_rows()).map(move |row| columns.map(|column| column[row]))
}

fn sorted_rows<const WIDTH: usize>(batches: &[RecordBatch], names: [&str; WIDTH]) -> Vec<[i64; WIDTH]> {
    let mut rows = batches.iter().flat_map(|batch| non_null_rows(batch, names)).collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn assert_dense_rows<'batch, const WIDTH: usize>(
    batches: impl IntoIterator<Item = &'batch RecordBatch>,
    names: [&str; WIDTH],
    keys: Range<i64>,
    expected: impl Fn(i64) -> [i64; WIDTH],
) {
    let mut seen = vec![false; (keys.end - keys.start) as usize];
    for batch in batches {
        for row in non_null_rows(batch, names) {
            let key = row[0];
            assert!(keys.contains(&key), "key {key} outside {keys:?}");
            let present = &mut seen[(key - keys.start) as usize];
            assert!(!*present, "duplicate key {key}");
            *present = true;
            assert_eq!(row, expected(key), "{names:?} at key {key}");
        }
    }
    if let Some(missing) = seen.iter().position(|present| !present) {
        panic!("missing key {}", keys.start + missing as i64);
    }
}

/// Frame `index` of a pair stream in which every frame holds the same `FRAME_ROWS` pairs, 16 MB.
/// Only an aggregate across frames removes the copies.
fn pair_frame(case: &Case) -> RecordBatch {
    case.batch(vec![int64(0..FRAME_ROWS), int64((0..FRAME_ROWS).map(|row| row + 1_000_000_000))])
}

fn assert_each_pair_once(batches: &[RecordBatch]) {
    assert_dense_rows(batches, ["src", "dst"], 0..FRAME_ROWS, |key| [key, key + 1_000_000_000]);
}

/// Twelve 16 MB frames are pulled before the first one is cut, and need two partitions of the
/// 128 MiB target. Each partition is aggregated once, over the slices of all frames, so the partial
/// states already are the result and no merge aggregate runs.
fn distinct_keys_are_cut_for_the_whole_input_and_aggregated_once_per_partition() {
    let case = Case::distinct_pairs();
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let mut execution = fixture.attempt();
    let frames = 12;
    let batches = vec![pair_frame(&case); frames];
    let output = case.aggregate_stream(&mut execution, batches, frames as i64 * FRAME_ROWS);
    assert_each_pair_once(&output);

    assert_eq!(fixture.partial_facts("group_key", "source_adjacent_partition_count"), ["2", "2"]);
    assert_eq!(fixture.partial_facts("group_key", "source_adjacent_max_partition_fan_in"), ["12", "12"]);
    let metrics = fixture.metrics.snapshot();
    assert_eq!(metrics.partial_aggregate_input_rows, frames as u64 * FRAME_ROWS as u64);
    assert_eq!(metrics.partial_aggregate_rows, FRAME_ROWS as u64);
    assert_eq!(fixture.merge_aggregate_count(), 0);
    let usage = execution.batches().expect("coordinator attempt").usage();
    assert_eq!((usage.batches, usage.stored_bytes, usage.retained_state_bytes), (0, 0, 0));
}

/// Waiting slices may hold 128 MiB of a 1 GiB grant uncharged. With the retained-state share taken
/// by another holder, the ninth 16 MB frame therefore aggregates a partition early. The result
/// does not change, and the copies that two partial aggregates of one partition keep are merged.
/// The share belongs to the attempt, so a holder in another fragment of it takes the same share.
/// A HOST share that could hold every stored batch leaves the charge as it is.
fn waiting_slices_are_aggregated_early_when_the_share_refuses_them() {
    let case = Case::distinct_pairs();
    let budget = 1024 * MIB;
    for (holder, host_spill_limit, partials) in [
        (None, 0, 2),
        (Some(ShareHolder::SameFragment), 0, 3),
        (Some(ShareHolder::OtherFragment), 0, 3),
        (Some(ShareHolder::SameFragment), 1024 * MIB, 3),
    ] {
        let fixture = Fixture::with_host_spill_limit(budget, host_spill_limit);
        let mut execution = fixture.attempt();
        let lease = fixture.context.try_acquire_attempt_work_lease(|| None).expect("work lease").expect("lease");
        let other_fragment = BoundedExecutionAttempt::new(lease.context(), budget, &fixture.metrics);
        let holder_fragment = if holder == Some(ShareHolder::OtherFragment) { &other_fragment } else { &execution };
        let mut other_holder = holder_fragment.batches().expect("coordinator attempt").charge(HoldShare::RetainedState);
        if holder.is_some() {
            assert!(other_holder.try_resize(other_holder.limit_bytes()));
        }
        let frames = 12;
        let output = case.aggregate_stream(&mut execution, vec![pair_frame(&case); frames], frames as i64 * FRAME_ROWS);
        assert_each_pair_once(&output);
        let metrics = fixture.metrics.snapshot();
        let case = format!("holder: {holder:?}, HOST limit: {host_spill_limit}");
        assert_eq!(metrics.partial_aggregate_count, partials, "{case}");
        assert_eq!(metrics.host_spilled_batches, 0, "{case}: a 1 GiB grant holds every batch");
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ShareHolder {
    SameFragment,
    OtherFragment,
}

/// Six 16 MB frames of unique keys fit one 128 MiB partition, but four SUMs beside each key make
/// their partial state about 2.5 times as large, which needs two.
fn partitions_are_sized_for_the_wider_of_input_and_partial_state() {
    let sums = ["s0", "s1", "s2", "s3"];
    let case = Case::new(&["k", "v"], &["k"], &sums.map(|alias| (AggregateFunction::Sum, "v", alias)));
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let frames = 6;
    let batches = (0..frames)
        .map(|index| {
            let rows = index * FRAME_ROWS..(index + 1) * FRAME_ROWS;
            case.batch(vec![int64(rows.clone()), int64(rows)])
        })
        .collect();
    let output = case.aggregate_stream(&mut fixture.attempt(), batches, frames * FRAME_ROWS);
    assert_eq!(fixture.partial_facts("group_key", "source_adjacent_partition_count"), ["2", "2"]);
    assert_dense_rows(&output, ["k", "s0", "s1", "s2", "s3"], 0..frames * FRAME_ROWS, |key| [key; 5]);
}

/// A join declares its probe rows and can return far fewer. The frames that may wait uncharged,
/// 128 MiB of a 1 GiB grant, are pulled before the first one is cut, and their bytes size the
/// partitions.
fn pulled_frames_size_the_partitions_whatever_rows_the_producer_declares() {
    let case = Case::distinct_pairs();
    for (frames, partitions) in [(4, "1"), (12, "2")] {
        let fixture = Fixture::new(1024 * MIB);
        let batches = vec![pair_frame(&case); frames];
        let output = case.aggregate_stream(&mut fixture.attempt(), batches, 1000 * FRAME_ROWS);
        assert_each_pair_once(&output);
        let counts = fixture.partial_facts("group_key", "source_adjacent_partition_count");
        assert!(!counts.is_empty() && counts.iter().all(|count| count == partitions), "{counts:?}");
    }
}

/// Frames whose four keys repeat are each reduced to one partial state, and the states merge.
fn repeated_keys_are_reduced_per_frame_and_merged() {
    let case =
        Case::new(&["k", "v"], &["k"], &[(AggregateFunction::Sum, "v", "total"), (AggregateFunction::Count, "v", "n")]);
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let frames = 3;
    let all_rows = frames * FRAME_ROWS;
    let batches = (0..frames)
        .map(|index| {
            let rows = index * FRAME_ROWS..(index + 1) * FRAME_ROWS;
            case.batch(vec![int64(rows.clone().map(|row| row % 4)), int64(rows)])
        })
        .collect();
    let output = case.aggregate_stream(&mut fixture.attempt(), batches, all_rows);
    let expected = (0..4)
        .map(|key| {
            let group = (0..all_rows).filter(|row| row % 4 == key);
            [key, group.clone().sum(), group.count() as i64]
        })
        .collect::<Vec<_>>();
    assert_eq!(sorted_rows(&output, ["k", "total", "n"]), expected);
    assert_eq!(fixture.partial_facts("local_reduction", "output_group_count"), ["4", "4", "4"]);
    assert_eq!(fixture.merge_aggregate_count(), 1);
}

/// A rolled-up key belongs to several input partitions, so each partition's states are cut again
/// by the state keys, which include the grouping id. NULL keys of the input stay apart from the
/// NULLs a grouping set writes.
fn grouping_sets_merge_rolled_up_groups_across_input_partitions() {
    let mut case = Case::new(
        &["k", "tag", "v"],
        &["k", "tag"],
        &[
            (AggregateFunction::Sum, "v", "total"),
            (AggregateFunction::Count, "v", "n"),
            (AggregateFunction::Avg, "v", "mean"),
        ],
    );
    // GROUPING SETS ((k, tag), (tag), ()).
    let masks = vec![vec![false, false], vec![true, false], vec![true, true]];
    case.aggregate.spec = case.aggregate.spec.with_grouping_sets(GroupingSetsSpec::new(masks, "__grouping_id"));
    let mut fields = case.output_schema.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
    fields.insert(2, Field::new("__grouping_id", ArrowDataType::UInt8, false));
    case.output_schema = Arc::new(Schema::new(fields));

    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let frames = 3;
    let frame = case.batch(vec![
        int64(0..FRAME_ROWS),
        Arc::new(Int64Array::from_iter((0..FRAME_ROWS).map(|row| (row % 3 > 0).then_some(row % 3)))),
        int64((0..FRAME_ROWS).map(|row| row % 5)),
    ]);
    let output = case.aggregate_stream(&mut fixture.attempt(), vec![frame; frames as usize], frames * FRAME_ROWS);
    // A grouping-sets partial records no strategy facts, so the counts come from the merge.
    let snapshot = fixture.metrics.snapshot();
    let merge = &snapshot.aggregate_strategy_decisions.first().expect("merge facts").facts;
    let merge_fact = |name: &str| merge.get(name).map(String::as_str);
    assert_eq!(merge_fact("partitioned_merge_partition_count"), Some("3"));
    assert_eq!(merge_fact("partitioned_merge_max_partition_fan_in"), Some("3"));

    let mut rolled_up = Vec::new();
    let mut detail_rows = 0;
    for batch in &output {
        let ids = batch.column_by_name("__grouping_id").expect("grouping id");
        let ids = ids.as_any().downcast_ref::<UInt8Array>().expect("uint8 grouping id").clone();
        let means = batch.column_by_name("mean").expect("mean");
        let means = means.as_any().downcast_ref::<Float64Array>().expect("float64 mean").clone();
        let columns = ["k", "tag", "total", "n"].map(|name| int64_column(batch, name));
        for row in 0..batch.num_rows() {
            let [k, tag, total, n] = columns.map(|column| column.is_valid(row).then(|| column.value(row)));
            let (total, n) = (total.expect("sum"), n.expect("count"));
            assert_eq!(means.value(row), total as f64 / n as f64);
            if ids.value(row) == 0 {
                let k = k.expect("detail key");
                assert_eq!((tag, total, n), ((k % 3 > 0).then_some(k % 3), frames * (k % 5), frames));
                detail_rows += 1;
            } else {
                assert_eq!(k, None);
                rolled_up.push((ids.value(row), tag, total, n));
            }
        }
    }
    assert_eq!(detail_rows, FRAME_ROWS);
    rolled_up.sort_unstable();
    let group = |keep: &dyn Fn(i64) -> bool| {
        let rows = (0..FRAME_ROWS).filter(|row| keep(*row));
        (frames * rows.clone().map(|row| row % 5).sum::<i64>(), frames * rows.count() as i64)
    };
    let by_tag = |tag: i64| group(&|row| row % 3 == tag);
    let all = group(&|_| true);
    let expected = vec![
        (rolled_up[0].0, None, by_tag(0).0, by_tag(0).1),
        (rolled_up[0].0, Some(1), by_tag(1).0, by_tag(1).1),
        (rolled_up[0].0, Some(2), by_tag(2).0, by_tag(2).1),
        (rolled_up[3].0, None, all.0, all.1),
    ];
    assert_eq!(rolled_up, expected);
    assert_ne!(rolled_up[0].0, rolled_up[3].0);
}

/// A resident frame larger than one partition target is cut by its keys. Each partition's partial
/// state holds every row of its groups, so no merge aggregate runs.
fn a_large_frame_is_aggregated_by_partition_without_a_merge() {
    // 9M rows of two Int64 columns are 144 MB, two partitions of the 128 MiB target.
    let (input_rows, distinct_keys) = (9_000_000i64, 6_000_000i64);
    let case = Case::new(&["k", "v"], &["k"], &[]);
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let mut execution = fixture.attempt();
    let input =
        fixture.upload(&case.batch(vec![int64((0..input_rows).map(|row| row % distinct_keys)), int64(0..input_rows)]));
    let output = execute_compiled_bounded_aggregate_from_frame(
        &mut execution,
        NodeId::from_index_for_test(1),
        &case.aggregate,
        &case.input_schema,
        &case.output_schema,
        input,
        false,
    )
    .expect("partitioned aggregate");
    let output = download(&mut execution, output);
    assert_dense_rows(&output, ["k"], 0..distinct_keys, |key| [key]);
    assert_eq!(fixture.partial_facts("group_key", "source_adjacent_partition_count"), ["2", "2"]);
    assert_eq!(fixture.merge_aggregate_count(), 0);
}

/// Partial state with one row per key: total = low = high = key, and n = 1.
fn partial_state(keys: impl IntoIterator<Item = i64>) -> RecordBatch {
    let keys = keys.into_iter().collect::<Vec<_>>();
    let counts = Arc::new(Int32Array::from(vec![1; keys.len()])) as ArrayRef;
    let key = int64(keys.into_iter());
    let columns = ["k", "total", "low", "high"].map(|name| (name, Arc::clone(&key)));
    RecordBatch::try_from_iter(columns.into_iter().chain([("n", counts)])).expect("partial state")
}

/// States of `case` over `partition_count` partitions, driven without an accumulation.
struct StateMerge<'a> {
    case: Case,
    fixture: &'a Fixture,
    execution: BoundedExecutionAttempt<'a>,
    states: PartitionStates,
    /// Every slice is cut for the planned count, as on a lane that took it before the count grew.
    planned_partition_count: usize,
}

impl<'a> StateMerge<'a> {
    fn new(fixture: &'a Fixture, partition_count: usize) -> Self {
        let case = Case::states();
        let execution = fixture.attempt();
        let store = execution.batches().expect("coordinator attempt").clone();
        let states = PartitionStates::new(&execution, case.target(), store, partition_count);
        Self { case, fixture, execution, states, planned_partition_count: partition_count }
    }

    fn push(&mut self, partition: usize, state: &RecordBatch) {
        let slices = vec![PartitionRows { partition, frame: self.fixture.upload(state) }];
        let states = PartitionSlices { partition_count: self.planned_partition_count, slices };
        self.states.push(&mut self.execution, states).expect("state slice");
    }

    fn finish(mut self) -> Vec<(usize, RecordBatch)> {
        let merged = self.states.into_merged(&mut self.execution).expect("merged states");
        let target = self.case.target();
        merged
            .partitions
            .into_iter()
            .map(|(partition, state)| {
                let state = state.pin(self.execution.metrics()).expect("pinned state").frame().clone();
                let output = finalize_merged_state(&mut self.execution, &target, state).expect("output rows");
                let batch = output.frame.frame().to_record_batch().expect("output download");
                (partition, batch)
            })
            .collect()
    }
}

const STATE_COLUMNS: [&str; 5] = ["k", "total", "low", "high", "n"];

fn merged_row(key: i64, copies: i64) -> [i64; 5] {
    [key, key * copies, key, key, copies]
}

fn assert_overlapping_slices(merged: &[(usize, RecordBatch)], partitions: usize, half: i64) {
    assert_eq!(merged.len(), partitions);
    for (index, (partition, batch)) in merged.iter().enumerate() {
        assert_eq!(*partition, index);
        let first = index as i64 * 4 * half;
        let overlap = first + half..first + 3 * half;
        assert_dense_rows([batch], STATE_COLUMNS, first..first + 4 * half, |key| {
            merged_row(key, if overlap.contains(&key) { 2 } else { 1 })
        });
    }
}

/// A lone slice of a partition has unique keys and needs no merge aggregate. Two slices of one
/// partition can share a key and need one.
fn only_partitions_with_several_slices_run_a_merge_aggregate() {
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let mut merge = StateMerge::new(&fixture, 3);
    merge.push(0, &partial_state([1, 3]));
    merge.push(2, &partial_state([2, 4]));
    merge.push(2, &partial_state([4, 6]));
    let merged = merge
        .finish()
        .into_iter()
        .map(|(partition, batch)| (partition, sorted_rows(&[batch], STATE_COLUMNS)))
        .collect::<Vec<_>>();
    assert_eq!(
        merged,
        vec![
            (0, vec![merged_row(1, 1), merged_row(3, 1)]),
            (2, vec![merged_row(2, 1), merged_row(4, 2), merged_row(6, 1)]),
        ]
    );
    assert_eq!(fixture.merge_aggregate_count(), 1);
}

/// Three overlapping 21 MB slices stay below one 128 MiB partition target and merge once, when the
/// input ends. They pass the 16 MiB that slices may hold without a charge, so with the share taken
/// the partition folds before the end, and its merged state is aggregated again. A HOST share that
/// could hold the slices waives their charge, and one they outgrow does not.
fn slices_below_one_target_fold_once_while_the_share_holds_them() {
    let (slice_rows, half) = (600_000i64, 300_000i64);
    for (share_taken, host_spill_limit, merge_aggregates) in
        [(false, 0, 1), (true, 0, 2), (true, 1024 * MIB, 1), (true, 32 * MIB, 2)]
    {
        let fixture = Fixture::with_host_spill_limit(DEVICE_BUDGET_BYTES, host_spill_limit);
        let mut merge = StateMerge::new(&fixture, 1);
        let mut other_holder = merge.execution.batches().expect("coordinator attempt").charge(HoldShare::RetainedState);
        if share_taken {
            assert!(other_holder.try_resize(other_holder.limit_bytes()));
        }
        for start in [0, half, 2 * half] {
            merge.push(0, &partial_state(start..start + slice_rows));
        }
        let case = format!("share taken: {share_taken}, HOST limit: {host_spill_limit}");
        assert_overlapping_slices(&merge.finish(), 1, half);
        assert_eq!(fixture.merge_aggregate_count(), merge_aggregates, "{case}");
        assert_eq!(fixture.metrics.snapshot().host_spilled_batches, 0, "{case}");
    }
}

/// Four partitions of three overlapping 21 MB partial states nearly fill a 288 MiB grant, so the
/// merge of each partition is rejected by the query cap. The rejection moves states of the
/// partitions merged later to host memory, the merge runs again, and every state comes back when
/// its merge or its finalization reads it. No partition is cut again, and the output is exact.
fn states_that_outgrow_the_grant_wait_in_host_memory_and_come_back() {
    let (slice_rows, half) = (600_000i64, 300_000i64);
    let fixture = Fixture::with_host_spill_limit(288 * MIB, 1024 * MIB);
    let partitions = 4;
    let mut merge = StateMerge::new(&fixture, partitions);
    for partition in 0..partitions {
        let first = partition as i64 * 4 * half;
        for start in [first, first + half, first + 2 * half] {
            merge.push(partition, &partial_state(start..start + slice_rows));
        }
    }
    assert_overlapping_slices(&merge.finish(), partitions, half);
    let metrics = fixture.metrics.snapshot();
    assert!(metrics.host_spilled_bytes > 0 && metrics.host_restored_bytes > 0, "{metrics:?}");
    let usage = fixture.context.attempt_batches().usage();
    assert_eq!((usage.batches, usage.stored_bytes, usage.host_bytes), (0, 0, 0));
}

/// One partition was planned and the states outgrow it: after two folds its merged state passes
/// twice the 128 MiB target. The count rises, and the slice that had not been stored yet, the
/// merged state and the later slices are cut for the new count.
fn a_partition_that_outgrows_its_target_is_cut_again() {
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let target = BoundedPartitionTargetPolicy::default().aggregate_partition_target_bytes(DEVICE_BUDGET_BYTES);
    // A partial state row has 36 bytes, so each slice alone fills the target.
    let slice_rows = (target / 36 + 1) as i64;
    let mut merge = StateMerge::new(&fixture, 1);
    for slice in 0..3 {
        merge.push(0, &partial_state(slice * slice_rows..(slice + 1) * slice_rows));
    }
    let partition_count = merge.states.partition_count();
    assert!(partition_count > 1);
    // Keys of every earlier slice come back, so states cut before and after the growth must meet.
    merge.push(0, &partial_state((0..3 * slice_rows).step_by(1000)));

    let merged = merge.finish();
    assert!(merged.iter().all(|(partition, _)| *partition < partition_count));
    let batches = merged.iter().map(|(_, batch)| batch);
    assert_dense_rows(batches, STATE_COLUMNS, 0..3 * slice_rows, |key| {
        merged_row(key, if key % 1000 == 0 { 2 } else { 1 })
    });
}

/// A cut for a higher partition count that fails leaves every state stored: here the first state
/// lacks the key column, so its hash partition fails before any state was cut.
fn a_failed_cut_leaves_every_state_stored() {
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let mut merge = StateMerge::new(&fixture, 1);
    let keyless = RecordBatch::try_from_iter([("other", int64(0..4))]).expect("keyless state");
    merge.push(0, &keyless);
    merge.push(0, &partial_state(0..4));
    let store = merge.execution.batches().expect("coordinator attempt").clone();
    let before = store.usage();
    assert_eq!(before.batches, 2);

    merge.states.partition_again(&mut merge.execution, 2).expect_err("the keyless state cannot be cut");
    let after = store.usage();
    assert_eq!((after.batches, after.stored_bytes), (before.batches, before.stored_bytes));
}

/// Lanes stage several pieces before the first one is committed. The first commit fixes three
/// partitions, and the pieces that proposed a single one are cut for them, whether they were
/// reduced or not.
fn pieces_staged_before_the_first_commit_are_cut_for_its_counts() {
    let case = Case::distinct_pairs();
    let fixture = Fixture::new(DEVICE_BUDGET_BYTES);
    let mut execution = fixture.attempt();
    let target = case.target();
    let pieces = [(InputTreatment::Partition, 20), (InputTreatment::Partition, 1), (InputTreatment::Reduce, 1)].map(
        |(treatment, whole)| {
            let piece = InputPiece { rows: fixture.upload(&pair_frame(&case)), source: None };
            let counts = CountSource::Open(InputShare { part: 1, whole });
            stage_piece(&mut execution, &target, piece, treatment, counts).expect("staged piece").expect("rows")
        },
    );
    let mut accumulation = AggregateAccumulation::new(&execution, &target).expect("accumulation");
    for piece in pieces {
        accumulation.commit_piece(&mut execution, piece).expect("committed piece");
        assert_eq!(accumulation.counts(), Some(PartitionCounts { inputs: 3, states: 3 }));
    }
    let output = accumulation.finish(&mut execution, None, false).expect("aggregate");
    assert_each_pair_once(&download(&mut execution, output));
}

/// An accumulation that is dropped before it finishes, as after a failure or a cancellation,
/// leaves no batch and no charge in the attempt.
fn an_abandoned_accumulation_leaves_the_store_empty() {
    let case = Case::distinct_pairs();
    let fixture = Fixture::new(1024 * MIB);
    let mut execution = fixture.attempt();
    let store = execution.batches().expect("coordinator attempt").clone();
    let mut accumulation = AggregateAccumulation::new(&execution, &case.target()).expect("accumulation");
    for _ in 0..10 {
        let frame = fixture.upload(&pair_frame(&case));
        let share = InputShare { part: 1, whole: 10 };
        accumulation.push_frame(&mut execution, frame, share).expect("pushed frame");
    }
    let usage = store.usage();
    assert!(usage.stored_bytes > 128 * MIB && usage.retained_state_bytes > 0, "{usage:?}");
    drop(accumulation);
    let usage = store.usage();
    assert_eq!((usage.batches, usage.stored_bytes, usage.retained_state_bytes), (0, 0, 0));
}

/// Where the slices of the input partitions wait before the coordinator takes them out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceHome {
    /// On the device, with no HOST share.
    Device,
    Host,
    /// In host memory, while another stored batch fills the grant, so that the query cap rejects the
    /// first restore.
    HostUnderFullGrant,
}

/// Commits `pieces` frames of the same pairs, cut for two input partitions, and moves the slices to
/// `home`. Returns the accumulation with the batch that fills the grant, if any.
fn waiting_partitions(
    case: &Case,
    fixture: &Fixture,
    pieces: usize,
    home: SliceHome,
) -> (AggregateAccumulation, Option<StoredBatch>) {
    let mut execution = fixture.attempt();
    let target = case.target();
    let mut accumulation = AggregateAccumulation::new(&execution, &target).expect("accumulation");
    for _ in 0..pieces {
        let piece = InputPiece { rows: fixture.upload(&pair_frame(case)), source: None };
        let counts = match accumulation.counts() {
            Some(counts) => CountSource::Fixed(counts),
            None => CountSource::Open(InputShare { part: 1, whole: 20 }),
        };
        let piece = stage_piece(&mut execution, &target, piece, InputTreatment::Partition, counts);
        accumulation
            .commit_piece(&mut execution, piece.expect("staged piece").expect("rows"))
            .expect("committed piece");
    }
    assert_eq!(accumulation.counts(), Some(PartitionCounts { inputs: 2, states: 2 }));
    if home == SliceHome::Device {
        return (accumulation, None);
    }
    execution.evict(u64::MAX, Spare::UsedBefore(NextUse::new(0, 0))).expect("the slices move");
    let store = execution.batches().expect("coordinator attempt");
    let usage = store.usage();
    assert!(usage.stored_bytes == 0 && usage.host_bytes > 0, "{usage:?}");
    let filler = (home == SliceHome::HostUnderFullGrant).then(|| {
        let rows = (fixture.device_budget_bytes - 2 * MIB) / 8;
        let filler = fixture.upload(&RecordBatch::try_from_iter([("v", int64(0..rows as i64))]).expect("filler"));
        let bytes = filler.device_bytes();
        store.insert(filler.frame, bytes, next_use(BatchKind::OutputState, 0))
    });
    (accumulation, filler)
}

/// Aggregates the waiting partitions on lanes, as the source driver does after its last batch. With
/// `fail_after_first` the coordinator fails once it handed out the first partition. Returns the
/// query-cap rejections during each take-out.
fn aggregate_waiting_partitions(
    case: &Case,
    fixture: &Fixture,
    accumulation: &mut AggregateAccumulation,
    fail_after_first: bool,
) -> Result<Vec<u64>> {
    let target = case.target();
    let coordinator = fixture.context.runtime()?.stream().identity();
    let rejections = || fixture.metrics.snapshot().retry_resource_exhausted_count;
    let mut take_outs = Vec::new();
    AggregateLaneDispatch::with_available_lanes(&mut fixture.attempt(), |dispatch, execution| {
        dispatch.execute_work(
            execution,
            accumulation,
            |accumulation, execution| {
                if fail_after_first && take_outs.len() == 1 {
                    let operation = "query_engine.aggregate.accumulation_test_take_out";
                    return Err(QueryError::new(QueryErrorCode::InvalidPlan, operation, "the next input failed"));
                }
                let Some(partition) = accumulation.take_waiting_partition() else { return Ok(None) };
                let before = rejections();
                let partition = partition.take_out(execution)?;
                take_outs.push(rejections() - before);
                Ok(Some(partition))
            },
            move |execution, partition| {
                let lane = execution.context().runtime()?;
                assert_ne!(lane.stream().identity(), coordinator, "the partition runs on a lane");
                assert!(partition.uses_stream(lane.stream()), "the coordinator moved the slices to the lane");
                reduce_partition(execution, &target, partition)
            },
            |accumulation, execution, states| accumulation.commit_partition(execution, states),
        )
    })?;
    Ok(take_outs)
}

/// The coordinator takes the slices of an input partition out of the store, from either memory, and a
/// lane aggregates them in the buffers they came in, whether the partition has one slice or several. A
/// restore that the query cap rejects runs again once another stored batch moved to host memory.
fn input_partitions_leave_the_store_for_their_lanes() {
    let case = Case::distinct_pairs();
    for pieces in [1, 3] {
        for (home, host_spill_limit) in
            [(SliceHome::Device, 0), (SliceHome::Host, 1024 * MIB), (SliceHome::HostUnderFullGrant, 1024 * MIB)]
        {
            let name = format!("{pieces} pieces, {home:?}");
            let fixture = Fixture::with_host_spill_limit(256 * MIB, host_spill_limit);
            let (mut accumulation, filler) = waiting_partitions(&case, &fixture, pieces, home);
            let copies_before = device_to_device_copy_count_for_test();
            let take_outs = aggregate_waiting_partitions(&case, &fixture, &mut accumulation, false)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(device_to_device_copy_count_for_test(), copies_before, "{name}: no lane copies its input");
            let rejected_first = u64::from(home == SliceHome::HostUnderFullGrant);
            assert_eq!(take_outs, [rejected_first, 0], "{name}");
            let fan_in = pieces.to_string();
            let fan_ins = fixture.partial_facts("group_key", "source_adjacent_max_partition_fan_in");
            assert_eq!(fan_ins, [fan_in.as_str(); 2], "{name}");
            let metrics = fixture.metrics.snapshot();
            let slices = 2 * pieces as u64;
            let spilled = if home == SliceHome::Device { 0 } else { slices + rejected_first };
            assert_eq!(metrics.host_spilled_batches, spilled, "{name}");

            drop(filler);
            let mut execution = fixture.attempt();
            let output = accumulation.finish(&mut execution, None, false).expect("aggregate");
            assert_each_pair_once(&download(&mut execution, output));
            let usage = fixture.context.attempt_batches().usage();
            let left = (usage.batches, usage.stored_bytes, usage.host_bytes, usage.retained_state_bytes);
            assert_eq!(left, (0, 0, 0, 0), "{name}");
        }
    }
}

/// A dispatch that fails while a lane owns the first partition leaves the store to the accumulation,
/// and dropping that leaves nothing on the device or in host memory.
fn a_dispatch_that_fails_after_a_take_out_leaves_the_store_empty() {
    let case = Case::distinct_pairs();
    for (home, host_spill_limit) in [(SliceHome::Device, 0), (SliceHome::Host, 1024 * MIB)] {
        let fixture = Fixture::with_host_spill_limit(256 * MIB, host_spill_limit);
        let (mut accumulation, _) = waiting_partitions(&case, &fixture, 3, home);
        let error =
            aggregate_waiting_partitions(&case, &fixture, &mut accumulation, true).expect_err("the second input fails");
        assert_eq!(error.code(), QueryErrorCode::InvalidPlan, "{home:?}");
        let store = fixture.context.attempt_batches();
        assert_eq!(store.usage().batches, 3, "{home:?}: the slices of the first partition left the store");
        drop(accumulation);
        let usage = store.usage();
        let left = (usage.batches, usage.stored_bytes, usage.host_bytes, usage.retained_state_bytes);
        assert_eq!(left, (0, 0, 0, 0), "{home:?}");
    }
}

/// How an input stream ends after its frames.
#[derive(Debug, Clone, Copy)]
enum InputEnd {
    Error,
    Cancellation,
    Panic,
}

/// Uploads its frames, moves every stored batch it can to host memory, then ends as `end` says.
struct FailingFrames {
    frames: std::vec::IntoIter<RecordBatch>,
    end: InputEnd,
}

impl ResidentFrameStreamSource for FailingFrames {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        if let Some(batch) = self.frames.next() {
            return Some(upload(execution.context(), execution.metrics(), &batch));
        }
        let operation = "query_engine.aggregate.accumulation_test_input";
        if let Err(error) = execution.evict(u64::MAX, Spare::UsedBefore(NextUse::new(0, 0))) {
            return Some(Err(error));
        }
        Some(match self.end {
            InputEnd::Error => Err(QueryError::new(QueryErrorCode::InvalidPlan, operation, "the input failed")),
            InputEnd::Cancellation => {
                execution.context().cancellation().cancel();
                Err(execution.context().check_cancellation(operation).expect_err("the query is cancelled"))
            },
            InputEnd::Panic => panic!("the input panicked"),
        })
    }
}

/// An aggregate whose input fails, is cancelled or panics after ten 16 MB frames, more than wait
/// uncharged, leaves no batch, no charge and no host bytes in the attempt's store, also when
/// batches wait in host memory.
fn a_failed_aggregate_leaves_the_store_empty() {
    let case = Case::distinct_pairs();
    for end in [InputEnd::Error, InputEnd::Cancellation, InputEnd::Panic] {
        let fixture = Fixture::with_host_spill_limit(1024 * MIB, 1024 * MIB);
        let frames = 10;
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut execution = fixture.attempt();
            let inputs = ResidentFrameStreamPayload::from_producer(
                None,
                None,
                (frames * FRAME_ROWS) as u64,
                case.input_schema.fields().len(),
                Box::new(FailingFrames { frames: vec![pair_frame(&case); frames as usize].into_iter(), end }),
            );
            execute_compiled_bounded_aggregate_from_stream(
                &mut execution,
                NodeId::from_index_for_test(1),
                &case.aggregate,
                &case.input_schema,
                &case.output_schema,
                inputs,
                false,
            )
            .map(|_| ())
        }));
        assert!(!matches!(result, Ok(Ok(()))), "{end:?} ends the aggregate");
        let usage = fixture.context.attempt_batches().usage();
        assert!(usage.pins > 0, "{end:?}: the frames were stored and read");
        assert!(fixture.metrics.snapshot().host_spilled_batches > 0, "{end:?}: batches waited in host memory");
        let left = (usage.batches, usage.stored_bytes, usage.host_bytes, usage.retained_state_bytes);
        assert_eq!(left, (0, 0, 0, 0), "{end:?}");
    }
}

#[test]
fn accumulation_cases() {
    run_named_cases(&[
        (
            "exec::bounded::aggregate::accumulation::tests::distinct_keys_are_cut_for_the_whole_input_and_aggregated_once_per_partition",
            distinct_keys_are_cut_for_the_whole_input_and_aggregated_once_per_partition,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::waiting_slices_are_aggregated_early_when_the_share_refuses_them",
            waiting_slices_are_aggregated_early_when_the_share_refuses_them,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::partitions_are_sized_for_the_wider_of_input_and_partial_state",
            partitions_are_sized_for_the_wider_of_input_and_partial_state,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::pulled_frames_size_the_partitions_whatever_rows_the_producer_declares",
            pulled_frames_size_the_partitions_whatever_rows_the_producer_declares,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::repeated_keys_are_reduced_per_frame_and_merged",
            repeated_keys_are_reduced_per_frame_and_merged,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::grouping_sets_merge_rolled_up_groups_across_input_partitions",
            grouping_sets_merge_rolled_up_groups_across_input_partitions,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::a_large_frame_is_aggregated_by_partition_without_a_merge",
            a_large_frame_is_aggregated_by_partition_without_a_merge,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::only_partitions_with_several_slices_run_a_merge_aggregate",
            only_partitions_with_several_slices_run_a_merge_aggregate,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::slices_below_one_target_fold_once_while_the_share_holds_them",
            slices_below_one_target_fold_once_while_the_share_holds_them,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::a_partition_that_outgrows_its_target_is_cut_again",
            a_partition_that_outgrows_its_target_is_cut_again,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::states_that_outgrow_the_grant_wait_in_host_memory_and_come_back",
            states_that_outgrow_the_grant_wait_in_host_memory_and_come_back,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::a_failed_cut_leaves_every_state_stored",
            a_failed_cut_leaves_every_state_stored,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::a_failed_aggregate_leaves_the_store_empty",
            a_failed_aggregate_leaves_the_store_empty,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::pieces_staged_before_the_first_commit_are_cut_for_its_counts",
            pieces_staged_before_the_first_commit_are_cut_for_its_counts,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::an_abandoned_accumulation_leaves_the_store_empty",
            an_abandoned_accumulation_leaves_the_store_empty,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::input_partitions_leave_the_store_for_their_lanes",
            input_partitions_leave_the_store_for_their_lanes,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::a_dispatch_that_fails_after_a_take_out_leaves_the_store_empty",
            a_dispatch_that_fails_after_a_take_out_leaves_the_store_empty,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::the_states_of_partitions_that_fold_again_stay_on_the_device",
            the_states_of_partitions_that_fold_again_stay_on_the_device,
        ),
        (
            "exec::bounded::aggregate::accumulation::tests::states_read_after_the_input_move_ahead_of_a_batch",
            states_read_after_the_input_move_ahead_of_a_batch,
        ),
    ]);
}

/// Writes `repeats` runs of `keys` rows of `k` and `v` to `path`, in row groups of 1 Mi rows, and
/// returns the source over the file. Row `r` of a run has the key `r` and every value is 1.
fn repeated_keys_source(path: &Path, schema: &ArrowSchemaRef, keys: usize, repeats: usize) -> LocalParquetSource {
    const ROW_GROUP_ROWS: usize = 1 << 20;
    // Plain, uncompressed pages keep the write of tens of millions of rows short in a debug build.
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    let file = File::create(path).expect("source file");
    let mut writer = ArrowWriter::try_new(file, Arc::clone(schema), Some(properties)).expect("parquet writer");
    let groups = (0..keys)
        .step_by(ROW_GROUP_ROWS)
        .map(|start| {
            let rows = start as i64..(start + ROW_GROUP_ROWS).min(keys) as i64;
            let values = Int64Array::from_iter_values(rows.clone().map(|_| 1));
            let columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(rows)), Arc::new(values)];
            RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
        })
        .collect::<Vec<_>>();
    for group in std::iter::repeat_n(&groups, repeats).flatten() {
        writer.write(group).expect("parquet write");
        writer.flush().expect("row group");
    }
    writer.close().expect("parquet close");
    let read_columns = schema.fields().iter().map(|field| field.name().clone()).collect();
    LocalParquetSource::from_files(vec![fixture_local_parquet_file(path)], Arc::clone(schema), read_columns)
}

/// SUM(`v`) per `k` over `keys` keys that each appear once in every `keys` rows and `repeats`
/// times in all, read in source batches under a grant of `budget_mib` whose stored batches may take
/// 4 GiB of host memory.
fn aggregate_repeated_keys(keys: usize, repeats: usize, budget_mib: u64) -> Fixture {
    let case = Case::new(&["k", "v"], &["k"], &[(AggregateFunction::Sum, "v", "total")]);
    let path = std::env::temp_dir().join(format!("query-engine-repeated-keys-{}-{keys}.parquet", std::process::id()));
    let source = repeated_keys_source(&path, &case.input_schema, keys, repeats);
    let fixture = Fixture::with_host_spill_limit(budget_mib * MIB, 4096 * MIB);
    // Source reads record their facts in the scope of a plan execution.
    let context = fixture.metrics.scope_context(&fixture.context).expect("metrics scope");
    let mut execution = BoundedExecutionAttempt::new(&context, fixture.device_budget_bytes, &fixture.metrics);
    let stream = plan_bounded_aggregate_input_local_parquet_source_stream(
        &context,
        &source,
        NodeId::from_index_for_test(0),
        false,
        AggregateInputHints { adjacent_stages: false, grouped_string_key: false },
        1,
        &fixture.metrics,
    )
    .expect("source plan");
    let output = execute_compiled_bounded_aggregate_from_source_stream(
        &mut execution,
        NodeId::from_index_for_test(1),
        &case.aggregate,
        &case.input_schema,
        &case.output_schema,
        stream,
        true,
        None,
        None,
    )
    .expect("aggregate");
    let output = download(&mut execution, output);
    std::fs::remove_file(&path).expect("source file removal");
    assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), keys);
    for batch in &output {
        let totals = int64_column(batch, "total");
        assert_eq!(totals.null_count(), 0);
        assert!(totals.values().iter().all(|total| *total == repeats as i64));
    }
    fixture
}

/// 16 Mi keys repeat four times across 64 Mi rows, and each of the partitions folds again before
/// the input ends. Moving its states ahead of a batch would copy them back for that fold, so the
/// source cuts its chunks instead and nothing moves to host memory.
fn the_states_of_partitions_that_fold_again_stay_on_the_device() {
    let fixture = aggregate_repeated_keys(16 << 20, 4, 1024);
    let metrics = fixture.metrics.snapshot();
    assert_eq!((metrics.retry_resource_exhausted_count, metrics.host_spilled_batches), (0, 0), "{metrics:?}");
}

/// 6 Mi keys repeat six times across 36 Mi rows, too few states for any of the partitions to fold
/// again before the input ends. Their states move to host memory ahead of a batch, without a
/// rejection, and nothing reads them before the input ends, so each moves once and comes back once.
fn states_read_after_the_input_move_ahead_of_a_batch() {
    let fixture = aggregate_repeated_keys(6 << 20, 6, 512);
    let metrics = fixture.metrics.snapshot();
    assert_eq!(metrics.retry_resource_exhausted_count, 0, "{metrics:?}");
    assert!(metrics.host_spilled_batches > 0, "{metrics:?}");
    assert_eq!(metrics.host_restored_bytes, metrics.host_spilled_bytes, "{metrics:?}");
}

/// Pieces keep being reduced while each at least halves its rows. After samples chose
/// partitioning, the pieces between two samples double.
#[test]
fn samples_of_unrepeated_keys_grow_rarer_and_reductions_speak_for_themselves() {
    let no_slices = || PartitionSlices { partition_count: 1, slices: Vec::new() };
    let reduced = |state_rows| StagedRows::Reduced { input_rows: 100, state_rows, states: no_slices() };
    let partitioned = |sampled| StagedRows::Partitioned { rows: no_slices(), source: None, sampled };

    let mut history = TreatmentHistory::new();
    let mut pieces_between_samples = Vec::new();
    for _ in 0..4 {
        assert_eq!(history.next(), InputTreatment::Sample);
        history.observe(&partitioned(true));
        let mut pieces = 0;
        while history.pieces_until_sample > 0 {
            assert_eq!(history.next(), InputTreatment::Partition);
            history.observe(&partitioned(false));
            pieces += 1;
        }
        pieces_between_samples.push(pieces);
    }
    assert_eq!(pieces_between_samples, [1, 2, 4, 8]);

    history.observe(&reduced(50));
    assert_eq!(history.next(), InputTreatment::Reduce);
    history.observe(&reduced(51));
    assert_eq!(history.next(), InputTreatment::Sample);
}
