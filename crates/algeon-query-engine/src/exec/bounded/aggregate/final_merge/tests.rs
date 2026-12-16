//! GPU cases for the merge of one key-distinct partial: converting its columns must give what the
//! merge aggregate gives, and the conversion must not apply where the aggregate changes a row.

use std::sync::Arc;

use arrow::{
    array::{
        Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, DurationMicrosecondArray, Float32Array,
        Float64Array, Int32Array, Int64Array, StringArray, TimestampMicrosecondArray, UInt32Array, UInt64Array,
    },
    compute::{SortColumn, lexsort_to_indices, take_record_batch},
    datatypes::{DataType as ArrowDataType, Field, Schema, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use cudf::{DataType as CudfDataType, TypeId, testing::run_named_cases};
use query_planning::expr::{AggregateExpr, Expr};
use query_runtime::runtime::StandaloneConfig;

use super::*;
use crate::exec::bounded::{ExecutionContext, NodeId};

const MERGE_AGGREGATE_OPERATION: &str = "query_engine.final_merge.aggregate";

struct Fixture {
    context: ExecutionContext,
    metrics: ExecutionMetrics,
}

impl Fixture {
    fn new() -> Self {
        Self {
            context: ExecutionContext::standalone(StandaloneConfig::default()).expect("standalone execution context"),
            metrics: ExecutionMetrics::detached("final_merge_tests"),
        }
    }

    fn attempt(&self) -> BoundedExecutionAttempt<'_> {
        let budget = self.context.memory_control_policy().device_budget_bytes;
        BoundedExecutionAttempt::new(&self.context, budget, &self.metrics)
    }

    fn partial(&self, batch: &RecordBatch) -> GpuDataFrame {
        let runtime = self.context.runtime().expect("execution runtime");
        GpuDataFrame::new(DataFrame::from_record_batch(&runtime, batch).expect("partial upload"))
    }

    /// Casts one uploaded column, for cuDF types the Arrow import does not produce.
    fn cast(&self, partial: GpuDataFrame, column: &str, target: CudfDataType) -> GpuDataFrame {
        let runtime = self.context.runtime().expect("execution runtime");
        GpuDataFrame::new(partial.frame().on(runtime.exec()).cast_column(column, target).expect("state cast"))
    }

    fn merge_aggregate_count(&self) -> usize {
        self.metrics
            .snapshot()
            .budgeted_execution_events
            .iter()
            .filter(|event| event.operation == MERGE_AGGREGATE_OPERATION)
            .count()
    }
}

/// One aggregate over key-distinct partial state, with the schemas the merge needs.
struct StateCase {
    spec: AggregateSpec,
    input_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl StateCase {
    /// `aggregates` lists (function, alias, output type); every argument reads column `v`.
    fn new(keys: &[(&str, ArrowDataType)], aggregates: &[(AggregateFunction, &str, ArrowDataType)]) -> Self {
        let key_fields = keys.iter().map(|(name, data_type)| Field::new(*name, data_type.clone(), true));
        let input_schema = Arc::new(Schema::new(
            key_fields.clone().chain(std::iter::once(Field::new("v", ArrowDataType::Int64, true))).collect::<Vec<_>>(),
        ));
        let output_schema = Arc::new(Schema::new(
            key_fields
                .chain(aggregates.iter().map(|(_, alias, data_type)| Field::new(*alias, data_type.clone(), true)))
                .collect::<Vec<_>>(),
        ));
        let spec = AggregateSpec::new(
            keys.iter().map(|(name, _)| Expr::column(*name)).collect(),
            aggregates
                .iter()
                .map(|(function, alias, _)| AggregateExpr::new(*function, Expr::column("v"), *alias))
                .collect(),
        );
        Self { spec, input_schema, output_schema }
    }

    fn target(&self) -> Arc<AggregateTarget> {
        let aggregate = AggregateNode { input: NodeId::from_index_for_test(0), spec: self.spec.clone() };
        AggregateTarget::new(NodeId::from_index_for_test(1), &aggregate, &self.input_schema, &self.output_schema)
            .expect("aggregate target")
    }

    fn converts(&self, partial: &GpuDataFrame) -> bool {
        merge_keeps_rows(&self.spec, partial).expect("state types readable")
    }

    fn aggregated(&self, fixture: &Fixture, partial: &GpuDataFrame) -> RecordBatch {
        merge_partial_states(&mut fixture.attempt(), &self.target(), 0, std::slice::from_ref(partial))
            .expect("merge aggregate")
            .frame()
            .to_record_batch()
            .expect("merged state download")
    }

    fn converted(&self, fixture: &Fixture, partial: &GpuDataFrame) -> RecordBatch {
        merged_state_of_key_distinct_partial(&mut fixture.attempt(), &self.target(), 0, partial)
            .expect("key-distinct conversion")
            .frame()
            .to_record_batch()
            .expect("conversion download")
    }

    /// Asserts that the conversion applies and equals the merge aggregate in column names, types,
    /// row set and value bits, and that it ran no aggregate.
    fn assert_conversion_matches_aggregate(&self, fixture: &Fixture, partial: &GpuDataFrame) {
        assert!(self.converts(partial), "{:?}", self.spec);
        let aggregates = fixture.merge_aggregate_count();
        let converted = self.converted(fixture, partial);
        assert_eq!(fixture.merge_aggregate_count(), aggregates, "the conversion runs no aggregate");
        let aggregated = self.aggregated(fixture, partial);
        assert_eq!(fixture.merge_aggregate_count(), aggregates + 1);
        let keys = self.spec.group_exprs.len();
        assert_batches_bitwise_equal(
            &sort_by_leading_columns(&converted, keys),
            &sort_by_leading_columns(&aggregated, keys),
        );
    }
}

fn sort_by_leading_columns(batch: &RecordBatch, count: usize) -> RecordBatch {
    let columns = (0..count)
        .map(|index| SortColumn { values: Arc::clone(batch.column(index)), options: None })
        .collect::<Vec<_>>();
    take_record_batch(batch, &lexsort_to_indices(&columns, None).expect("sort keys")).expect("sorted batch")
}

/// Float columns compare by bit pattern so NaN payloads and signed zeros count as differences.
fn assert_batches_bitwise_equal(left: &RecordBatch, right: &RecordBatch) {
    let fields = |batch: &RecordBatch| {
        batch
            .schema()
            .fields()
            .iter()
            .map(|field| (field.name().clone(), field.data_type().clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(fields(left), fields(right));
    for (index, (left, right)) in left.columns().iter().zip(right.columns()).enumerate() {
        match left.data_type() {
            ArrowDataType::Float64 => assert_eq!(float_bits::<Float64Array>(left), float_bits::<Float64Array>(right)),
            ArrowDataType::Float32 => assert_eq!(float_bits::<Float32Array>(left), float_bits::<Float32Array>(right)),
            _ => assert_eq!(left.to_data(), right.to_data(), "column {index}"),
        }
    }
}

trait FloatBits {
    fn bits(&self) -> Vec<Option<u64>>;
}

impl FloatBits for Float64Array {
    fn bits(&self) -> Vec<Option<u64>> {
        self.iter().map(|value| value.map(f64::to_bits)).collect()
    }
}

impl FloatBits for Float32Array {
    fn bits(&self) -> Vec<Option<u64>> {
        self.iter().map(|value| value.map(|value| u64::from(value.to_bits()))).collect()
    }
}

fn float_bits<A: FloatBits + 'static>(array: &ArrayRef) -> Vec<Option<u64>> {
    array.as_any().downcast_ref::<A>().expect("float column").bits()
}

/// Five unique keys, one of them NULL: a NULL key forms its own group.
fn keys() -> ArrayRef {
    Arc::new(Int64Array::from(vec![Some(3), None, Some(1), Some(7), Some(5)]))
}

fn state_batch(state: ArrayRef) -> RecordBatch {
    RecordBatch::try_from_iter([("k", keys()), ("s", state)]).expect("state batch")
}

fn decimal_state() -> ArrayRef {
    Arc::new(
        Decimal128Array::from(vec![Some(12_345), None, Some(-1), Some(i64::MAX as i128), Some(0)])
            .with_precision_and_scale(25, 2)
            .expect("decimal state"),
    )
}

/// Float states with a NaN, a negative zero, infinities and a NULL.
fn float64_state() -> ArrayRef {
    Arc::new(Float64Array::from(vec![Some(f64::NAN), Some(-0.0), Some(f64::INFINITY), None, Some(-1.5e300)]))
}

fn float32_state() -> ArrayRef {
    Arc::new(Float32Array::from(vec![Some(f32::NAN), Some(-0.0), Some(f32::NEG_INFINITY), None, Some(2.5)]))
}

fn sum_conversion_matches_the_aggregate_for_type_preserving_states() {
    let fixture = Fixture::new();
    let decimal = || ArrowDataType::Decimal128(25, 2);
    let cases: Vec<(ArrayRef, ArrowDataType, Option<CudfDataType>)> = vec![
        (
            Arc::new(Int64Array::from(vec![Some(i64::MAX), None, Some(i64::MIN), Some(0), Some(-7)])),
            ArrowDataType::Int64,
            None,
        ),
        (decimal_state(), decimal(), None),
        (decimal_state(), decimal(), Some(CudfDataType::fixed_point(TypeId::Decimal64, -2).unwrap())),
        (
            Arc::new(
                Decimal128Array::from(vec![Some(1), None, Some(-99_999), Some(0), Some(7)])
                    .with_precision_and_scale(9, 3)
                    .unwrap(),
            ),
            ArrowDataType::Decimal128(9, 3),
            Some(CudfDataType::fixed_point(TypeId::Decimal32, -3).unwrap()),
        ),
        (
            Arc::new(DurationMicrosecondArray::from(vec![Some(1), None, Some(-5), Some(i64::MAX), Some(0)])),
            ArrowDataType::Duration(TimeUnit::Microsecond),
            None,
        ),
    ];
    for (state, output_type, cast) in cases {
        let case = StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Sum, "s", output_type)]);
        let mut partial = fixture.partial(&state_batch(state));
        if let Some(target) = cast {
            partial = fixture.cast(partial, "s", target);
        }
        case.assert_conversion_matches_aggregate(&fixture, &partial);
    }
}

fn min_max_conversion_matches_the_aggregate_for_every_state_type() {
    let fixture = Fixture::new();
    let states: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![Some(i32::MIN), None, Some(0), Some(i32::MAX), Some(4)])),
        Arc::new(UInt64Array::from(vec![Some(u64::MAX), Some(0), None, Some(1), Some(9)])),
        float64_state(),
        float32_state(),
        Arc::new(StringArray::from(vec![Some(""), Some("zz"), None, Some("a"), Some("\u{00e9}")])),
        Arc::new(BooleanArray::from(vec![Some(true), None, Some(false), Some(true), Some(false)])),
        Arc::new(Date32Array::from(vec![Some(0), Some(-1), Some(20_000), None, Some(1)])),
        Arc::new(TimestampMicrosecondArray::from(vec![Some(1), None, Some(-2), Some(i64::MAX), Some(0)])),
        decimal_state(),
    ];
    for state in states {
        let output_type = state.data_type().clone();
        for function in [AggregateFunction::Min, AggregateFunction::Max] {
            let case = StateCase::new(&[("k", ArrowDataType::Int64)], &[(function, "s", output_type.clone())]);
            case.assert_conversion_matches_aggregate(&fixture, &fixture.partial(&state_batch(Arc::clone(&state))));
        }
    }
}

fn count_conversion_casts_integer_states_like_the_aggregate() {
    let fixture = Fixture::new();
    let states: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1, 0, 7, i32::MAX, 3])),
        Arc::new(Int64Array::from(vec![1, 0, 7, i64::MAX, 3])),
        Arc::new(UInt32Array::from(vec![1, 0, 7, u32::MAX, 3])),
    ];
    for state in states {
        let case =
            StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Count, "s", ArrowDataType::Int64)]);
        case.assert_conversion_matches_aggregate(&fixture, &fixture.partial(&state_batch(state)));
    }
}

/// Two keys, one of them a string with a NULL, and aggregates whose state columns are in a
/// different order than the output schema.
fn mixed_conversion_matches_the_aggregate_with_composite_keys_and_reordered_state() {
    let fixture = Fixture::new();
    let case = StateCase::new(
        &[("k", ArrowDataType::Int64), ("tag", ArrowDataType::Utf8)],
        &[
            (AggregateFunction::Sum, "total", ArrowDataType::Decimal128(25, 2)),
            (AggregateFunction::Min, "low", ArrowDataType::Utf8),
            (AggregateFunction::Max, "high", ArrowDataType::Float64),
            (AggregateFunction::Count, "n", ArrowDataType::Int64),
        ],
    );
    let batch = RecordBatch::try_from_iter([
        ("n", Arc::new(Int32Array::from(vec![2, 1, 1, 5, 9])) as ArrayRef),
        ("high", float64_state()),
        ("tag", Arc::new(StringArray::from(vec![Some("a"), Some("a"), None, Some("b"), Some("a")]))),
        ("total", decimal_state()),
        ("k", Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(1), Some(1), None]))),
        ("low", Arc::new(StringArray::from(vec![Some("x"), None, Some(""), Some("y"), Some("z")]))),
    ])
    .expect("mixed state batch");
    case.assert_conversion_matches_aggregate(&fixture, &fixture.partial(&batch));
}

/// The merge aggregate changes each of these states or is needed to merge them, so the conversion
/// must not apply. The integer SUM case shows the type change that rules it out.
fn conversion_rejects_states_that_the_aggregate_changes() {
    let fixture = Fixture::new();
    let int32_sum =
        StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Sum, "s", ArrowDataType::Int64)]);
    let int32_state = fixture.partial(&state_batch(Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]))));
    assert!(!int32_sum.converts(&int32_state));
    let merged = int32_sum.aggregated(&fixture, &int32_state);
    assert_eq!(merged.schema().field_with_name("s").expect("sum column").data_type(), &ArrowDataType::Int64);

    // The aggregate adds a lone -0.0 to a zero accumulator and returns 0.0.
    let float_sum =
        StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Sum, "s", ArrowDataType::Float64)]);
    let float_state = fixture.partial(&state_batch(float64_state()));
    assert!(!float_sum.converts(&float_state));
    let merged = float_sum.aggregated(&fixture, &float_state);
    let negative_zero_key = merged
        .column_by_name("k")
        .and_then(|keys| keys.as_any().downcast_ref::<Int64Array>().cloned())
        .and_then(|keys| keys.iter().position(|key| key.is_none()))
        .expect("the NULL key holds -0.0");
    let sums = merged.column_by_name("s").expect("sum column").as_any().downcast_ref::<Float64Array>().expect("f64");
    assert_eq!(sums.value(negative_zero_key).to_bits(), 0.0_f64.to_bits());

    for (function, state) in [
        (AggregateFunction::Sum, Arc::new(UInt64Array::from(vec![1_u64, 2, 3, 4, 5])) as ArrayRef),
        (AggregateFunction::Sum, float32_state()),
        (AggregateFunction::Sum, Arc::new(BooleanArray::from(vec![true, false, true, true, false]))),
        (AggregateFunction::Count, float64_state()),
        (AggregateFunction::NUnique, Arc::new(Int64Array::from(vec![1_i64, 1, 2, 1, 3]))),
    ] {
        let case = StateCase::new(&[("k", ArrowDataType::Int64)], &[(function, "s", ArrowDataType::Int64)]);
        assert!(!case.converts(&fixture.partial(&state_batch(state))), "{function:?}");
    }

    let mut distinct_count =
        StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Count, "s", ArrowDataType::Int64)]);
    distinct_count.spec.aggr_exprs[0].distinct = true;
    let count_state = fixture.partial(&state_batch(Arc::new(Int64Array::from(vec![1_i64, 1, 2, 1, 3]))));
    assert!(!distinct_count.converts(&count_state));

    let with_avg = StateCase::new(
        &[("k", ArrowDataType::Int64)],
        &[(AggregateFunction::Sum, "s", ArrowDataType::Int64), (AggregateFunction::Avg, "a", ArrowDataType::Float64)],
    );
    assert!(!with_avg.converts(&count_state));

    let mut global =
        StateCase::new(&[("k", ArrowDataType::Int64)], &[(AggregateFunction::Sum, "s", ArrowDataType::Int64)]);
    global.spec.group_exprs.clear();
    assert!(!global.converts(&count_state));
}

#[test]
fn key_distinct_partial_conversion_cases() {
    run_named_cases(&[
        (
            "exec::bounded::aggregate::final_merge::tests::sum_conversion_matches_the_aggregate_for_type_preserving_states",
            sum_conversion_matches_the_aggregate_for_type_preserving_states,
        ),
        (
            "exec::bounded::aggregate::final_merge::tests::min_max_conversion_matches_the_aggregate_for_every_state_type",
            min_max_conversion_matches_the_aggregate_for_every_state_type,
        ),
        (
            "exec::bounded::aggregate::final_merge::tests::count_conversion_casts_integer_states_like_the_aggregate",
            count_conversion_casts_integer_states_like_the_aggregate,
        ),
        (
            "exec::bounded::aggregate::final_merge::tests::mixed_conversion_matches_the_aggregate_with_composite_keys_and_reordered_state",
            mixed_conversion_matches_the_aggregate_with_composite_keys_and_reordered_state,
        ),
        (
            "exec::bounded::aggregate::final_merge::tests::conversion_rejects_states_that_the_aggregate_changes",
            conversion_rejects_states_that_the_aggregate_changes,
        ),
    ]);
}
