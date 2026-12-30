//! Tests cover: `col()` / `lit()`, arithmetic operators, comparisons,
//! unary ops (`is_null`, `is_not_null`, `cast`, `Not`), `.alias()`,
//! `DataFrame::with_columns`, null fill, cumulative, aggregation, string ops,
//! and conditional (`when`/`then`/`otherwise`).

use std::sync::Arc;

use arrow::{
    array::{ArrayRef, AsArray, Decimal64Array, Decimal128Array, Int32Array, ListArray, StringArray},
    buffer::{NullBuffer, OffsetBuffer, ScalarBuffer},
    compute::kernels::numeric,
    datatypes::{DataType as ArrowDataType, Field, Int32Type, Schema},
    record_batch::RecordBatch,
};
use cudf::{
    CudfType, DataFrame, DataType, ErrorCode, ErrorKind, Exec, ExecutionBudgetRequest, Runtime, ScalarValue, Series,
    StringSliceOptions, TimestampResolution, TypeId,
    core::error::{FactKeyName, FactValue},
    ops::{
        binary::BinaryOperator,
        expr::{Expr, col, lit, lit_null, when},
    },
};
use rapids_interop::{ColumnLayout, DataType as InteropDataType, Placement};

use crate::common::{error_context_value, execution_budget_token, nullable_series, series};

/// Build a simple 3-row DataFrame with columns "x" (i32) and "y" (i32).
fn xy_df() -> DataFrame {
    let x = series::<i32>("x", &[10, 20, 30]).unwrap();
    let y = series::<i32>("y", &[1, 2, 3]).unwrap();
    DataFrame::from_series([("x", x), ("y", y)]).unwrap()
}

fn df_with_series(name: &str, series: Series) -> DataFrame {
    DataFrame::from_series([(name, series)]).unwrap()
}

fn i32_df(name: &str, data: &[i32]) -> DataFrame {
    df_with_series(name, series::<i32>(name, data).unwrap())
}

fn nullable_i32_df(name: &str, data: &[i32], validity: &[bool]) -> DataFrame {
    df_with_series(name, nullable_series::<i32>(name, data, validity).unwrap())
}

fn f64_df(name: &str, data: &[f64]) -> DataFrame {
    df_with_series(name, series::<f64>(name, data).unwrap())
}

fn nullable_f64_df(name: &str, data: &[f64], validity: &[bool]) -> DataFrame {
    df_with_series(name, nullable_series::<f64>(name, data, validity).unwrap())
}

fn decimal128_df_from_arrow(name: &str, values: Vec<Option<i128>>, precision: u8, scale: i8) -> DataFrame {
    let amount = Decimal128Array::from(values).with_precision_and_scale(precision, scale).unwrap();
    let schema = Schema::new(vec![Field::new(name, ArrowDataType::Decimal128(precision, scale), true)]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(amount)]).unwrap();
    let runtime = Runtime::builder().build().unwrap();
    DataFrame::from_record_batch(&runtime, &batch).unwrap()
}

fn decimal128_pair_df_from_arrow(
    left_name: &str,
    left_values: Vec<Option<i128>>,
    right_name: &str,
    right_values: Vec<Option<i128>>,
    precision: u8,
    scale: i8,
) -> DataFrame {
    let left = Decimal128Array::from(left_values).with_precision_and_scale(precision, scale).unwrap();
    let right = Decimal128Array::from(right_values).with_precision_and_scale(precision, scale).unwrap();
    let schema = Schema::new(vec![
        Field::new(left_name, ArrowDataType::Decimal128(precision, scale), true),
        Field::new(right_name, ArrowDataType::Decimal128(precision, scale), true),
    ]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(left), Arc::new(right)]).unwrap();
    let runtime = Runtime::builder().build().unwrap();
    DataFrame::from_record_batch(&runtime, &batch).unwrap()
}

/// A pair of `Decimal128` columns `a` and `b` built from `(raw, valid)` rows, so a null row keeps the raw value
/// given for it under the mask.
fn decimal128_pair_df_with_masked_raw_values(
    a: &[(i128, bool)],
    b: &[(i128, bool)],
    precision: u8,
    scale: i8,
) -> DataFrame {
    let column = |rows: &[(i128, bool)]| {
        let values = ScalarBuffer::from(rows.iter().map(|(raw, _)| *raw).collect::<Vec<_>>());
        let validity = NullBuffer::from(rows.iter().map(|(_, valid)| *valid).collect::<Vec<_>>());
        Arc::new(Decimal128Array::new(values, Some(validity)).with_precision_and_scale(precision, scale).unwrap())
    };
    let schema = Schema::new(vec![
        Field::new("a", ArrowDataType::Decimal128(precision, scale), true),
        Field::new("b", ArrowDataType::Decimal128(precision, scale), true),
    ]);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![column(a), column(b)]).unwrap();
    DataFrame::from_record_batch(&Runtime::builder().build().unwrap(), &batch).unwrap()
}

/// The raw values of a `Decimal128` result, `None` in a null row.
fn decimal128_raw_options(result: Series) -> Vec<Option<i128>> {
    let name = "result";
    let batch = DataFrame::from_series([(name, result)]).unwrap().to_record_batch().unwrap();
    batch.column(0).as_any().downcast_ref::<Decimal128Array>().unwrap().iter().collect()
}

fn bool_df(name: &str, data: &[bool]) -> DataFrame {
    df_with_series(name, series::<bool>(name, data).unwrap())
}

fn str_df(name: &str, data: &[&str]) -> DataFrame {
    df_with_series(name, series(name, data).unwrap())
}

fn eval(expr: Expr, df: &DataFrame) -> Series {
    expr.eval(df).unwrap()
}

fn eval_i32(expr: Expr, df: &DataFrame) -> Vec<i32> {
    eval(expr, df).to_vec_strict::<i32>().unwrap()
}

fn eval_i16(expr: Expr, df: &DataFrame) -> Vec<i16> {
    eval(expr, df).to_vec_strict::<i16>().unwrap()
}

fn eval_f64(expr: Expr, df: &DataFrame) -> Vec<f64> {
    eval(expr, df).to_vec_strict::<f64>().unwrap()
}

fn eval_bool(expr: Expr, df: &DataFrame) -> Vec<bool> {
    eval(expr, df).to_vec_strict::<bool>().unwrap()
}

fn host_export_fixed_width_bytes(series: &Series) -> Vec<u8> {
    let export = series.try_prepare_host_column_export().unwrap();
    let values_id = match export.column().layout() {
        ColumnLayout::FixedWidth { values } => *values,
        other => panic!("expected fixed-width host export, got {other:?}"),
    };
    let binding =
        export.bindings().iter().find(|binding| binding.id() == values_id).expect("missing fixed-width values binding");

    assert_eq!(*binding.placement(), Placement::Host);

    // SAFETY: prepared host exports retain their backing host buffers, and the
    // binding lifetime is tied to the export value held in this function.
    unsafe { std::slice::from_raw_parts(binding.bytes().base_ptr() as *const u8, binding.bytes().byte_len()).to_vec() }
}

fn host_export_dtype(series: &Series) -> InteropDataType {
    series.try_prepare_host_column_export().unwrap().column().data_type()
}

fn host_export_i32_values(series: &Series) -> Vec<i32> {
    host_export_fixed_width_bytes(series)
        .as_chunks::<{ std::mem::size_of::<i32>() }>()
        .0
        .iter()
        .map(|chunk| i32::from_ne_bytes(*chunk))
        .collect()
}

fn host_export_i64_values(series: &Series) -> Vec<i64> {
    host_export_fixed_width_bytes(series)
        .as_chunks::<{ std::mem::size_of::<i64>() }>()
        .0
        .iter()
        .map(|chunk| i64::from_ne_bytes(*chunk))
        .collect()
}

fn host_export_i128_values(series: &Series) -> Vec<i128> {
    host_export_fixed_width_bytes(series)
        .as_chunks::<{ std::mem::size_of::<i128>() }>()
        .0
        .iter()
        .map(|chunk| i128::from_ne_bytes(*chunk))
        .collect()
}

fn assert_arrow_decimal128_column(frame: &DataFrame, name: &str, expected_raw_values: &[i128], scale: i8) {
    let batch = frame.select([name]).unwrap().to_record_batch().unwrap();
    assert_eq!(*batch.schema().field(0).data_type(), ArrowDataType::Decimal128(38, scale));
    let values = batch.column(0).as_any().downcast_ref::<Decimal128Array>().unwrap();
    assert_eq!(values.precision(), 38);
    assert_eq!(values.scale(), scale);
    assert_eq!(values.values().as_ref(), expected_raw_values);
}

fn assert_output_name(expr: Expr, expected: Option<&str>) {
    assert_eq!(expr.output_name(), expected);
}

fn col_resolves_existing_column() {
    let df = xy_df();
    let result = eval(col("x"), &df);
    assert_eq!(result.len(), 3);
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![10, 20, 30]);
}

fn col_missing_column_errors() {
    let df = xy_df();
    let err = col("zzz").eval(&df).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);
}

fn lit_i32_broadcasts() {
    let df = xy_df();
    let result = eval(lit(42i32).alias("c"), &df);
    assert_eq!(result.len(), 3);
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![42, 42, 42]);
}

fn into_lit_and_into_expr_resolve_unambiguously_after_glob_import() {
    // `cudf::ops::expr` glob-exports both `IntoLit` and `IntoExpr`; a numeric
    // literal's `into_expr` must still resolve to a single method.
    use cudf::ops::expr::*;

    let df = xy_df();
    let result = eval(5i32.into_expr().alias("c"), &df);
    assert_eq!(result.len(), 3);
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![5, 5, 5]);
}

fn lit_f64_broadcasts() {
    let df = xy_df();
    let result = eval(lit(3.25f64).alias("pi"), &df);
    assert_eq!(result.len(), 3);
    assert_eq!(result.to_vec_strict::<f64>().unwrap(), vec![3.25, 3.25, 3.25]);
}

fn lit_string_broadcasts() {
    let df = xy_df();
    let result = eval(lit("hello").alias("s"), &df);
    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap().id(), TypeId::String);
}

fn lit_null_broadcasts_typed_nulls() {
    let df = xy_df();
    let result = eval(lit_null(TypeId::Int32).alias("missing"), &df);

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Int32);
    assert_eq!(result.null_count(), 3);
}

fn lit_decimal32_broadcasts_dtype_scale_and_raw_values() {
    let df = xy_df();
    let result = eval(lit(ScalarValue::Decimal32 { raw: 12_345, scale: -2 }).alias("amount"), &df);

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal32, -2).unwrap());
    assert_eq!(host_export_dtype(&result), InteropDataType::fixed_point(rapids_interop::TypeId::Decimal32, -2));
    assert_eq!(host_export_i32_values(&result), vec![12_345, 12_345, 12_345]);
}

fn lit_decimal64_broadcasts_dtype_scale_and_raw_values() {
    let df = xy_df();
    let result = eval(lit(ScalarValue::Decimal64 { raw: -98_765_432, scale: -4 }).alias("amount"), &df);

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal64, -4).unwrap());
    assert_eq!(host_export_dtype(&result), InteropDataType::fixed_point(rapids_interop::TypeId::Decimal64, -4));
    assert_eq!(host_export_i64_values(&result), vec![-98_765_432, -98_765_432, -98_765_432]);
}

fn lit_decimal128_broadcasts_dtype_scale_and_raw_values() {
    let df = xy_df();
    let raw = 123_456_789_012_345_678_901i128;
    let result = eval(lit(ScalarValue::Decimal128 { raw, scale: -6 }).alias("amount"), &df);

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal128, -6).unwrap());
    assert_eq!(host_export_dtype(&result), InteropDataType::fixed_point(rapids_interop::TypeId::Decimal128, -6));
    assert_eq!(host_export_i128_values(&result), vec![raw, raw, raw]);
}

fn binary_expr_aligns_mixed_decimal_storage_before_arithmetic() {
    let discount = series("discount", &[5i64, 25])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(DataType::fixed_point(TypeId::Decimal64, -2).unwrap())
        .unwrap();
    let df = df_with_series("discount", discount);

    let result = eval((lit(ScalarValue::Decimal128 { raw: 1, scale: 0 }) - col("discount")).alias("net"), &df);

    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal128, -2).unwrap());
    assert_eq!(host_export_i128_values(&result), vec![-400, -2400]);

    let result = eval(col("discount") - lit(ScalarValue::Decimal128 { raw: 1, scale: 0 }), &df);
    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal128, -2).unwrap());
    assert_eq!(host_export_i128_values(&result), vec![400, 2400]);
}

fn lit_timestamp_broadcasts_dtype_and_raw_values() {
    let df = xy_df();
    let result = eval(
        lit(ScalarValue::Timestamp { raw: 1_700_000_123_456, resolution: TimestampResolution::Microseconds })
            .alias("ts"),
        &df,
    );

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap(), DataType::new(TypeId::TimestampMicroseconds));
    assert_eq!(host_export_dtype(&result), InteropDataType::new(rapids_interop::TypeId::TimestampMicroseconds));
    assert_eq!(host_export_i64_values(&result), vec![1_700_000_123_456; 3]);
}

fn lit_duration_broadcasts_dtype_and_raw_values() {
    let df = xy_df();
    let result = eval(
        lit(ScalarValue::Duration { raw: -42_000_000, resolution: TimestampResolution::Nanoseconds }).alias("duration"),
        &df,
    );

    assert_eq!(result.len(), 3);
    assert_eq!(result.dtype().unwrap(), DataType::new(TypeId::DurationNanoseconds));
    assert_eq!(host_export_dtype(&result), InteropDataType::new(rapids_interop::TypeId::DurationNanoseconds));
    assert_eq!(host_export_i64_values(&result), vec![-42_000_000; 3]);
}

fn raw_literals_eval_in_use_resolved_override_domain_for_allocations() {
    let source_rt = Runtime::builder().build().unwrap();
    let override_rt = Runtime::builder().build().unwrap();
    let df = DataFrame::from_series([("x", source_rt.series(&[1i32, 2, 3]).unwrap())]).unwrap();
    let execution = override_rt.exec();
    let input_placement = df.placement();
    let override_placement = override_rt.placement();

    let decimal = lit(ScalarValue::Decimal64 { raw: 12_345, scale: -2 }).eval_in(&df, execution).unwrap();
    let timestamp =
        lit(ScalarValue::Timestamp { raw: 1_700_000_123_456, resolution: TimestampResolution::Microseconds })
            .eval_in(&df, execution)
            .unwrap();
    let duration = lit(ScalarValue::Duration { raw: -42_000_000, resolution: TimestampResolution::Nanoseconds })
        .eval_in(&df, execution)
        .unwrap();

    for result in [&decimal, &timestamp, &duration] {
        let placement = result.placement();
        assert_eq!(placement.device, input_placement.device);
        assert_eq!(placement.stream_debug, override_placement.stream_debug);
        assert_eq!(placement.memory_resource_debug, override_placement.memory_resource_debug);
    }

    assert_eq!(decimal.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal64, -2).unwrap());
    assert_eq!(host_export_i64_values(&decimal), vec![12_345; 3]);
    assert_eq!(timestamp.dtype().unwrap(), DataType::new(TypeId::TimestampMicroseconds));
    assert_eq!(host_export_i64_values(&timestamp), vec![1_700_000_123_456; 3]);
    assert_eq!(duration.dtype().unwrap(), DataType::new(TypeId::DurationNanoseconds));
    assert_eq!(host_export_i64_values(&duration), vec![-42_000_000; 3]);
}

fn alias_sets_output_name_without_materializing_series_metadata() {
    let df = xy_df();
    let expr = col("x").alias("renamed");

    assert_output_name(expr.clone(), Some("renamed"));

    let result = eval(expr, &df);
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![10, 20, 30]);
}

fn add_col_col() {
    let df = xy_df();
    assert_eq!(eval_i32((col("x") + col("y")).alias("sum"), &df), vec![11, 22, 33]);
}

fn add_col_lit() {
    let df = xy_df();
    assert_eq!(eval_i32((col("x") + lit(100i32)).alias("plus"), &df), vec![110, 120, 130]);
}

fn add_col_scalar_without_lit() {
    let df = xy_df();
    assert_eq!(eval_i32((col("x") + 100i32).alias("plus"), &df), vec![110, 120, 130]);
}

fn add_scalar_lhs_without_lit() {
    let df = xy_df();
    assert_eq!(eval_i32((100i32 + col("x")).alias("plus"), &df), vec![110, 120, 130]);
}

fn compound_expr_add_mul() {
    let df = xy_df();
    assert_eq!(eval_i32(((col("x") + col("y")) * lit(2i32)).alias("r"), &df), vec![22, 44, 66]);
}

fn sub_col_col() {
    let df = xy_df();
    assert_eq!(eval_i32((col("x") - col("y")).alias("diff"), &df), vec![9, 18, 27]);
}

fn mul_col_col() {
    let df = xy_df();
    assert_eq!(eval_i32((col("x") * col("y")).alias("prod"), &df), vec![10, 40, 90]);
}

fn div_col_col() {
    let df = xy_df();
    // cuDF integer division: 10/1=10, 20/2=10, 30/3=10
    assert_eq!(eval_i32((col("x") / col("y")).alias("quot"), &df), vec![10, 10, 10]);

    let nullable = nullable_i32_df("x", &[10, i32::MIN], &[true, false]);
    assert_eq!(eval(col("x") / lit(-1i32), &nullable).to_optional_vec::<i32>().unwrap(), vec![Some(-10), None]);
    let error = (col("x") / lit(0i32)).eval(&nullable).unwrap_err();
    assert_eq!(error.detail_value("operator"), Some("div"));
    assert_eq!(error.code(), ErrorCode::DivisionByZero);
    let all_null = nullable_i32_df("x", &[0, i32::MIN], &[false, false]);
    assert_eq!(eval(col("x") / lit(0i32), &all_null).null_count(), 2);
    assert_eq!(eval(col("x") / lit(0i32), &i32_df("x", &[])).len(), 0);
    let minimum = i32_df("x", &[i32::MIN]);
    let error = (col("x") / lit(-1i32)).eval(&minimum).unwrap_err();
    assert_eq!(error.detail_value("reason"), Some("overflow"));
    assert_eq!(eval_i32(col("x") % lit(-1i32), &minimum), vec![0]);
}

fn binary_expr_decimal128_div_with_explicit_type_preserves_fractional_scale() {
    let df = decimal128_pair_df_from_arrow(
        "numerator",
        vec![Some(100_000_000), Some(100_000_000)],
        "denominator",
        vec![Some(400_000_000), Some(200_000_000)],
        38,
        8,
    );
    let output_type = DataType::fixed_point(TypeId::Decimal128, -8).unwrap();

    let ratio = col("numerator")
        .binary_op_with_type(col("denominator"), BinaryOperator::Div, output_type)
        .alias("ratio")
        .eval(&df)
        .unwrap();

    assert_eq!(ratio.dtype().unwrap(), output_type);
    assert_eq!(host_export_i128_values(&ratio), vec![25_000_000, 50_000_000]);

    let ratio_frame = DataFrame::from_series([("ratio", ratio)]).unwrap();
    assert_arrow_decimal128_column(&ratio_frame, "ratio", &[25_000_000, 50_000_000], 8);
}

fn with_columns_with_budget_decimal128_div_with_explicit_type_materializes_fractional_arrow_output() {
    let df = decimal128_pair_df_from_arrow(
        "numerator",
        vec![Some(100_000_000), Some(300_000_000)],
        "denominator",
        vec![Some(400_000_000), Some(600_000_000)],
        38,
        8,
    );
    let output_type = DataType::fixed_point(TypeId::Decimal128, -8).unwrap();
    let token = execution_budget_token(
        &Runtime::builder().build().unwrap(),
        ExecutionBudgetRequest::new(64 * 1024 * 1024).with_boundary("decimal_div_expr"),
    )
    .unwrap();

    let outcome = token
        .run("dataframe::with_columns", |exec| {
            df.on(exec).with_columns([(
                "ratio",
                col("numerator").binary_op_with_type(col("denominator"), BinaryOperator::Div, output_type),
            )])
        })
        .unwrap();
    let result = outcome.value();

    assert_eq!(outcome.report().request().boundary(), "decimal_div_expr");
    assert_eq!(result.series("ratio").unwrap().dtype().unwrap(), output_type);
    assert_arrow_decimal128_column(result, "ratio", &[25_000_000, 50_000_000], 8);
}

// Decimal division follows arrow-arith, which DataFusion uses: `lhs * 10^k / rhs` over the rows that are valid in
// both operands, failing where the quotient leaves i128. Decimal128(38, 8) / Decimal128(38, 8) has the arrow result type
// Decimal128(38, 12), so `k` is 12.
const DECIMAL_DIV_FACTOR: i128 = 1_000_000_000_000;

fn decimal128_div_expr() -> Expr {
    let output_type = DataType::fixed_point(TypeId::Decimal128, -12).unwrap();
    col("a").binary_op_with_type(col("b"), BinaryOperator::Div, output_type)
}

fn decimal_div_error_with_code(result: cudf::Result<Series>, code: ErrorCode) -> cudf::Error {
    let error = result.expect_err("the division must fail");
    assert_eq!(error.code(), code);
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.detail_value("operator"), Some("div"));
    error
}

fn binary_expr_decimal128_div_truncates_toward_zero_and_skips_rows_with_a_null_operand() {
    // Rows 5 to 7 carry a zero divisor under or next to a null operand, which arrow never evaluates.
    let df = decimal128_pair_df_with_masked_raw_values(
        &[
            (100_000_000, true),
            (700_000_000, true),
            (-100_000_000, true),
            (5, true),
            (9, false),
            (11, true),
            (13, false),
        ],
        &[(400_000_000, true), (-200_000_000, true), (300_000_000, true), (7, true), (0, true), (0, false), (0, false)],
        38,
        8,
    );

    let quotient = decimal128_div_expr().eval(&df).unwrap();

    let expected = |lhs: i128, rhs: i128| Some(lhs * DECIMAL_DIV_FACTOR / rhs);
    assert_eq!(
        decimal128_raw_options(quotient),
        vec![
            expected(100_000_000, 400_000_000),
            expected(700_000_000, -200_000_000),
            expected(-100_000_000, 300_000_000),
            expected(5, 7),
            None,
            None,
            None
        ]
    );
}

fn binary_expr_decimal128_div_fails_on_a_zero_divisor_in_a_valid_row() {
    let df = decimal128_pair_df_with_masked_raw_values(&[(1, true), (2, true)], &[(1, true), (0, true)], 38, 8);

    let error = decimal_div_error_with_code(decimal128_div_expr().eval(&df), ErrorCode::DivisionByZero);

    assert!(error.detail_value("divisor_type_id").is_some());
}

fn binary_expr_decimal128_div_matches_arrow_where_the_scaled_dividend_overflows_i128() {
    let highest = i128::MAX / DECIMAL_DIV_FACTOR;
    let one = 100_000_000;
    let largest = 10_i128.pow(38) - 1;
    let magnitudes = [1, 3, one, highest, highest + 1, 2 * highest, 10_i128.pow(37) + 7, largest / 3, largest];
    let values = magnitudes.into_iter().flat_map(|value| [value, -value]).collect::<Vec<_>>();
    let column = |value: i128| Decimal128Array::from(vec![value]).with_precision_and_scale(38, 8).unwrap();

    let mut quotients = Vec::new();
    for &dividend in &values {
        for &divisor in &values {
            match numeric::div(&column(dividend), &column(divisor)) {
                Ok(quotient) => quotients.push((
                    (dividend, true),
                    (divisor, true),
                    Some(quotient.as_any().downcast_ref::<Decimal128Array>().unwrap().value(0)),
                )),
                Err(arrow_error) => {
                    let df = decimal128_pair_df_with_masked_raw_values(
                        &[(1, true), (dividend, true)],
                        &[(one, true), (divisor, true)],
                        38,
                        8,
                    );
                    let error =
                        decimal_div_error_with_code(decimal128_div_expr().eval(&df), ErrorCode::ValueOutOfRange);
                    assert_eq!(error.detail_value("reason"), Some("overflow"), "{arrow_error}");
                },
            }
        }
    }
    assert!(quotients.iter().any(|((dividend, _), ..)| dividend.abs() > highest), "a scaled dividend must overflow");
    assert!(quotients.len() < values.len() * values.len(), "a quotient must overflow");
    // Null rows are never evaluated, whatever their masked values are.
    quotients.extend([((largest, true), (0, false), None), ((largest, false), (1, true), None)]);

    let (dividends, divisors): (Vec<_>, Vec<_>) = quotients.iter().map(|(lhs, rhs, _)| (*lhs, *rhs)).unzip();
    let df = decimal128_pair_df_with_masked_raw_values(&dividends, &divisors, 38, 8);
    let expected = quotients.iter().map(|(.., quotient)| *quotient).collect::<Vec<_>>();
    assert_eq!(decimal128_raw_options(decimal128_div_expr().eval(&df).unwrap()), expected);

    let null_divisor = decimal128_pair_df_with_masked_raw_values(&[(highest + 1, true)], &[(0, false)], 38, 8);
    assert_eq!(decimal128_raw_options(decimal128_div_expr().eval(&null_divisor).unwrap()), vec![None]);
}

fn binary_expr_decimal128_div_fails_on_the_minimum_value_divided_by_minus_one() {
    // Equal scales make the result scale equal the dividend scale, so the dividend is not scaled.
    let df = |rows: &[(i128, bool)], divisors: &[(i128, bool)]| {
        decimal128_pair_df_with_masked_raw_values(rows, divisors, 38, 0)
    };
    let quotient = || col("a") / col("b");

    let overflow = df(&[(i128::MIN, true), (6, true)], &[(-1, true), (-1, true)]);
    let error = decimal_div_error_with_code(quotient().eval(&overflow), ErrorCode::ValueOutOfRange);
    assert_eq!(error.detail_value("reason"), Some("overflow"));

    let safe = df(&[(i128::MIN, true), (i128::MIN, false), (6, true)], &[(-2, true), (-1, true), (-1, true)]);
    assert_eq!(decimal128_raw_options(quotient().eval(&safe).unwrap()), vec![Some(i128::MIN / -2), None, Some(-6)]);
}

fn binary_expr_decimal64_div_checks_zero_divisors_and_quotients_in_its_storage_width() {
    let decimal64_df = |a: Vec<i64>, b: Vec<i64>| {
        let column = |values: Vec<i64>| Arc::new(Decimal64Array::from(values).with_precision_and_scale(18, 2).unwrap());
        let schema = Schema::new(vec![
            Field::new("a", ArrowDataType::Decimal64(18, 2), true),
            Field::new("b", ArrowDataType::Decimal64(18, 2), true),
        ]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![column(a), column(b)]).unwrap();
        DataFrame::from_record_batch(&Runtime::builder().build().unwrap(), &batch).unwrap()
    };

    let zero_divisor = decimal64_df(vec![5, 6], vec![1, 0]);
    decimal_div_error_with_code((col("a") / col("b")).eval(&zero_divisor), ErrorCode::DivisionByZero);

    // Dividing at two more digits multiplies the dividend by 10^4, whose limit in an i64 is i64::MAX / 10^4.
    let output_type = DataType::fixed_point(TypeId::Decimal64, -4).unwrap();
    let divide = || col("a").binary_op_with_type(col("b"), BinaryOperator::Div, output_type);
    let highest = i64::MAX / 10_000;
    let around_the_bound = divide().eval(&decimal64_df(vec![highest, highest + 1], vec![100, -100])).unwrap();
    assert_eq!(host_export_i64_values(&around_the_bound), vec![highest * 100, -(highest + 1) * 100]);
    let error = decimal_div_error_with_code(
        divide().eval(&decimal64_df(vec![highest + 1], vec![1])),
        ErrorCode::ValueOutOfRange,
    );
    assert_eq!(error.detail_value("reason"), Some("overflow"));
}

fn rem_col_lit() {
    let df = xy_df(); // x = [10, 20, 30]
    assert_eq!(eval_i32((col("x") % lit(3i32)).alias("mod3"), &df), vec![1, 2, 0]);
}

fn binary_expr_type_error_preserves_eval_operation_and_operator_detail() {
    let df = xy_df();

    let err = (col("x") + lit("not_numeric")).eval(&df).unwrap_err();

    assert_eq!(err.code(), ErrorCode::TypeMismatch);
    assert_eq!(err.operation(), "expr::eval_in");
    assert_eq!(err.detail_value("operator"), Some("add"));
}

fn binary_string_literal_comparisons_fit_without_broadcast_storage() {
    let rows = 32 * 1024;
    let values = (0..rows).map(|index| if index % 2 == 0 { "item_view" } else { "buy_comp" }).collect::<Vec<_>>();
    let validity = (0..rows).map(|index| index % 3 != 0).collect::<Vec<_>>();
    let events = nullable_series("event_type", &values, &validity).unwrap();
    let frame = df_with_series("event_type", events);
    let runtime = Runtime::builder().build().unwrap();
    let budget_bytes = 8 * 1024 * 1024;
    let token = execution_budget_token(
        &runtime,
        ExecutionBudgetRequest::new(budget_bytes).with_boundary("string_literal_comparison"),
    )
    .unwrap();
    // The scalar fits in the grant; a row-aligned copy of its characters alone exceeds it.
    let long_literal = "x".repeat(1024);
    assert!(long_literal.len() * rows > budget_bytes);
    let outcome = token
        .run("dataframe::with_columns", |exec| {
            frame.on(exec).with_columns([
                ("view", col("event_type").eq(lit("item_view").alias("event_name"))),
                ("long", col("event_type").eq(lit(long_literal))),
                ("null", col("event_type").eq(lit_null(TypeId::String))),
            ])
        })
        .unwrap();
    let output = outcome.value();
    assert_eq!(
        output.series("view").unwrap().to_optional_vec::<bool>().unwrap(),
        (0..rows).map(|index| validity[index].then_some(index % 2 == 0)).collect::<Vec<_>>()
    );
    assert_eq!(
        output.series("long").unwrap().to_optional_vec::<bool>().unwrap(),
        validity.iter().map(|valid| valid.then_some(false)).collect::<Vec<_>>()
    );
    assert_eq!(output.series("null").unwrap().null_count(), rows);
    assert!(outcome.report().allocator_high_water_bytes().unwrap() <= budget_bytes);

    let empty = str_df("event_type", &[]);
    assert_eq!(eval(col("event_type").eq("item_view"), &empty).len(), 0);
}

fn neg_expr() {
    let df = xy_df(); // x = [10, 20, 30]
    assert_eq!(eval_i32((-col("x")).alias("neg"), &df), vec![-10, -20, -30]);
}

fn bitand_bool() {
    let a = series::<bool>("a", &[true, true, false, false]).unwrap();
    let b = series::<bool>("b", &[true, false, true, false]).unwrap();
    let df = DataFrame::from_series([("a", a), ("b", b)]).unwrap();
    let result = (col("a") & col("b")).alias("and").eval(&df).unwrap();
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, false, false, false]);
    assert_eq!(eval_bool(col("a") & lit(true), &df), vec![true, true, false, false]);
    assert_eq!(eval(col("a") & lit_null(TypeId::Bool8), &df).null_count(), 4);
}

fn bitand_bool_scalar_lhs_without_lit() {
    let df = bool_df("b", &[true, false, true, false]);
    let result = eval((true & col("b")).alias("and"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, false, true, false]);
}

fn bitor_bool() {
    let a = series::<bool>("a", &[true, true, false, false]).unwrap();
    let b = series::<bool>("b", &[true, false, true, false]).unwrap();
    let df = DataFrame::from_series([("a", a), ("b", b)]).unwrap();
    let result = (col("a") | col("b")).alias("or").eval(&df).unwrap();
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, true, true, false]);
}

fn pow_builder() {
    let df = f64_df("x", &[2.0, 3.0, 4.0]);
    assert_eq!(eval_f64(col("x").pow(lit(2.0f64)).alias("sq"), &df), vec![4.0, 9.0, 16.0]);
}

fn pow_builder_scalar_without_lit() {
    let df = f64_df("x", &[2.0, 3.0, 4.0]);
    assert_eq!(eval_f64(col("x").pow(2.0f64).alias("sq"), &df), vec![4.0, 9.0, 16.0]);
}

fn pow_checked_fails_only_for_a_valid_zero_base_with_a_negative_exponent() {
    let pair = |bases: &[f64], exponents: &[f64], valid: &[bool]| {
        DataFrame::from_series([
            ("x", nullable_series::<f64>("x", bases, valid).unwrap()),
            ("e", series::<f64>("e", exponents).unwrap()),
        ])
        .unwrap()
    };
    let power = || col("x").pow_checked(col("e"));

    for zero in [0.0, -0.0] {
        let df = pair(&[2.0, zero], &[-1.0, -2.0], &[true, true]);
        // `pow` keeps the IEEE infinity that `pow_checked` rejects.
        assert_eq!(eval_f64(col("x").pow(col("e")), &df), vec![0.5, f64::INFINITY]);
        for expr in [power(), col("x").pow_checked(lit(-1.0f64)), lit(zero).pow_checked(col("e"))] {
            let error = expr.eval(&df).unwrap_err();
            assert_eq!(error.code(), ErrorCode::DivisionByZero);
            assert_eq!(error.detail_value("reason"), Some("zero_to_negative_power"));
        }
    }

    // A zero base and a negative exponent on different rows, or under a null, do not fail.
    let apart = pair(&[0.0, 2.0, 0.0, 0.0], &[3.0, -1.0, f64::NAN, -1.0], &[true, true, true, false]);
    let values = eval(power(), &apart).to_optional_vec::<f64>().unwrap();
    assert_eq!(values[..2], [Some(0.0), Some(0.5)]);
    assert!(values[2].unwrap().is_nan());
    assert_eq!(values[3], None);
    assert_eq!(
        eval(col("x").pow_checked(lit(2.0f64)), &apart).to_optional_vec::<f64>().unwrap(),
        vec![Some(0.0), Some(4.0), Some(0.0), None]
    );
    assert_eq!(eval(col("x").pow_checked(lit(-1.0f64)), &f64_df("x", &[])).len(), 0);

    let error = col("x").pow_checked(lit(2.0f64)).eval(&i32_df("x", &[2])).unwrap_err();
    assert_eq!(error.code(), ErrorCode::TypeMismatch);
}

fn is_distinct_from_takes_every_nan_as_one_value() {
    fn check<T>(name: &str, [zero, negative_zero, one, nan, other_nan]: [T; 5])
    where T: CudfType + Into<ScalarValue> {
        // Two nulls over different values, one null, equal values, both zeros, unequal
        // values, two NaN of one and of two bit patterns, and a NaN beside a value and a null.
        let left = [one, one, one, zero, one, nan, nan, nan, nan];
        let right = [nan, one, one, negative_zero, zero, nan, other_nan, one, one];
        let left_valid = [false, false, true, true, true, true, true, true, true];
        let right_valid = [false, true, true, true, true, true, true, true, false];
        let df = DataFrame::from_series([
            ("l", nullable_series::<T>("l", &left, &left_valid).unwrap()),
            ("r", nullable_series::<T>("r", &right, &right_valid).unwrap()),
        ])
        .unwrap();
        let not_distinct = [true, false, true, true, false, true, true, false, false];
        let is_nan = [false, false, false, false, false, true, true, true, true];
        let is_one = [false, false, true, false, true, false, false, false, false];
        for (rhs, same) in [(col("r"), not_distinct), (lit(other_nan), is_nan), (lit(one), is_one)] {
            assert_eq!(eval_bool(col("l").is_not_distinct_from(rhs.clone()), &df), same, "{name}");
            assert_eq!(eval_bool(col("l").is_distinct_from(rhs), &df), same.map(|same| !same), "{name}");
        }
        assert_eq!(
            eval_bool(lit(nan).is_not_distinct_from(col("r")), &df),
            [false, false, false, false, false, true, true, false, false],
            "{name}"
        );
    }
    check("f32", [0.0f32, -0.0, 1.0, f32::NAN, f32::from_bits(0xffc0_0001)]);
    check("f64", [0.0f64, -0.0, 1.0, f64::NAN, f64::from_bits(0xfff8_0000_0000_0001)]);

    let df = nullable_i32_df("x", &[1, 2, 3], &[true, true, false]);
    assert_eq!(eval_bool(col("x").is_distinct_from(lit(2i32)), &df), [true, false, true]);
    assert_eq!(eval_bool(col("x").is_not_distinct_from(col("x")), &df), [true, true, true]);
}

/// The device `pow` returns a neighbour of several of these results, such as
/// 2047.9999999999998 for `2^11`. The rows from the reciprocals on are not
/// exact but correctly rounded, and the last ones keep the zeros, infinities
/// and `NaN` of `pow`, which a product or a root alone does not give.
fn pow_checked_is_exact_where_float64_represents_the_result() {
    let smallest = f64::from_bits(1);
    let inverse_root = f64::from_bits((1023 + 537) << 52);
    let cases = [
        (2.0, 11.0, 2048.0),
        (2.0, 31.0, 2_147_483_648.0),
        (10.0, 17.0, 1e17),
        (10.0, 22.0, 1e22),
        (-19.0, 3.0, -6859.0),
        (19.0, 2.0, 361.0),
        (3.0, 33.0, 5_559_060_566_555_523.0),
        (9.0, 0.5, 3.0),
        (361.0, 1.5, 6859.0),
        (4.0, -0.5, 0.5),
        (0.25, -1.5, 8.0),
        (2.0, -1074.0, smallest),
        (0.5, 1074.0, smallest),
        (0.25, 537.0, smallest),
        (smallest, -0.5, inverse_root),
        (smallest, 0.5, 1.0 / inverse_root),
        (81.0, 0.25, 3.0),
        (130_321.0, 0.75, 6859.0),
        (6561.0, 0.375, 27.0),
        (1_853_020_188_851_841.0, 0.03125, 3.0),
        (f64::from_bits(1 << 50), 1.0 / 1024.0, 0.5),
        (f64::from_bits(1 << 50), -1.0 / 1024.0, 2.0),
        // The odd part and the exponent of a subnormal base and result.
        (f64::from_bits(9), 0.5, 3.0 / inverse_root),
        (f64::from_bits(3), 1.0, f64::from_bits(3)),
        (1.5, -1.0, 1.0 / 1.5),
        (10.0, -2.0, 0.01),
        (10.0, -3.0, 0.001),
        (10.0, -22.0, 1e-22),
        (81.0, -0.25, 1.0 / 3.0),
        (-3.0, -3.0, -1.0 / 27.0),
        (1.1, 2.0, 1.1 * 1.1),
        (300_007.0, 3.0, 27_001_890_044_100_343_u64 as f64),
        (2.0, 0.5, 2.0_f64.sqrt()),
        (0.5, -0.5, 2.0_f64.sqrt()),
        (2.0, 1.5, 8.0_f64.sqrt()),
        // Subnormal results that a second rounding would change.
        (f64::from_bits(0x1ff1_a3bf_a29a_fff2), 2.0, f64::from_bits(0x0004_dca0_c4c4_6dab)),
        (26_388_279_066_624.0, -23.0, f64::from_bits(0x0001_75bb_89a6_7c1b)),
        // The odd part of 6668^5 has more than 53 bits, so this is no product of two exact powers.
        (6668.0, 10.0, 6668_u128.pow(10) as f64),
        // Five exact square roots of 3^32, then a rounded one.
        (1_853_020_188_851_841.0, 1.0 / 64.0, 3.0_f64.sqrt()),
        (-1.0, 4097.0, -1.0),
        (-0.0, 3.0, -0.0),
        (-0.0, 0.5, 0.0),
        (f64::NEG_INFINITY, 0.5, f64::INFINITY),
        (f64::NEG_INFINITY, -3.0, -0.0),
        (f64::NEG_INFINITY, -1.5, 0.0),
        (1e200, 2.0, f64::INFINITY),
        (-1e-200, 3.0, -0.0),
        (-4.0, 0.5, f64::NAN),
        (f64::NAN, 0.0, 1.0),
    ];
    let same =
        |actual: f64, expected: f64| actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan());
    let bases = cases.map(|(base, _, _)| base);
    let exponents = cases.map(|(_, exponent, _)| exponent);
    let df = DataFrame::from_series([
        ("x", series::<f64>("x", &bases).unwrap()),
        ("e", series::<f64>("e", &exponents).unwrap()),
    ])
    .unwrap();
    let by_row = eval_f64(col("x").pow_checked(col("e")), &df);
    for ((base, exponent, expected), by_row) in cases.into_iter().zip(by_row) {
        assert!(same(by_row, expected), "{base:e}^{exponent} by row: {by_row:e}");
        let by_literal = eval_f64(col("x").pow_checked(lit(exponent)), &f64_df("x", &[base]))[0];
        assert!(same(by_literal, expected), "{base:e}^{exponent} by a literal exponent: {by_literal:e}");
    }
}

/// One operation rounds correctly where `pow` can miss. A product of rounded
/// factors is further from the result than `pow` on many of these rows, so they
/// keep the bits of `pow`.
fn pow_checked_rounds_one_operation_and_is_pow_otherwise() {
    let bases = (0..20_000).map(|row| f64::from(row * 25 + 110 + row % 24) / 100.0).collect::<Vec<_>>();
    let one_operation = |exponent: f64, base: f64| match exponent {
        2.0 => Some(base * base),
        0.5 => Some(base.sqrt()),
        -1.0 => Some(1.0 / base),
        _ => None,
    };
    let exponents = [2.0, 0.5, -1.0, 3.0, 4.0, 7.0, 12.5, 0.75, 0.3, -2.0, -3.0, -12.5];
    let by_row = (0..bases.len()).map(|row| exponents[row % exponents.len()]).collect::<Vec<_>>();
    let df = DataFrame::from_series([
        ("x", series::<f64>("x", &bases).unwrap()),
        ("e", series::<f64>("e", &by_row).unwrap()),
    ])
    .unwrap();
    // The square of more than 36 significant bits is rounded, and none of these bases is a square.
    let rounded = |base: f64| base.to_bits().trailing_zeros() < 17;
    assert!(bases.iter().filter(|base| rounded(**base)).count() > 15_000);
    let check = |exponent: Expr, exponent_of: &dyn Fn(usize) -> f64| {
        let checked = eval_f64(col("x").pow_checked(exponent.clone()), &df);
        let pow = eval_f64(col("x").pow(exponent), &df);
        for (row, base) in bases.iter().copied().enumerate().filter(|(_, base)| rounded(*base)) {
            let expected = one_operation(exponent_of(row), base).unwrap_or(pow[row]);
            let exponent = exponent_of(row);
            assert_eq!(checked[row].to_bits(), expected.to_bits(), "{base}^{exponent}: {:e}", checked[row]);
        }
    };
    check(col("e"), &|row| by_row[row]);
    for exponent in exponents {
        check(lit(exponent), &|_| exponent);
    }
}

fn floor_div_builder() {
    let df = xy_df(); // x = [10, 20, 30]
    assert_eq!(eval_i32(col("x").floor_div(lit(3i32)).alias("fd"), &df), vec![3, 6, 10]);
}

fn abs_builder() {
    let df = i32_df("v", &[-5, 0, 7]);
    assert_eq!(eval_i32(col("v").abs().alias("a"), &df), vec![5, 0, 7]);
}

fn sqrt_builder() {
    let df = f64_df("v", &[4.0, 9.0, 16.0]);
    assert_eq!(eval_f64(col("v").sqrt().alias("r"), &df), vec![2.0, 3.0, 4.0]);
}

fn ceil_floor_builder() {
    let df = f64_df("v", &[1.2, 2.7, -0.5]);
    assert_eq!(eval_f64(col("v").ceil().alias("c"), &df), vec![2.0, 3.0, 0.0]);
    assert_eq!(eval_f64(col("v").floor().alias("f"), &df), vec![1.0, 2.0, -1.0]);
}

fn round_builder_uses_half_up_semantics() {
    let df = f64_df("v", &[1.235, 2.225, -1.235, -2.225]);

    assert_eq!(eval_f64(col("v").round(2).alias("r"), &df), vec![1.24, 2.23, -1.24, -2.23]);
}

fn round_builder_supports_decimal128() {
    let df = decimal128_df_from_arrow("amount", vec![Some(12345), Some(12344), Some(-12345)], 20, 3);

    let result = eval(col("amount").round(2).alias("rounded_amount"), &df);

    assert_eq!(result.dtype().unwrap(), DataType::fixed_point(TypeId::Decimal128, -2).unwrap());
    assert_eq!(host_export_i128_values(&result), vec![1235, 1234, -1235]);
}

fn gt_lit_produces_bool() {
    let df = xy_df();
    let result = eval(col("x").gt(lit(15i32)).alias("big"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![false, true, true]);
}

fn gt_scalar_without_lit_produces_bool() {
    let df = xy_df();
    let result = eval(col("x").gt(15i32).alias("big"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![false, true, true]);
}

fn eq_col_col() {
    let x = series::<i32>("a", &[1, 2, 3]).unwrap();
    let y = series::<i32>("b", &[1, 99, 3]).unwrap();
    let df = DataFrame::from_series([("a", x), ("b", y)]).unwrap();
    let result = col("a").eq(col("b")).alias("same").eval(&df).unwrap();
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, false, true]);
}

fn lt_lit_with_alias() {
    let df = xy_df();
    assert_eq!(eval_bool(col("x").lt(lit(25i32)).alias("small"), &df), vec![true, true, false]);
}

fn ne_col_col() {
    let x = series::<i32>("a", &[1, 2, 3]).unwrap();
    let y = series::<i32>("b", &[1, 99, 3]).unwrap();
    let df = DataFrame::from_series([("a", x), ("b", y)]).unwrap();
    let result = col("a").ne(col("b")).alias("diff").eval(&df).unwrap();
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![false, true, false]);
}

fn ge_and_le() {
    let df = xy_df();
    assert_eq!(eval_bool(col("x").ge(lit(20i32)).alias("ge20"), &df), vec![false, true, true]);
    assert_eq!(eval_bool(col("x").le(lit(20i32)).alias("le20"), &df), vec![true, true, false]);
}

fn timestamp_days_literal_comparison_matches_tpch_date_filter_shape() {
    let shipdate = series("shipdate", &[18_262i32, 18_263, 18_264])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationDays)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampDays)
        .unwrap();
    let df = df_with_series("shipdate", shipdate);

    let result = eval(
        col("shipdate")
            .lt(lit(ScalarValue::Timestamp { raw: 18_263, resolution: TimestampResolution::Days }))
            .alias("before_cutoff"),
        &df,
    );

    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, false, false]);
}

fn timestamp_days_plus_duration_expr_preserves_timestamp_resolution() {
    let shipdate = series("shipdate", &[18_262i32, 18_263, 18_264])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationDays)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampDays)
        .unwrap();
    let df = df_with_series("shipdate", shipdate);

    let result = eval(
        (col("shipdate") + lit(ScalarValue::Duration { raw: 5, resolution: TimestampResolution::Days }))
            .alias("later_shipdate"),
        &df,
    );

    assert_eq!(result.dtype().unwrap().id(), TypeId::TimestampDays);
    assert_eq!(host_export_i32_values(&result), vec![18_267, 18_268, 18_269]);
}

fn timestamp_days_datetime_offset_adds_calendrical_months() {
    let shipdate = series("shipdate", &[18_262i32, 18_293, 18_322])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationDays)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampDays)
        .unwrap();
    let df = df_with_series("shipdate", shipdate);

    let result = eval(col("shipdate").dt().offset(1, 2, 0).alias("shifted_shipdate"), &df);

    assert_eq!(result.dtype().unwrap().id(), TypeId::TimestampDays);
    assert_eq!(host_export_i32_values(&result), vec![18_295, 18_324, 18_355]);
}

fn timestamp_days_datetime_offset_rejects_non_exact_duration_resolution() {
    let shipdate = series("shipdate", &[18_262i32])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationDays)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampDays)
        .unwrap();
    let df = df_with_series("shipdate", shipdate);

    let err = col("shipdate").dt().offset(0, 0, 1).alias("shifted_shipdate").eval(&df).unwrap_err();

    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(err.operation(), "expr::eval_in");
    assert_eq!(err.detail_value("resolution"), Some("Days"));
    assert_eq!(err.detail_value("days"), Some("0"));
    assert_eq!(err.detail_value("nanoseconds"), Some("1"));
}

fn datetime_offset_zero_interval_still_rejects_non_timestamp_input() {
    let df = i32_df("x", &[1, 2, 3]);

    let err = col("x").dt().offset(0, 0, 0).alias("x").eval(&df).unwrap_err();

    assert_eq!(err.code(), ErrorCode::TypeMismatch);
    assert_eq!(err.operation(), "expr::eval_in");
    assert_eq!(err.detail_value("actual_type_id"), Some("int32"));
    assert_eq!(err.detail_value("expected_family"), Some("timestamp"));
}

fn timestamp_expr_datetime_namespace_extracts_components() {
    let dates = series("ts", &[0i32, 31, 365])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationDays)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampDays)
        .unwrap();
    let df = df_with_series("ts", dates);

    assert_eq!(eval_i16(col("ts").dt().year().alias("year"), &df), vec![1970, 1970, 1971]);
    assert_eq!(eval_i16(col("ts").dt().month().alias("month"), &df), vec![1, 2, 1]);
    assert_eq!(eval_i16(col("ts").dt().day().alias("day"), &df), vec![1, 1, 1]);
    assert_output_name(col("ts").dt().year(), Some("ts"));
}

fn timestamp_expr_datetime_namespace_extracts_time_of_day_components() {
    // 2020-03-04 12:34:56.789123 and 1969-12-31 23:59:59.999999.
    let instants = series("ts", &[1_583_325_296_789_123i64, -1])
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::DurationMicroseconds)
        .unwrap()
        .on(Exec::RETAINED)
        .astype(TypeId::TimestampMicroseconds)
        .unwrap();
    let df = df_with_series("ts", instants);

    assert_eq!(eval_i16(col("ts").dt().hour().alias("hour"), &df), vec![12, 23]);
    assert_eq!(eval_i16(col("ts").dt().minute().alias("minute"), &df), vec![34, 59]);
    assert_eq!(eval_i16(col("ts").dt().second().alias("second"), &df), vec![56, 59]);
    assert_eq!(eval_i16(col("ts").dt().millisecond().alias("millisecond"), &df), vec![789, 999]);
    assert_eq!(eval_i16(col("ts").dt().microsecond().alias("microsecond"), &df), vec![123, 999]);
    assert_output_name(col("ts").dt().hour(), Some("ts"));
}

fn is_null_expr() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);
    let result = eval(col("v").is_null().alias("nulls"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![false, true, false]);
}

fn is_not_null_expr() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);
    assert_eq!(eval_bool(col("v").is_not_null().alias("valid"), &df), vec![true, false, true]);
}

fn cast_i32_to_f64() {
    let df = xy_df();
    let result = eval(col("x").cast(TypeId::Float64).alias("xf"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert_eq!(result.to_vec_strict::<f64>().unwrap(), vec![10.0, 20.0, 30.0]);
}

fn cast_f64_to_i64_truncates_and_preserves_nulls() {
    let df = nullable_f64_df("x", &[1.9, -1.9, 0.0], &[true, true, false]);

    let result = eval(col("x").cast(TypeId::Int64).alias("xi"), &df);

    assert_eq!(result.dtype().unwrap().id(), TypeId::Int64);
    assert_eq!(result.to_optional_vec::<i64>().unwrap(), vec![Some(1), Some(-1), None]);
}

fn cast_f64_to_i64_rejects_nan_and_unrepresentable_values() {
    let df = f64_df("x", &[f64::NAN, f64::INFINITY, 1.0e40]);

    let err = col("x").cast(TypeId::Int64).alias("xi").eval(&df).unwrap_err();

    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

fn dataframe_cast_column_f64_to_i64_uses_checked_semantics() {
    let df = nullable_f64_df("x", &[1.9, -1.9, 0.0], &[true, true, false]);

    let result = df.on(Exec::RETAINED).cast_column("x", TypeId::Int64).unwrap();

    assert_eq!(result.series("x").unwrap().dtype().unwrap().id(), TypeId::Int64);
    assert_eq!(result.series("x").unwrap().to_optional_vec::<i64>().unwrap(), vec![Some(1), Some(-1), None]);

    let invalid = f64_df("x", &[f64::NAN, f64::INFINITY, 1.0e40]);
    let err = invalid.on(Exec::RETAINED).cast_column("x", TypeId::Int64).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ValueOutOfRange);
}

fn cast_decimal128_to_f64_uses_decimal_scale() {
    let df = decimal128_df_from_arrow("amount", vec![Some(12345), Some(-678), None], 20, 2);

    let result = eval(col("amount").cast(TypeId::Float64).alias("amount_f64"), &df);

    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert_eq!(result.to_optional_vec::<f64>().unwrap(), vec![Some(123.45), Some(-6.78), None]);
}

fn filter_expr_falls_back_to_boolean_mask_for_cast_predicates() {
    let df = xy_df();

    let filtered = df.on(Exec::RETAINED).filter_expr(col("x").cast(TypeId::Float64).gt(15.0f64)).unwrap();

    assert_eq!(filtered.series("x").unwrap().to_vec_strict::<i32>().unwrap(), vec![20, 30]);
    assert_eq!(filtered.series("y").unwrap().to_vec_strict::<i32>().unwrap(), vec![2, 3]);
}

fn not_operator() {
    let df = bool_df("mask", &[true, false, true]);
    assert_eq!(eval_bool((!col("mask")).alias("inv"), &df), vec![false, true, false]);
}

fn with_columns_adds_new_column() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([(col("x") + col("y")).alias("sum")]).unwrap();
    assert_eq!(df2.num_columns(), 3);
    assert_eq!(df2.column_names(), vec!["x", "y", "sum"]);
    let sum = df2.series("sum").unwrap();
    assert_eq!(sum.to_vec_strict::<i32>().unwrap(), vec![11, 22, 33]);
}

fn with_columns_replaces_existing() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([(col("x") * lit(2i32)).alias("x")]).unwrap();
    assert_eq!(df2.num_columns(), 2);
    let x = df2.series("x").unwrap();
    assert_eq!(x.to_vec_strict::<i32>().unwrap(), vec![20, 40, 60]);
}

fn with_columns_multiple_exprs() {
    let df = xy_df();
    let df2 = df
        .on(Exec::RETAINED)
        .with_columns([(col("x") + lit(1i32)).alias("x1"), (col("y") * lit(10i32)).alias("y10")])
        .unwrap();
    assert_eq!(df2.num_columns(), 4);
    assert_eq!(df2.series("x1").unwrap().to_vec_strict::<i32>().unwrap(), vec![11, 21, 31]);
    assert_eq!(df2.series("y10").unwrap().to_vec_strict::<i32>().unwrap(), vec![10, 20, 30]);
}

fn with_columns_named_pair_allows_binary_expr_without_alias() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([("x1", col("x") + 1i32)]).unwrap();
    assert_eq!(df2.num_columns(), 3);
    assert_eq!(df2.series("x1").unwrap().to_vec_strict::<i32>().unwrap(), vec![11, 21, 31]);
}

fn with_columns_named_pair_allows_if_else_without_alias() {
    let df = i32_df("x", &[1, 2, 3]);
    let df2 =
        df.on(Exec::RETAINED).with_columns([("big", when(col("x").gt(1i32)).then(100i32).otherwise(0i32))]).unwrap();
    assert_eq!(df2.series("big").unwrap().to_vec_strict::<i32>().unwrap(), vec![0, 100, 100]);
}

fn with_columns_named_pair_overrides_inner_alias() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([("x1", (col("x") + 1i32).alias("ignored"))]).unwrap();
    assert_eq!(df2.num_columns(), 3);
    assert_eq!(df2.column_names(), vec!["x", "y", "x1"]);
    assert_eq!(df2.series("x1").unwrap().to_vec_strict::<i32>().unwrap(), vec![11, 21, 31]);
}

fn with_columns_named_pair_overrides_inherited_output_name() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([("x_copy", col("x").cast(TypeId::Float64))]).unwrap();
    assert_eq!(df2.num_columns(), 3);
    assert_eq!(df2.column_names(), vec!["x", "y", "x_copy"]);
    assert_eq!(df2.series("x_copy").unwrap().dtype().unwrap().id(), TypeId::Float64);
}

fn with_columns_no_alias_errors() {
    let df = xy_df();
    // (col + lit) has no alias and is not a bare col(); should error.
    let err = df.on(Exec::RETAINED).with_columns([col("x") + lit(1i32)]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnsupportedOperation);
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(err.operation(), "dataframe::with_columns");
    assert_eq!(error_context_value(&err, "resource").as_deref(), Some("output_name"));
    assert_eq!(error_context_value(&err, "reason").as_deref(), Some("missing_output_name"));
    assert_eq!(
        error_context_value(&err, "remedy").as_deref(),
        Some("use .alias(...) or provide an explicit (name, expr) pair"),
    );
}

fn with_columns_sees_original_state() {
    let df = xy_df(); // x = [10,20,30], y = [1,2,3]
    // Both expressions see the original x, even though the first replaces x.
    let df2 =
        df.on(Exec::RETAINED).with_columns([lit(0i32).alias("x"), (col("x") + lit(1i32)).alias("x_plus_one")]).unwrap();
    let x = df2.series("x").unwrap();
    assert_eq!(x.to_vec_strict::<i32>().unwrap(), vec![0, 0, 0]);
    let xp = df2.series("x_plus_one").unwrap();
    assert_eq!(xp.to_vec_strict::<i32>().unwrap(), vec![11, 21, 31]);
}

fn with_columns_bare_col_uses_column_name() {
    let df = xy_df();
    // Bare col("x") has output_name = Some("x"), so it should work without .alias().
    let df2 = df.on(Exec::RETAINED).with_columns([col("x")]).unwrap();
    assert_eq!(df2.num_columns(), 2);
}

fn output_name_propagates_through_cast() {
    assert_output_name(col("x").cast(TypeId::Float64), Some("x"));
}

fn output_name_propagates_through_is_null() {
    assert_output_name(col("x").is_null(), Some("x"));
}

fn output_name_propagates_through_is_not_null() {
    assert_output_name(col("x").is_not_null(), Some("x"));
}

fn output_name_propagates_through_unary_op() {
    assert_output_name(col("x").abs(), Some("x"));
}

fn output_name_propagates_through_log() {
    assert_output_name(col("x").log(), Some("x"));
}

fn with_columns_cast_no_alias_needed() {
    let df = xy_df();
    let df2 = df.on(Exec::RETAINED).with_columns([col("x").cast(TypeId::Float64)]).unwrap();
    assert_eq!(df2.num_columns(), 2);
    assert_eq!(df2.series("x").unwrap().dtype().unwrap().id(), TypeId::Float64);
}

fn with_columns_is_null_no_alias_needed() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);
    let df2 = df.on(Exec::RETAINED).with_columns([col("v").is_null()]).unwrap();
    assert_eq!(df2.series("v").unwrap().dtype().unwrap().id(), TypeId::Bool8);
}

fn in_list_expression_evaluates_literal_membership_with_nulls() {
    let df = nullable_i32_df("v", &[1, 0, 3, 4], &[true, false, true, true]);

    let result = eval(col("v").is_in_list(vec![lit(1i32), lit(4i32)]).alias("member"), &df);
    assert_eq!(result.to_optional_vec::<bool>().unwrap(), vec![Some(true), None, Some(false), Some(true)]);

    let result = eval(col("v").is_not_in_list(vec![lit(1i32), lit(4i32)]).alias("not_member"), &df);
    assert_eq!(result.to_optional_vec::<bool>().unwrap(), vec![Some(false), None, Some(true), Some(false)]);
}

/// The third list is null and owns the elements 30 and 40, which no operation
/// may read. The smallest `i32` index overflows when libcudf negates it.
fn list_expression_reads_elements_and_lengths() {
    let lists = ListArray::new(
        Arc::new(Field::new("item", ArrowDataType::Int32, true)),
        OffsetBuffer::from_lengths([2, 0, 2, 1]),
        Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40), Some(50)])),
        Some(NullBuffer::from(vec![true, true, false, true])),
    );
    let batch = RecordBatch::try_from_iter([("v", Arc::new(lists) as ArrayRef)]).unwrap();
    let runtime = Runtime::builder().build().unwrap();
    let df = DataFrame::from_record_batch(&runtime, &batch).unwrap();

    for (index, expected) in [
        (0, [Some(10), None, None, Some(50)]),
        (1, [None; 4]),
        (-1, [None, None, None, Some(50)]),
        (-2, [Some(10), None, None, None]),
        (i32::MAX, [None; 4]),
        (i32::MIN, [None; 4]),
    ] {
        assert_eq!(eval(col("v").list().element(index), &df).to_optional_vec::<i32>().unwrap(), expected, "{index}");
    }
    let lengths = eval(col("v").list().len(), &df).to_optional_vec::<i32>().unwrap();
    assert_eq!(lengths, [Some(2), Some(0), None, Some(1)]);
}

/// The first two lists of the array are cut off by the slice, so the offsets of the others do not
/// start at zero. The null list still spans the string "dd".
fn list_string_bytes_counts_the_strings_of_each_list() {
    let lists = |values: StringArray, lengths: &[usize], validity: Option<Vec<bool>>| {
        ListArray::new(
            Arc::new(Field::new("item", ArrowDataType::Utf8, true)),
            OffsetBuffer::from_lengths(lengths.iter().copied()),
            Arc::new(values),
            validity.map(NullBuffer::from),
        )
    };
    let values = StringArray::from(vec![Some("cut"), Some("off"), Some("a"), None, Some("日本"), Some("dd"), Some("")]);
    let whole = lists(values, &[1, 1, 3, 0, 1, 1], Some(vec![true, true, true, true, false, true]));
    let runtime = Runtime::builder().build().unwrap();
    let string_bytes = |array: ListArray| {
        let batch = RecordBatch::try_from_iter([("v", Arc::new(array) as ArrayRef)]).unwrap();
        let frame = DataFrame::from_record_batch(&runtime, &batch).unwrap();
        frame.series("v").unwrap().on(runtime.exec()).list().string_bytes().unwrap()
    };
    let bytes = |array| string_bytes(array).to_vec_strict::<i64>().unwrap();
    assert_eq!(bytes(whole.slice(2, 3)), [7, 0, 2]);
    assert_eq!(bytes(whole), [3, 3, 7, 0, 2, 0]);
    assert_eq!(bytes(lists(StringArray::from(Vec::<&str>::new()), &[0, 0], None)), [0, 0]);
    let no_rows = string_bytes(lists(StringArray::from(Vec::<&str>::new()), &[], None));
    assert_eq!((no_rows.len(), no_rows.dtype().unwrap().id()), (0, TypeId::Int64));

    let numbers = ListArray::from_iter_primitive::<Int32Type, _, _>([Some([Some(1)])]);
    let batch = RecordBatch::try_from_iter([("v", Arc::new(numbers) as ArrayRef)]).unwrap();
    let frame = DataFrame::from_record_batch(&runtime, &batch).unwrap();
    let error = frame.series("v").unwrap().on(runtime.exec()).list().string_bytes().unwrap_err();
    assert_eq!(error.code(), ErrorCode::TypeMismatch);
}

fn explode_repeats_rows_and_skips_elements_under_null_lists() {
    let lists = ListArray::new(
        Arc::new(Field::new("item", ArrowDataType::Int32, true)),
        OffsetBuffer::from_lengths([1, 2, 0, 2, 1]),
        Arc::new(Int32Array::from(vec![Some(9), Some(10), None, Some(30), Some(40), Some(50)])),
        Some(NullBuffer::from(vec![true, true, true, false, true])),
    );
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4])) as ArrayRef),
        ("v", Arc::new(lists) as ArrayRef),
        ("name", Arc::new(StringArray::from(vec![Some("z"), Some("a"), Some("b"), Some("c"), None])) as ArrayRef),
    ])
    .unwrap();
    let runtime = Runtime::builder().build().unwrap();
    let df = DataFrame::from_record_batch(&runtime, &batch).unwrap();
    let columns = |frame: &DataFrame| {
        assert_eq!(frame.column_names(), ["id", "v", "name"]);
        let batch = frame.to_record_batch().unwrap();
        let ids = batch.column(0).as_primitive::<Int32Type>().values().to_vec();
        let elements = batch.column(1).as_primitive::<Int32Type>().iter().collect::<Vec<_>>();
        let names = batch.column(2).as_string::<i32>().iter().map(|name| name.map(str::to_owned)).collect::<Vec<_>>();
        (ids, elements, names)
    };
    let name = |name: &str| Some(name.to_string());

    assert_eq!(
        columns(&df.on(Exec::RETAINED).explode("v", 1..5).unwrap()),
        (vec![1, 1, 4], vec![Some(10), None, Some(50)], vec![name("a"), name("a"), None]),
    );
    assert_eq!(
        columns(&df.on(Exec::RETAINED).explode_outer("v", 1..5).unwrap()),
        (
            vec![1, 1, 2, 3, 4],
            vec![Some(10), None, None, None, Some(50)],
            vec![name("a"), name("a"), name("b"), name("c"), None],
        ),
    );
    assert_eq!(df.on(Exec::RETAINED).explode_outer("v", 2..2).unwrap().num_rows(), 0);
    for (column, rows) in [("v", 3..6), ("id", 0..5)] {
        let error = df.on(Exec::RETAINED).explode(column, rows).unwrap_err();
        assert_eq!((error.code(), error.operation()), (ErrorCode::ForeignInvalidArgument, "dataframe::explode"));
    }
}

fn in_list_expression_rejects_empty_haystack() {
    let df = i32_df("v", &[1, 2, 3]);

    let err = col("v").is_in_list(vec![]).alias("member").eval(&df).unwrap_err();

    assert_eq!(err.code(), ErrorCode::UnsupportedOperation);
    assert_eq!(err.operation(), "expr::eval_in");
    assert_eq!(err.detail_value("reason"), Some("empty_in_list"));
}

fn is_not_in_list_expression_propagates_nulls_for_all_null_input() {
    let df = nullable_i32_df("v", &[0, 0, 0], &[false, false, false]);

    let result = eval(col("v").is_not_in_list(vec![lit(1i32)]).alias("not_member"), &df);

    assert_eq!(result.to_optional_vec::<bool>().unwrap(), vec![None, None, None]);
}

fn is_not_in_list_expression_propagates_nulls_for_all_null_haystack() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);

    let result = eval(col("v").is_not_in_list(vec![lit_null(TypeId::Int32)]).alias("not_member"), &df);

    assert_eq!(result.to_optional_vec::<bool>().unwrap(), vec![None, None, None]);
}

fn log_expr() {
    let df = f64_df("x", &[1.0, std::f64::consts::E, std::f64::consts::E * std::f64::consts::E]);
    let result = eval(col("x").log().alias("ln_x"), &df);
    let values = result.to_vec_strict::<f64>().unwrap();

    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert!((values[0] - 0.0).abs() < 1e-10);
    assert!((values[1] - 1.0).abs() < 1e-10);
    assert!((values[2] - 2.0).abs() < 1e-10);
}

fn exp_expr() {
    let df = f64_df("x", &[0.0, 1.0, f64::NEG_INFINITY]);
    let result = eval(col("x").exp().alias("exp_x"), &df);
    let values = result.to_vec_strict::<f64>().unwrap();

    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert_eq!(values[0], 1.0);
    assert!((values[1] - std::f64::consts::E).abs() < 1e-12);
    assert_eq!(values[2], 0.0);
}

fn fillna_scalar_replaces_nulls() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);
    let result = eval(col("v").fillna(0i32).alias("filled"), &df);
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![1, 0, 3]);
    assert_eq!(result.null_count(), 0);
}

fn fillna_scalar_preserves_output_name() {
    assert_output_name(col("v").fillna(0i32), Some("v"));
}

fn fillna_with_column_path() {
    let v = nullable_series::<i32>("v", &[1, 0, 3], &[true, false, true]).unwrap();
    let backup = series::<i32>("backup", &[10, 20, 30]).unwrap();
    let df = DataFrame::from_series([("v", v), ("backup", backup)]).unwrap();
    let result = col("v").fillna_with(col("backup")).alias("filled").eval(&df).unwrap();
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![1, 20, 3]);
    assert_eq!(result.null_count(), 0);
}

fn fillna_with_preserves_output_name() {
    assert_output_name(col("v").fillna_with(col("backup")), Some("v"));
}

fn ffill_expr() {
    let df = nullable_i32_df("v", &[1, 0, 3, 0], &[true, false, true, false]);
    assert_eq!(eval_i32(col("v").ffill().alias("ff"), &df), vec![1, 1, 3, 3]);
}

fn bfill_expr() {
    let df = nullable_i32_df("v", &[0, 0, 3, 0], &[false, false, true, false]);
    let result = eval(col("v").bfill().alias("bf"), &df);
    // Last element remains null since there's no following value.
    assert_eq!(result.null_count(), 1);
    let vals = result.to_optional_vec::<i32>().unwrap();
    assert_eq!(vals, vec![Some(3), Some(3), Some(3), None]);
}

fn cumsum_expr() {
    // cumsum output type for i32 is i32 (scan preserves type)
    let df = i32_df("x", &[1, 2, 3, 4]);
    assert_eq!(eval_i32(col("x").cumsum().alias("cs"), &df), vec![1, 3, 6, 10]);
}

fn cummin_expr() {
    let df = i32_df("x", &[3, 1, 4, 1]);
    assert_eq!(eval_i32(col("x").cummin().alias("cm"), &df), vec![3, 1, 1, 1]);
}

fn cummax_expr() {
    let df = i32_df("x", &[1, 3, 2, 5]);
    assert_eq!(eval_i32(col("x").cummax().alias("cm"), &df), vec![1, 3, 3, 5]);
}

fn cumprod_expr() {
    let df = i32_df("x", &[1, 2, 3, 4]);
    assert_eq!(eval_i32(col("x").cumprod().alias("cp"), &df), vec![1, 2, 6, 24]);
}

fn cumsum_preserves_output_name() {
    assert_output_name(col("x").cumsum(), Some("x"));
}

fn with_columns_fillna_no_alias_needed() {
    let df = nullable_i32_df("v", &[1, 0, 3], &[true, false, true]);
    let df2 = df.on(Exec::RETAINED).with_columns([col("v").fillna(99i32)]).unwrap();
    assert_eq!(df2.series("v").unwrap().null_count(), 0);
    assert_eq!(df2.series("v").unwrap().to_vec_strict::<i32>().unwrap(), vec![1, 99, 3]);
}

fn with_columns_cumsum_no_alias_needed() {
    let df = i32_df("x", &[1, 2, 3]);
    let df2 = df.on(Exec::RETAINED).with_columns([col("x").cumsum()]).unwrap();
    assert_eq!(df2.series("x").unwrap().to_vec_strict::<i32>().unwrap(), vec![1, 3, 6]);
}

// Aggregate results are broadcast to every input row.
fn agg_sum() {
    let df = i32_df("x", &[10, 20, 30]);
    let result = eval(col("x").agg().sum().alias("s"), &df);
    assert_eq!(result.len(), 3);
    // i32 sum → i64
    assert_eq!(result.to_vec_strict::<i64>().unwrap(), vec![60, 60, 60]);
}

fn agg_mean() {
    let df = i32_df("x", &[10, 20, 30]);
    let result = eval(col("x").agg().mean().alias("m"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert_eq!(result.to_vec_strict::<f64>().unwrap(), vec![20.0, 20.0, 20.0]);
}

fn agg_min_max() {
    let df = i32_df("x", &[10, 20, 30]);
    assert_eq!(eval_i32(col("x").agg().min().alias("mn"), &df), vec![10, 10, 10]);
    assert_eq!(eval_i32(col("x").agg().max().alias("mx"), &df), vec![30, 30, 30]);
}

fn agg_std_var() {
    let df = f64_df("x", &[2.0, 4.0, 6.0]);
    let std_r = eval(col("x").agg().std(1).alias("s"), &df);
    assert_eq!(std_r.dtype().unwrap().id(), TypeId::Float64);
    let var_r = eval(col("x").agg().var(1).alias("v"), &df);
    assert_eq!(var_r.dtype().unwrap().id(), TypeId::Float64);
    // var = 4.0, std = 2.0 for [2,4,6] with ddof=1
    let std_vals = std_r.to_vec_strict::<f64>().unwrap();
    assert!((std_vals[0] - 2.0).abs() < 1e-10);
    let var_vals = var_r.to_vec_strict::<f64>().unwrap();
    assert!((var_vals[0] - 4.0).abs() < 1e-10);
}

fn agg_median() {
    let df = i32_df("x", &[10, 20, 30]);
    let result = eval(col("x").agg().median().alias("med"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Float64);
    assert_eq!(result.to_vec_strict::<f64>().unwrap(), vec![20.0, 20.0, 20.0]);
}

fn agg_any_all() {
    let df = bool_df("f", &[true, false, true]);
    assert_eq!(eval_bool(col("f").agg().any().alias("a"), &df), vec![true, true, true]);
    assert_eq!(eval_bool(col("f").agg().all().alias("b"), &df), vec![false, false, false]);
}

fn agg_product() {
    let df = i32_df("x", &[2, 3, 5]);
    assert_eq!(eval_i32(col("x").agg().product().alias("p"), &df), vec![30, 30, 30]);
}

fn agg_sum_string_reports_expr_reduce_operation_on_type_error() {
    let df = str_df("s", &["a", "b"]);
    let err = col("s").agg().sum().alias("total").eval(&df).unwrap_err();

    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(err.code(), ErrorCode::UnsupportedDtype);
    assert_eq!(err.operation(), "expr::reduce");
    assert_eq!(err.fact_value(FactKeyName::TypeId), Some(&FactValue::TypeId(TypeId::String)));
    assert_eq!(error_context_value(&err, "input_type").as_deref(), None);
}

fn reduce_requires_explicit_output_name() {
    assert_output_name(col("x").agg().sum(), None);
}

fn pct_pattern() {
    let df = f64_df("x", &[10.0, 20.0, 30.0]);
    // (x / x.agg().sum()) should give each row's fraction of total.
    let vals = eval_f64((col("x") / col("x").agg().sum()).alias("pct"), &df);
    assert!((vals[0] - 10.0 / 60.0).abs() < 1e-10);
    assert!((vals[1] - 20.0 / 60.0).abs() < 1e-10);
    assert!((vals[2] - 30.0 / 60.0).abs() < 1e-10);
}

fn with_columns_rejects_unaliased_reduce() {
    let df = i32_df("x", &[10, 20, 30]);
    let err = df.on(Exec::RETAINED).with_columns([col("x").agg().sum()]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnsupportedOperation);
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(err.operation(), "dataframe::with_columns");
    assert_eq!(error_context_value(&err, "resource").as_deref(), Some("output_name"));
    assert_eq!(error_context_value(&err, "reason").as_deref(), Some("missing_output_name"));
    assert_eq!(
        error_context_value(&err, "remedy").as_deref(),
        Some("use .alias(...) or provide an explicit (name, expr) pair"),
    );
}

fn with_columns_reduce_requires_alias_or_explicit_name() {
    let df = i32_df("x", &[10, 20, 30]);
    let df2 = df.on(Exec::RETAINED).with_columns([("x_total", col("x").agg().sum())]).unwrap();
    assert_eq!(df2.series("x_total").unwrap().to_vec_strict::<i64>().unwrap(), vec![60, 60, 60]);
}

fn str_lower_expr() {
    let df = str_df("s", &["Hello", "WORLD", "Foo"]);
    let result = eval(col("s").str().lower().alias("lo"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::String);
    assert_eq!(result.len(), 3);
}

fn str_upper_expr() {
    let df = str_df("s", &["Hello", "world", "Foo"]);
    let result = eval(col("s").str().upper().alias("up"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::String);
}

fn str_strip_expr() {
    let df = str_df("s", &["  hi  ", " lo", "ok "]);
    let stripped = eval(col("s").str().strip().alias("st"), &df);
    assert_eq!(stripped.dtype().unwrap().id(), TypeId::String);
    let l = eval(col("s").str().lstrip().alias("ls"), &df);
    assert_eq!(l.dtype().unwrap().id(), TypeId::String);
    let r = eval(col("s").str().rstrip().alias("rs"), &df);
    assert_eq!(r.dtype().unwrap().id(), TypeId::String);
}

fn str_len_expr() {
    let df = str_df("s", &["ab", "cde", "f"]);
    assert_eq!(eval_i32(col("s").str().len().alias("n"), &df), vec![2, 3, 1]);
}

fn str_byte_count_expr() {
    let df = str_df("s", &["ab", "cde", "f"]);
    assert_eq!(eval_i32(col("s").str().byte_count().alias("n"), &df), vec![2, 3, 1]);
}

fn str_contains_expr() {
    let df = str_df("s", &["foobar", "baz", "foo"]);
    let result = eval(col("s").str().contains("foo").alias("has"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, false, true]);
}

fn str_like_expr() {
    let df = str_df("s", &["abc", "axc", "abbc", "literal%"]);
    let result = eval(col("s").str().like("a_c").alias("matches"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::Bool8);
    assert_eq!(result.to_vec_strict::<bool>().unwrap(), vec![true, true, false, false]);

    let escaped = eval(col("s").str().like_escape("literal/%", "/").alias("escaped"), &df);
    assert_eq!(escaped.to_vec_strict::<bool>().unwrap(), vec![false, false, false, true]);
}

fn str_slice_expr() {
    let df = str_df("s", &["abcdef", "\u{4F60}\u{597D}\u{4E16}\u{754C}"]);
    let result = eval(col("s").str().slice(StringSliceOptions::new(Some(1), Some(3))).alias("part"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::String);
    assert_eq!(result.to_strings_strict().unwrap(), vec!["bc".to_string(), "\u{597D}\u{4E16}".to_string()]);
}

fn str_startswith_expr() {
    let df = str_df("s", &["abc", "bca", "axy"]);
    assert_eq!(eval_bool(col("s").str().starts_with("a").alias("sw"), &df), vec![true, false, true]);
}

fn str_endswith_expr() {
    let df = str_df("s", &["abc", "bca", "xya"]);
    assert_eq!(eval_bool(col("s").str().ends_with("a").alias("ew"), &df), vec![false, true, true]);
}

fn str_preserves_output_name() {
    assert_output_name(col("s").str().lower(), Some("s"));
}

fn with_columns_str_lower_no_alias() {
    let df = str_df("s", &["Hello", "WORLD"]);
    let df2 = df.on(Exec::RETAINED).with_columns([col("s").str().lower()]).unwrap();
    assert_eq!(df2.series("s").unwrap().dtype().unwrap().id(), TypeId::String);
}

fn when_then_otherwise_basic() {
    let df = i32_df("x", &[1, 2, 3]);
    assert_eq!(
        eval_i32(when(col("x").gt(lit(1i32))).then(lit(100i32)).otherwise(lit(0i32)).alias("out"), &df,),
        vec![0, 100, 100]
    );
}

fn when_then_otherwise_scalar_literals_without_lit() {
    let df = i32_df("x", &[1, 2, 3]);
    assert_eq!(eval_i32(when(col("x").gt(1i32)).then(100i32).otherwise(0i32).alias("out"), &df), vec![0, 100, 100]);
}

fn when_then_otherwise_column_branches() {
    let x = series::<i32>("x", &[10, 20, 30]).unwrap();
    let y = series::<i32>("y", &[1, 2, 3]).unwrap();
    let flag = series::<bool>("f", &[true, false, true]).unwrap();
    let df = DataFrame::from_series([("x", x), ("y", y), ("f", flag)]).unwrap();
    let result = when(col("f")).then(col("x")).otherwise(col("y")).alias("pick").eval(&df).unwrap();
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![10, 2, 30]);
}

fn when_then_otherwise_with_nulls_in_condition() {
    // libcudf copy_if_else: null mask positions produce the false_val
    let cond = nullable_series::<bool>("c", &[true, false, false], &[true, false, true]).unwrap();
    let x = series::<i32>("x", &[10, 20, 30]).unwrap();
    let y = series::<i32>("y", &[1, 2, 3]).unwrap();
    let df = DataFrame::from_series([("c", cond), ("x", x), ("y", y)]).unwrap();
    let result = when(col("c")).then(col("x")).otherwise(col("y")).alias("out").eval(&df).unwrap();
    // row 0: cond valid & true  → x[0]=10
    // row 1: cond null          → y[1]=2
    // row 2: cond valid & false → y[2]=3
    assert_eq!(result.to_vec_strict::<i32>().unwrap(), vec![10, 2, 3]);
}

fn when_then_otherwise_string_branches() {
    let df = i32_df("age", &[20, 10, 30]);
    let result =
        eval(when(col("age").ge(lit(18i32))).then(lit("adult")).otherwise(lit("minor")).alias("category"), &df);
    assert_eq!(result.dtype().unwrap().id(), TypeId::String);
    assert_eq!(result.len(), 3);
    assert_eq!(result.to_strings_strict().unwrap(), vec!["adult", "minor", "adult"]);
}

fn if_else_output_name_is_none() {
    assert_output_name(when(col("x").gt(lit(1i32))).then(lit(100i32)).otherwise(lit(0i32)), None);
}

fn if_else_requires_alias_in_with_columns() {
    let df = i32_df("x", &[1, 2, 3]);
    let err = df
        .on(Exec::RETAINED)
        .with_columns([when(col("x").gt(lit(1i32))).then(lit(100i32)).otherwise(lit(0i32))])
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnsupportedOperation);
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(err.operation(), "dataframe::with_columns");
    assert_eq!(error_context_value(&err, "resource").as_deref(), Some("output_name"));
    assert_eq!(error_context_value(&err, "reason").as_deref(), Some("missing_output_name"));
    assert_eq!(
        error_context_value(&err, "remedy").as_deref(),
        Some("use .alias(...) or provide an explicit (name, expr) pair"),
    );
}

fn if_else_with_alias_in_with_columns() {
    let df = i32_df("x", &[1, 2, 3]);
    let df2 = df
        .on(Exec::RETAINED)
        .with_columns([when(col("x").gt(lit(1i32))).then(lit(100i32)).otherwise(lit(0i32)).alias("big")])
        .unwrap();
    assert_eq!(df2.series("big").unwrap().to_vec_strict::<i32>().unwrap(), vec![0, 100, 100]);
}

fn when_then_otherwise_composite() {
    let df = i32_df("age", &[25, 12, 18]);
    let df2 = df
        .on(Exec::RETAINED)
        .with_columns([when(col("age").ge(lit(18i32))).then(lit("adult")).otherwise(lit("minor")).alias("category")])
        .unwrap();
    assert_eq!(df2.series("category").unwrap().dtype().unwrap().id(), TypeId::String);
    assert_eq!(df2.series("category").unwrap().len(), 3);
    assert_eq!(df2.series("category").unwrap().to_strings_strict().unwrap(), vec!["adult", "minor", "adult"]);
}

pub(super) const CASES: &[(&str, fn())] = &[
    ("expr_tests::col_resolves_existing_column", col_resolves_existing_column),
    ("expr_tests::col_missing_column_errors", col_missing_column_errors),
    ("expr_tests::lit_i32_broadcasts", lit_i32_broadcasts),
    (
        "expr_tests::into_lit_and_into_expr_resolve_unambiguously_after_glob_import",
        into_lit_and_into_expr_resolve_unambiguously_after_glob_import,
    ),
    ("expr_tests::lit_f64_broadcasts", lit_f64_broadcasts),
    (
        "expr_tests::list_string_bytes_counts_the_strings_of_each_list",
        list_string_bytes_counts_the_strings_of_each_list,
    ),
    ("expr_tests::lit_string_broadcasts", lit_string_broadcasts),
    ("expr_tests::lit_null_broadcasts_typed_nulls", lit_null_broadcasts_typed_nulls),
    (
        "expr_tests::lit_decimal32_broadcasts_dtype_scale_and_raw_values",
        lit_decimal32_broadcasts_dtype_scale_and_raw_values,
    ),
    (
        "expr_tests::lit_decimal64_broadcasts_dtype_scale_and_raw_values",
        lit_decimal64_broadcasts_dtype_scale_and_raw_values,
    ),
    (
        "expr_tests::lit_decimal128_broadcasts_dtype_scale_and_raw_values",
        lit_decimal128_broadcasts_dtype_scale_and_raw_values,
    ),
    (
        "expr_tests::binary_expr_aligns_mixed_decimal_storage_before_arithmetic",
        binary_expr_aligns_mixed_decimal_storage_before_arithmetic,
    ),
    ("expr_tests::lit_timestamp_broadcasts_dtype_and_raw_values", lit_timestamp_broadcasts_dtype_and_raw_values),
    ("expr_tests::lit_duration_broadcasts_dtype_and_raw_values", lit_duration_broadcasts_dtype_and_raw_values),
    (
        "expr_tests::raw_literals_eval_in_use_resolved_override_domain_for_allocations",
        raw_literals_eval_in_use_resolved_override_domain_for_allocations,
    ),
    (
        "expr_tests::alias_sets_output_name_without_materializing_series_metadata",
        alias_sets_output_name_without_materializing_series_metadata,
    ),
    ("expr_tests::add_col_col", add_col_col),
    ("expr_tests::add_col_lit", add_col_lit),
    ("expr_tests::add_col_scalar_without_lit", add_col_scalar_without_lit),
    ("expr_tests::add_scalar_lhs_without_lit", add_scalar_lhs_without_lit),
    ("expr_tests::compound_expr_add_mul", compound_expr_add_mul),
    ("expr_tests::sub_col_col", sub_col_col),
    ("expr_tests::mul_col_col", mul_col_col),
    ("expr_tests::div_col_col", div_col_col),
    (
        "expr_tests::binary_expr_decimal128_div_with_explicit_type_preserves_fractional_scale",
        binary_expr_decimal128_div_with_explicit_type_preserves_fractional_scale,
    ),
    (
        "expr_tests::with_columns_with_budget_decimal128_div_with_explicit_type_materializes_fractional_arrow_output",
        with_columns_with_budget_decimal128_div_with_explicit_type_materializes_fractional_arrow_output,
    ),
    (
        "expr_tests::binary_expr_decimal128_div_truncates_toward_zero_and_skips_rows_with_a_null_operand",
        binary_expr_decimal128_div_truncates_toward_zero_and_skips_rows_with_a_null_operand,
    ),
    (
        "expr_tests::binary_expr_decimal128_div_fails_on_a_zero_divisor_in_a_valid_row",
        binary_expr_decimal128_div_fails_on_a_zero_divisor_in_a_valid_row,
    ),
    (
        "expr_tests::binary_expr_decimal128_div_matches_arrow_where_the_scaled_dividend_overflows_i128",
        binary_expr_decimal128_div_matches_arrow_where_the_scaled_dividend_overflows_i128,
    ),
    (
        "expr_tests::binary_expr_decimal128_div_fails_on_the_minimum_value_divided_by_minus_one",
        binary_expr_decimal128_div_fails_on_the_minimum_value_divided_by_minus_one,
    ),
    (
        "expr_tests::binary_expr_decimal64_div_checks_zero_divisors_and_quotients_in_its_storage_width",
        binary_expr_decimal64_div_checks_zero_divisors_and_quotients_in_its_storage_width,
    ),
    ("expr_tests::rem_col_lit", rem_col_lit),
    (
        "expr_tests::binary_expr_type_error_preserves_eval_operation_and_operator_detail",
        binary_expr_type_error_preserves_eval_operation_and_operator_detail,
    ),
    (
        "expr_tests::binary_string_literal_comparisons_fit_without_broadcast_storage",
        binary_string_literal_comparisons_fit_without_broadcast_storage,
    ),
    ("expr_tests::neg_expr", neg_expr),
    ("expr_tests::bitand_bool", bitand_bool),
    ("expr_tests::bitand_bool_scalar_lhs_without_lit", bitand_bool_scalar_lhs_without_lit),
    ("expr_tests::bitor_bool", bitor_bool),
    ("expr_tests::pow_builder", pow_builder),
    ("expr_tests::pow_builder_scalar_without_lit", pow_builder_scalar_without_lit),
    (
        "expr_tests::pow_checked_fails_only_for_a_valid_zero_base_with_a_negative_exponent",
        pow_checked_fails_only_for_a_valid_zero_base_with_a_negative_exponent,
    ),
    (
        "expr_tests::pow_checked_is_exact_where_float64_represents_the_result",
        pow_checked_is_exact_where_float64_represents_the_result,
    ),
    (
        "expr_tests::pow_checked_rounds_one_operation_and_is_pow_otherwise",
        pow_checked_rounds_one_operation_and_is_pow_otherwise,
    ),
    ("expr_tests::is_distinct_from_takes_every_nan_as_one_value", is_distinct_from_takes_every_nan_as_one_value),
    ("expr_tests::floor_div_builder", floor_div_builder),
    ("expr_tests::abs_builder", abs_builder),
    ("expr_tests::sqrt_builder", sqrt_builder),
    ("expr_tests::ceil_floor_builder", ceil_floor_builder),
    ("expr_tests::round_builder_uses_half_up_semantics", round_builder_uses_half_up_semantics),
    ("expr_tests::round_builder_supports_decimal128", round_builder_supports_decimal128),
    ("expr_tests::gt_lit_produces_bool", gt_lit_produces_bool),
    ("expr_tests::gt_scalar_without_lit_produces_bool", gt_scalar_without_lit_produces_bool),
    ("expr_tests::eq_col_col", eq_col_col),
    ("expr_tests::lt_lit_with_alias", lt_lit_with_alias),
    ("expr_tests::ne_col_col", ne_col_col),
    ("expr_tests::ge_and_le", ge_and_le),
    (
        "expr_tests::timestamp_days_literal_comparison_matches_tpch_date_filter_shape",
        timestamp_days_literal_comparison_matches_tpch_date_filter_shape,
    ),
    (
        "expr_tests::timestamp_days_plus_duration_expr_preserves_timestamp_resolution",
        timestamp_days_plus_duration_expr_preserves_timestamp_resolution,
    ),
    (
        "expr_tests::timestamp_days_datetime_offset_adds_calendrical_months",
        timestamp_days_datetime_offset_adds_calendrical_months,
    ),
    (
        "expr_tests::timestamp_days_datetime_offset_rejects_non_exact_duration_resolution",
        timestamp_days_datetime_offset_rejects_non_exact_duration_resolution,
    ),
    (
        "expr_tests::datetime_offset_zero_interval_still_rejects_non_timestamp_input",
        datetime_offset_zero_interval_still_rejects_non_timestamp_input,
    ),
    (
        "expr_tests::timestamp_expr_datetime_namespace_extracts_components",
        timestamp_expr_datetime_namespace_extracts_components,
    ),
    (
        "expr_tests::timestamp_expr_datetime_namespace_extracts_time_of_day_components",
        timestamp_expr_datetime_namespace_extracts_time_of_day_components,
    ),
    ("expr_tests::is_null_expr", is_null_expr),
    ("expr_tests::is_not_null_expr", is_not_null_expr),
    ("expr_tests::cast_i32_to_f64", cast_i32_to_f64),
    ("expr_tests::cast_f64_to_i64_truncates_and_preserves_nulls", cast_f64_to_i64_truncates_and_preserves_nulls),
    (
        "expr_tests::cast_f64_to_i64_rejects_nan_and_unrepresentable_values",
        cast_f64_to_i64_rejects_nan_and_unrepresentable_values,
    ),
    (
        "expr_tests::dataframe_cast_column_f64_to_i64_uses_checked_semantics",
        dataframe_cast_column_f64_to_i64_uses_checked_semantics,
    ),
    ("expr_tests::cast_decimal128_to_f64_uses_decimal_scale", cast_decimal128_to_f64_uses_decimal_scale),
    (
        "expr_tests::filter_expr_falls_back_to_boolean_mask_for_cast_predicates",
        filter_expr_falls_back_to_boolean_mask_for_cast_predicates,
    ),
    ("expr_tests::not_operator", not_operator),
    ("expr_tests::with_columns_adds_new_column", with_columns_adds_new_column),
    ("expr_tests::with_columns_replaces_existing", with_columns_replaces_existing),
    ("expr_tests::with_columns_multiple_exprs", with_columns_multiple_exprs),
    (
        "expr_tests::with_columns_named_pair_allows_binary_expr_without_alias",
        with_columns_named_pair_allows_binary_expr_without_alias,
    ),
    (
        "expr_tests::with_columns_named_pair_allows_if_else_without_alias",
        with_columns_named_pair_allows_if_else_without_alias,
    ),
    ("expr_tests::with_columns_named_pair_overrides_inner_alias", with_columns_named_pair_overrides_inner_alias),
    (
        "expr_tests::with_columns_named_pair_overrides_inherited_output_name",
        with_columns_named_pair_overrides_inherited_output_name,
    ),
    ("expr_tests::with_columns_no_alias_errors", with_columns_no_alias_errors),
    ("expr_tests::with_columns_sees_original_state", with_columns_sees_original_state),
    ("expr_tests::with_columns_bare_col_uses_column_name", with_columns_bare_col_uses_column_name),
    ("expr_tests::output_name_propagates_through_cast", output_name_propagates_through_cast),
    ("expr_tests::output_name_propagates_through_is_null", output_name_propagates_through_is_null),
    ("expr_tests::output_name_propagates_through_is_not_null", output_name_propagates_through_is_not_null),
    ("expr_tests::output_name_propagates_through_unary_op", output_name_propagates_through_unary_op),
    ("expr_tests::output_name_propagates_through_log", output_name_propagates_through_log),
    ("expr_tests::with_columns_cast_no_alias_needed", with_columns_cast_no_alias_needed),
    ("expr_tests::with_columns_is_null_no_alias_needed", with_columns_is_null_no_alias_needed),
    (
        "expr_tests::in_list_expression_evaluates_literal_membership_with_nulls",
        in_list_expression_evaluates_literal_membership_with_nulls,
    ),
    (
        "expr_tests::explode_repeats_rows_and_skips_elements_under_null_lists",
        explode_repeats_rows_and_skips_elements_under_null_lists,
    ),
    ("expr_tests::list_expression_reads_elements_and_lengths", list_expression_reads_elements_and_lengths),
    ("expr_tests::in_list_expression_rejects_empty_haystack", in_list_expression_rejects_empty_haystack),
    (
        "expr_tests::is_not_in_list_expression_propagates_nulls_for_all_null_input",
        is_not_in_list_expression_propagates_nulls_for_all_null_input,
    ),
    (
        "expr_tests::is_not_in_list_expression_propagates_nulls_for_all_null_haystack",
        is_not_in_list_expression_propagates_nulls_for_all_null_haystack,
    ),
    ("expr_tests::log_expr", log_expr),
    ("expr_tests::exp_expr", exp_expr),
    ("expr_tests::fillna_scalar_replaces_nulls", fillna_scalar_replaces_nulls),
    ("expr_tests::fillna_scalar_preserves_output_name", fillna_scalar_preserves_output_name),
    ("expr_tests::fillna_with_column_path", fillna_with_column_path),
    ("expr_tests::fillna_with_preserves_output_name", fillna_with_preserves_output_name),
    ("expr_tests::ffill_expr", ffill_expr),
    ("expr_tests::bfill_expr", bfill_expr),
    ("expr_tests::cumsum_expr", cumsum_expr),
    ("expr_tests::cummin_expr", cummin_expr),
    ("expr_tests::cummax_expr", cummax_expr),
    ("expr_tests::cumprod_expr", cumprod_expr),
    ("expr_tests::cumsum_preserves_output_name", cumsum_preserves_output_name),
    ("expr_tests::with_columns_fillna_no_alias_needed", with_columns_fillna_no_alias_needed),
    ("expr_tests::with_columns_cumsum_no_alias_needed", with_columns_cumsum_no_alias_needed),
    ("expr_tests::agg_sum", agg_sum),
    ("expr_tests::agg_mean", agg_mean),
    ("expr_tests::agg_min_max", agg_min_max),
    ("expr_tests::agg_std_var", agg_std_var),
    ("expr_tests::agg_median", agg_median),
    ("expr_tests::agg_any_all", agg_any_all),
    ("expr_tests::agg_product", agg_product),
    (
        "expr_tests::agg_sum_string_reports_expr_reduce_operation_on_type_error",
        agg_sum_string_reports_expr_reduce_operation_on_type_error,
    ),
    ("expr_tests::reduce_requires_explicit_output_name", reduce_requires_explicit_output_name),
    ("expr_tests::pct_pattern", pct_pattern),
    ("expr_tests::with_columns_rejects_unaliased_reduce", with_columns_rejects_unaliased_reduce),
    (
        "expr_tests::with_columns_reduce_requires_alias_or_explicit_name",
        with_columns_reduce_requires_alias_or_explicit_name,
    ),
    ("expr_tests::str_lower_expr", str_lower_expr),
    ("expr_tests::str_upper_expr", str_upper_expr),
    ("expr_tests::str_strip_expr", str_strip_expr),
    ("expr_tests::str_len_expr", str_len_expr),
    ("expr_tests::str_byte_count_expr", str_byte_count_expr),
    ("expr_tests::str_contains_expr", str_contains_expr),
    ("expr_tests::str_like_expr", str_like_expr),
    ("expr_tests::str_slice_expr", str_slice_expr),
    ("expr_tests::str_startswith_expr", str_startswith_expr),
    ("expr_tests::str_endswith_expr", str_endswith_expr),
    ("expr_tests::str_preserves_output_name", str_preserves_output_name),
    ("expr_tests::with_columns_str_lower_no_alias", with_columns_str_lower_no_alias),
    ("expr_tests::when_then_otherwise_basic", when_then_otherwise_basic),
    ("expr_tests::when_then_otherwise_scalar_literals_without_lit", when_then_otherwise_scalar_literals_without_lit),
    ("expr_tests::when_then_otherwise_column_branches", when_then_otherwise_column_branches),
    ("expr_tests::when_then_otherwise_with_nulls_in_condition", when_then_otherwise_with_nulls_in_condition),
    ("expr_tests::when_then_otherwise_string_branches", when_then_otherwise_string_branches),
    ("expr_tests::if_else_output_name_is_none", if_else_output_name_is_none),
    ("expr_tests::if_else_requires_alias_in_with_columns", if_else_requires_alias_in_with_columns),
    ("expr_tests::if_else_with_alias_in_with_columns", if_else_with_alias_in_with_columns),
    ("expr_tests::when_then_otherwise_composite", when_then_otherwise_composite),
];
