//! Join-side frames and output-size bounds shared by the join stages.
//!
//! `BoundedJoinSideFrame` is a join input narrowed to the columns the join needs. The
//! sizing functions bound the bytes a gathered join output can retain from the input column
//! dtypes and an output row count. The hash join uses those bounds to cut its output into
//! slices before any output column is allocated. A bound is an estimate for slicing and
//! metrics. The grant itself is enforced by the query allocator. The joins that gather their
//! output whole only report a bound.

use std::{collections::BTreeMap, ops::Range};

use arrow::datatypes::DataType as ArrowDataType;
use cudf::{TypeId, interop::arrow_host::arrow_type_from_cudf_dtype, ops::col};

use super::{
    BoundedExecutionAttempt, DataFrame, GpuDataFrame, JoinOutputColumn, JoinOutputColumnUpperBoundInput, JoinSide,
    NodeId, QueryError, ResidentGpuFrame, Result, cudf_query_error, execution_budget_token_for_boundary,
    join_input_columns_with_order, join_output_upper_bound_bytes, join_side_projection_with_order,
    observe_device_memory_bytes, select_join_input,
};

/// One join input narrowed to the columns the join needs, with its row count and device
/// bytes.
///
/// Built from a consumed `ResidentGpuFrame`. The holder owns the device allocations, which
/// free when the value drops. `rows` and `bytes` are read once when the side is prepared
/// and never updated. The side names no resident owner; a stage whose lanes read the side
/// keeps the `ResidentGpuFrame` it came from.
pub(in crate::exec::bounded) struct BoundedJoinSideFrame {
    pub(in crate::exec::bounded) frame: DataFrame,
    pub(in crate::exec::bounded) rows: u64,
    pub(in crate::exec::bounded) bytes: u64,
}

impl From<ResidentGpuFrame> for BoundedJoinSideFrame {
    fn from(input: ResidentGpuFrame) -> Self {
        let (rows, bytes) = (input.frame.num_rows() as u64, input.device_bytes());
        Self { frame: input.frame.into_frame(), rows, bytes }
    }
}

pub(in crate::exec::bounded) fn release_bounded_join_side_frame(side: BoundedJoinSideFrame) {
    // Release the input before the caller starts another allocation on the query domain.
    drop(side);
}

/// Narrows `input` to `columns` plus any hidden DataFusion order columns it carries, and
/// reads the result's row count and device bytes.
///
/// Consumes `input`. A missing column or a device accounting failure drops it; the caller
/// has nothing to release after an error.
pub(in crate::exec::bounded) fn prepare_bounded_join_side_input_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    input: ResidentGpuFrame,
    columns: &[String],
    input_side: JoinSide,
) -> Result<BoundedJoinSideFrame> {
    narrow_join_input(execution, input, columns, input_side).map(BoundedJoinSideFrame::from)
}

/// [`prepare_bounded_join_side_input_from_resident_frame`] for a stage that keeps the
/// resident owners of the columns, such as another query's output the input aliases.
pub(in crate::exec::bounded) fn narrow_join_input(
    execution: &mut BoundedExecutionAttempt<'_>,
    input: ResidentGpuFrame,
    columns: &[String],
    input_side: JoinSide,
) -> Result<ResidentGpuFrame> {
    let input = input.frame;
    let columns = join_input_columns_with_order(input.frame(), columns);
    let selected = select_join_input(input.frame().clone(), &columns, join_side_label(input_side))?;
    let frame = GpuDataFrame::try_new_with_source_residency(selected, &input)?;
    let bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
}

fn join_side_label(side: JoinSide) -> &'static str {
    match side {
        JoinSide::Left => "left",
        JoinSide::Right => "right",
    }
}

/// The sum of two byte bounds, or `None` when either is unknown.
pub(super) fn sum_bounds(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    left.zip(right).map(|(left, right)| left.saturating_add(right))
}

/// Most ranges that replace one probe row range whose join does not fit. A range that still does
/// not fit is replaced again when its turn comes, so the ranges listed at once stay few whatever
/// the matches.
const MAX_REPLACEMENT_RANGES: u64 = 1024;

/// Matches whose two gather maps take at most `target_bytes`, and at most the matches libcudf
/// allows one pair of maps.
pub(super) fn gather_map_fitting_pairs(target_bytes: u64) -> u64 {
    // The bytes of the largest pair of maps libcudf can hold, and of the pair for one match.
    let largest_bytes = cudf::DataFrameHashJoinPairIndices::reservation_upper_bound_bytes_for_row_bound(usize::MAX);
    let match_bytes = cudf::DataFrameHashJoinPairIndices::reservation_upper_bound_bytes_for_row_bound(1);
    target_bytes.min(largest_bytes as u64) / match_bytes as u64
}

/// How many ranges replace `rows` probe rows with `pairs` matches when `fitting_pairs` matches fit
/// one join. The count brings an average range to half the matches that fit, so a range with twice
/// the average matches per row still fits. `None` when the matches fit, or there is one row, which
/// cannot be cut.
///
/// The count comes from the matches. Two or more ranges replace the rows, so a range always has
/// fewer, down to one row, whatever `fitting_pairs`.
pub(super) fn replacement_range_count(pairs: u64, fitting_pairs: u64, rows: usize) -> Option<usize> {
    let rows = rows as u64;
    if pairs <= fitting_pairs || rows <= 1 {
        return None;
    }
    Some(pairs.div_ceil((fitting_pairs / 2).max(1)).max(2).min(rows).min(MAX_REPLACEMENT_RANGES) as usize)
}

/// Cuts `rows` into `count` consecutive ranges that cover each row once and differ by at most one
/// row in length.
pub(super) fn equal_row_ranges(rows: Range<usize>, count: usize) -> impl Iterator<Item = Range<usize>> {
    let (base, longer) = (rows.len() / count, rows.len() % count);
    let mut start = rows.start;
    (0..count).map(move |index| {
        let end = start + base + usize::from(index < longer);
        let range = start..end;
        start = end;
        range
    })
}

/// Upper bound on the bytes a gather of `expected_output_rows` rows retains, summed over the
/// `projection` columns of each side in `sides`, for a join that gathers its output whole and only
/// reports the bound. `None` when a column has no closed-form bound.
///
/// A side's bound has the cost and the errors of [`JoinSideOutputBound::new`], with one exception:
/// an output with a list of strings or of nested elements has no bound here, and no device work is
/// done for it.
pub(super) fn reported_join_output_upper_bound_bytes(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    sides: &[(&DataFrame, JoinSide)],
    expected_output_rows: u64,
    projection: &[JoinOutputColumn],
) -> Result<Option<u64>> {
    let sides = sides
        .iter()
        .map(|&(frame, side)| (frame, side, projected_output_columns_for_retained_sizing(projection, side)))
        .collect::<Vec<_>>();
    if sides.iter().any(|(frame, _, columns)| columns.iter().any(|column| is_variable_width_list(frame, column))) {
        return Ok(None);
    }
    let mut total = Some(0);
    for (frame, side, columns) in sides {
        let bound = JoinSideOutputBound::new(execution, node_id, frame, &columns, side)?;
        total = sum_bounds(total, bound.bytes(expected_output_rows)?);
    }
    Ok(total)
}

/// Whether `column` is a list whose elements have no fixed width. A column that cannot be read is
/// not one; the bound that is computed next reports the error.
fn is_variable_width_list(frame: &DataFrame, column: &str) -> bool {
    let Ok(series) = frame.series(column) else {
        return false;
    };
    series.dtype().is_ok_and(|dtype| dtype.id() == TypeId::List)
        && series.list_element_dtype().is_ok_and(|element| !element.id().is_fixed_width())
}

/// What bounds the bytes a gather of one join side retains, read from the side's frame once and
/// applied to any output row count.
///
/// The bound holds for a gather from any subset of the frame's rows, because each column's input
/// is a maximum over the whole column.
pub(super) struct JoinSideOutputBound {
    node_id: NodeId,
    side: JoinSide,
    /// `None` when a column has no closed-form bound.
    columns: Option<Vec<JoinOutputColumnBound>>,
}

impl JoinSideOutputBound {
    /// Reads the bound inputs of `columns` of `frame`, each source column once.
    ///
    /// Hidden DataFusion order columns of `frame` are added to `columns`, because the gathered
    /// output carries them. A string column needs its longest value, found by a device reduction
    /// over the whole column (byte counts, then a maximum) under a budget token on the attempt
    /// context; this call can allocate on the query domain, and the request does not depend on
    /// the output row count. A list column needs its longest list, found the same way, and a list
    /// of strings also needs the most string bytes one list holds. A list of nested elements, which
    /// the type contract does not admit, is bounded by the whole input column per gathered row.
    pub(super) fn new(
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        frame: &DataFrame,
        columns: &[String],
        side: JoinSide,
    ) -> Result<Self> {
        let mut columns = columns.to_vec();
        join_side_projection_with_order(frame, &mut columns);
        let mut bounds = Vec::with_capacity(columns.len());
        let mut column_cache: BTreeMap<String, JoinOutputColumnBound> = BTreeMap::new();
        for column in columns {
            let bound = if let Some(bound) = column_cache.get(column.as_str()) {
                bound.clone()
            } else {
                let Some(bound) =
                    join_output_upper_bound_column_for_frame_column(execution, node_id, frame, column.as_str(), side)?
                else {
                    return Ok(Self { node_id, side, columns: None });
                };
                column_cache.insert(column, bound.clone());
                bound
            };
            bounds.push(bound);
        }
        Ok(Self { node_id, side, columns: Some(bounds) })
    }

    /// Upper bound on the bytes a gather of `expected_output_rows` rows retains, or `None` when a
    /// column, or the sum, has no bound. A side with no columns retains nothing. Errors carry
    /// `node_id`, `side` and `expected_output_rows` facts.
    pub(super) fn bytes(&self, expected_output_rows: u64) -> Result<Option<u64>> {
        let Some(columns) = &self.columns else {
            return Ok(None);
        };
        join_output_columns_upper_bound_bytes(expected_output_rows, columns).map_err(|error| {
            error
                .with_fact_if_absent("node_id", self.node_id)
                .with_fact_if_absent("side", self.side)
                .with_fact_if_absent("expected_output_rows", expected_output_rows)
        })
    }
}

/// Per-column input to the output bound.
#[derive(Clone)]
enum JoinOutputColumnBound {
    Standard(JoinOutputColumnUpperBoundInput),
    /// A list whose elements have one width: a gathered row holds at most the longest list.
    FixedWidthList {
        max_elements: u64,
        element: JoinOutputColumnUpperBoundInput,
    },
    /// A list of strings: a gathered row holds at most the elements of the longest list and at most
    /// the string bytes of the list with the most. The two lists can be different rows.
    StringList {
        max_elements: u64,
        max_string_bytes: u64,
    },
    /// A list of nested elements. The payload of a gathered row is bounded only by the whole input
    /// column.
    NestedList {
        input_column_bytes: u64,
    },
}

/// The summed column bounds, or `None` when one column, or the sum, has no
/// bound.
fn join_output_columns_upper_bound_bytes(
    expected_output_rows: u64,
    columns: &[JoinOutputColumnBound],
) -> Result<Option<u64>> {
    let mut total = 0u64;
    for column in columns {
        let column_bytes = match column {
            JoinOutputColumnBound::Standard(column) => {
                join_output_upper_bound_bytes(expected_output_rows, std::slice::from_ref(column))?
            },
            JoinOutputColumnBound::FixedWidthList { max_elements, element } => {
                list_output_upper_bound_bytes(expected_output_rows, *max_elements, element)?
            },
            JoinOutputColumnBound::StringList { max_elements, max_string_bytes } => {
                match expected_output_rows.checked_mul(*max_string_bytes) {
                    Some(string_bytes) => list_output_upper_bound_bytes(
                        expected_output_rows,
                        *max_elements,
                        &JoinOutputColumnUpperBoundInput {
                            data_type: ArrowDataType::Utf8,
                            input_max_string_length_bytes: None,
                            input_total_string_bytes: Some(string_bytes),
                        },
                    )?,
                    None => None,
                }
            },
            // A gather output row cannot retain more child payload than the entire input list column.
            JoinOutputColumnBound::NestedList { input_column_bytes } => expected_output_rows
                .checked_mul(*input_column_bytes)
                .and_then(|gathered| gathered.checked_add(list_rows_bytes(expected_output_rows)?)),
        };
        let Some(next) = column_bytes.and_then(|bytes| total.checked_add(bytes)) else {
            return Ok(None);
        };
        total = next;
    }
    Ok(Some(total))
}

/// Bytes of a list column of `rows` rows of at most `max_elements` elements each, or `None` on
/// overflow. `element` bounds the column of all elements.
fn list_output_upper_bound_bytes(
    rows: u64,
    max_elements: u64,
    element: &JoinOutputColumnUpperBoundInput,
) -> Result<Option<u64>> {
    let Some(elements) = rows.checked_mul(max_elements) else {
        return Ok(None);
    };
    let elements = join_output_upper_bound_bytes(elements, std::slice::from_ref(element))?;
    Ok(elements.and_then(|elements| elements.checked_add(list_rows_bytes(rows)?)))
}

/// Bytes of the offsets and the validity mask of a list column of `rows` rows, or `None` on
/// overflow.
fn list_rows_bytes(rows: u64) -> Option<u64> {
    let validity = rows.div_ceil(8).div_ceil(64).checked_mul(64)?;
    rows.checked_add(1)?.checked_mul(4)?.checked_add(validity)
}

/// Names of the output-projected columns of `side`, one entry per projection entry.
///
/// Duplicates are kept: a source column projected twice is two output columns that each
/// retain bytes. `projected_output_columns` lists each source column once.
pub(super) fn projected_output_columns_for_retained_sizing(
    projection: &[JoinOutputColumn],
    side: JoinSide,
) -> Vec<String> {
    projection.iter().filter(|column| column.side == side).map(|column| column.column.name().to_string()).collect()
}

fn join_output_upper_bound_column_for_frame_column(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    frame: &DataFrame,
    column: &str,
    side: JoinSide,
) -> Result<Option<JoinOutputColumnBound>> {
    let series = frame.series(column).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.output_upper_bound",
            "failed to access join output source column for closed-form sizing",
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("side", side)
        .with_fact("column", column)
    })?;
    let cudf_dtype = series.dtype().map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.output_upper_bound",
            "failed to inspect join output source column dtype for closed-form sizing",
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("side", side)
        .with_fact("column", column)
    })?;
    if cudf_dtype.id() == TypeId::List {
        let element = series.list_element_dtype().map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.output_upper_bound",
                "failed to inspect list join output element dtype for closed-form sizing",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("side", side)
            .with_fact("column", column)
        })?;
        if element.id().is_fixed_width()
            && let Ok(data_type) = arrow_type_from_cudf_dtype(element)
        {
            let max_elements =
                longest_value_for_join_output_sizing(execution, node_id, frame, column, side, ValueLength::Elements)?;
            return Ok(Some(JoinOutputColumnBound::FixedWidthList {
                max_elements,
                element: JoinOutputColumnUpperBoundInput {
                    data_type,
                    input_max_string_length_bytes: None,
                    input_total_string_bytes: None,
                },
            }));
        }
        if element.id() == TypeId::String {
            let mut longest =
                |length| longest_value_for_join_output_sizing(execution, node_id, frame, column, side, length);
            return Ok(Some(JoinOutputColumnBound::StringList {
                max_elements: longest(ValueLength::Elements)?,
                max_string_bytes: longest(ValueLength::ElementStringBytes)?,
            }));
        }
        let input_column_bytes = series.device_allocated_size_bytes().map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.output_upper_bound",
                "failed to inspect list join output source bytes for closed-form sizing",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("side", side)
            .with_fact("column", column)
        })?;
        return Ok(u64::try_from(input_column_bytes)
            .ok()
            .map(|input_column_bytes| JoinOutputColumnBound::NestedList { input_column_bytes }));
    }
    // A dtype the Arrow mapping does not cover has no closed-form bound.
    let Ok(data_type) = arrow_type_from_cudf_dtype(cudf_dtype) else {
        return Ok(None);
    };
    let input_max_string_length_bytes = if join_output_dtype_needs_string_max(&data_type) {
        Some(longest_value_for_join_output_sizing(execution, node_id, frame, column, side, ValueLength::StringBytes)?)
    } else {
        None
    };
    Ok(Some(JoinOutputColumnBound::Standard(JoinOutputColumnUpperBoundInput {
        data_type,
        input_max_string_length_bytes,
        input_total_string_bytes: None,
    })))
}

/// What the length of a variable-width value counts.
#[derive(Clone, Copy)]
enum ValueLength {
    StringBytes,
    Elements,
    /// The bytes of all strings of a list.
    ElementStringBytes,
}

impl ValueLength {
    const fn boundary(self) -> &'static str {
        match self {
            Self::StringBytes => "join_output_string_length_sizing",
            Self::Elements => "join_output_list_length_sizing",
            Self::ElementStringBytes => "join_output_list_string_bytes_sizing",
        }
    }
}

/// Length of the longest value of a string or list column, by a device reduction under a budget
/// token.
///
/// An empty frame returns 0 without touching the device. A column whose maximum is null
/// returns 0.
fn longest_value_for_join_output_sizing(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    frame: &DataFrame,
    column: &str,
    side: JoinSide,
    length: ValueLength,
) -> Result<u64> {
    const OPERATION: &str = "query_engine.bounded.join.output_value_length_sizing";
    if frame.num_rows() == 0 {
        return Ok(0);
    }
    let boundary = length.boundary();
    let with_facts = |error: QueryError| {
        error
            .with_fact("node_id", node_id)
            .with_fact("side", side)
            .with_fact("column", column)
            .with_fact("boundary", boundary)
    };
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        boundary,
        OPERATION,
        "failed to create bounded native join output value-length sizing budget token",
    )
    .map_err(with_facts)?;
    let lengths = match length {
        ValueLength::StringBytes => frame.series(column).and_then(|series| series.on(token.exec()).str().byte_count()),
        ValueLength::Elements => col(column).list().len().eval_in(frame, token.exec()),
        ValueLength::ElementStringBytes => {
            frame.series(column).and_then(|series| series.on(token.exec()).list().string_bytes())
        },
    }
    .map_err(|error| {
        with_facts(cudf_query_error(OPERATION, "failed to compute value lengths for join output sizing", error))
    })?;
    let lengths = lengths.on(token.exec());
    // One value's length is an INT32; the bytes of a list's strings can exceed it.
    let longest = match length {
        ValueLength::StringBytes | ValueLength::Elements => {
            lengths.max_value::<i32>().map(|longest| longest.map(i64::from))
        },
        ValueLength::ElementStringBytes => lengths.max_value::<i64>(),
    }
    .map_err(|error| {
        with_facts(cudf_query_error(OPERATION, "failed to reduce the value lengths for join output sizing", error))
    })?;
    Ok(longest.unwrap_or(0).max(0) as u64)
}

fn join_output_dtype_needs_string_max(data_type: &ArrowDataType) -> bool {
    matches!(data_type, ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View)
}

#[cfg(test)]
mod tests {
    use std::{ops::Range, sync::Arc};

    use arrow::{
        array::{
            Array, ArrayRef, GenericListBuilder, Int64Array, ListArray, OffsetSizeTrait, StringArray, StringBuilder,
        },
        datatypes::Float32Type,
        record_batch::RecordBatch,
    };
    use query_planning::{
        capability::JoinStrategy,
        expr::ColumnRef,
        plan::{JoinKey, JoinNode, JoinSpec, JoinType},
        policy::PlanningPolicy,
    };

    use super::*;
    use crate::exec::bounded::{
        JoinOutputConsumer, execute_bounded_compiled_join_build_from_resident_frame,
        execute_bounded_compiled_join_materialize, execute_bounded_compiled_join_probe_from_resident_frame,
        join::cap_fixture::{CapFixture, upload},
    };

    /// The bound sizes the slices of a join output, so a bound that grows with the rows of the
    /// input column cuts the output of a large input into slices of a few rows.
    #[test]
    fn list_output_is_bounded_by_the_longest_list() {
        const ROWS: u64 = 4096;
        const ELEMENTS: u64 = 16;
        let vectors = ListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..ROWS).map(|row| (row % 5 != 0).then(|| (0..row % (ELEMENTS + 1)).map(|value| Some(value as f32)))),
        );
        let batch = RecordBatch::try_from_iter([("vectors", Arc::new(vectors) as ArrayRef)]).unwrap();
        let fixture = CapFixture::new(1 << 30, "list_output_bound");
        let mut execution = fixture.attempt();
        let input = upload(&execution, &batch);
        let bound = column_bound(&mut execution, &input, "vectors").bytes(ROWS).unwrap().expect("a list has a bound");

        let payload = ROWS * ELEMENTS * 4;
        assert!((payload..payload * 5 / 4).contains(&bound), "{bound}");
    }

    fn column_bound(
        execution: &mut BoundedExecutionAttempt<'_>,
        input: &ResidentGpuFrame,
        column: &str,
    ) -> JoinSideOutputBound {
        let node_id = NodeId::from_index_for_test(1);
        JoinSideOutputBound::new(execution, node_id, input.frame.frame(), &[column.to_string()], JoinSide::Left)
            .unwrap()
    }

    /// A list column over `rows`. `list(row)` gives the elements, `None` for a NULL list.
    fn string_lists<O: OffsetSizeTrait>(
        rows: Range<usize>,
        list: impl Fn(usize) -> Option<Vec<Option<String>>>,
    ) -> ArrayRef {
        let mut builder = GenericListBuilder::<O, _>::new(StringBuilder::new());
        for row in rows {
            builder.append_option(list(row));
        }
        Arc::new(builder.finish())
    }

    /// The bound of a list of strings covers what a gather allocates, for every gather a join can
    /// ask for: each row once, one row many times, a single row, and the NULL rows an outer join
    /// adds. Where all rows are alike it stays within twice the allocation, whatever the number of
    /// input rows.
    #[test]
    fn string_list_output_bound_covers_every_gather() {
        const ROWS: usize = 4096;
        const TAIL: usize = 1234;
        let text = |row: usize, element: usize| Some(format!("tag-{:06}", row * 31 + element));
        let alike = |row: usize| Some((0..4).map(|element| text(row, element)).collect::<Vec<_>>());
        let long_list = |row: usize| {
            let elements = if row == TAIL { 5000 } else { row % 3 };
            Some((0..elements).map(|element| text(row, element)).collect())
        };
        let long_string = |row: usize| Some(vec![Some("x".repeat(if row == TAIL { 1 << 18 } else { row % 9 }))]);
        let holes = |row: usize| {
            (!row.is_multiple_of(7)).then(|| {
                (0..row % 5).map(|element| text(row, element).filter(|_| !(row + element).is_multiple_of(3))).collect()
            })
        };
        let shapes = [
            ("alike", string_lists::<i32>(0..ROWS, alike)),
            ("alike_large", string_lists::<i64>(0..ROWS, alike)),
            ("sliced", string_lists::<i32>(0..2 * ROWS, alike).slice(ROWS / 2, ROWS)),
            ("long_list", string_lists::<i32>(0..ROWS, long_list)),
            ("long_string", string_lists::<i64>(0..ROWS, long_string)),
            ("holes", string_lists::<i32>(0..ROWS, holes)),
            ("empty", string_lists::<i32>(0..ROWS, |_| Some(Vec::new()))),
            ("null_elements", string_lists::<i32>(0..ROWS, |_| Some(vec![None; 3]))),
            ("null_lists", string_lists::<i32>(0..ROWS, |_| None)),
        ];
        let names = shapes.each_ref().map(|(name, _)| *name);
        let batch = RecordBatch::try_from_iter(shapes).unwrap();
        let fixture = CapFixture::new(4 << 30, "string_list_output_bound");
        let mut execution = fixture.attempt();
        let input = upload(&execution, &batch);
        let runtime = execution.context().runtime().unwrap();
        let (rows, tail) = (ROWS as i32, TAIL as i32);
        let gathers: [(&str, Vec<i32>); 6] = [
            ("each row once", (0..rows).rev().collect()),
            ("one row many times", vec![tail; 300]),
            ("one row", vec![tail]),
            // An index past the input gives a NULL row.
            ("half NULL rows", (0..2 * rows).collect()),
            ("NULL rows", vec![rows; 1000]),
            ("no row", Vec::new()),
        ];
        for name in names {
            let bound = column_bound(&mut execution, &input, name);
            let series = input.frame.frame().series(name).unwrap();
            for (gather, map) in &gathers {
                let output = series.on(runtime.exec()).gather(&runtime.series(map).unwrap()).unwrap();
                let allocated = output.device_allocated_size_bytes().unwrap() as u64;
                let bytes = bound.bytes(map.len() as u64).unwrap().expect("a list of strings has a bound");
                assert!(allocated <= bytes, "{name}, {gather}: {allocated} bytes allocated, bound {bytes}");
                if name.starts_with("alike") && *gather == "each row once" {
                    assert!(bytes < 2 * allocated, "{name}, {gather}: {allocated} bytes allocated, bound {bytes}");
                }
            }
        }
    }

    /// A join that gathers its output whole only reports the output bound. A string column is
    /// bounded by its longest value. An output with a list of strings reports no bound, whatever its
    /// other columns are.
    #[test]
    fn a_join_that_gathers_its_output_whole_reports_no_bound_for_a_list_of_strings() {
        const ROWS: usize = 1000;
        let ids = Arc::new(Int64Array::from_iter_values(0..ROWS as i64)) as ArrayRef;
        let name = |row: usize| format!("name-{row}");
        let names = StringArray::from_iter_values((0..ROWS).map(name));
        let lists = string_lists::<i32>(0..ROWS, |row| Some(vec![Some(name(row))]));
        let batch = RecordBatch::try_from_iter([
            ("k", Arc::clone(&ids)),
            ("id", ids),
            ("name", Arc::new(names) as ArrayRef),
            ("names", lists),
        ])
        .unwrap();
        let bound_of = |data_type, input_max_string_length_bytes| {
            let column = JoinOutputColumnUpperBoundInput {
                data_type,
                input_max_string_length_bytes,
                input_total_string_bytes: None,
            };
            join_output_upper_bound_bytes(ROWS as u64, &[column]).unwrap().unwrap()
        };
        let strategies = [
            (JoinType::Inner, JoinSide::Right, JoinStrategy::OneShotEqui),
            (JoinType::Inner, JoinSide::Right, JoinStrategy::PartitionedHashEqui),
            (JoinType::LeftSemi, JoinSide::Right, JoinStrategy::FilteredSemiAnti),
            (JoinType::LeftSemi, JoinSide::Left, JoinStrategy::HashLeftMatch),
        ];
        for (join_type, build_side, strategy) in strategies {
            for (columns, expected) in [
                (vec!["id"], Some(bound_of(ArrowDataType::Int64, None))),
                (vec!["name"], Some(bound_of(ArrowDataType::Utf8, Some("name-999".len() as u64)))),
                (vec!["names"], None),
                (vec!["name", "names"], None),
            ] {
                let projection = columns
                    .iter()
                    .map(|column| JoinOutputColumn::left(ColumnRef::input(0, *column, *column), *column))
                    .collect();
                let spec = JoinSpec::new(
                    join_type.clone(),
                    vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
                )
                .with_build_side(build_side)
                .with_output_projection(projection);
                let node = JoinNode { inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)], spec };
                let fixture = CapFixture::new(1 << 30, "reported_join_output_bound");
                let mut execution = fixture.attempt();
                let node_id = NodeId::from_index_for_test(2);
                let build = upload(&execution, &batch);
                let build = execute_bounded_compiled_join_build_from_resident_frame(
                    &mut execution,
                    node_id,
                    &node,
                    (strategy == JoinStrategy::HashLeftMatch).then(|| batch.schema()),
                    strategy,
                    PlanningPolicy::default().keyed_hash_join,
                    build,
                )
                .unwrap();
                let probe = upload(&execution, &batch);
                let probe = execute_bounded_compiled_join_probe_from_resident_frame(
                    &mut execution,
                    node_id,
                    &node,
                    build,
                    probe,
                    JoinOutputConsumer::Frame,
                )
                .unwrap();
                let output =
                    execute_bounded_compiled_join_materialize(&mut execution, node_id, &node, probe, None).unwrap();

                assert_eq!(output.frame.frame().num_rows(), ROWS);
                let snapshot = fixture.metrics().snapshot();
                let joins = snapshot.operators.iter().filter_map(|operator| operator.join.as_ref()).collect::<Vec<_>>();
                let [join] = joins.as_slice() else { panic!("{strategy:?}, {columns:?}: {joins:?}") };
                let mut bound = join.output_reservation_bytes;
                assert!(bound.is_none_or(|bytes| bytes >= join.output_bytes), "{strategy:?}, {columns:?}: {join:?}");
                if strategy == JoinStrategy::PartitionedHashEqui {
                    // The sum over the partitions, each with its own padding.
                    bound = bound.zip(expected).map(|(sum, whole)| if sum - whole < 1024 { whole } else { sum });
                }
                assert_eq!(bound, expected, "{strategy:?}, {columns:?}");
            }
        }
    }
}
