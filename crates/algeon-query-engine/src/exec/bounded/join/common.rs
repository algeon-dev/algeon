//! Join-side frames and output-size bounds shared by the join stages.
//!
//! `BoundedJoinSideFrame` is a join input narrowed to the columns the join needs. The
//! sizing functions bound the bytes a gathered join output can retain from the input column
//! dtypes and an output row count. The hash join uses those bounds to cut its output into
//! slices before any output column is allocated. A bound is an estimate for slicing and
//! metrics. The grant itself is enforced by the query allocator.

use std::collections::BTreeMap;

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
/// and never updated.
pub(in crate::exec::bounded) struct BoundedJoinSideFrame {
    pub(in crate::exec::bounded) frame: DataFrame,
    pub(in crate::exec::bounded) rows: u64,
    pub(in crate::exec::bounded) bytes: u64,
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
    prepare_bounded_join_side_input(execution, input.frame, columns, input_side)
}
fn prepare_bounded_join_side_input(
    execution: &mut BoundedExecutionAttempt<'_>,
    input: GpuDataFrame,
    columns: &[String],
    input_side: JoinSide,
) -> Result<BoundedJoinSideFrame> {
    let input_frame = input.into_frame();
    let columns = join_input_columns_with_order(&input_frame, columns);
    let selected = match select_join_input(input_frame, &columns, join_side_label(input_side)) {
        Ok(frame) => frame,
        Err(error) => {
            return Err(error);
        },
    };
    let rows = selected.num_rows() as u64;
    let bytes = match observe_device_memory_bytes(&GpuDataFrame::new(selected.clone()), execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Err(error);
        },
    };
    Ok(BoundedJoinSideFrame { frame: selected, rows, bytes })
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

/// Upper bound on the bytes `columns` of `frame` retain after a gather of
/// `expected_output_rows` rows, or `None` when a column has no closed-form bound.
///
/// One-off form of [`JoinSideOutputBound`], with its cost and its errors.
pub(super) fn join_side_output_upper_bound_bytes(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    frame: &DataFrame,
    expected_output_rows: u64,
    columns: &[String],
    side: JoinSide,
) -> Result<Option<u64>> {
    JoinSideOutputBound::new(execution, node_id, frame, columns, side)?.bytes(expected_output_rows)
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
    /// the output row count. A list column of fixed-width elements needs its longest list, found
    /// the same way. Any other list column is bounded by the whole input column per gathered row.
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
    /// A list of strings or of nested values. The payload of a gathered row is bounded only by
    /// the whole input column.
    List {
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
                let elements = match expected_output_rows.checked_mul(*max_elements) {
                    Some(elements) => join_output_upper_bound_bytes(elements, std::slice::from_ref(element))?,
                    None => None,
                };
                elements.and_then(|elements| elements.checked_add(list_rows_bytes(expected_output_rows)?))
            },
            // A gather output row cannot retain more child payload than the entire input list column.
            JoinOutputColumnBound::List { input_column_bytes } => expected_output_rows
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
            .map(|input_column_bytes| JoinOutputColumnBound::List { input_column_bytes }));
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
}

impl ValueLength {
    const fn boundary(self) -> &'static str {
        match self {
            Self::StringBytes => "join_output_string_length_sizing",
            Self::Elements => "join_output_list_length_sizing",
        }
    }
}

/// Length of the longest value of a string or list column, by a device reduction under a budget
/// token.
///
/// An empty frame returns 0 without touching the device, and so does a column whose
/// maximum is null.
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
    }
    .map_err(|error| {
        with_facts(cudf_query_error(OPERATION, "failed to compute value lengths for join output sizing", error))
    })?;
    let longest = lengths.on(token.exec()).max_value::<i32>().map_err(|error| {
        with_facts(cudf_query_error(OPERATION, "failed to reduce the value lengths for join output sizing", error))
    })?;
    Ok(longest.unwrap_or(0).max(0) as u64)
}

fn join_output_dtype_needs_string_max(data_type: &ArrowDataType) -> bool {
    matches!(data_type, ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::{ArrayRef, ListArray, ListBuilder, StringBuilder},
        datatypes::Float32Type,
        record_batch::RecordBatch,
    };
    use query_planning::plan::NodeId;

    use super::*;
    use crate::exec::bounded::join::cap_fixture::{CapFixture, upload};

    /// The bound sizes the slices of a join output, so a bound that grows with the rows of the
    /// input column cuts the output of a large input into slices of a few rows.
    #[test]
    fn list_output_is_bounded_by_the_longest_list() {
        const ROWS: u64 = 4096;
        const ELEMENTS: u64 = 16;
        let vectors = ListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..ROWS).map(|row| (row % 5 != 0).then(|| (0..row % (ELEMENTS + 1)).map(|value| Some(value as f32)))),
        );
        let mut names = ListBuilder::new(StringBuilder::new());
        for row in 0..ROWS {
            names.append_value([Some(format!("name-{row}"))]);
        }
        let batch = RecordBatch::try_from_iter([
            ("vectors", Arc::new(vectors) as ArrayRef),
            ("names", Arc::new(names.finish()) as ArrayRef),
        ])
        .unwrap();
        let fixture = CapFixture::new(1 << 30, "list_output_bound");
        let mut execution = fixture.attempt();
        let input = upload(&execution, &batch);
        let mut bound = |column: &str, rows| {
            join_side_output_upper_bound_bytes(
                &mut execution,
                NodeId::from_index_for_test(1),
                input.frame.frame(),
                rows,
                &[column.to_string()],
                JoinSide::Left,
            )
            .unwrap()
            .expect("a list column has a bound")
        };

        let payload = ROWS * ELEMENTS * 4;
        assert!((payload..payload * 5 / 4).contains(&bound("vectors", ROWS)), "{}", bound("vectors", ROWS));
        let names_bytes = input.frame.frame().series("names").unwrap().device_allocated_size_bytes().unwrap() as u64;
        assert!(bound("names", 2) >= 2 * names_bytes);
    }
}
