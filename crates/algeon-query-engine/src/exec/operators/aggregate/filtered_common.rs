use std::{cmp, collections::BTreeSet};

use arrow::datatypes::DataType as ArrowDataType;
use cudf::ops::materialization;
use query_runtime::observability::BudgetWindowPeaks;

use super::{
    AggregateExpr, AggregateFunction, AggregateSpec, PER_COLUMN_ALIGNMENT_PADDING_BYTES, Result,
    STRING_OFFSET_BYTES_CONSERVATIVE, filtered_segment_policy::FilteredAggregateSegmentationPolicy,
    row_selection::position_columns,
};
use crate::datatypes::arrow_fixed_width_byte_size;

/// True when `spec` holds an aggregate whose state the row-chunked filtered paths cannot merge:
/// DISTINCT, NUnique, a whole-group aggregate, variance or standard deviation.
pub(super) fn unsupported_stateful_filtered_merge(spec: &AggregateSpec) -> bool {
    spec.aggr_exprs.iter().any(|expr| {
        expr.distinct
            || expr.function.reads_whole_group()
            || matches!(
                expr.function,
                AggregateFunction::NUnique
                    | AggregateFunction::StddevSamp
                    | AggregateFunction::StddevPop
                    | AggregateFunction::VarSamp
                    | AggregateFunction::VarPop
            )
    })
}

/// Bytes of the columns that the single-pass form of a filtered aggregate adds to its input.
#[derive(Debug, Clone, Copy)]
pub(super) struct FilteredInputFootprint {
    pub(super) filtered_count: usize,
    pub(super) unique_filter_predicate_count: usize,
    pub(super) value_bytes: u64,
    pub(super) validity_bytes: u64,
    pub(super) predicate_bytes: u64,
    /// The widest masked argument plus two bytes for the validity and predicate allowance. It
    /// sizes the row chunks, which only aggregates with a mergeable state use.
    pub(super) max_segment_input_bytes_per_row: u64,
}

impl FilteredInputFootprint {
    /// Counts a value column of the type `input_type` returns, a validity mask and one predicate
    /// byte per row for each filtered aggregate. A first or last value masks a row position
    /// instead of its argument, and calls with one condition share it, so the position columns of
    /// `spec` are counted once each.
    pub(super) fn estimate(
        spec: &AggregateSpec,
        input_rows: u64,
        input_type: impl Fn(&AggregateExpr) -> Result<ArrowDataType>,
    ) -> Result<Self> {
        let mut footprint = Self {
            filtered_count: 0,
            unique_filter_predicate_count: 0,
            value_bytes: 0,
            validity_bytes: 0,
            predicate_bytes: 0,
            max_segment_input_bytes_per_row: 1,
        };
        let mut unique_filter_predicates = BTreeSet::new();
        for (aggregate_expr, filter) in
            spec.aggr_exprs.iter().filter_map(|expr| expr.filter.as_ref().map(|filter| (expr, filter)))
        {
            footprint.filtered_count += 1;
            unique_filter_predicates.insert(filter.to_string());
            if aggregate_expr.function.selects_row() {
                continue;
            }
            let element_width = footprint.add_masked_column(&input_type(aggregate_expr)?, input_rows);
            footprint.max_segment_input_bytes_per_row =
                footprint.max_segment_input_bytes_per_row.max(element_width.saturating_add(2));
        }
        footprint.unique_filter_predicate_count = unique_filter_predicates.len();
        for (data_type, masked) in position_columns(spec)? {
            if masked {
                footprint.add_masked_column(&data_type, input_rows);
            } else {
                footprint.add_values(&data_type, input_rows);
            }
        }
        Ok(footprint)
    }

    /// Bytes of all added columns.
    pub(super) fn total_bytes(&self) -> u64 {
        self.value_bytes.saturating_add(self.validity_bytes).saturating_add(self.predicate_bytes)
    }

    fn add_masked_column(&mut self, data_type: &ArrowDataType, rows: u64) -> u64 {
        self.validity_bytes = self.validity_bytes.saturating_add(null_mask_bytes(rows));
        self.predicate_bytes = self.predicate_bytes.saturating_add(rows);
        self.add_values(data_type, rows)
    }

    fn add_values(&mut self, data_type: &ArrowDataType, rows: u64) -> u64 {
        let element_width = filtered_fixed_width_dtype_size(data_type).unwrap_or(STRING_OFFSET_BYTES_CONSERVATIVE);
        self.value_bytes = self.value_bytes.saturating_add(rows.saturating_mul(element_width));
        element_width
    }
}

/// Raises the observed temporary and retained peaks to the maxima of a closed budget window.
pub(super) fn add_segmented_budgeted_execution_stats(
    observed_temporary_peak_bytes: &mut u64,
    observed_retained_peak_bytes: &mut u64,
    peaks: BudgetWindowPeaks,
) {
    if let Some(bytes) = peaks.observed_peak_bytes {
        *observed_temporary_peak_bytes = (*observed_temporary_peak_bytes).max(bytes);
    }
    if let Some(bytes) = peaks.retained_bytes {
        *observed_retained_peak_bytes = (*observed_retained_peak_bytes).max(bytes);
    }
}

/// Estimated bytes of one column of `rows` rows: values at the fixed element width (other types
/// at `STRING_OFFSET_BYTES_CONSERVATIVE`), a validity mask when nullable, and the per-column
/// alignment padding. Saturates on overflow.
pub(super) fn estimate_column_bytes(data_type: &ArrowDataType, nullable: bool, rows: u64) -> Result<u64> {
    let width = filtered_fixed_width_dtype_size(data_type).unwrap_or(STRING_OFFSET_BYTES_CONSERVATIVE);
    let validity = if nullable { null_mask_bytes(rows) } else { 0 };
    Ok(rows.saturating_mul(width).saturating_add(validity).saturating_add(PER_COLUMN_ALIGNMENT_PADDING_BYTES))
}

pub(super) fn filtered_fixed_width_dtype_size(data_type: &ArrowDataType) -> Option<u64> {
    arrow_fixed_width_byte_size(data_type)
}

/// How many masked arguments one segment holds, at least one: the segment's temporary-byte
/// target, less the predicate columns retained for the chunk, divided by the bytes of one masked
/// argument over `rows_per_chunk` rows.
pub(super) fn filtered_inputs_per_segment_for_budget(
    max_segment_input_bytes_per_row: u64,
    rows_per_chunk: u64,
    retained_predicate_bytes_per_row: u64,
    budget_bytes: u64,
    target_temporary_bytes: u64,
) -> usize {
    let target = FilteredAggregateSegmentationPolicy::default()
        .segment_temporary_budget_bytes(target_temporary_bytes, budget_bytes);
    let retained_predicate_bytes = retained_predicate_bytes_per_row.saturating_mul(rows_per_chunk);
    let available_for_masked_inputs = target.saturating_sub(retained_predicate_bytes).max(1);
    let per_input_bytes = max_segment_input_bytes_per_row.saturating_mul(rows_per_chunk);
    usize::try_from(cmp::max(1, available_for_masked_inputs / per_input_bytes.max(1))).unwrap_or(usize::MAX)
}

/// cuDF null-mask allocation bytes for `rows`, saturating on overflow like the
/// other terms of the filtered-aggregate size estimate.
pub(super) fn null_mask_bytes(rows: u64) -> u64 {
    usize::try_from(rows)
        .ok()
        .and_then(|rows| materialization::null_mask_bytes(rows).ok())
        .map_or(u64::MAX, |bytes| bytes as u64)
}
