//! Byte-range coalescing and row-group selection for native Parquet scans.
//!
//! DataFusion splits a file into byte ranges across partitions; the native
//! reader reads row groups. This module maps each file's ranges back to a
//! whole-file read or an explicit row-group selection, and evaluates
//! pruning-only predicates against row-group statistics.

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use arrow::datatypes::SchemaRef;
use datafusion::{
    common::ScalarValue,
    datasource::{
        listing::PartitionedFile,
        physical_plan::{
            FileScanConfig, FileSource, ParquetSource,
            parquet::{ParquetAccessPlan, RowGroupAccess},
        },
    },
    execution::object_store::ObjectStoreUrl,
    logical_expr::Operator,
    parquet::file::{
        metadata::{ColumnChunkMetaData, RowGroupMetaData},
        statistics::Statistics,
    },
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr,
            LikeExpr, Literal, NotExpr,
        },
    },
    physical_plan::filter::FilterExec,
};
use parquet::arrow::arrow_reader::RowSelection;
use query_planning::{
    expr::BinaryOp,
    source::{ExcludedRows, PredicateDisposition as NativePredicateDisposition},
};

use super::{
    expression_contract::validate_physical_expr_contract,
    footers::{FooterUnavailable, object_parquet_footer},
};
use crate::capability::CapabilityReason;

#[derive(Debug, Clone, Copy)]
pub(super) enum RangeComparison {
    Eq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    /// Keeps the row group when min/max cannot safely evaluate the operator.
    Unhandled,
}

pub(super) fn range_comparison_from_binary_op(op: BinaryOp) -> RangeComparison {
    match op {
        BinaryOp::Eq => RangeComparison::Eq,
        BinaryOp::Lt => RangeComparison::Lt,
        BinaryOp::LtEq => RangeComparison::LtEq,
        BinaryOp::Gt => RangeComparison::Gt,
        BinaryOp::GtEq => RangeComparison::GtEq,
        _ => RangeComparison::Unhandled,
    }
}

pub(super) fn range_comparison_from_operator(op: Operator) -> RangeComparison {
    match op {
        Operator::Eq => RangeComparison::Eq,
        Operator::Lt => RangeComparison::Lt,
        Operator::LtEq => RangeComparison::LtEq,
        Operator::Gt => RangeComparison::Gt,
        Operator::GtEq => RangeComparison::GtEq,
        _ => RangeComparison::Unhandled,
    }
}

pub(super) fn ordered_range_may_satisfy<T: PartialOrd>(min: T, max: T, op: RangeComparison, literal: T) -> bool {
    match op {
        RangeComparison::Eq => min <= literal && literal <= max,
        RangeComparison::Lt => min < literal,
        RangeComparison::LtEq => min <= literal,
        RangeComparison::Gt => max > literal,
        RangeComparison::GtEq => max >= literal,
        RangeComparison::Unhandled => true,
    }
}

pub(super) fn float_range_may_satisfy(min: f64, max: f64, op: RangeComparison, literal: f64) -> bool {
    if min.is_nan() || max.is_nan() || literal.is_nan() {
        return true;
    }
    ordered_range_may_satisfy(min, max, op, literal)
}

pub(super) fn and_may_satisfy(left: Option<bool>, right: Option<bool>) -> bool {
    !matches!(left, Some(false)) && !matches!(right, Some(false))
}

pub(super) fn or_may_satisfy(left: Option<bool>, right: Option<bool>) -> bool {
    !matches!((left, right), (Some(false), Some(false)))
}

pub(super) fn in_list_may_satisfy<T>(
    literals: &[T],
    mut comparison_may_satisfy: impl FnMut(&T) -> Option<bool>,
) -> Option<bool> {
    if literals.is_empty() {
        return Some(false);
    }
    let mut saw_unknown = false;
    for literal in literals {
        match comparison_may_satisfy(literal) {
            Some(true) => return Some(true),
            Some(false) => {},
            None => saw_unknown = true,
        }
    }
    Some(saw_unknown)
}

pub(super) fn is_null_may_satisfy(statistics: &Statistics) -> Option<bool> {
    Some(statistics.null_count_opt()? > 0)
}

pub(super) fn is_not_null_may_satisfy(statistics: &Statistics, row_count: u64) -> Option<bool> {
    Some(statistics.null_count_opt()? < row_count)
}

mod row_groups;

pub(super) use row_groups::metadata_row_group_selections;

/// Partitioned file chosen for native local Parquet scan after range coalescing.
#[derive(Debug, Clone)]
pub(super) struct CoalescedLocalParquetFile<'a> {
    pub(super) file: &'a PartitionedFile,
    pub(super) byte_range_representation: LocalParquetByteRangeRepresentation,
    pub(super) byte_range_row_groups: Option<Vec<usize>>,
    pub(super) selections: BTreeMap<usize, &'a RowSelection>,
}

impl CoalescedLocalParquetFile<'_> {
    pub(super) fn selected_groups(&self, pruned: Option<&Vec<usize>>) -> Option<Vec<usize>> {
        let explicit = self.byte_range_row_groups.clone().or_else(|| explicit_row_group_selection(self.file));
        // Preserve explicit whole-group reads. For partial groups or a file
        // with excluded rows, remove groups ruled out by the predicate before
        // assigning row numbers.
        let selects_rows = !self.selections.is_empty() || self.file.extensions.get::<ExcludedRows>().is_some();
        match (explicit, pruned) {
            (Some(mut groups), Some(pruned)) if selects_rows => {
                groups.retain(|index| pruned.binary_search(index).is_ok());
                Some(groups)
            },
            (Some(groups), _) => Some(groups),
            (None, groups) => groups.cloned(),
        }
    }
}

/// Meaning assigned to DataFusion byte ranges after pruning analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LocalParquetByteRangeRepresentation {
    WholeFile,
    RowGroupSelection,
}

#[derive(Debug)]
struct FileCoverage<'a> {
    location: String,
    size: u64,
    partition_values: &'a [ScalarValue],
    representative: &'a PartitionedFile,
    entry_count: usize,
    saw_unranged: bool,
    saw_ranged_extension: bool,
    ranges: Vec<RangeCoverage<'a>>,
    byte_range_representation: LocalParquetByteRangeRepresentation,
    byte_range_row_groups: Option<Vec<usize>>,
    selections: BTreeMap<usize, &'a RowSelection>,
}

#[derive(Debug, Clone, Copy)]
struct RangeCoverage<'a> {
    start: i64,
    end: i64,
    file: &'a PartitionedFile,
}

pub(super) fn coalesced_local_parquet_scan_files<'a>(
    object_store_url: &ObjectStoreUrl,
    files: &[&'a PartitionedFile],
) -> Result<Vec<CoalescedLocalParquetFile<'a>>, CapabilityReason> {
    let mut coverages = Vec::<FileCoverage<'a>>::new();
    for file in files {
        if let Some(range) = &file.range
            && (range.start < 0
                || range.end <= range.start
                || u64::try_from(range.end).map_err(|_error| CapabilityReason::NativeSourceByteRange)?
                    > file.object_meta.size
                || !range_extensions_are_supported(file)?)
        {
            return Err(CapabilityReason::NativeSourceByteRange);
        }

        let location = file.object_meta.location.as_ref().to_string();
        let coverage_index = if let Some(index) = coverages.iter().position(|coverage| coverage.location == location) {
            index
        } else {
            coverages.push(FileCoverage {
                location,
                size: file.object_meta.size,
                partition_values: &file.partition_values,
                representative: file,
                entry_count: 0,
                saw_unranged: false,
                saw_ranged_extension: false,
                ranges: Vec::new(),
                byte_range_representation: LocalParquetByteRangeRepresentation::WholeFile,
                byte_range_row_groups: None,
                selections: BTreeMap::new(),
            });
            coverages.len() - 1
        };
        let coverage = &mut coverages[coverage_index];
        if coverage.size != file.object_meta.size {
            return Err(CapabilityReason::NativeSourceByteRange);
        }
        if coverage.partition_values != file.partition_values.as_slice() {
            return Err(CapabilityReason::NativeSourcePartitionValues);
        }
        coverage.entry_count += 1;
        if let Some(range) = &file.range {
            coverage.ranges.push(RangeCoverage { start: range.start, end: range.end, file });
            if !file.extensions.is_empty() {
                coverage.saw_ranged_extension = true;
            }
        } else {
            coverage.saw_unranged = true;
        }
    }

    for coverage in &mut coverages {
        if coverage.saw_unranged {
            if coverage.entry_count != 1 || !coverage.ranges.is_empty() {
                return Err(CapabilityReason::NativeSourceByteRange);
            }
            let file = coverage.representative;
            if let Some(plan) = file.extensions.get::<ParquetAccessPlan>()
                && has_row_level_selection(file)
            {
                let footer = object_parquet_footer(object_store_url, &file.object_meta)
                    .map_err(|_| CapabilityReason::NativeSourceRowSelection)?;
                if plan.len() != footer.num_row_groups() {
                    return Err(CapabilityReason::NativeSourceRowSelection);
                }
                for (index, group) in footer.row_groups().iter().enumerate() {
                    record_row_selection(file, index, group, &mut coverage.selections)?;
                }
            }
            continue;
        }

        if ranges_cover_full_file(coverage)? && !coverage.saw_ranged_extension {
            continue;
        }

        let row_groups = row_groups_for_byte_ranges(object_store_url, coverage)?;
        coverage.byte_range_representation = LocalParquetByteRangeRepresentation::RowGroupSelection;
        coverage.byte_range_row_groups = Some(row_groups);
    }

    Ok(coverages
        .into_iter()
        .map(|coverage| CoalescedLocalParquetFile {
            file: coverage.representative,
            byte_range_representation: coverage.byte_range_representation,
            byte_range_row_groups: coverage.byte_range_row_groups,
            selections: coverage.selections,
        })
        .collect())
}

fn ranges_cover_full_file(coverage: &mut FileCoverage<'_>) -> Result<bool, CapabilityReason> {
    let size = i64::try_from(coverage.size).map_err(|_error| CapabilityReason::NativeSourceByteRange)?;
    coverage.ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let mut next_start = 0i64;
    for range in &coverage.ranges {
        if range.start != next_start || range.end <= range.start {
            return Ok(false);
        }
        next_start = range.end;
    }
    Ok(next_start == size)
}

fn row_groups_for_byte_ranges(
    object_store_url: &ObjectStoreUrl,
    coverage: &mut FileCoverage<'_>,
) -> Result<Vec<usize>, CapabilityReason> {
    if !ranges_are_non_overlapping(coverage) {
        return Err(CapabilityReason::NativeSourceByteRange);
    }
    let metadata =
        object_parquet_footer(object_store_url, &coverage.representative.object_meta).map_err(|unavailable| {
            match unavailable {
                FooterUnavailable::Local => CapabilityReason::NativeSourceByteRange,
                FooterUnavailable::RemoteNotCached => CapabilityReason::NativeSourceRemoteFooterUnavailable,
            }
        })?;
    let row_group_count = metadata.num_row_groups();
    let ranges = coverage
        .ranges
        .iter()
        .map(|range| {
            u64::try_from(range.start).map_err(|_error| CapabilityReason::NativeSourceByteRange)?;
            u64::try_from(range.end).map_err(|_error| CapabilityReason::NativeSourceByteRange)?;
            if let Some(access_plan) = range.file.extensions.get::<ParquetAccessPlan>()
                && access_plan.len() != row_group_count
            {
                return Err(CapabilityReason::NativeSourceByteRange);
            }
            Ok(range)
        })
        .collect::<Result<Vec<_>, CapabilityReason>>()?;
    let mut row_groups = Vec::new();
    for (index, row_group) in metadata.row_groups().iter().enumerate() {
        let Some(start) = row_group_range_pruning_offset(row_group) else {
            return Err(CapabilityReason::NativeSourceByteRange);
        };
        let mut selected = false;
        for range in &ranges {
            if range.start <= start
                && start < range.end
                && record_row_selection(range.file, index, row_group, &mut coverage.selections)?
            {
                selected = true;
                break;
            }
        }
        if selected {
            row_groups.push(index);
        }
    }
    Ok(row_groups)
}

fn ranges_are_non_overlapping(coverage: &mut FileCoverage<'_>) -> bool {
    coverage.ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let mut previous_end = None;
    for range in &coverage.ranges {
        if previous_end.is_some_and(|end| range.start < end) {
            return false;
        }
        previous_end = Some(range.end);
    }
    true
}

// Only the split containing the first page owns this group. A different
// split may carry a different access plan for the same object.
fn record_row_selection<'a>(
    file: &'a PartitionedFile,
    index: usize,
    group: &RowGroupMetaData,
    selections: &mut BTreeMap<usize, &'a RowSelection>,
) -> Result<bool, CapabilityReason> {
    let Some(plan) = file.extensions.get::<ParquetAccessPlan>() else {
        return Ok(true);
    };
    match &plan.inner()[index] {
        RowGroupAccess::Skip => Ok(false),
        RowGroupAccess::Scan => Ok(true),
        RowGroupAccess::Selection(selection) => {
            // One pass: a selection of a dense delete set has a selector per
            // deleted run, and each count walks all of them.
            let (mut total, mut skipped) = (0_usize, 0_usize);
            for run in selection.iter() {
                total += run.row_count;
                if run.skip {
                    skipped += run.row_count;
                }
            }
            if usize::try_from(group.num_rows()).ok() != Some(total) {
                return Err(CapabilityReason::NativeSourceRowSelection);
            }
            if skipped == total {
                return Ok(false);
            }
            if skipped > 0 {
                selections.insert(index, selection);
            }
            Ok(true)
        },
    }
}

fn row_group_range_pruning_offset(row_group: &RowGroupMetaData) -> Option<i64> {
    let column = row_group.columns().first()?;
    Some(first_dictionary_or_data_page_offset(column))
}

fn first_dictionary_or_data_page_offset(column: &ColumnChunkMetaData) -> i64 {
    column.dictionary_page_offset().unwrap_or_else(|| column.data_page_offset())
}

fn range_extensions_are_supported(file: &PartitionedFile) -> Result<bool, CapabilityReason> {
    Ok(has_only_native_file_extensions(file))
}

/// Whether every extension of `file` is one native lowering reads: a
/// DataFusion access plan, or the excluded rows a table format attached.
pub(super) fn has_only_native_file_extensions(file: &PartitionedFile) -> bool {
    let known = usize::from(file.extensions.get::<ParquetAccessPlan>().is_some())
        + usize::from(file.extensions.get::<ExcludedRows>().is_some());
    file.extensions.len() == known
}

pub(super) fn parquet_predicate_disposition(
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
    source_schema: &SchemaRef,
    reader_pushdown: bool,
) -> NativePredicateDisposition {
    if reader_pushdown {
        return NativePredicateDisposition::ReaderPushdown;
    }
    if parquet_source.filter().is_none() {
        return if filter.is_some() {
            NativePredicateDisposition::NativePostScanOnly
        } else {
            NativePredicateDisposition::Absent
        };
    }
    // Without a filter above the scan, the scan predicate is the scan's row
    // predicate. It prunes row groups, and lowering filters its rows after the
    // read as it does for a filter whose predicate the scan repeats.
    if filter.is_none() || validate_pruning_only_parquet_predicate(parquet_source, filter, source_schema).is_ok() {
        NativePredicateDisposition::PruningOnly
    } else {
        NativePredicateDisposition::NativePostScanOnly
    }
}

/// A filter reads scan outputs. Footer statistics and the reader predicate
/// address inputs, even when an alias shadows a different physical column.
pub(super) fn filter_on_scan_input(
    parquet_source: &ParquetSource,
    filter: &FilterExec,
) -> Option<Arc<dyn PhysicalExpr>> {
    match parquet_source.projection() {
        Some(projection) => projection.unproject_expr(filter.predicate()).ok(),
        None => Some(Arc::clone(filter.predicate())),
    }
}

pub(super) fn validate_pruning_only_parquet_predicate(
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
    _source_schema: &SchemaRef,
) -> Result<(), CapabilityReason> {
    let Some(scan_predicate) = parquet_source.filter() else {
        return Ok(());
    };
    let Some(filter) = filter else {
        // Default SQL can leave dynamic pruning predicates on the scan. They are optimizer hints
        // with no row-level semantics; native execution can read the source in full.
        return if scan_predicate_is_dynamic_filter_hint(scan_predicate.as_ref()) {
            Ok(())
        } else {
            Err(CapabilityReason::NativeSourcePushedDownParquetPredicate)
        };
    };
    let filter_schema = filter.input().schema();
    validate_physical_expr_contract(filter.predicate(), &filter_schema)
        .map_err(|rejection| rejection.capability_reason())?;
    if filter_on_scan_input(parquet_source, filter)
        .is_some_and(|predicate| scan_predicate_matches_filter(scan_predicate.as_ref(), predicate.as_ref()))
    {
        Ok(())
    } else {
        Err(CapabilityReason::NativeSourcePushedDownParquetPredicate)
    }
}

pub(crate) fn scan_predicate_exactly_matches_filter(
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
) -> bool {
    let (Some(scan_predicate), Some(filter)) = (parquet_source.filter(), filter) else {
        return false;
    };
    filter_on_scan_input(parquet_source, filter)
        .is_some_and(|predicate| physical_expr_eq(scan_predicate.as_ref(), predicate.as_ref()))
}

pub(in crate::native) fn scan_predicate_is_dynamic_filter_hint(expr: &dyn PhysicalExpr) -> bool {
    if expr.downcast_ref::<DynamicFilterPhysicalExpr>().is_some() {
        return true;
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        return matches!(binary.op(), Operator::And | Operator::Or)
            && scan_predicate_is_dynamic_filter_hint(binary.left().as_ref())
            && scan_predicate_is_dynamic_filter_hint(binary.right().as_ref());
    }
    false
}

pub(in crate::native) fn scan_predicate_without_dynamic_filter_hints(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<Arc<dyn PhysicalExpr>> {
    if scan_predicate_is_dynamic_filter_hint(expr.as_ref()) {
        return None;
    }
    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return Some(Arc::clone(expr));
    };
    if !matches!(binary.op(), Operator::And) {
        return Some(Arc::clone(expr));
    }
    match (
        scan_predicate_without_dynamic_filter_hints(binary.left()),
        scan_predicate_without_dynamic_filter_hints(binary.right()),
    ) {
        (Some(left), Some(right)) => Some(Arc::new(BinaryExpr::new(left, Operator::And, right))),
        (Some(expr), None) | (None, Some(expr)) => Some(expr),
        (None, None) => None,
    }
}

fn scan_predicate_matches_filter(scan_predicate: &dyn PhysicalExpr, filter_predicate: &dyn PhysicalExpr) -> bool {
    if scan_predicate_is_dynamic_filter_hint(scan_predicate) {
        return true;
    }
    if physical_expr_eq(scan_predicate, filter_predicate) {
        return true;
    }
    let Some(scan_binary) = scan_predicate.downcast_ref::<BinaryExpr>() else {
        return filter_conjunction_contains(filter_predicate, scan_predicate);
    };
    if !matches!(scan_binary.op(), Operator::And) {
        return filter_conjunction_contains(filter_predicate, scan_predicate);
    }
    if scan_predicate_is_dynamic_filter_hint(scan_binary.left().as_ref()) {
        return scan_predicate_matches_filter(scan_binary.right().as_ref(), filter_predicate);
    }
    if scan_predicate_is_dynamic_filter_hint(scan_binary.right().as_ref()) {
        return scan_predicate_matches_filter(scan_binary.left().as_ref(), filter_predicate);
    }
    scan_predicate_matches_filter(scan_binary.left().as_ref(), filter_predicate)
        && scan_predicate_matches_filter(scan_binary.right().as_ref(), filter_predicate)
}

fn filter_conjunction_contains(filter_predicate: &dyn PhysicalExpr, scan_predicate: &dyn PhysicalExpr) -> bool {
    if physical_expr_eq(filter_predicate, scan_predicate) {
        return true;
    }
    let Some(filter_binary) = filter_predicate.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    matches!(filter_binary.op(), Operator::And)
        && (filter_conjunction_contains(filter_binary.left().as_ref(), scan_predicate)
            || filter_conjunction_contains(filter_binary.right().as_ref(), scan_predicate))
}

fn physical_expr_eq(left: &dyn PhysicalExpr, right: &dyn PhysicalExpr) -> bool {
    if let (Some(left), Some(right)) = (left.downcast_ref::<Column>(), right.downcast_ref::<Column>()) {
        return left.name() == right.name();
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<Literal>(), right.downcast_ref::<Literal>()) {
        return left.value() == right.value();
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<BinaryExpr>(), right.downcast_ref::<BinaryExpr>()) {
        return left.op() == right.op()
            && physical_expr_eq(left.left().as_ref(), right.left().as_ref())
            && physical_expr_eq(left.right().as_ref(), right.right().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<NotExpr>(), right.downcast_ref::<NotExpr>()) {
        return physical_expr_eq(left.arg().as_ref(), right.arg().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<IsNullExpr>(), right.downcast_ref::<IsNullExpr>()) {
        return physical_expr_eq(left.arg().as_ref(), right.arg().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<IsNotNullExpr>(), right.downcast_ref::<IsNotNullExpr>()) {
        return physical_expr_eq(left.arg().as_ref(), right.arg().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<CastExpr>(), right.downcast_ref::<CastExpr>()) {
        return left.cast_type() == right.cast_type() && physical_expr_eq(left.expr().as_ref(), right.expr().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<LikeExpr>(), right.downcast_ref::<LikeExpr>()) {
        return left.negated() == right.negated()
            && left.case_insensitive() == right.case_insensitive()
            && physical_expr_eq(left.expr().as_ref(), right.expr().as_ref())
            && physical_expr_eq(left.pattern().as_ref(), right.pattern().as_ref());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<InListExpr>(), right.downcast_ref::<InListExpr>()) {
        return left.negated() == right.negated()
            && physical_expr_eq(left.expr().as_ref(), right.expr().as_ref())
            && physical_expr_slices_eq(left.list(), right.list());
    }
    if let (Some(left), Some(right)) = (left.downcast_ref::<CaseExpr>(), right.downcast_ref::<CaseExpr>()) {
        return optional_physical_expr_eq(left.expr(), right.expr())
            && left.when_then_expr().len() == right.when_then_expr().len()
            && left.when_then_expr().iter().zip(right.when_then_expr()).all(|(left, right)| {
                physical_expr_eq(left.0.as_ref(), right.0.as_ref())
                    && physical_expr_eq(left.1.as_ref(), right.1.as_ref())
            })
            && optional_physical_expr_eq(left.else_expr(), right.else_expr());
    }
    if let (Some(left), Some(right)) =
        (left.downcast_ref::<ScalarFunctionExpr>(), right.downcast_ref::<ScalarFunctionExpr>())
    {
        return left.name().eq_ignore_ascii_case(right.name()) && physical_expr_slices_eq(left.args(), right.args());
    }
    false
}

fn optional_physical_expr_eq(left: Option<&Arc<dyn PhysicalExpr>>, right: Option<&Arc<dyn PhysicalExpr>>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => physical_expr_eq(left.as_ref(), right.as_ref()),
        (None, None) => true,
        _ => false,
    }
}

fn physical_expr_slices_eq(left: &[Arc<dyn PhysicalExpr>], right: &[Arc<dyn PhysicalExpr>]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| physical_expr_eq(left.as_ref(), right.as_ref()))
}

fn explicit_row_group_selection(file: &PartitionedFile) -> Option<Vec<usize>> {
    let plan = file.extensions.get::<ParquetAccessPlan>()?;
    Some(
        plan.inner()
            .iter()
            .enumerate()
            .filter_map(|(index, access)| match access {
                RowGroupAccess::Skip => None,
                RowGroupAccess::Selection(selection) if selection.row_count() == 0 => None,
                _ => Some(index),
            })
            .collect(),
    )
}

pub(super) fn selected_row_groups_from_access_plans(files: &[&PartitionedFile]) -> Option<usize> {
    if files.is_empty() {
        return None;
    }
    files.iter().try_fold(0usize, |total, file| {
        explicit_row_group_selection_count(file).map(|count| total.saturating_add(count))
    })
}

fn explicit_row_group_selection_count(file: &PartitionedFile) -> Option<usize> {
    let access_plan = file.extensions.get::<ParquetAccessPlan>()?;
    Some(access_plan.inner().iter().filter(|access| !matches!(access, RowGroupAccess::Skip)).count())
}

pub(super) fn has_row_level_selection(file: &PartitionedFile) -> bool {
    let Some(access_plan) = file.extensions.get::<ParquetAccessPlan>() else {
        return false;
    };
    access_plan.inner().iter().any(|access| matches!(access, RowGroupAccess::Selection(_)))
}

pub(super) fn local_object_path_to_filesystem(location: &str) -> PathBuf {
    PathBuf::from("/").join(location)
}
