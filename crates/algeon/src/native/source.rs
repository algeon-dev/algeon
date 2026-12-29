//! Validation and resolution of DataFusion Parquet scans as native sources.
//!
//! A scan lowers when its object store, partition columns, reader factory,
//! declared ordering, file groups and byte ranges can be represented by the
//! native local or S3 Parquet source. Footers are read through the planning
//! pass's `FooterScope`, remote ones from the session's file metadata cache;
//! nothing here opens data pages.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cugraph")]
use std::sync::Arc;

use arrow::datatypes::{Schema, SchemaRef};
#[cfg(feature = "cugraph")]
use datafusion::{datasource::source::DataSourceExec, physical_plan::ExecutionPlan};
use datafusion::{
    datasource::{
        listing::PartitionedFile,
        physical_plan::{FileScanConfig, FileSource, ParquetSource},
    },
    execution::object_store::ObjectStoreUrl,
    object_store::ObjectMeta,
    physical_plan::filter::FilterExec,
};
use parquet::{
    arrow::arrow_reader::RowSelection,
    file::metadata::{KeyValue, ParquetMetaData},
};
use query_planning::{
    chunk::{decoded::row_group_decoded_bytes_from_footer, row_group::parquet_schema_digest},
    expr::LiteralValue as NativeLiteralValue,
    parquet_stats::{
        ColumnByteKind, file_column_bloom_filter_bytes, file_column_list_elements, row_group_column_bytes,
        row_group_null_counts_for_file_column,
    },
    source::{
        ExcludedRows, GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY,
        GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY, GraphSimpleDirectedEdgeTopology,
        LocalParquetFile as NativeLocalParquetFile, PartitionColumnDisposition as NativePartitionColumnDisposition,
        SourceColumnRef as NativeSourceColumnRef,
    },
};
#[cfg(feature = "cugraph")]
use query_planning::{
    plan::GraphAlgorithmSpec, plan::GraphResidencyDescriptor,
    plan::graph_residency_descriptor_for_local_parquet_source, source::LocalParquetSource as NativeLocalParquetSource,
};
use serde_json::Value;

#[cfg(feature = "cugraph")]
use super::footers::FooterScope;
use super::{
    footers::{object_parquet_footer, planned_local_identity},
    literal::{NativeLiteralContext, native_literal_value},
    pruning::{
        coalesced_local_parquet_scan_files, local_object_path_to_filesystem, metadata_row_group_selections,
        scan_predicate_is_dynamic_filter_hint, validate_pruning_only_parquet_predicate,
    },
    reverse_scan::reads_rows_in_reverse,
};
use crate::{capability::CapabilityReason, native_exec::ImmutableFile};

mod columns;
mod diagnostics;
mod freshness;
mod s3_parquet;

pub(super) use columns::{
    NativeParquetColumnRequirements, native_physical_file_schema, native_source_output_schema,
    parquet_source_has_row_level_predicate, required_parquet_column_requirements_for_scan_columns,
};
pub(super) use diagnostics::{SourceRead, local_parquet_source_diagnostics, source_diagnostics_for_normalized_plan};
pub(crate) use freshness::{PlannedHostParquetFiles, source_files_are_unchanged};
pub(crate) use s3_parquet::{ParquetReadStrategyConfig, S3_STORAGE_PROFILE_ID, ambient_s3_endpoint};
use s3_parquet::{ParquetSourceMetadata, resolve_parquet_source_with_metadata};

/// Checks that the native source can read the scan and returns its native
/// files, so lowering builds per-file facts such as excluded rows once.
/// `ordered` says whether the scan's parent reads its rows in the declared
/// order.
pub(super) fn validate_slice1_parquet_scan(
    file_scan: &FileScanConfig,
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
    source_schema: SchemaRef,
    column_requirements: &NativeParquetColumnRequirements,
    ordered: bool,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<Vec<NativeLocalParquetFile>, CapabilityReason> {
    if !native_parquet_object_store_scan_is_supported(file_scan) {
        return Err(CapabilityReason::NativeSourceNonLocalObjectStore);
    }
    validate_partition_columns(file_scan, &column_requirements.partition_column_indices)?;
    if file_scan.expr_adapter_factory.is_some() {
        return Err(CapabilityReason::NativeSourceExprAdapter);
    }
    if !native_parquet_file_reader_factory_is_supported(parquet_source) {
        return Err(CapabilityReason::NativeSourceParquetFileReaderFactory);
    }
    if !native_declared_output_ordering_scan_is_supported(file_scan, ordered) {
        return Err(CapabilityReason::NativeSourceOutputOrdering);
    }
    if reads_rows_in_reverse(parquet_source) || !native_preserve_order_scan_is_supported(file_scan, ordered) {
        return Err(CapabilityReason::NativeSourcePreserveOrder);
    }
    if parquet_source
        .filter()
        .is_some_and(|predicate| filter.is_none() && scan_predicate_is_dynamic_filter_hint(predicate.as_ref()))
    {
        validate_pruning_only_parquet_predicate(parquet_source, filter, &source_schema)?;
    }
    local_parquet_files(file_scan, parquet_source, filter, source_schema, column_requirements, source_reads)
}

/// DataFusion keeps file order when the scan declares an ordering or its
/// limit is order sensitive. A limit keeps the first rows of each run, which a
/// sequential read of several runs does not reproduce whatever the parent
/// reads; without a limit, file order matters only to a parent that reads it.
pub(super) fn native_preserve_order_scan_is_supported(file_scan: &FileScanConfig, ordered: bool) -> bool {
    !file_scan.preserves_file_order()
        || native_scan_read_order_matches_file_groups(file_scan)
        || !ordered && file_scan.limit.is_none()
}

/// A scan's declared ordering matters only to a parent that reads its rows in
/// that order.
pub(super) fn native_declared_output_ordering_scan_is_supported(file_scan: &FileScanConfig, ordered: bool) -> bool {
    !ordered || file_scan.output_ordering.is_empty() || native_scan_read_order_matches_file_groups(file_scan)
}

/// Whether the native reader reproduces the row order of the scan's file
/// groups.
///
/// Native lowering reads the scan as one sequential file list. One file group
/// is read in its own order. Groups that are byte ranges of a single file are
/// coalesced back into that file (`coalesced_local_parquet_scan_files`) and
/// read in row-group order, which is the file's order. Groups over several
/// files are parallel sorted runs that a sequential read does not merge.
fn native_scan_read_order_matches_file_groups(file_scan: &FileScanConfig) -> bool {
    if file_scan.file_groups.len() == 1 {
        return true;
    }
    let mut locations =
        file_scan.file_groups.iter().flat_map(|group| group.files()).map(|file| &file.object_meta.location);
    locations.next().is_some_and(|first| locations.all(|location| location == first))
}

pub(super) fn native_parquet_object_store_scan_is_supported(file_scan: &FileScanConfig) -> bool {
    let object_store_url = file_scan.object_store_url.as_str();
    object_store_url.starts_with("file://") || object_store_url.starts_with("s3://")
}

const STOCK_PARQUET_FILE_READER_FACTORY_DEBUG_PREFIXES: [&str; 2] =
    ["DefaultParquetFileReaderFactory { store: ", "CachedParquetFileReaderFactory { store: "];

pub(super) fn native_parquet_file_reader_factory_is_supported(parquet_source: &ParquetSource) -> bool {
    // DataFusion's normal local-file scans can carry its default or cached
    // object-store reader factory. Native local reads represent that contract
    // directly through filesystem paths; caller-provided factories remain
    // rejected because they may change bytes, metadata, caching, credentials,
    // or IO semantics in ways the native source IR cannot represent.
    //
    // `ParquetFileReaderFactory` in DataFusion 56 has no `Any` supertrait; the
    // concrete type is unreachable. The derived `Debug` of the two stock
    // factories opens with `Name { store: `. Requiring that full opening rejects
    // wrappers such as `DefaultParquetFileReaderFactoryProxy` and same-named
    // types with other fields. A caller type that reproduces both name and first
    // field is indistinguishable until the trait exposes a type identity.
    parquet_source.parquet_file_reader_factory().is_none_or(|factory| {
        let debug = format!("{factory:?}");
        STOCK_PARQUET_FILE_READER_FACTORY_DEBUG_PREFIXES.iter().any(|prefix| debug.starts_with(prefix))
    })
}

/// Derives a stable graph-residency descriptor directly from a DataFusion
/// local-Parquet scan.
///
/// This is narrower than native execution lowering. Graph cache identity is a
/// complete edge *rowset* contract. The scan's parallel file grouping and declared
/// output order do not affect it. Both matter to a host-visible native execution
/// plan, and native execution lowering therefore keeps rejecting such scans in
/// [`validate_slice1_parquet_scan`].
///
/// Pushed reader predicates and scan limits can change the effective rowset in
/// ways this direct adapter does not model. A scan with either one yields no
/// descriptor.
#[cfg(feature = "cugraph")]
pub(crate) fn graph_residency_descriptor_for_datafusion_local_parquet_scan(
    source_exec: &DataSourceExec,
    graph_spec: &GraphAlgorithmSpec,
    source_reads: &ParquetReadStrategyConfig,
) -> Option<GraphResidencyDescriptor> {
    let source = graph_local_parquet_source_for_datafusion_local_parquet_scan(source_exec, source_reads)?;
    graph_residency_descriptor_for_local_parquet_source(&source, graph_spec).descriptor().cloned()
}

/// Builds the engine-owned source model for the exact DataFusion local-Parquet
/// rowset accepted by the direct graph path.
///
/// Callers can use this only to carry source-owned descriptive evidence into
/// an engine capability decision; filters, limits, and unsupported scan semantics
/// remain fail-closed in the shared bridge below.
#[cfg(feature = "cugraph")]
pub(crate) fn graph_local_parquet_source_for_datafusion_local_parquet_scan(
    source_exec: &DataSourceExec,
    source_reads: &ParquetReadStrategyConfig,
) -> Option<NativeLocalParquetSource> {
    let _footers = FooterScope::enter();
    let (file_scan, parquet_source) = source_exec.downcast_to_file_source::<ParquetSource>()?;
    graph_residency_local_parquet_scan_source(source_exec, file_scan, parquet_source, source_reads).ok()
}

/// Returns the exact row count for the same narrow local-Parquet rowset that
/// may form a graph-residency key.
///
/// The conversion rejects pushed predicates and scan limits. The total is
/// therefore footer-proven for the exact rows consumed by a graph build. Graph
/// admission can use it in its construction model when DataFusion's generic scan
/// statistics are inexact.
#[cfg(feature = "cugraph")]
pub(crate) fn exact_row_count_for_datafusion_local_parquet_scan(
    source_exec: &DataSourceExec,
    source_reads: &ParquetReadStrategyConfig,
) -> Option<u64> {
    let source = graph_local_parquet_source_for_datafusion_local_parquet_scan(source_exec, source_reads)?;
    source.exact_selected_row_count()
}

/// Returns the footer-proven graph vertex upper bound for the same exact
/// local-Parquet rowset accepted by the graph-residency bridge.
///
/// This shares the rowset checks with
/// [`exact_row_count_for_datafusion_local_parquet_scan`]. A detached fixture
/// manifest or a query/session setting must not price a different scan.
#[cfg(feature = "cugraph")]
pub(crate) fn graph_vertex_upper_bound_for_datafusion_local_parquet_scan(
    source_exec: &DataSourceExec,
    source_reads: &ParquetReadStrategyConfig,
) -> Option<u64> {
    let source = graph_local_parquet_source_for_datafusion_local_parquet_scan(source_exec, source_reads)?;
    source.graph_vertex_upper_bound()
}

/// Returns whether an exact DataFusion local-Parquet edge rowset proves that
/// Python-compatible null filtering and directed-pair deduplication are
/// semantic no-ops for these endpoint columns.
///
/// The engine-owned source contract rejects projections that stop denoting the
/// complete physical file rowset and refuses multi-file inputs because a
/// per-file certificate cannot establish cross-file uniqueness.
#[cfg(feature = "cugraph")]
pub(crate) fn datafusion_local_parquet_scan_has_simple_directed_edge_topology(
    source_exec: &DataSourceExec,
    source_column: &str,
    destination_column: &str,
    source_reads: &ParquetReadStrategyConfig,
) -> bool {
    graph_local_parquet_source_for_datafusion_local_parquet_scan(source_exec, source_reads)
        .is_some_and(|source| source.has_simple_directed_edge_topology(source_column, destination_column))
}

#[cfg(feature = "cugraph")]
fn graph_residency_local_parquet_scan_source(
    source_exec: &DataSourceExec,
    file_scan: &FileScanConfig,
    parquet_source: &ParquetSource,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLocalParquetSource, CapabilityReason> {
    // Cache identity must describe the exact graph rowset. The general native
    // lowerer can model these features for execution, but this source-only
    // bridge leaves them unkeyable until it also fingerprints their complete
    // semantics.
    if file_scan.limit.is_some() || parquet_source.filter().is_some() {
        return Err(CapabilityReason::NativeSourcePushedDownParquetPredicate);
    }
    if !native_parquet_object_store_scan_is_supported(file_scan) {
        return Err(CapabilityReason::NativeSourceNonLocalObjectStore);
    }
    if file_scan.expr_adapter_factory.is_some() {
        return Err(CapabilityReason::NativeSourceExprAdapter);
    }
    if !native_parquet_file_reader_factory_is_supported(parquet_source) {
        return Err(CapabilityReason::NativeSourceParquetFileReaderFactory);
    }

    let required_scan_output_indices = (0..source_exec.schema().fields().len()).collect::<Vec<_>>();
    let requirements = required_parquet_column_requirements_for_scan_columns(
        file_scan,
        parquet_source,
        None,
        &required_scan_output_indices,
    )?;
    validate_partition_columns(file_scan, &requirements.partition_column_indices)?;
    let source_schema = native_source_output_schema(file_scan, &requirements)?;
    let files =
        local_parquet_files(file_scan, parquet_source, None, Arc::clone(&source_schema), &requirements, source_reads)?;

    if files.iter().any(|file| file.excluded_rows.is_some()) {
        return Err(CapabilityReason::NativeSourceRowSelection);
    }
    Ok(NativeLocalParquetSource::from_files(files, source_schema, requirements.read_columns)
        .with_column_roles(requirements.projected_output_columns, requirements.pure_filter_columns)
        .with_column_source_refs(
            requirements.read_column_file_indices,
            requirements.projected_output_column_source_refs,
            requirements.pure_filter_column_source_refs,
        )
        .with_file_column_count(requirements.file_column_count)
        .with_partition_columns(requirements.partition_columns)
        .with_missing_columns(requirements.missing_columns))
}

/// Converts DataFusion `PartitionedFile` entries into native local Parquet files.
///
/// The bridge carries over stable file identity, filesystem paths, selected row
/// groups, and required partition values while rejecting scan metadata that the
/// native source contract cannot represent.
pub(super) fn local_parquet_files(
    file_scan: &FileScanConfig,
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
    source_schema: SchemaRef,
    column_requirements: &NativeParquetColumnRequirements,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<Vec<NativeLocalParquetFile>, CapabilityReason> {
    let files = file_scan.file_groups.iter().flat_map(|group| group.files()).collect::<Vec<_>>();
    if local_parquet_scan_is_empty(file_scan) {
        return Err(CapabilityReason::NativeSourceEmpty);
    }
    let scan_files = coalesced_local_parquet_scan_files(&file_scan.object_store_url, &files)?;
    let metadata_row_group_selections =
        metadata_row_group_selections(&scan_files, file_scan, parquet_source, filter, &source_schema);
    let mut native_files = Vec::with_capacity(scan_files.len());
    for (file_index, scan_file) in scan_files.iter().enumerate() {
        let file = scan_file.file;
        let mut native_file = native_parquet_file_for_scan(file_scan, file, source_reads)?;
        if file.extensions.get::<ImmutableFile>().is_some() {
            native_file = native_file.with_immutable_content();
        }
        if !column_requirements.partition_column_indices.is_empty() {
            native_file = native_file
                .with_partition_values(native_partition_values(file, &column_requirements.partition_column_indices)?);
        }
        native_file.row_groups = scan_file
            .selected_groups(metadata_row_group_selections.as_ref().and_then(|selections| selections.get(file_index)));
        native_file = attach_row_group_byte_metadata(
            native_file,
            &file_scan.object_store_url,
            &file.object_meta,
            &source_schema,
            column_requirements,
        );
        if !scan_file.selections.is_empty() {
            native_file = with_excluded_rows(native_file, &scan_file.selections, column_requirements)?;
        }
        if let Some(excluded) = file.extensions.get::<ExcludedRows>() {
            // The two would need merging; a table format that attaches a
            // bitmap only skips or scans whole groups in its access plan.
            if !scan_file.selections.is_empty() {
                return Err(CapabilityReason::NativeSourceRowSelection);
            }
            native_file = with_file_excluded_rows(native_file, excluded, column_requirements)?;
        }
        native_files.push(native_file);
    }
    Ok(native_files)
}

/// States the rows that partial row-group selections skip as file-relative
/// positions. A source that decodes no column never sees the skipped rows,
/// so it takes each partial group's selected row count in their place.
fn with_excluded_rows(
    mut native_file: NativeLocalParquetFile,
    selections: &BTreeMap<usize, &RowSelection>,
    column_requirements: &NativeParquetColumnRequirements,
) -> Result<NativeLocalParquetFile, CapabilityReason> {
    let invalid = || CapabilityReason::NativeSourceRowSelection;
    let selected = native_file.row_groups.clone().ok_or_else(invalid)?;
    let rows = native_file.row_group_rows.as_mut().ok_or_else(invalid)?;
    let mut starts = Vec::with_capacity(rows.len());
    let mut file_rows = 0_u64;
    for count in rows.iter() {
        starts.push(file_rows);
        file_rows = file_rows.checked_add(*count).ok_or_else(invalid)?;
    }
    let mut excluded = Vec::new();
    for group in selected {
        let Some(selection) = selections.get(&group) else {
            continue;
        };
        if column_requirements.read_columns.is_empty() {
            *rows.get_mut(group).ok_or_else(invalid)? = selection.row_count() as u64;
            continue;
        }
        let mut position = *starts.get(group).ok_or_else(invalid)?;
        for run in selection.iter() {
            let end = position.checked_add(run.row_count as u64).ok_or_else(invalid)?;
            if run.skip {
                excluded.push(position..end);
            }
            position = end;
        }
    }
    if !excluded.is_empty() {
        native_file = native_file.with_excluded_rows(ExcludedRows::from_ranges(excluded).ok_or_else(invalid)?);
    }
    Ok(native_file)
}

/// Adds the excluded rows a table format attached to the file. A source that
/// decodes no column takes each selected group's remaining row count instead,
/// read from the bitmap without decoding.
fn with_file_excluded_rows(
    mut native_file: NativeLocalParquetFile,
    excluded: &ExcludedRows,
    column_requirements: &NativeParquetColumnRequirements,
) -> Result<NativeLocalParquetFile, CapabilityReason> {
    let invalid = || CapabilityReason::NativeSourceRowSelection;
    // Execution maps positions through the decoded groups, so they are named.
    let rows = native_file.row_group_rows.as_mut().ok_or_else(invalid)?;
    let mut start = 0_u64;
    let mut starts = Vec::with_capacity(rows.len());
    for count in rows.iter() {
        starts.push(start);
        start = start.checked_add(*count).ok_or_else(invalid)?;
    }
    if excluded.bitmap().max().is_some_and(|max| max >= start) {
        return Err(invalid());
    }
    let group_count = rows.len();
    let selected = native_file.row_groups.get_or_insert_with(|| (0..group_count).collect()).clone();
    if column_requirements.read_columns.is_empty() {
        let rows = native_file.row_group_rows.as_mut().ok_or_else(invalid)?;
        for group in selected {
            let (Some(&start), Some(count)) = (starts.get(group), rows.get_mut(group)) else {
                return Err(invalid());
            };
            *count -= excluded.count_within(start..start + *count);
        }
        return Ok(native_file);
    }
    Ok(native_file.with_excluded_rows(excluded.clone()))
}

pub(super) fn local_parquet_scan_is_empty(file_scan: &FileScanConfig) -> bool {
    file_scan.file_groups.iter().all(|group| group.files().is_empty())
}

pub(super) fn native_parquet_file_for_scan(
    file_scan: &FileScanConfig,
    file: &PartitionedFile,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<NativeLocalParquetFile, CapabilityReason> {
    if file_scan.object_store_url.as_str().starts_with("file://") {
        let path = local_object_path_to_filesystem(file.object_meta.location.as_ref());
        // Execution reads the file as it is now, not as the scan listed it. A
        // file that is gone keeps the path as its identity, and its read fails.
        let identity = planned_local_identity(&path);
        let native_file = NativeLocalParquetFile::new(path).with_file_size_bytes(file.object_meta.size);
        return Ok(match identity {
            Ok(identity) => native_file.with_stable_id(identity),
            Err(_missing) => native_file,
        });
    }

    if !file_scan.object_store_url.as_str().starts_with("s3://") {
        return Err(CapabilityReason::NativeSourceNonLocalObjectStore);
    }

    let uri = object_store_file_uri(file_scan, file)?;
    let metadata = ParquetSourceMetadata {
        size_bytes: Some(file.object_meta.size),
        content_identity: file.object_meta.e_tag.as_ref().or(file.object_meta.version.as_ref()).cloned(),
    };
    let resolved = resolve_parquet_source_with_metadata(uri.as_str(), source_reads, &metadata)
        .map_err(|_error| CapabilityReason::NativeSourceNonLocalObjectStore)?;
    NativeLocalParquetFile::from_resolved_parquet_source(resolved)
        .map(|native_file| native_file.with_file_size_bytes(file.object_meta.size))
        .map_err(|_error| CapabilityReason::NativeSourceNonLocalObjectStore)
}

fn object_store_file_uri(file_scan: &FileScanConfig, file: &PartitionedFile) -> Result<String, CapabilityReason> {
    let location = file.object_meta.location.as_ref();
    if location.starts_with("s3://") {
        return Ok(location.to_string());
    }
    if location.contains("://") {
        return Err(CapabilityReason::NativeSourceNonLocalObjectStore);
    }
    let base = file_scan.object_store_url.as_str().trim_end_matches('/');
    let key = location.trim_start_matches('/');
    Ok(format!("{base}/{key}"))
}

/// Attaches the row-group byte, row, null-count, and graph metadata of
/// `object`'s footer. An object without a footer keeps none of it.
pub(super) fn attach_row_group_byte_metadata(
    mut native_file: NativeLocalParquetFile,
    object_store_url: &ObjectStoreUrl,
    object: &ObjectMeta,
    source_schema: &Schema,
    column_requirements: &NativeParquetColumnRequirements,
) -> NativeLocalParquetFile {
    let Ok(footer) = object_parquet_footer(object_store_url, object) else {
        return native_file;
    };
    let metadata = footer.as_ref();
    let read_column_indexes = column_requirements.read_column_file_indices.iter().copied().collect::<BTreeSet<_>>();
    let projected_column_indexes = column_requirements
        .projected_output_column_source_refs
        .iter()
        .filter_map(file_source_ref_index)
        .collect::<BTreeSet<_>>();
    let pure_filter_column_indexes = column_requirements
        .pure_filter_column_source_refs
        .iter()
        .filter_map(file_source_ref_index)
        .filter(|index| !projected_column_indexes.contains(index))
        .collect::<BTreeSet<_>>();

    if let Some(row_group_bytes) = metadata
        .row_groups()
        .iter()
        .map(|row_group| row_group_column_bytes(row_group, &read_column_indexes, ColumnByteKind::Compressed))
        .collect::<Option<Vec<_>>>()
    {
        native_file = native_file.with_row_group_bytes(row_group_bytes);
    }
    let projected_compressed_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| row_group_column_bytes(row_group, &projected_column_indexes, ColumnByteKind::Compressed))
        .collect::<Option<Vec<_>>>();
    let projected_uncompressed_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| row_group_column_bytes(row_group, &projected_column_indexes, ColumnByteKind::Uncompressed))
        .collect::<Option<Vec<_>>>();
    if let (Some(compressed), Some(uncompressed)) = (projected_compressed_bytes, projected_uncompressed_bytes) {
        native_file = native_file.with_projected_row_group_bytes(compressed, uncompressed);
    }
    let pure_filter_compressed_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| row_group_column_bytes(row_group, &pure_filter_column_indexes, ColumnByteKind::Compressed))
        .collect::<Option<Vec<_>>>();
    let pure_filter_uncompressed_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| row_group_column_bytes(row_group, &pure_filter_column_indexes, ColumnByteKind::Uncompressed))
        .collect::<Option<Vec<_>>>();
    if let (Some(compressed), Some(uncompressed)) = (pure_filter_compressed_bytes, pure_filter_uncompressed_bytes) {
        native_file = native_file.with_pure_filter_row_group_bytes(compressed, uncompressed);
    }
    if let Some(decoded_bytes) = row_group_decoded_bytes_from_footer(
        metadata,
        source_schema,
        &column_requirements.read_columns,
        &column_requirements.read_column_file_indices,
    ) {
        native_file = native_file.with_row_group_decoded_bytes(decoded_bytes);
    }
    if let Some(row_group_rows) = metadata
        .row_groups()
        .iter()
        .map(|row_group| u64::try_from(row_group.num_rows()).ok())
        .collect::<Option<Vec<_>>>()
    {
        native_file = native_file.with_row_group_rows(row_group_rows);
    }
    native_file = native_file.with_parquet_schema_digest(parquet_schema_digest(metadata));
    if let Some(vertex_upper_bound) = graph_vertex_upper_bound_from_footer(metadata) {
        native_file = native_file.with_graph_vertex_upper_bound(vertex_upper_bound);
    }
    if let Some(topology) = graph_simple_directed_edge_topology_from_footer(metadata) {
        native_file = native_file.with_graph_simple_directed_edge_topology(topology);
    }
    for (column, file_index) in
        column_requirements.read_columns.iter().zip(&column_requirements.read_column_file_indices)
    {
        let Ok(field) = source_schema.field_with_name(column) else {
            continue;
        };
        if let Some(bytes) = file_column_bloom_filter_bytes(metadata, *file_index, field.data_type()) {
            native_file = native_file.with_bloom_filter_bytes(*file_index, bytes);
        }
        if let Some(elements) = file_column_list_elements(metadata, *file_index, field.data_type()) {
            native_file = native_file.with_list_elements(*file_index, elements);
        }
    }
    for column_index in read_column_indexes {
        let Some(null_counts) = row_group_null_counts_for_file_column(metadata, column_index) else {
            continue;
        };
        native_file = native_file.with_row_group_null_counts(column_index, null_counts);
    }

    native_file
}

/// Reads exactly one parseable graph-vertex upper bound from the Parquet
/// footer. Duplicate, empty, or malformed metadata yields no bound; the function
/// never picks between conflicting producer values.
fn graph_vertex_upper_bound_from_footer(metadata: &ParquetMetaData) -> Option<u64> {
    graph_vertex_upper_bound_from_key_value_metadata(metadata.file_metadata().key_value_metadata()?)
}

fn graph_vertex_upper_bound_from_key_value_metadata(metadata: &[KeyValue]) -> Option<u64> {
    let mut entries = metadata.iter().filter(|entry| entry.key == GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY);
    let value = entries.next()?.value.as_deref()?.parse::<u64>().ok()?;
    entries.next().is_none().then_some(value)
}

/// Reads exactly one valid simple-directed topology certificate from a Parquet
/// footer. A malformed, duplicate, or overbroad entry remains unavailable;
/// callers then retain the normal Python-compatible edge-normalize path.
///
/// The payload carries only physical column indices. The native source contract
/// compares the declared physical column roles to the resolved scan bindings.
/// An alias therefore cannot claim a proof for another column.
fn graph_simple_directed_edge_topology_from_footer(
    metadata: &ParquetMetaData,
) -> Option<GraphSimpleDirectedEdgeTopology> {
    graph_simple_directed_edge_topology_from_key_value_metadata(metadata.file_metadata().key_value_metadata()?)
}

fn graph_simple_directed_edge_topology_from_key_value_metadata(
    metadata: &[KeyValue],
) -> Option<GraphSimpleDirectedEdgeTopology> {
    let mut entries =
        metadata.iter().filter(|entry| entry.key == GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY);
    let value = entries.next()?.value.as_deref()?;
    if entries.next().is_some() {
        return None;
    }
    let Value::Object(footer) = serde_json::from_str(value).ok()? else {
        return None;
    };
    if footer.len() != 2 {
        return None;
    }
    let source_column_index = footer.get("source_column_index")?.as_u64()?.try_into().ok()?;
    let destination_column_index = footer.get("destination_column_index")?.as_u64()?.try_into().ok()?;
    GraphSimpleDirectedEdgeTopology::new(source_column_index, destination_column_index)
}

fn file_source_ref_index(source_ref: &NativeSourceColumnRef) -> Option<usize> {
    match source_ref {
        NativeSourceColumnRef::File(index) => Some(*index),
        NativeSourceColumnRef::Partition(_) | NativeSourceColumnRef::MissingNull(_) => None,
    }
}

fn validate_partition_columns(
    file_scan: &FileScanConfig,
    required_partition_indices: &[usize],
) -> Result<(), CapabilityReason> {
    let files = file_scan.file_groups.iter().flat_map(|group| group.files()).collect::<Vec<_>>();
    if required_partition_indices.is_empty() {
        return Ok(());
    }

    let partition_column_count = file_scan.table_partition_cols().len();
    if required_partition_indices.iter().any(|index| *index >= partition_column_count) {
        return Err(CapabilityReason::NativeSourcePartitionValues);
    }
    for file in &files {
        if required_partition_indices.iter().any(|index| file.partition_values.get(*index).is_none()) {
            return Err(CapabilityReason::NativeSourcePartitionValues);
        }
        native_partition_values(file, required_partition_indices)?;
    }
    Ok(())
}

fn partition_column_disposition(
    file_scan: &FileScanConfig,
    files: &[&PartitionedFile],
    required_partition_indices: &[usize],
) -> NativePartitionColumnDisposition {
    if required_partition_indices.is_empty() {
        return NativePartitionColumnDisposition::Absent;
    }
    let partition_column_count = file_scan.table_partition_cols().len();
    if required_partition_indices.iter().all(|index| *index < partition_column_count)
        && files.iter().all(|file| native_partition_values(file, required_partition_indices).is_ok())
    {
        NativePartitionColumnDisposition::Represented
    } else {
        NativePartitionColumnDisposition::Rejected
    }
}

fn native_partition_values(
    file: &PartitionedFile,
    required_partition_indices: &[usize],
) -> Result<Vec<NativeLiteralValue>, CapabilityReason> {
    required_partition_indices
        .iter()
        .map(|index| {
            file.partition_values
                .get(*index)
                .ok_or(CapabilityReason::NativeSourcePartitionValues)
                .and_then(|value| native_literal_value(value, NativeLiteralContext::SourceValue))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use parquet::file::metadata::KeyValue;

    use super::{
        GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY, GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY,
        GraphSimpleDirectedEdgeTopology, graph_simple_directed_edge_topology_from_key_value_metadata,
        graph_vertex_upper_bound_from_key_value_metadata,
    };

    #[test]
    fn graph_vertex_footer_metadata_accepts_one_valid_value_and_fails_closed_otherwise() {
        let entry = |value: Option<&str>| {
            KeyValue::new(GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY.to_string(), value.map(ToString::to_string))
        };

        assert_eq!(graph_vertex_upper_bound_from_key_value_metadata(&[entry(Some("4894081"))]), Some(4_894_081));
        assert_eq!(graph_vertex_upper_bound_from_key_value_metadata(&[entry(Some("bad"))]), None);
        assert_eq!(graph_vertex_upper_bound_from_key_value_metadata(&[entry(None)]), None);
        assert_eq!(
            graph_vertex_upper_bound_from_key_value_metadata(&[entry(Some("7")), entry(Some("8"))]),
            None,
            "duplicate footer entries must not let admission choose an arbitrary producer value"
        );
    }

    #[test]
    fn simple_directed_edge_topology_footer_requires_one_exact_schema() {
        let entry = |value: Option<&str>| {
            KeyValue::new(
                GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY.to_string(),
                value.map(ToString::to_string),
            )
        };

        assert_eq!(
            graph_simple_directed_edge_topology_from_key_value_metadata(&[entry(Some(
                r#"{"destination_column_index":2,"source_column_index":1}"#,
            ))]),
            GraphSimpleDirectedEdgeTopology::new(1, 2),
        );
        assert_eq!(graph_simple_directed_edge_topology_from_key_value_metadata(&[entry(Some("not-json"))]), None);
        assert_eq!(
            graph_simple_directed_edge_topology_from_key_value_metadata(&[entry(Some(
                r#"{"source_column_index":1,"destination_column_index":1}"#,
            ))]),
            None,
            "a topology certificate must name two distinct endpoint columns"
        );
        assert_eq!(
            graph_simple_directed_edge_topology_from_key_value_metadata(&[entry(Some(
                r#"{"source_column_index":1,"destination_column_index":2,"extra":true}"#,
            ))]),
            None,
            "unknown footer fields must not silently broaden a certificate"
        );
        assert_eq!(
            graph_simple_directed_edge_topology_from_key_value_metadata(&[
                entry(Some(r#"{"source_column_index":1,"destination_column_index":2}"#)),
                entry(Some(r#"{"source_column_index":1,"destination_column_index":2}"#)),
            ]),
            None,
            "duplicate footer entries must not let source lowering choose an arbitrary certificate"
        );
    }
}
