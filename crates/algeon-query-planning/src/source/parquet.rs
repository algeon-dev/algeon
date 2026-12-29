//! Native Parquet source contracts.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::PathBuf,
    sync::Arc,
};

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};

use super::{
    ExcludedRows,
    diagnostics::{
        LocalParquetDiagnosticColumns, PredicateDisposition, RejectedSourceFeature, SourceDiagnostics,
        ZeroColumnCountDisposition, files_have_proven_direct_device_read, redacted_debug_value,
    },
    location::{ParquetSourceLocation, object_store_reader_path, parquet_source_location_for_original},
    predicate::{
        reader_predicate_expr_is_supported, reader_predicate_references_decimal_column,
        reader_predicate_root_is_supported, reader_predicate_source_contract_shape_is_supported,
        rewrite_fixed_prefix_substring_reader_predicate,
    },
    read_policy::{CredentialMode, ParquetReadStrategy, ResolvedParquetSource},
};
use crate::{
    backend::AnalysisContext,
    expr::{BinaryOp, Expr, LiteralValue},
};

/// Read bytes per Bloom filter byte from which a lookup is worth its filters.
///
/// The [measurements](https://algeon.dev/design/native-lowering#scan-predicates)
/// with the file in the page cache, where reading columns is cheapest, put the
/// break-even between 24 and 28.
const MIN_READ_BYTES_PER_BLOOM_FILTER_BYTE: u64 = 32;

/// Bloom filter bits per row from which a key counts as mostly distinct.
///
/// Writers size a filter by its distinct values, at 6 bits or more for each
/// with a false-positive rate of 5% or lower.
const MIN_BLOOM_FILTER_BITS_PER_ROW: u64 = 4;

/// What a Bloom filter lookup loads and what it can save.
#[derive(Default)]
struct BloomFilterFootprint {
    read_bytes: u64,
    filter_bytes: u64,
    rows: u64,
}

/// Synthetic output column used for Parquet plans that only need a row count.
///
/// A zero-column count source reads no physical columns and produces row counts
/// from file or row-group metadata. It projects no normal source columns.
pub const ZERO_COLUMN_COUNT_COLUMN: &str = "__algeon_native_zero_column_row_count";

/// Parquet-footer key for a graph vertex upper bound tied to the complete edge
/// rowset in one file.
///
/// The producer must derive the value from the same edge artifact it writes.
/// Consumers only use it when the native source still represents the complete,
/// unfiltered file rowset; it is deliberately not a query/session override.
pub const GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY: &str = "algeon.graph.vertex_upper_bound";

/// Parquet-footer key for a complete, simple directed edge rowset.
///
/// Its JSON value declares the physical root-column indices for the source and
/// destination endpoints. The producer attests that both endpoints are
/// non-null and each ordered endpoint pair appears exactly once. Consumers use
/// it only for one complete, unfiltered file; a per-file proof cannot establish
/// uniqueness across a multi-file source.
pub const GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY: &str = "algeon.graph.simple_directed_edge_topology";

/// Footer-proven topology needed to skip Python-compatible edge normalization.
///
/// This is deliberately a narrow source contract. It does not cover graph
/// algorithms or their workspace. It proves only that filtering null endpoints
/// and deduplicating a directed edge list are semantic no-ops for these two
/// physical Parquet columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphSimpleDirectedEdgeTopology {
    /// Zero-based physical Parquet root-column index for the source endpoint.
    pub(crate) source_column_index: usize,
    /// Zero-based physical Parquet root-column index for the destination endpoint.
    pub(crate) destination_column_index: usize,
}

impl GraphSimpleDirectedEdgeTopology {
    /// Creates a simple-directed topology proof for two distinct endpoint columns.
    pub const fn new(source_column_index: usize, destination_column_index: usize) -> Option<Self> {
        if source_column_index == destination_column_index {
            return None;
        }
        Some(Self { source_column_index, destination_column_index })
    }
}

fn schema_column_indices(schema: &SchemaRef, columns: &[String]) -> Vec<usize> {
    columns.iter().filter_map(|column| schema.index_of(column).ok()).collect()
}

/// Partition column materialized from frontend file metadata.
///
/// Partition columns are synthetic source columns: they are not present in the
/// Parquet file schema, but they may be read, projected, or used by filters as
/// if they came from the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionColumn {
    /// Column name exposed to native expressions.
    pub name: String,
    /// Arrow type of the partition value.
    pub data_type: DataType,
    /// Whether the partition value may be null.
    pub nullable: bool,
}

impl PartitionColumn {
    /// Declares a synthetic partition column with its exposed Arrow type and nullability.
    pub fn new(name: impl Into<String>, data_type: DataType, nullable: bool) -> Self {
        Self { name: name.into(), data_type, nullable }
    }
}

/// Nullable logical column absent from the physical Parquet file schema.
///
/// Missing columns are explicit source facts. They are materialized as typed
/// null GPU columns after the file/chunk row count is known and before
/// source-local filters or projections run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingColumn {
    /// Column name exposed to native expressions.
    pub name: String,
    /// Arrow type of the typed null column.
    pub data_type: DataType,
    /// Whether the logical table column is nullable.
    pub nullable: bool,
}

impl MissingColumn {
    /// Declares a missing logical column; source validation checks whether
    /// typed-null materialization is permitted by its nullability.
    pub fn new(name: impl Into<String>, data_type: DataType, nullable: bool) -> Self {
        Self { name: name.into(), data_type, nullable }
    }
}

/// cuDF reader-side decimal storage type proven from Parquet metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParquetReaderDecimalTypeId {
    /// 32-bit fixed-point decimal.
    Decimal32,
    /// 64-bit fixed-point decimal.
    Decimal64,
    /// 128-bit fixed-point decimal.
    Decimal128,
}

impl ParquetReaderDecimalTypeId {
    /// Stable label for the decimal storage width in reader diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decimal32 => "decimal32",
            Self::Decimal64 => "decimal64",
            Self::Decimal128 => "decimal128",
        }
    }
}

/// Per-file Parquet decimal reader type for one decoded read column.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParquetReaderDecimalType {
    /// Column name as it appears in the source read projection.
    pub column_name: String,
    /// cuDF storage width used by the Parquet reader.
    pub type_id: ParquetReaderDecimalTypeId,
    /// cuDF fixed-point scale. Parquet/Arrow scale 2 is represented as -2.
    pub cudf_scale: i32,
}

impl ParquetReaderDecimalType {
    /// Declares the reader storage width and cuDF scale for one decoded column.
    pub fn new(column_name: impl Into<String>, type_id: ParquetReaderDecimalTypeId, cudf_scale: i32) -> Self {
        Self { column_name: column_name.into(), type_id, cudf_scale }
    }
}

/// Reference to the source location for a logical column.
///
/// File columns are indexed against the Parquet file schema. Partition columns
/// are indexed against `LocalParquetSource::partition_columns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceColumnRef {
    /// Physical column in the Parquet file schema.
    File(usize),
    /// Synthetic column from partition metadata.
    Partition(usize),
    /// Nullable logical column missing from the physical file schema.
    MissingNull(usize),
}

/// Frontend-neutral local Parquet scan contract.
///
/// Carries files, emitted schema, column roles, reader predicate, and IO
/// diagnostics for native source execution.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalParquetSource {
    /// Local Parquet files to scan, including per-file metadata and pruning.
    pub files: Vec<LocalParquetFile>,
    /// Schema of the emitted source output. Read file columns come first, then partition columns.
    pub schema: SchemaRef,
    /// Optional schema exposed to the query plan when execution transforms the
    /// physical read frame before yielding source output.
    pub output_schema_override: Option<SchemaRef>,
    /// Physical Parquet columns that the engine must read.
    ///
    /// These columns are emitted by the source. They include projected file
    /// columns and file columns needed only by source-adjacent filters.
    /// Partition columns are excluded because partition values come from file
    /// metadata and are emitted after `read_columns`.
    pub read_columns: Vec<String>,
    /// File column indices for `read_columns`: a root column of the Parquet
    /// file schema, or a field of a struct column, as
    /// [`struct_field_columns`](crate::parquet_stats::struct_field_columns)
    /// numbers them.
    pub read_column_file_indices: Vec<usize>,
    /// Number of root columns in the source Parquet file schema. `None` when
    /// the frontend did not state it, which also states that no read column is
    /// a struct field.
    pub(crate) file_column_count: Option<usize>,
    /// Source columns expected to survive source-adjacent filters/projections.
    pub projected_output_columns: Vec<String>,
    /// Source references for `projected_output_columns`.
    pub projected_output_column_source_refs: Vec<SourceColumnRef>,
    /// Columns emitted only so source-adjacent native filters can evaluate.
    ///
    /// These should be removed by a later native projection when they are not
    /// needed downstream.
    pub pure_filter_columns: Vec<String>,
    /// Source references for `pure_filter_columns`.
    pub pure_filter_column_source_refs: Vec<SourceColumnRef>,
    /// Synthetic source columns populated from file partition values.
    pub partition_columns: Vec<PartitionColumn>,
    /// Nullable logical source columns materialized as typed null columns.
    pub missing_columns: Vec<MissingColumn>,
    /// Source-level scan limit applied before source-adjacent native filters.
    pub scan_limit: Option<usize>,
    /// Reader-level Parquet predicate applied by the cuDF reader before source-local native filters.
    ///
    /// This predicate is expressed over `read_columns`; every referenced column
    /// must resolve to a physical file column that is present in the read
    /// projection. Partition and missing-null columns are not reader-visible.
    pub reader_predicate: Option<Expr>,
    /// Trusted source cardinality upper bound after source-level scan limit and
    /// reader predicate have been applied.
    pub max_rows: Option<usize>,
    /// Source-owner unique keys expressed in emitted physical column names.
    pub unique_key_columns: Vec<BTreeSet<String>>,
    /// Source capability and rejection details captured during lowering.
    pub diagnostics: SourceDiagnostics,
    /// Read one physical row-presence column, then emit row-count weights.
    pub(crate) count_star_probe: bool,
}

impl LocalParquetSource {
    /// Builds a source from fully described local Parquet files.
    ///
    /// `schema` must describe the source node's emitted schema. By default,
    /// every read file column is also marked as projected output metadata and no
    /// partition columns or pure filter columns are represented.
    pub fn from_files(files: Vec<LocalParquetFile>, schema: SchemaRef, read_columns: Vec<String>) -> Self {
        let read_column_file_indices = schema_column_indices(&schema, &read_columns);
        let projected_output_columns = read_columns.clone();
        let projected_output_column_source_refs =
            read_column_file_indices.iter().copied().map(SourceColumnRef::File).collect::<Vec<_>>();
        let pure_filter_columns = Vec::new();
        let pure_filter_column_source_refs = Vec::new();
        let partition_columns = Vec::new();
        let missing_columns = Vec::new();
        let diagnostics = SourceDiagnostics::for_local_parquet_files(
            &files,
            LocalParquetDiagnosticColumns {
                read_columns: &read_columns,
                read_column_file_indices: &read_column_file_indices,
                projected_output_columns: &projected_output_columns,
                projected_output_column_source_refs: &projected_output_column_source_refs,
                pure_filter_columns: &pure_filter_columns,
                pure_filter_column_source_refs: &pure_filter_column_source_refs,
                partition_columns: &partition_columns,
                missing_columns: &missing_columns,
                scan_limit: None,
            },
        );
        Self {
            files,
            schema,
            output_schema_override: None,
            read_columns,
            read_column_file_indices,
            file_column_count: None,
            projected_output_columns,
            projected_output_column_source_refs,
            pure_filter_columns,
            pure_filter_column_source_refs,
            partition_columns,
            missing_columns,
            scan_limit: None,
            reader_predicate: None,
            max_rows: None,
            unique_key_columns: Vec::new(),
            diagnostics,
            count_star_probe: false,
        }
    }

    /// Declares a single-file source with the supplied output schema and read columns.
    pub fn new(path: impl Into<PathBuf>, schema: SchemaRef, read_columns: Vec<String>) -> Self {
        Self::from_files(vec![LocalParquetFile::new(path)], schema, read_columns)
    }

    /// Attaches sets of columns proven unique by the caller. No data scan is
    /// performed to verify these claims.
    pub fn with_unique_key_columns(mut self, unique_key_columns: Vec<BTreeSet<String>>) -> Self {
        self.unique_key_columns = unique_key_columns;
        self
    }

    /// Builds the metadata-only representation for count-only Parquet scans.
    ///
    /// Zero-column count sources read no physical or partition columns. They use
    /// `ZERO_COLUMN_COUNT_COLUMN` as the synthetic output field and mark the
    /// diagnostics as represented. The caller must have proven that the shape is
    /// safe to answer from file or row-group metadata.
    pub fn zero_column_count(mut files: Vec<LocalParquetFile>) -> Self {
        for file in &mut files {
            file.partition_values.clear();
        }
        let schema = Arc::new(Schema::new(vec![Field::new(ZERO_COLUMN_COUNT_COLUMN, DataType::Int64, false)]));
        let mut source = Self::from_files(files, schema, Vec::new());
        source.mark_zero_column_count_represented();
        source
    }

    /// Builds a COUNT(*) fallback source that reads a physical row-presence
    /// column but emits one Int64 row-count weight per read unit.
    pub fn count_star_probe(files: Vec<LocalParquetFile>, read_schema: SchemaRef, read_columns: Vec<String>) -> Self {
        let output_schema = Arc::new(Schema::new(vec![Field::new(ZERO_COLUMN_COUNT_COLUMN, DataType::Int64, false)]));
        let mut source = Self::from_files(files, read_schema, read_columns);
        source.output_schema_override = Some(output_schema);
        source.count_star_probe = true;
        source
    }

    /// Sets projected and filter-only logical column roles.
    ///
    /// This does not change `schema`; it only records which emitted source
    /// columns are expected to survive source-adjacent filtering/projection and
    /// which emitted columns are only filter inputs.
    ///
    /// Source references are inferred from `read_columns` and
    /// `partition_columns`.
    pub fn with_column_roles(
        mut self,
        projected_output_columns: Vec<String>,
        pure_filter_columns: Vec<String>,
    ) -> Self {
        let projected_output_column_source_refs = self.source_column_refs(&projected_output_columns);
        let pure_filter_column_source_refs = self.source_column_refs(&pure_filter_columns);
        self.projected_output_columns = projected_output_columns;
        self.projected_output_column_source_refs = projected_output_column_source_refs;
        self.pure_filter_columns = pure_filter_columns;
        self.pure_filter_column_source_refs = pure_filter_column_source_refs;
        if self.output_schema_override.is_none() {
            let mut seen = BTreeSet::new();
            let fields = self
                .projected_output_columns
                .iter()
                .chain(&self.pure_filter_columns)
                .filter(|column| seen.insert((*column).clone()))
                .map(|column| self.schema.field_with_name(column).cloned())
                .collect::<std::result::Result<Vec<_>, _>>();
            if let Ok(fields) = fields {
                self.output_schema_override = Some(Arc::new(Schema::new(fields)));
            }
        }
        self.refresh_diagnostics();
        self
    }

    /// Sets explicit source references for read, projected, and filter-only columns.
    ///
    /// Use this when frontend scan metadata already resolved logical columns to
    /// file-schema positions or synthetic partition columns.
    pub fn with_column_source_refs(
        mut self,
        read_column_file_indices: Vec<usize>,
        projected_output_column_source_refs: Vec<SourceColumnRef>,
        pure_filter_column_source_refs: Vec<SourceColumnRef>,
    ) -> Self {
        self.read_column_file_indices = read_column_file_indices;
        self.projected_output_column_source_refs = projected_output_column_source_refs;
        self.pure_filter_column_source_refs = pure_filter_column_source_refs;
        self.refresh_diagnostics();
        self
    }

    /// Sets explicit file-schema indices for column roles with no partition columns.
    pub fn with_column_file_indices(
        self,
        read_column_file_indices: Vec<usize>,
        projected_output_column_file_indices: Vec<usize>,
        pure_filter_column_file_indices: Vec<usize>,
    ) -> Self {
        self.with_column_source_refs(
            read_column_file_indices,
            projected_output_column_file_indices.into_iter().map(SourceColumnRef::File).collect(),
            pure_filter_column_file_indices.into_iter().map(SourceColumnRef::File).collect(),
        )
    }

    /// Sets the schema exposed to downstream query-plan nodes.
    ///
    /// This is used when the physical Parquet read schema contains file-local
    /// names, but the source output has already been mapped back to logical
    /// table names by explicit output-column refs. Non-count-probe callers must
    /// still include every output override field in `schema`, because execution
    /// schema coercion and source-contract lowering operate on that execution
    /// source schema.
    pub fn with_output_schema_override(mut self, output_schema: SchemaRef) -> Self {
        self.output_schema_override = Some(output_schema);
        self
    }

    /// Sets the number of root columns in the source Parquet file schema, which
    /// tells a struct field from a root column by its file index.
    pub fn with_file_column_count(mut self, file_column_count: usize) -> Self {
        self.file_column_count = Some(file_column_count);
        self
    }

    /// Replaces the partition columns, which are represented as synthetic source columns.
    pub fn with_partition_columns(mut self, partition_columns: Vec<PartitionColumn>) -> Self {
        self.partition_columns = partition_columns;
        self.refresh_diagnostics();
        self
    }

    /// Replaces the missing columns, which are represented as typed null source columns.
    pub fn with_missing_columns(mut self, missing_columns: Vec<MissingColumn>) -> Self {
        self.missing_columns = missing_columns;
        self.refresh_diagnostics();
        self
    }

    /// Sets a source-level scan limit, which keeps the first rows in file order.
    pub fn with_scan_limit(mut self, scan_limit: Option<usize>) -> Self {
        self.scan_limit = scan_limit;
        self.refresh_diagnostics();
        self
    }

    /// Sets a trusted source cardinality upper bound.
    pub fn with_max_rows(mut self, max_rows: Option<usize>) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Whether a rewrite may replace this source's selection with a wider one
    /// and re-apply each reader's own selection above the result. A scan limit
    /// keeps the first rows of whatever the selection admits, so a wider
    /// selection changes which rows a narrower reader sees, and a count-star
    /// probe emits row-count weights in place of rows.
    pub(crate) fn selection_can_widen(&self) -> bool {
        self.scan_limit.is_none() && !self.count_star_probe
    }

    /// Whether a predicate evaluated above this source may also skip rows or
    /// row groups in it. A scan limit keeps the first rows the source reads, so
    /// skipping some lets it keep rows that the predicate should never see.
    pub(crate) fn selection_can_narrow(&self) -> bool {
        self.scan_limit.is_none()
    }

    /// Replaces the reader predicate. `max_rows` is a bound proven from the
    /// previous predicate, so it is cleared; diagnostics are rebuilt.
    pub(crate) fn replace_reader_predicate(&mut self, predicate: Option<Expr>) {
        self.reader_predicate = predicate;
        self.max_rows = None;
        self.refresh_diagnostics();
    }

    /// Whether the cuDF reader evaluates the reader predicate instead of a
    /// native filter above the source.
    ///
    /// It has to when the source applies something after the predicate: a scan
    /// limit keeps the first rows the predicate admits, and a zero-column count
    /// or count-star probe source emits row-count weights, which carry no
    /// column a filter could read. It also does for an equality that can skip
    /// row groups by Bloom filter, when the source reads enough to be worth it.
    pub fn reader_predicate_runs_in_reader(&self) -> bool {
        self.reader_predicate.as_ref().is_some_and(|predicate| {
            self.scan_limit.is_some()
                || self.count_star_probe
                || self.is_zero_column_count_source()
                || self.is_bloom_filter_lookup(predicate)
        })
    }

    /// Whether the reader can skip row groups for `predicate` by Bloom filter:
    /// it is `column = literal`, and every file has Bloom filters of that
    /// column which a literal of its type can probe.
    ///
    /// Every file also has to be local. libcudf reads the filters one after
    /// another, so on S3 the round trips take as long as the column bytes the
    /// lookup avoids.
    ///
    /// The sizes in the footers also have to make a saving likely:
    ///
    /// - The source reads at least [`MIN_READ_BYTES_PER_BLOOM_FILTER_BYTE`]
    ///   times the bytes of those filters. A lookup loads the filters of every
    ///   selected row group, which takes longer than decoding a few narrow
    ///   columns.
    /// - The filters hold at least [`MIN_BLOOM_FILTER_BITS_PER_ROW`]. A smaller
    ///   filter was sized for a key that repeats within a row group, and such a
    ///   key tends to occur in every group.
    fn is_bloom_filter_lookup(&self, predicate: &Expr) -> bool {
        let Expr::Binary { left, op: BinaryOp::Eq, right, .. } = predicate else {
            return false;
        };
        let ((Expr::Column(column), Expr::Literal(literal)) | (Expr::Literal(literal), Expr::Column(column))) =
            (left.as_ref(), right.as_ref())
        else {
            return false;
        };
        let Some(SourceColumnRef::File(file_index)) = self.source_column_ref(column.name()) else {
            return false;
        };
        let literal_has_column_type =
            self.schema.field_with_name(column.name()).is_ok_and(|field| match (field.data_type(), literal) {
                (
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
                    LiteralValue::Utf8(_) | LiteralValue::LargeUtf8(_),
                ) => true,
                (data_type, literal) => *data_type == literal.data_type(),
            });
        literal_has_column_type
            && self.files.iter().all(|file| file.resolved_source.read_strategy() != ParquetReadStrategy::RemoteDirect)
            && self.selected_bloom_filter_footprint(file_index).is_some_and(|footprint| {
                footprint.filter_bytes > 0
                    && footprint.read_bytes / footprint.filter_bytes >= MIN_READ_BYTES_PER_BLOOM_FILTER_BYTE
                    && footprint.filter_bytes.saturating_mul(8) / MIN_BLOOM_FILTER_BITS_PER_ROW >= footprint.rows
            })
    }

    /// Footer sizes for a lookup in the Bloom filters of `file_index`, over the
    /// selected row groups of every file. `None` when a file lacks one of them.
    fn selected_bloom_filter_footprint(&self, file_index: usize) -> Option<BloomFilterFootprint> {
        let mut total = BloomFilterFootprint::default();
        for file in &self.files {
            let read_bytes = file.row_group_bytes.as_ref()?;
            let rows = file.row_group_rows.as_ref()?;
            let filter_bytes = file.bloom_filter_bytes.get(&file_index)?;
            for row_group in file.selected_or_all_row_groups(filter_bytes.len()) {
                total.read_bytes = total.read_bytes.checked_add(*read_bytes.get(row_group)?)?;
                total.filter_bytes = total.filter_bytes.checked_add(*filter_bytes.get(row_group)?)?;
                total.rows = total.rows.checked_add(*rows.get(row_group)?)?;
            }
        }
        Some(total)
    }

    /// Removes the reader predicate for a native filter directly above the
    /// source to evaluate, or returns `None` when the source has none or
    /// [`Self::reader_predicate_runs_in_reader`].
    ///
    /// Every column the predicate reads becomes an emitted filter-only column
    /// when the source did not already emit it. `max_rows` was proven from the
    /// predicate and is cleared. The predicate disposition becomes
    /// `PruningOnly`: the predicate selected the source's row groups at
    /// planning, and the filter evaluates its rows.
    pub(crate) fn take_reader_predicate_for_filter(&mut self) -> Option<Expr> {
        if self.reader_predicate_runs_in_reader() {
            return None;
        }
        let predicate = self.reader_predicate.take()?;
        if let Some(output_schema) = &self.output_schema_override {
            let missing = predicate
                .columns()
                .map(|column| column.name().to_string())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .filter(|column| output_schema.field_with_name(column).is_err())
                .filter_map(|column| Some((self.schema.field_with_name(&column).ok()?.clone(), column)))
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                let mut fields = output_schema.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
                for (field, column) in missing {
                    let source_ref = self.source_column_ref(&column);
                    self.pure_filter_columns.push(column);
                    self.pure_filter_column_source_refs.extend(source_ref);
                    fields.push(field);
                }
                self.output_schema_override = Some(Arc::new(Schema::new(fields)));
                self.diagnostics.pure_filter_column_count = self.pure_filter_columns.len();
            }
        }
        self.max_rows = None;
        self.diagnostics.predicate_disposition = PredicateDisposition::PruningOnly;
        Some(predicate)
    }

    /// The diagnostics the source reports after source predicate placement,
    /// which reports a reader predicate that a native filter evaluates as
    /// `PruningOnly` (see [`Self::reader_predicate_runs_in_reader`]).
    pub fn placed_diagnostics(&self) -> SourceDiagnostics {
        let mut diagnostics = self.diagnostics.clone();
        if self.reader_predicate.is_some() && !self.reader_predicate_runs_in_reader() {
            diagnostics.predicate_disposition = PredicateDisposition::PruningOnly;
        }
        diagnostics
    }

    /// Sets a reader-level Parquet predicate.
    ///
    /// Callers should only set predicates for expressions accepted by
    /// [`Self::reader_predicate_is_supported`]. Validation also checks this
    /// before execution.
    pub fn with_reader_predicate(mut self, predicate: Expr) -> Self {
        self.reader_predicate = Some(predicate);
        self.refresh_diagnostics();
        self
    }

    /// Returns true if `predicate` can be lowered to the cuDF Parquet reader AST
    /// using this source's read-column projection.
    pub fn reader_predicate_is_supported(&self, predicate: &Expr, ctx: AnalysisContext<'_>) -> bool {
        // The reader would drop rows before execution removes excluded rows
        // by their position in the decoded chunk.
        self.files.iter().all(|file| file.excluded_rows.is_none())
            // Reader predicates address the reader's root columns by position,
            // and the fields read from one struct share a root column.
            && !self.reads_struct_field()
            && reader_predicate_root_is_supported(predicate)
            && reader_predicate_expr_is_supported(self, predicate, ctx)
            && (!reader_predicate_references_decimal_column(self, predicate)
                || reader_predicate_source_contract_shape_is_supported(self, predicate))
    }

    fn reads_struct_field(&self) -> bool {
        self.file_column_count
            .is_some_and(|roots| self.read_column_file_indices.iter().any(|file_index| *file_index >= roots))
    }

    /// Returns a reader-level predicate expression accepted by the cuDF Parquet
    /// reader contract.
    ///
    /// Most accepted predicates are returned unchanged. Fixed ASCII prefix
    /// predicates of the form `SUBSTRING(column FROM 1 FOR n) IN (...)` are
    /// rewritten to equivalent lexicographic string ranges because the cuDF
    /// reader AST can express string comparisons but not string slicing.
    pub fn reader_predicate_supported_expression(&self, predicate: &Expr, ctx: AnalysisContext<'_>) -> Option<Expr> {
        if self.reader_predicate_is_supported(predicate, ctx) {
            return Some(predicate.clone());
        }
        let rewritten = rewrite_fixed_prefix_substring_reader_predicate(predicate)?;
        self.reader_predicate_is_supported(&rewritten, ctx).then_some(rewritten)
    }

    /// Returns true when the reader predicate needs per-source-chunk metadata
    /// to lower correctly.
    pub fn reader_predicate_requires_source_contract(&self, predicate: &Expr) -> bool {
        reader_predicate_references_decimal_column(self, predicate)
    }

    /// Recomputes source diagnostics from current files and column roles,
    /// preserving the predicate and metadata-only count dispositions. A source
    /// with a reader predicate reports `ReaderPushdown`; one without keeps the
    /// disposition its frontend or source predicate placement recorded, unless
    /// that was `ReaderPushdown`.
    pub fn refresh_diagnostics(&mut self) {
        let zero_column_count_represented = self.is_zero_column_count_source();
        let predicate_disposition = self.diagnostics.predicate_disposition;
        self.diagnostics = SourceDiagnostics::for_local_parquet_files(&self.files, self.diagnostic_columns());
        if self.reader_predicate.is_some() {
            self.diagnostics.predicate_disposition = PredicateDisposition::ReaderPushdown;
        } else if predicate_disposition != PredicateDisposition::ReaderPushdown {
            self.diagnostics.predicate_disposition = predicate_disposition;
        }
        if zero_column_count_represented {
            self.mark_zero_column_count_represented();
        }
    }

    /// Returns the schema this source exposes to the native plan graph.
    pub fn output_schema(&self) -> &SchemaRef {
        self.output_schema_override.as_ref().unwrap_or(&self.schema)
    }

    /// Returns true when this source is the metadata-only zero-column count form.
    pub fn is_zero_column_count_source(&self) -> bool {
        self.diagnostics.zero_column_count_disposition == ZeroColumnCountDisposition::Represented
    }

    /// Returns true when this source reads a carrier column only to emit count weights.
    pub fn is_count_star_probe_source(&self) -> bool {
        self.count_star_probe
    }

    fn mark_zero_column_count_represented(&mut self) {
        self.read_columns.clear();
        self.read_column_file_indices.clear();
        self.projected_output_columns.clear();
        self.projected_output_column_source_refs.clear();
        self.pure_filter_columns.clear();
        self.pure_filter_column_source_refs.clear();
        self.partition_columns.clear();
        self.missing_columns.clear();
        self.diagnostics = SourceDiagnostics::for_local_parquet_files(&self.files, self.diagnostic_columns());
        if self.reader_predicate.is_some() {
            self.diagnostics.predicate_disposition = PredicateDisposition::ReaderPushdown;
        }
        self.diagnostics.zero_column_count_disposition = ZeroColumnCountDisposition::Represented;
        self.diagnostics.rejected_features.retain(|feature| *feature != RejectedSourceFeature::ZeroColumnCount);
        self.diagnostics.direct_device_read =
            self.diagnostics.rejected_features.is_empty() && files_have_proven_direct_device_read(&self.files);
    }

    /// Number of file entries represented by the source.
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Number of physical columns selected for decoding.
    pub fn read_column_count(&self) -> usize {
        self.read_columns.len()
    }

    /// Number of source columns expected to remain after source-adjacent native
    /// filtering/projection.
    pub fn projected_output_column_count(&self) -> usize {
        self.projected_output_columns.len()
    }

    /// Number of emitted source columns used only by source filter evaluation.
    pub fn pure_filter_column_count(&self) -> usize {
        self.pure_filter_columns.len()
    }

    /// Total selected row groups across files, or zero when unknown.
    pub fn selected_row_group_count(&self) -> usize {
        self.files.iter().map(LocalParquetFile::selected_row_group_count).sum()
    }

    pub(crate) fn exact_selected_row_group_rows(&self) -> Option<Vec<u64>> {
        self.files.iter().try_fold(Vec::with_capacity(self.selected_row_group_count()), |mut selected_rows, file| {
            let row_group_rows = file.row_group_rows.as_ref()?;
            match file.row_groups.as_ref() {
                Some(row_groups) => {
                    for row_group in row_groups {
                        selected_rows.push(*row_group_rows.get(*row_group)?);
                    }
                },
                None => selected_rows.extend(row_group_rows.iter().copied()),
            }
            Some(selected_rows)
        })
    }

    /// Returns the exact number of rows represented by the selected Parquet
    /// row groups, when every selected group has footer-backed row metadata.
    ///
    /// This is deliberately narrower than the source's descriptive estimates:
    /// callers that need an exact graph-input cardinality cannot substitute
    /// file sizes, optimizer statistics, or an unselected row-group total.
    pub fn exact_selected_row_count(&self) -> Option<u64> {
        self.exact_selected_row_group_rows()?.into_iter().try_fold(0_u64, |total, rows| total.checked_add(rows))
    }

    /// Returns a footer-proven graph vertex upper bound when this source still
    /// denotes complete, unfiltered edge-file rowsets.
    ///
    /// A graph vertex count belongs to the exact source rowset that produced
    /// it. A scan limit, reader predicate, or selected row-group subset
    /// changes that rowset, so the method returns `None` and does not carry the
    /// file-level value across such a transformation. Multiple whole files are
    /// safe to sum: duplicate vertices only make the result more conservative.
    pub fn graph_vertex_upper_bound(&self) -> Option<u64> {
        if !self.has_complete_untransformed_graph_rowset() {
            return None;
        }

        self.files.iter().try_fold(0_u64, |total, file| total.checked_add(file.graph_vertex_upper_bound?))
    }

    /// Returns the footer-proven raw edge-row count when this source still
    /// denotes complete, unfiltered edge-file rowsets.
    ///
    /// Edge normalization retains this raw source frame while its normalized
    /// graph frame is live. The count therefore belongs to the source rowset. It
    /// does not transfer to a transformed graph operator or to a caller-provided
    /// estimate.
    pub(crate) fn graph_raw_edge_row_count(&self) -> Option<u64> {
        self.has_complete_untransformed_graph_rowset().then(|| self.exact_selected_row_count()).flatten()
    }

    /// Returns whether this source proves a simple directed edge relation for
    /// the two requested physical file columns.
    ///
    /// A file footer cannot prove that endpoint pairs are unique *across*
    /// several files, so this accepts a single complete local Parquet file.
    /// Column roles must resolve directly to physical file columns, which
    /// excludes aliases, partition columns, and materialized null columns from
    /// the proof.
    pub fn has_simple_directed_edge_topology(&self, source_column: &str, destination_column: &str) -> bool {
        if !self.has_complete_untransformed_graph_rowset() || self.files.len() != 1 {
            return false;
        }
        let (Some(SourceColumnRef::File(source_column_index)), Some(SourceColumnRef::File(destination_column_index))) =
            (self.source_column_ref(source_column), self.source_column_ref(destination_column))
        else {
            return false;
        };
        self.files[0].graph_simple_directed_edge_topology
            == GraphSimpleDirectedEdgeTopology::new(source_column_index, destination_column_index)
    }

    fn has_complete_untransformed_graph_rowset(&self) -> bool {
        self.scan_limit.is_none()
            && self.reader_predicate.is_none()
            && self.files.iter().all(|file| file.row_groups.is_none() && file.excluded_rows.is_none())
    }

    /// Whether diagnostics indicate that direct device read is supported.
    pub fn is_direct_device_read(&self) -> bool {
        self.diagnostics.direct_device_read
    }

    /// Number of synthetic partition columns in the source schema.
    pub fn partition_column_count(&self) -> usize {
        self.partition_columns.len()
    }

    /// Returns true when every file represented by this source proves a
    /// physical file column has no nulls in its selected row groups.
    pub(crate) fn selected_file_column_has_no_nulls(&self, file_column_index: usize) -> bool {
        !self.files.is_empty()
            && self.files.iter().all(|file| file.selected_row_groups_have_no_nulls(file_column_index))
    }

    fn source_column_refs(&self, columns: &[String]) -> Vec<SourceColumnRef> {
        columns.iter().filter_map(|column| self.source_column_ref(column)).collect()
    }

    fn diagnostic_columns(&self) -> LocalParquetDiagnosticColumns<'_> {
        LocalParquetDiagnosticColumns {
            read_columns: &self.read_columns,
            read_column_file_indices: &self.read_column_file_indices,
            projected_output_columns: &self.projected_output_columns,
            projected_output_column_source_refs: &self.projected_output_column_source_refs,
            pure_filter_columns: &self.pure_filter_columns,
            pure_filter_column_source_refs: &self.pure_filter_column_source_refs,
            partition_columns: &self.partition_columns,
            missing_columns: &self.missing_columns,
            scan_limit: self.scan_limit,
        }
    }

    /// Resolves a logical source column to a file, partition, or missing-null column reference.
    pub fn source_column_ref(&self, column: &str) -> Option<SourceColumnRef> {
        if let Some(index) = self.projected_output_columns.iter().position(|output_column| output_column == column) {
            return self.projected_output_column_source_refs.get(index).copied();
        }
        if let Some(index) = self.pure_filter_columns.iter().position(|filter_column| filter_column == column) {
            return self.pure_filter_column_source_refs.get(index).copied();
        }
        self.read_columns
            .iter()
            .position(|read_column| read_column == column)
            .map(|index| SourceColumnRef::File(self.read_column_file_indices[index]))
            .or_else(|| {
                self.partition_columns
                    .iter()
                    .position(|partition_column| partition_column.name == column)
                    .map(SourceColumnRef::Partition)
                    .or_else(|| {
                        self.missing_columns
                            .iter()
                            .position(|missing_column| missing_column.name == column)
                            .map(SourceColumnRef::MissingNull)
                    })
            })
    }
}

/// One local or object-store Parquet file plus optional row-group metadata.
///
/// Byte vectors are aligned with the selected row groups when `row_groups` is
/// present, otherwise with the frontend's represented row-group order. `None`
/// means the metadata is unavailable; it does not mean zero.
#[derive(Clone, PartialEq)]
pub struct LocalParquetFile {
    /// Explicit source location for the Parquet file.
    pub location: ParquetSourceLocation,
    /// Path-shaped reader string retained for existing diagnostics and cuDF
    /// reader APIs. Object-store URIs are represented as path-shaped strings
    /// but must be created through `object_store_uri`.
    pub path: PathBuf,
    /// Resolved reader strategy and decode contract for this file.
    pub resolved_source: ResolvedParquetSource,
    /// Stable identifier for diagnostics, pruning, and executor bookkeeping.
    ///
    /// Frontends should choose a value that remains stable across equivalent
    /// plans, commonly derived from path plus object metadata.
    pub stable_id: String,
    /// Known file size in bytes, when available from frontend metadata.
    pub file_size_bytes: Option<u64>,
    /// Selected Parquet row-group indices.
    ///
    /// `None` means no explicit row-group selection was represented. `Some`
    /// limits the scan to the listed row groups. `Some(vec![])` selects zero row
    /// groups, which marks a source proven empty.
    pub row_groups: Option<Vec<usize>>,
    /// Estimated or known byte sizes for selected row groups.
    pub row_group_bytes: Option<Vec<u64>>,
    /// Estimated or known compressed byte sizes for projected output file columns.
    pub projected_row_group_compressed_bytes: Option<Vec<u64>>,
    /// Estimated or known uncompressed byte sizes for projected output file columns.
    ///
    /// Bounded source chunk planning uses this as its primary chunk-size input
    /// when available. Columns used only by source-adjacent filters are tracked
    /// separately so they can contribute to read/decode cost without forcing
    /// retained output sizing.
    pub projected_row_group_uncompressed_bytes: Option<Vec<u64>>,
    /// Estimated or known compressed byte sizes for pure-filter file columns.
    pub pure_filter_row_group_compressed_bytes: Option<Vec<u64>>,
    /// Estimated or known uncompressed byte sizes for pure-filter file columns.
    pub pure_filter_row_group_uncompressed_bytes: Option<Vec<u64>>,
    /// Estimated decoded device bytes of the source's read columns, in physical
    /// Parquet row-group order. Chunk planning compares this estimate with the
    /// source-byte target; frontends derive it with
    /// [`row_group_decoded_bytes_from_footer`](crate::chunk::decoded::row_group_decoded_bytes_from_footer).
    pub row_group_decoded_bytes: Option<Vec<u64>>,
    /// Estimated or known row counts in physical Parquet row-group order.
    ///
    /// The vector covers every physical row group; `row_groups`, when present,
    /// contains the physical IDs selected for this source.
    pub row_group_rows: Option<Vec<u64>>,
    /// Footer-proven upper bound on distinct graph vertices in this complete
    /// edge file, when the fixture/data producer attached one.
    ///
    /// This is not applied to a partial row-group selection or a transformed
    /// source. [`LocalParquetSource::graph_vertex_upper_bound`] enforces that
    /// rowset-identity boundary before admission consumes it.
    pub graph_vertex_upper_bound: Option<u64>,
    /// Footer-proven simple directed-edge topology for this complete file.
    ///
    /// The proof is intentionally stored per file and becomes usable only
    /// through [`LocalParquetSource::has_simple_directed_edge_topology`], which
    /// refuses partial or multi-file sources.
    pub(crate) graph_simple_directed_edge_topology: Option<GraphSimpleDirectedEdgeTopology>,
    /// Per-file-column null counts by row group, keyed by physical root column index.
    ///
    /// Inner vectors are indexed by physical row-group number. They are not
    /// indexed by selected row-group position. `None` means the footer did not
    /// prove a null count for that column chunk.
    pub row_group_null_counts: BTreeMap<usize, Vec<Option<u64>>>,
    /// Stored Bloom filter bytes by physical row group, keyed by physical root
    /// column index, for the columns a reader can probe with a literal of their
    /// declared type. From
    /// [`file_column_bloom_filter_bytes`](crate::parquet_stats::file_column_bloom_filter_bytes);
    /// empty when the frontend did not read the footer.
    pub bloom_filter_bytes: BTreeMap<usize, Vec<u64>>,
    /// Elements of each variable-width list column by physical row group, keyed
    /// by physical root column index. A null or empty list counts as one. From
    /// [`file_column_list_elements`](crate::parquet_stats::file_column_list_elements);
    /// empty when the frontend did not read the footer.
    pub list_elements: BTreeMap<usize, Vec<u64>>,
    /// Whether the table format forbids a change of the file, so that its
    /// identity needs no check after a read.
    pub is_immutable: bool,
    /// Per-read-column decimal storage types proven from Parquet metadata.
    pub reader_decimal_types: Vec<ParquetReaderDecimalType>,
    /// Values for `LocalParquetSource::partition_columns` in source order.
    pub partition_values: Vec<LiteralValue>,
    /// Physical rows the scan must not emit. A file with excluded rows needs
    /// an explicit `row_groups` selection, footer `row_group_rows` and a
    /// source that decodes at least one column; see [`ExcludedRows`].
    pub excluded_rows: Option<ExcludedRows>,
    /// Digest of the footer schema, from
    /// [`parquet_schema_digest`](crate::chunk::row_group::parquet_schema_digest).
    /// Chunks of files with different digests never share a batched read.
    /// `None` when the frontend did not read the footer; chunk planning then
    /// takes it from the footer it loads.
    pub parquet_schema_digest: Option<[u8; 32]>,
}

impl fmt::Debug for LocalParquetFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalParquetFile")
            .field("location", &self.location.diagnostic_location())
            .field("path", &redacted_debug_value("path", self.path.display().to_string().as_str()))
            .field("resolved_source", &self.resolved_source)
            .field("stable_id", &self.location.diagnostic_stable_id(self.stable_id.as_str()))
            .field("file_size_bytes", &self.file_size_bytes)
            .field("row_groups", &self.row_groups)
            .field("row_group_bytes", &self.row_group_bytes)
            .field("projected_row_group_compressed_bytes", &self.projected_row_group_compressed_bytes)
            .field("projected_row_group_uncompressed_bytes", &self.projected_row_group_uncompressed_bytes)
            .field("pure_filter_row_group_compressed_bytes", &self.pure_filter_row_group_compressed_bytes)
            .field("pure_filter_row_group_uncompressed_bytes", &self.pure_filter_row_group_uncompressed_bytes)
            .field("row_group_decoded_bytes", &self.row_group_decoded_bytes)
            .field("row_group_rows", &self.row_group_rows)
            .field("graph_vertex_upper_bound", &self.graph_vertex_upper_bound)
            .field("graph_simple_directed_edge_topology", &self.graph_simple_directed_edge_topology)
            .field("row_group_null_counts", &self.row_group_null_counts)
            .field("bloom_filter_bytes", &self.bloom_filter_bytes)
            .field("list_elements", &self.list_elements)
            .field("is_immutable", &self.is_immutable)
            .field("reader_decimal_types", &self.reader_decimal_types)
            .field("partition_values", &self.partition_values)
            .field("excluded_rows", &self.excluded_rows)
            .field(
                "parquet_schema_digest",
                &self.parquet_schema_digest.map(|digest| blake3::Hash::from(digest).to_hex()),
            )
            .finish()
    }
}

impl LocalParquetFile {
    /// Clears the byte estimates that depend on the source's read or
    /// projected columns, so a rewrite that changes those columns never keeps
    /// figures measured for the old ones. The engine reloads them from the
    /// footer during chunk planning.
    pub(crate) fn clear_column_byte_estimates(&mut self) {
        self.row_group_bytes = None;
        self.projected_row_group_compressed_bytes = None;
        self.projected_row_group_uncompressed_bytes = None;
        self.pure_filter_row_group_compressed_bytes = None;
        self.pure_filter_row_group_uncompressed_bytes = None;
        self.row_group_decoded_bytes = None;
    }

    /// Creates a file descriptor with no optional metadata.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let stable_id = path.display().to_string();
        let reader_location = path.display().to_string();
        Self {
            location: ParquetSourceLocation::local_path(path.clone()),
            path,
            resolved_source: ResolvedParquetSource::local_kvikio(reader_location),
            stable_id,
            file_size_bytes: None,
            row_groups: None,
            row_group_bytes: None,
            projected_row_group_compressed_bytes: None,
            projected_row_group_uncompressed_bytes: None,
            pure_filter_row_group_compressed_bytes: None,
            pure_filter_row_group_uncompressed_bytes: None,
            row_group_decoded_bytes: None,
            row_group_rows: None,
            graph_vertex_upper_bound: None,
            graph_simple_directed_edge_topology: None,
            row_group_null_counts: BTreeMap::new(),
            bloom_filter_bytes: BTreeMap::new(),
            list_elements: BTreeMap::new(),
            is_immutable: false,
            reader_decimal_types: Vec::new(),
            partition_values: Vec::new(),
            excluded_rows: None,
            parquet_schema_digest: None,
        }
    }

    /// Creates an explicit object-store file descriptor.
    pub fn object_store_uri(uri: impl Into<String>) -> Result<Self, String> {
        let uri = uri.into();
        let location = ParquetSourceLocation::object_store_uri(uri.clone())?;
        let stable_id = location.diagnostic_location();
        Ok(Self {
            location,
            path: PathBuf::from(object_store_reader_path(&uri)),
            resolved_source: ResolvedParquetSource::remote_kvikio(uri, CredentialMode::SharedProcessEnv),
            stable_id,
            file_size_bytes: None,
            row_groups: None,
            row_group_bytes: None,
            projected_row_group_compressed_bytes: None,
            projected_row_group_uncompressed_bytes: None,
            pure_filter_row_group_compressed_bytes: None,
            pure_filter_row_group_uncompressed_bytes: None,
            row_group_decoded_bytes: None,
            row_group_rows: None,
            graph_vertex_upper_bound: None,
            graph_simple_directed_edge_topology: None,
            row_group_null_counts: BTreeMap::new(),
            bloom_filter_bytes: BTreeMap::new(),
            list_elements: BTreeMap::new(),
            is_immutable: false,
            reader_decimal_types: Vec::new(),
            partition_values: Vec::new(),
            excluded_rows: None,
            parquet_schema_digest: None,
        })
    }

    /// Creates a file descriptor from an already resolved reader contract.
    pub fn from_resolved_parquet_source(resolved_source: ResolvedParquetSource) -> Result<Self, String> {
        let location = parquet_source_location_for_original(&resolved_source.original_location)?;
        let stable_id = location.diagnostic_location();
        Ok(Self {
            location,
            path: PathBuf::from(resolved_source.reader_location()),
            resolved_source,
            stable_id,
            file_size_bytes: None,
            row_groups: None,
            row_group_bytes: None,
            projected_row_group_compressed_bytes: None,
            projected_row_group_uncompressed_bytes: None,
            pure_filter_row_group_compressed_bytes: None,
            pure_filter_row_group_uncompressed_bytes: None,
            row_group_decoded_bytes: None,
            row_group_rows: None,
            graph_vertex_upper_bound: None,
            graph_simple_directed_edge_topology: None,
            row_group_null_counts: BTreeMap::new(),
            bloom_filter_bytes: BTreeMap::new(),
            list_elements: BTreeMap::new(),
            is_immutable: false,
            reader_decimal_types: Vec::new(),
            partition_values: Vec::new(),
            excluded_rows: None,
            parquet_schema_digest: None,
        })
    }

    /// Replaces the resolved reader contract and updates the reader path.
    pub fn with_resolved_parquet_source(mut self, resolved_source: ResolvedParquetSource) -> Result<Self, String> {
        self.location = parquet_source_location_for_original(&resolved_source.original_location)?;
        self.path = PathBuf::from(resolved_source.reader_location());
        self.resolved_source = resolved_source;
        Ok(self)
    }

    /// Sets the stable file identifier used by native diagnostics/execution.
    pub fn with_stable_id(mut self, stable_id: impl Into<String>) -> Self {
        self.stable_id = stable_id.into();
        self
    }

    /// Sets known file size in bytes.
    pub fn with_file_size_bytes(mut self, file_size_bytes: u64) -> Self {
        self.file_size_bytes = Some(file_size_bytes);
        self
    }

    /// Sets the selected row groups for this file.
    pub fn with_row_groups(mut self, row_groups: Vec<usize>) -> Self {
        self.row_groups = Some(row_groups);
        self
    }

    /// Sets byte-size metadata for selected row groups.
    pub fn with_row_group_bytes(mut self, row_group_bytes: Vec<u64>) -> Self {
        self.row_group_bytes = Some(row_group_bytes);
        self
    }

    /// Sets projected output column byte-size metadata for row groups.
    pub fn with_projected_row_group_bytes(mut self, compressed_bytes: Vec<u64>, uncompressed_bytes: Vec<u64>) -> Self {
        self.projected_row_group_compressed_bytes = Some(compressed_bytes);
        self.projected_row_group_uncompressed_bytes = Some(uncompressed_bytes);
        self
    }

    /// Sets pure-filter column byte-size metadata for row groups.
    pub fn with_pure_filter_row_group_bytes(
        mut self,
        compressed_bytes: Vec<u64>,
        uncompressed_bytes: Vec<u64>,
    ) -> Self {
        self.pure_filter_row_group_compressed_bytes = Some(compressed_bytes);
        self.pure_filter_row_group_uncompressed_bytes = Some(uncompressed_bytes);
        self
    }

    /// Sets the decoded read-column byte estimate in physical Parquet row-group order.
    pub fn with_row_group_decoded_bytes(mut self, decoded_bytes: Vec<u64>) -> Self {
        self.row_group_decoded_bytes = Some(decoded_bytes);
        self
    }

    /// Sets row-count metadata in physical Parquet row-group order.
    pub fn with_row_group_rows(mut self, row_group_rows: Vec<u64>) -> Self {
        self.row_group_rows = Some(row_group_rows);
        self
    }

    /// Attaches a footer-proven graph vertex upper bound for this complete
    /// edge-file rowset.
    ///
    /// Frontend code should populate this only by reading
    /// [`GRAPH_VERTEX_UPPER_BOUND_PARQUET_METADATA_KEY`] from this file's
    /// Parquet footer. The bound stays on the file descriptor, so it travels with
    /// the file it describes and cannot come from a detached query setting.
    pub fn with_graph_vertex_upper_bound(mut self, graph_vertex_upper_bound: u64) -> Self {
        self.graph_vertex_upper_bound = Some(graph_vertex_upper_bound);
        self
    }

    /// Attaches a footer-proven simple-directed edge topology for this complete
    /// Parquet file.
    ///
    /// Frontends must populate this only from
    /// [`GRAPH_SIMPLE_DIRECTED_EDGE_TOPOLOGY_PARQUET_METADATA_KEY`]. The source
    /// contract checks complete-rowset and single-file identity before graph
    /// lowering can use it.
    pub fn with_graph_simple_directed_edge_topology(
        mut self,
        graph_simple_directed_edge_topology: GraphSimpleDirectedEdgeTopology,
    ) -> Self {
        self.graph_simple_directed_edge_topology = Some(graph_simple_directed_edge_topology);
        self
    }

    /// Sets row-group null-count metadata for one physical file column.
    pub fn with_row_group_null_counts(mut self, file_column_index: usize, null_counts: Vec<Option<u64>>) -> Self {
        self.row_group_null_counts.insert(file_column_index, null_counts);
        self
    }

    /// Sets the Bloom filter bytes per physical row group of one file column.
    pub fn with_bloom_filter_bytes(mut self, file_column_index: usize, bloom_filter_bytes: Vec<u64>) -> Self {
        self.bloom_filter_bytes.insert(file_column_index, bloom_filter_bytes);
        self
    }

    /// Sets the element count per physical row group of one list column.
    pub fn with_list_elements(mut self, file_column_index: usize, list_elements: Vec<u64>) -> Self {
        self.list_elements.insert(file_column_index, list_elements);
        self
    }

    /// Marks a file that its table format never changes.
    #[must_use]
    pub const fn with_immutable_content(mut self) -> Self {
        self.is_immutable = true;
        self
    }

    /// Whether the scan reads no row of this file.
    pub(crate) fn selects_no_rows(&self) -> bool {
        self.row_groups.as_ref().is_some_and(Vec::is_empty)
    }

    /// Returns true when footer stats prove this file column has no nulls in
    /// every selected row group represented by this file descriptor.
    pub(crate) fn selected_row_groups_have_no_nulls(&self, file_column_index: usize) -> bool {
        let Some(null_counts) = self.row_group_null_counts.get(&file_column_index) else {
            return false;
        };
        let selected = self.selected_or_all_row_groups(null_counts.len());
        selected.iter().all(|row_group| null_counts.get(*row_group).and_then(|count| *count) == Some(0))
    }

    /// Sets per-read-column decimal storage types proven from Parquet metadata.
    pub fn with_reader_decimal_types(mut self, reader_decimal_types: Vec<ParquetReaderDecimalType>) -> Self {
        self.reader_decimal_types = reader_decimal_types;
        self
    }

    /// Sets the footer schema digest.
    pub fn with_parquet_schema_digest(mut self, digest: [u8; 32]) -> Self {
        self.parquet_schema_digest = Some(digest);
        self
    }

    /// Sets the physical rows the scan must not emit.
    pub fn with_excluded_rows(mut self, excluded_rows: ExcludedRows) -> Self {
        self.excluded_rows = Some(excluded_rows);
        self
    }

    /// Sets values for represented partition columns.
    pub fn with_partition_values(mut self, partition_values: Vec<LiteralValue>) -> Self {
        self.partition_values = partition_values;
        self
    }

    /// Returns the selected row-group indices, or every index below
    /// `row_group_count` when no selection is represented.
    ///
    /// An explicit empty selection stays empty; see [`Self::row_groups`].
    pub fn selected_or_all_row_groups(&self, row_group_count: usize) -> Vec<usize> {
        self.row_groups.clone().unwrap_or_else(|| (0..row_group_count).collect())
    }

    /// Returns the represented selected row-group count, or zero if unknown.
    pub fn selected_row_group_count(&self) -> usize {
        self.row_groups.as_ref().map_or_else(
            || {
                self.row_group_bytes
                    .as_ref()
                    .or(self.projected_row_group_uncompressed_bytes.as_ref())
                    .or(self.row_group_rows.as_ref())
                    .map_or(0, Vec::len)
            },
            Vec::len,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::source::{
        LakehouseCacheStatus, ParquetReadStrategy, ResolvedParquetInput,
        diagnostics::{redacted_object_store_path_diagnostic, redacted_stable_id_diagnostic},
    };

    #[test]
    fn column_roles_expose_projected_then_filter_only_fields_without_duplicates() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("filter", DataType::Boolean, false),
            Field::new("shared", DataType::Utf8, true),
            Field::new("projected", DataType::Int64, false),
        ]));
        let source = LocalParquetSource::from_files(
            vec![LocalParquetFile::new("roles.parquet")],
            schema,
            vec!["filter".to_owned(), "shared".to_owned(), "projected".to_owned()],
        )
        .with_column_roles(
            vec!["projected".to_owned(), "shared".to_owned()],
            vec!["filter".to_owned(), "shared".to_owned()],
        );

        assert_eq!(
            source.output_schema().fields().iter().map(|field| field.name().as_str()).collect::<Vec<_>>(),
            ["projected", "shared", "filter"]
        );
        assert_eq!(source.output_schema().field(0).data_type(), &DataType::Int64);
        assert_eq!(source.output_schema().field(1).data_type(), &DataType::Utf8);
        assert_eq!(source.output_schema().field(2).data_type(), &DataType::Boolean);
    }

    #[test]
    fn resolved_local_file_uri_uses_filesystem_path_for_location_and_reader_path() {
        let mut source = ResolvedParquetSource::local_kvikio("/tmp/table.parquet");
        source.original_location = "file:/tmp/table.parquet".to_string();
        let file = LocalParquetFile::from_resolved_parquet_source(source).unwrap();

        assert_eq!(file.location.as_local_path(), Some(Path::new("/tmp/table.parquet")));
        assert_eq!(file.path, PathBuf::from("/tmp/table.parquet"));
    }

    #[test]
    fn resolved_local_file_uri_with_localhost_authority_is_local_path() {
        let mut source = ResolvedParquetSource::local_kvikio("/tmp/table.parquet");
        source.original_location = "file://localhost/tmp/table.parquet".to_string();
        let file = LocalParquetFile::from_resolved_parquet_source(source).unwrap();

        assert_eq!(file.location.as_local_path(), Some(Path::new("/tmp/table.parquet")));
    }

    #[test]
    fn remote_direct_source_diagnostics_are_not_proven_direct_device_reads() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let file = LocalParquetFile::from_resolved_parquet_source(ResolvedParquetSource::remote_kvikio(
            "s3://bucket/table/part-0.parquet",
            CredentialMode::SharedProcessEnv,
        ))
        .unwrap();
        let source = LocalParquetSource::from_files(vec![file], schema, vec!["id".to_string()]);

        assert_eq!(source.diagnostics.source_read_strategy, "remote_direct");
        assert!(!source.diagnostics.direct_device_read);
        assert!(source.diagnostics.rejected_features.is_empty());
    }

    #[test]
    fn object_store_uri_defaults_to_tagged_remote_kvikio_input() {
        let uri = "s3://bucket/table/part-0.parquet";
        let file = LocalParquetFile::object_store_uri(uri).unwrap();

        assert!(matches!(
            &file.resolved_source.input,
            ResolvedParquetInput::RemoteKvikio {
                uri: resolved_uri,
                credential_mode: CredentialMode::SharedProcessEnv,
                storage_profile_id: None,
            } if resolved_uri == uri
        ));
        assert_eq!(file.resolved_source.reader_location(), uri);
        assert_eq!(file.resolved_source.read_strategy(), ParquetReadStrategy::RemoteDirect);
    }

    #[test]
    fn remote_and_local_cache_object_store_identity_stays_with_its_tagged_access_path() {
        let remote =
            ResolvedParquetSource::remote_kvikio("s3://bucket/table/part-0.parquet", CredentialMode::ScopedResolved)
                .with_storage_profile_id("remote-profile");
        assert!(matches!(
            &remote.input,
            ResolvedParquetInput::RemoteKvikio {
                credential_mode: CredentialMode::ScopedResolved,
                storage_profile_id: Some(profile_id),
                ..
            } if profile_id == "remote-profile"
        ));

        let cached = ResolvedParquetSource::local_cache_kvikio(
            "s3://bucket/table/part-0.parquet",
            "/tmp/cache/part-0.parquet",
            CredentialMode::ScopedResolved,
            LakehouseCacheStatus::Hit,
        )
        .with_storage_profile_id("maintenance-profile");
        assert!(matches!(
            &cached.input,
            ResolvedParquetInput::LocalKvikio { reader_path }
                if reader_path == "/tmp/cache/part-0.parquet"
        ));
        assert_eq!(cached.credential_mode(), CredentialMode::ScopedResolved);
        assert_eq!(cached.storage_profile_id(), Some("maintenance-profile"));
    }

    #[test]
    fn object_store_default_stable_ids_are_redacted_hashes() {
        let uri = "s3://secret-bucket/private/key.parquet?X-Amz-Signature=abc";
        let file = LocalParquetFile::from_resolved_parquet_source(ResolvedParquetSource::remote_kvikio(
            uri,
            CredentialMode::SharedProcessEnv,
        ))
        .unwrap();

        assert!(file.stable_id.starts_with("object_store:s3:fnv64:"));
        assert!(!file.stable_id.contains("secret-bucket"));
        assert!(!file.stable_id.contains("X-Amz-Signature"));
        assert_eq!(redacted_stable_id_diagnostic(uri), file.stable_id);
    }

    #[test]
    fn source_debug_redacts_object_store_locations_and_stable_ids() {
        let uri = "s3://secret-bucket/private/key.parquet?X-Amz-Signature=abc";
        let source = ResolvedParquetSource::remote_kvikio(uri, CredentialMode::SharedProcessEnv)
            .with_lakehouse_cache_config("/tmp/cache/secret-bucket/private/key.parquet?token=abc", None)
            .with_lakehouse_cache_path("/tmp/cache/secret-bucket/private/key.parquet?token=abc");
        let file = LocalParquetFile::from_resolved_parquet_source(source)
            .unwrap()
            .with_stable_id("s3://secret-bucket/private/key.parquet?X-Amz-Signature=abc");

        let rendered = format!("{file:?}");
        for sensitive in ["secret-bucket", "private/key", "X-Amz-Signature", "token=abc"] {
            assert!(!rendered.contains(sensitive), "debug output leaked {sensitive}: {rendered}");
        }

        let location = ParquetSourceLocation::object_store_uri(uri).unwrap();
        let rendered_location = format!("{location:?}");
        for sensitive in ["secret-bucket", "private/key", "X-Amz-Signature", "abc"] {
            assert!(
                !rendered_location.contains(sensitive),
                "location debug output leaked {sensitive}: {rendered_location}"
            );
        }
    }

    #[test]
    fn object_store_path_diagnostics_are_redacted_hashes() {
        let path = "secret-bucket/private/key.parquet?X-Amz-Signature=abc";
        let diagnostic = redacted_object_store_path_diagnostic(path);

        assert!(diagnostic.starts_with("object_store_path:fnv64:"));
        for sensitive in ["secret-bucket", "private/key", "X-Amz-Signature", "abc"] {
            assert!(!diagnostic.contains(sensitive), "diagnostic leaked {sensitive}: {diagnostic}");
        }
    }

    #[test]
    fn exact_selected_row_count_uses_only_footer_proven_selected_groups() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let source = LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new("first.parquet").with_row_groups(vec![0, 2]).with_row_group_rows(vec![3, 5, 7]),
                LocalParquetFile::new("second.parquet").with_row_group_rows(vec![11]),
            ],
            schema,
            vec!["id".to_string()],
        );

        assert_eq!(source.exact_selected_row_count(), Some(21));
    }

    #[test]
    fn graph_vertex_upper_bound_requires_complete_untransformed_file_rowsets() {
        let schema = Arc::new(Schema::new(vec![Field::new("src", DataType::Int64, false)]));
        let complete = LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new("first.parquet").with_graph_vertex_upper_bound(7),
                LocalParquetFile::new("second.parquet").with_graph_vertex_upper_bound(11),
            ],
            Arc::clone(&schema),
            vec!["src".to_string()],
        );

        assert_eq!(complete.graph_vertex_upper_bound(), Some(18));
        assert_eq!(complete.graph_raw_edge_row_count(), None);
        assert_eq!(complete.clone().with_scan_limit(Some(1)).graph_vertex_upper_bound(), None);
        assert_eq!(complete.with_scan_limit(Some(1)).graph_raw_edge_row_count(), None);

        let selected_row_groups = LocalParquetSource::from_files(
            vec![LocalParquetFile::new("first.parquet").with_row_groups(vec![0]).with_graph_vertex_upper_bound(7)],
            schema,
            vec!["src".to_string()],
        );
        assert_eq!(selected_row_groups.graph_vertex_upper_bound(), None);
        assert_eq!(selected_row_groups.graph_raw_edge_row_count(), None);
    }

    #[test]
    fn graph_raw_edge_row_count_requires_complete_footer_proven_rowsets() {
        let schema = Arc::new(Schema::new(vec![Field::new("src", DataType::Int64, false)]));
        let complete = LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new("first.parquet").with_row_group_rows(vec![3, 5]),
                LocalParquetFile::new("second.parquet").with_row_group_rows(vec![7]),
            ],
            Arc::clone(&schema),
            vec!["src".to_string()],
        );
        assert_eq!(complete.graph_raw_edge_row_count(), Some(15));

        let partial = LocalParquetSource::from_files(
            vec![LocalParquetFile::new("first.parquet").with_row_group_rows(vec![3, 5]).with_row_groups(vec![0])],
            schema,
            vec!["src".to_string()],
        );
        assert_eq!(partial.graph_raw_edge_row_count(), None);
    }

    #[test]
    fn simple_directed_edge_topology_requires_one_complete_matching_file() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("src", DataType::Int64, false),
            Field::new("dst", DataType::Int64, false),
        ]));
        let topology = GraphSimpleDirectedEdgeTopology::new(0, 1).expect("distinct endpoint columns");
        let complete = LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new("edges.parquet")
                    .with_row_group_rows(vec![3])
                    .with_graph_simple_directed_edge_topology(topology),
            ],
            Arc::clone(&schema),
            vec!["src".to_string(), "dst".to_string()],
        );

        assert!(complete.has_simple_directed_edge_topology("src", "dst"));
        assert!(!complete.has_simple_directed_edge_topology("dst", "src"));
        assert!(!complete.with_scan_limit(Some(1)).has_simple_directed_edge_topology("src", "dst"));

        let multi_file = LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new("first.parquet").with_graph_simple_directed_edge_topology(topology),
                LocalParquetFile::new("second.parquet").with_graph_simple_directed_edge_topology(topology),
            ],
            schema,
            vec!["src".to_string(), "dst".to_string()],
        );
        assert!(!multi_file.has_simple_directed_edge_topology("src", "dst"));
    }
}
