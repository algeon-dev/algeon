//! A named-column wrapper around GPU columns for DataFrame operations.
//!
//! [`DataFrame`] stores columns individually as `Arc<Column>`, enabling
//! schema-only operations like rename, select, without_columns, and clone to
//! share GPU memory via reference counting. Column data is not deep-copied.
use std::sync::Arc;

#[cfg(any(test, feature = "test-hooks"))]
use crate::frame::testing_hooks;
use crate::{
    core::{
        column::{Column, ColumnView},
        error::{Error, ErrorCode, FACT_ACTUAL_ROWS, FACT_COLUMN_INDEX, FACT_EXPECTED_ROWS, Result},
        schema,
        table::{Table, TableView},
    },
    frame::series::Series,
    hash::{FastIndexMap, fast_index_map, fast_index_map_with_capacity},
    internal::{reassemble::dataframe_from_table_and_names, resolve::validate_no_duplicate_names},
    ops::groupby,
    runtime::{CudaStream, DeviceId, ExecutionPlacement, Runtime, execution_domain::ExecutionDomain},
};

/// Named, ordered collection of GPU columns.
///
/// `DataFrame` has immutable value semantics. Mutating operations return a
/// newly constructed `DataFrame` without modifying the receiver.
///
/// Columns are stored as `Arc<Column>`. Metadata operations (rename, column
/// selection, projection, cloning, and unchanged columns in `with_column`)
/// share underlying column buffers through reference counts without copying
/// GPU memory.
///
/// # Display
///
/// [`std::fmt::Display`] for `DataFrame` is metadata-only. It reports row and
/// column counts plus per-column schema details, but it does not materialize
/// cell values to host memory.
///
/// Row subset selection is performed via [`head`](crate::FrameOps::head),
/// [`tail`](crate::FrameOps::tail), or [`slice`](crate::FrameOps::slice)
/// before inspecting column values on the host.
///
/// # Interop
///
/// [`try_prepare_device_table_export`](Self::try_prepare_device_table_export)
/// describes the device buffers to a consumer without copying them;
/// [`try_prepare_host_table_export`](Self::try_prepare_host_table_export) and
/// [`to_record_batch`](Self::to_record_batch) copy the rows to host memory.
#[derive(Clone)]
pub struct DataFrame {
    pub(super) columns: FastIndexMap<String, Arc<Column>>,
    pub(super) row_count: usize,
    pub(super) domain: Arc<ExecutionDomain>,
}

/// Split output of a DataFrame join operation.
///
/// This is the compatibility form containing the raw join sides. Each side
/// has columns `[key_columns..., payload_columns...]`.
#[derive(Debug, Clone)]
pub struct DataFrameJoinSides {
    /// Left-side result: key columns + left payload columns.
    pub left: DataFrame,
    /// Right-side result: key columns + right payload columns.
    pub right: DataFrame,
}

fn named_column_len(name: &str, column: &Arc<Column>, operation: &'static str) -> Result<usize> {
    column
        .view()
        .map_err(|e| e.reanchor(operation).with_column(name.to_string()))?
        .len()
        .map_err(|e| e.reanchor(operation).with_column(name.to_string()))
}

fn dataframe_from_named_column_arcs<I>(named_columns: I, operation: &'static str) -> Result<DataFrame>
where I: IntoIterator<Item = (String, Arc<Column>)> {
    let named_columns = named_columns.into_iter().collect::<Vec<_>>();
    if named_columns.is_empty() {
        return Err(Error::new_with(
            ErrorCode::EmptyConstructionRequiresRuntime,
            operation,
            "creating an empty dataframe requires an explicit runtime because no authoritative input columns exist",
        )
        .with_detail("remedy", "use Runtime::empty_dataframe()"));
    }

    let names = named_columns.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>();
    validate_no_duplicate_names(&names, operation)?;

    let mut named_columns = named_columns.into_iter();
    let (first_name, first_column) = named_columns.next().expect("non-empty dataframe retains its first column");
    let first_rows = named_column_len(&first_name, &first_column, operation)?;

    let mut columns: FastIndexMap<String, Arc<Column>> = fast_index_map_with_capacity(names.len());
    columns.insert(first_name, first_column);

    for (name, column) in named_columns {
        let rows = named_column_len(&name, &column, operation)?;
        if rows != first_rows {
            return Err(Error::new_with(
                ErrorCode::ColumnLengthMismatch,
                operation,
                format!("column '{}' has {} rows but first column has {} rows", name, rows, first_rows),
            )
            .with_column(name)
            .with_fact(FACT_ACTUAL_ROWS, rows)
            .with_fact(FACT_EXPECTED_ROWS, first_rows));
        }
        columns.insert(name, column);
    }

    let domain = derive_frame_domain_from_columns(&columns, operation)?;
    Ok(DataFrame { columns, row_count: first_rows, domain })
}

pub(crate) fn derive_frame_domain_from_columns(
    columns: &FastIndexMap<String, Arc<Column>>,
    operation: &'static str,
) -> Result<Arc<ExecutionDomain>> {
    let Some((_, first_column)) = columns.iter().next() else {
        return Err(Error::new_with(
            ErrorCode::EmptyConstructionRequiresRuntime,
            operation,
            "creating an empty dataframe requires an explicit runtime because no authoritative input columns exist",
        )
        .with_detail("remedy", "use Runtime::empty_dataframe()"));
    };

    let domain = Arc::clone(first_column.execution_domain().base());
    for (name, column) in columns.iter().skip(1) {
        ExecutionDomain::require_same_provenance(
            &domain,
            column.execution_domain(),
            operation,
            "dataframe construction requires all columns to already share one retained provenance",
            "use copy_into_runtime(...) to relocate all Series inputs into one Runtime before constructing the DataFrame",
        )
        .map_err(|e| e.with_column(name.clone()))?;
    }

    Ok(domain)
}

pub(crate) fn frame_domain_matches_columns(
    columns: &FastIndexMap<String, Arc<Column>>,
    frame_domain: &Arc<ExecutionDomain>,
) -> bool {
    columns.values().all(|column| ExecutionDomain::same_provenance(frame_domain, column.execution_domain()))
}

pub(crate) fn resolve_frame_domain_from_authoritative_source(
    columns: &FastIndexMap<String, Arc<Column>>,
    authoritative_domain: &Arc<ExecutionDomain>,
    operation: &'static str,
) -> Result<Arc<ExecutionDomain>> {
    let authoritative_domain = authoritative_domain.base();
    if columns.is_empty() {
        return Ok(Arc::clone(authoritative_domain));
    }

    for (name, column) in columns {
        if !ExecutionDomain::same_provenance(authoritative_domain, column.execution_domain()) {
            return Err(Error::new_with(
                ErrorCode::CrossProvenanceInputs,
                operation,
                "all columns in a dataframe must share the authoritative retained provenance",
            )
            .with_column(name.clone())
            .with_detail("left_domain", authoritative_domain.debug_label())
            .with_detail("right_domain", column.execution_domain().debug_label()));
        }
    }

    Ok(Arc::clone(authoritative_domain))
}

impl DataFrame {
    pub(crate) fn empty_in_domain(domain: Arc<ExecutionDomain>) -> Self {
        Self { columns: fast_index_map(), row_count: 0, domain: domain.into_base() }
    }

    /// Crate-private constructor from column names and owned [`Column`] values.
    ///
    /// Advanced constructor. For most user-facing code, prefer
    /// [`DataFrame::from_series`] with explicit schema names.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `names.len() != columns.len()`
    /// - Any name is duplicated
    /// - Columns have different row counts
    pub(crate) fn new(names: Vec<String>, columns: Vec<Column>) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(schema::column_name_count_mismatch_error(
                "dataframe::new",
                "number of names must equal number of columns",
                names.len(),
                columns.len(),
            ));
        }

        validate_no_duplicate_names(&names, "dataframe::new")?;

        if columns.is_empty() {
            return Err(Error::new_with(
                ErrorCode::EmptyConstructionRequiresRuntime,
                "dataframe::new",
                "creating an empty dataframe requires an explicit runtime because no authoritative input columns exist",
            )
            .with_detail("remedy", "use Runtime::empty_dataframe()"));
        }

        let first_rows = columns[0].view()?.len()?;
        for (i, col) in columns.iter().enumerate().skip(1) {
            let rows = col.view()?.len()?;
            if rows != first_rows {
                return Err(Error::new_with(
                    ErrorCode::ColumnLengthMismatch,
                    "dataframe::new",
                    format!("column {} has {} rows but column 0 has {} rows", i, rows, first_rows),
                )
                .with_fact(FACT_COLUMN_INDEX, i)
                .with_fact(FACT_ACTUAL_ROWS, rows)
                .with_fact(FACT_EXPECTED_ROWS, first_rows));
            }
        }

        let mut map: FastIndexMap<String, Arc<Column>> = fast_index_map_with_capacity(names.len());
        for (name, col) in names.into_iter().zip(columns) {
            map.insert(name, Arc::new(col));
        }

        let domain = derive_frame_domain_from_columns(&map, "dataframe::new")?;
        Ok(Self { columns: map, row_count: first_rows, domain })
    }

    /// Wrap an existing [`Table`] with column names.
    ///
    /// # Errors
    ///
    /// Returns an error if `names.len()` does not match the table's column
    /// count, or if names contain duplicates.
    pub fn from_table(table: Table, names: Vec<String>) -> Result<Self> {
        let (num_cols, row_count) = {
            let view = table.view()?;
            let num_cols = view.num_columns()?;
            (num_cols, view.num_rows()?)
        };
        let table_domain = Arc::clone(table.execution_domain());

        let expected = names.len();
        if expected != num_cols {
            return Err(schema::column_name_count_mismatch_error(
                "dataframe::from_table",
                "number of names must equal number of table columns",
                names.len(),
                num_cols,
            ));
        }

        validate_no_duplicate_names(&names, "dataframe::from_table")?;

        let cols = table.into_columns()?;
        let mut map: FastIndexMap<String, Arc<Column>> = fast_index_map_with_capacity(names.len());
        for (name, col) in names.into_iter().zip(cols) {
            map.insert(name, Arc::new(col));
        }

        let domain = resolve_frame_domain_from_authoritative_source(&map, &table_domain, "dataframe::from_table")?;
        Ok(Self { columns: map, row_count, domain })
    }

    /// Create a `DataFrame` from an iterator of `(name, Series)` pairs.
    ///
    /// `DataFrame` is the schema authority: the pair key becomes the column
    /// name in the resulting frame, regardless of any name metadata carried by
    /// the `Series` itself. This also means unnamed `Series` are accepted as
    /// long as the caller supplies an explicit output name here.
    ///
    /// GPU data is shared via `Arc`; no device copy.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Any name is duplicated
    /// - Columns have different row counts
    pub fn from_series<I, S>(pairs: I) -> Result<Self>
    where
        I: IntoIterator<Item = (S, Series)>,
        S: Into<String>,
    {
        let iter = pairs.into_iter();
        let (lower, _) = iter.size_hint();
        let mut named_columns = Vec::with_capacity(lower);

        for (name, series) in iter {
            named_columns.push((name.into(), Arc::clone(series.column_arc())));
        }

        dataframe_from_named_column_arcs(named_columns, "dataframe::from_series")
    }

    /// Construct a `DataFrame` directly from pre-validated parts.
    ///
    /// This skips all validation (duplicate names, row-count consistency)
    /// and is intended for internal reassembly helpers that have already
    /// performed those checks.
    ///
    /// # Safety contract (logic invariants only)
    ///
    /// The caller must ensure:
    /// - No duplicate keys in `columns`
    /// - All columns have `row_count` rows
    pub(crate) fn from_raw_parts(
        columns: FastIndexMap<String, Arc<Column>>,
        row_count: usize,
        domain: Arc<ExecutionDomain>,
    ) -> Self {
        debug_assert!(
            frame_domain_matches_columns(&columns, &domain),
            "dataframe::from_raw_parts requires all column domains to match the frame domain",
        );
        Self { columns, row_count, domain: domain.into_base() }
    }

    /// Returns the number of columns.
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Returns the logical number of rows.
    ///
    /// This is cached DataFrame metadata. Schema-only operations such as
    /// [`select`](Self::select) and [`without_columns`](Self::without_columns) preserve it even if
    /// the resulting DataFrame has zero columns. Bare constructors with no
    /// columns, however, create a `0 x 0` DataFrame because they have no
    /// external row index to preserve.
    pub fn num_rows(&self) -> usize {
        self.row_count
    }

    /// Ensure this DataFrame is placed in the target runtime.
    ///
    /// Columns already in the target runtime's retained provenance are shared
    /// without copying. Columns from a different retained provenance are
    /// fenced and deep-copied into the target runtime.
    pub fn copy_into_runtime(&self, runtime: &Runtime) -> Result<Self> {
        let operation = "dataframe::copy_into_runtime";
        let output_domain = Arc::clone(runtime.execution_domain());
        #[cfg(any(test, feature = "test-hooks"))]
        let should_copy = self
            .columns
            .values()
            .any(|column| !ExecutionDomain::same_provenance(column.execution_domain(), &output_domain));
        let output = self.in_domain(&output_domain, operation)?;
        #[cfg(any(test, feature = "test-hooks"))]
        if should_copy {
            testing_hooks::record_device_to_device_copy();
        }
        Ok(output)
    }

    /// Moves this frame into `runtime`, where its columns release their memory
    /// on the runtime's stream.
    ///
    /// A column this frame owns alone keeps its device buffers and their
    /// memory resource; only the stream that orders its later work and its
    /// release changes. One column listed under several names counts as
    /// owned alone. A column that another frame, series or export still
    /// shares is deep-copied into `runtime`, the rule
    /// [`try_into_table`](Self::try_into_table) applies, and the other owner
    /// keeps the original. A frame already in the runtime's retained
    /// provenance is returned unchanged.
    ///
    /// The runtime's stream waits for the work already enqueued on the
    /// frame's stream before the move, and the host thread does not block.
    ///
    /// # Errors
    ///
    /// `CrossDeviceInputs` when the frame and `runtime` are on different
    /// devices. An error from a later column drops the frame.
    pub fn move_into_runtime(self, runtime: &Runtime) -> Result<Self> {
        let operation = "dataframe::move_into_runtime";
        let target = runtime.execution_domain();
        ExecutionDomain::require_same_device_for_mixed_inputs(&self.domain, target, operation)?;
        if ExecutionDomain::same_provenance(&self.domain, target) {
            return Ok(self);
        }
        let Self { columns, row_count, domain } = self;
        let mut names = Vec::with_capacity(columns.len());
        let mut occurrences: FastIndexMap<*const Column, Vec<Arc<Column>>> = fast_index_map();
        for (name, column) in columns {
            let identity = Arc::as_ptr(&column);
            names.push((name, identity));
            occurrences.entry(identity).or_default().push(column);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let mut copied = false;
        let mut moved: FastIndexMap<*const Column, Arc<Column>> = fast_index_map_with_capacity(occurrences.len());
        for (identity, mut arcs) in occurrences {
            let mut column = arcs.pop().expect("every identity has at least one occurrence");
            // The frame's other names for this column release their references,
            // so a column the frame alone owns is uniquely referenced below.
            drop(arcs);
            let name = || names.iter().find(|(_, owner)| *owner == identity).map(|(name, _)| name.clone());
            let column = match Arc::get_mut(&mut column) {
                Some(owned) => {
                    owned
                        .rebind_into_domain(target, operation)
                        .map_err(|e| e.with_column(name().unwrap_or_default()))?;
                    column
                },
                None => {
                    #[cfg(any(test, feature = "test-hooks"))]
                    {
                        copied = true;
                    }
                    Arc::new(
                        column
                            .copy_into_domain(Arc::clone(target), operation)
                            .map_err(|e| e.with_column(name().unwrap_or_default()))?,
                    )
                },
            };
            moved.insert(identity, column);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if copied {
            testing_hooks::record_device_to_device_copy();
        }
        let columns = names
            .into_iter()
            .map(|(name, identity)| (name, Arc::clone(&moved[&identity])))
            .collect::<FastIndexMap<_, _>>();
        let domain = ExecutionDomain::inherit_retained_lifetime(target, &domain)?;
        Ok(Self { columns, row_count, domain })
    }

    /// Reports whether this frame orders its work and the release of its
    /// columns on `stream`.
    pub fn uses_stream(&self, stream: &CudaStream) -> bool {
        self.domain.stream().identity() == stream.identity()
    }

    /// This frame with its columns in `output_domain`: columns already there
    /// are shared, the others are device-copied.
    pub(crate) fn in_domain(&self, output_domain: &Arc<ExecutionDomain>, operation: &'static str) -> Result<Self> {
        let columns = self.clone_or_copy_columns_into_domain(output_domain, operation)?;
        let domain = resolve_frame_domain_from_authoritative_source(&columns, output_domain, operation)?;
        Ok(Self { columns, row_count: self.row_count, domain })
    }

    /// Consume the `DataFrame`, returning an owned table and column names.
    ///
    /// Columns that are uniquely owned (`Arc` strong count == 1) are moved
    /// without copying. Shared columns (strong count > 1) are deep-copied
    /// so the returned `Table` owns independent device memory.
    ///
    /// Uniquely owned columns transfer without copying. Columns with shared
    /// references are deep-copied into the target table domain.
    pub fn try_into_table(self) -> Result<(Table, Vec<String>)> {
        let mut names: Vec<String> = Vec::with_capacity(self.columns.len());
        let mut cols: Vec<Column> = Vec::with_capacity(self.columns.len());

        for (name, arc_col) in self.columns {
            let col = match Arc::try_unwrap(arc_col) {
                Ok(col) => col,
                Err(shared) => shared
                    .copy_into_domain(Arc::clone(&self.domain), "dataframe::try_into_table")
                    .map_err(|e| e.with_column(name.clone()))?,
            };
            names.push(name);
            cols.push(col);
        }

        let table = if cols.is_empty() {
            Table::from_columns_in_domain_with_num_rows(
                cols,
                self.row_count,
                Arc::clone(&self.domain),
                "dataframe::try_into_table",
            )?
        } else {
            Table::from_columns(cols).map_err(|e| e.reanchor("dataframe::try_into_table"))?
        };
        Ok((table, names))
    }

    /// Build a borrowed [`TableView`] from the individual `Arc<Column>`s.
    pub(crate) fn build_table_view(&self) -> Result<TableView<'_>> {
        let views: Vec<ColumnView<'_>> = self.columns.values().map(|col| col.view()).collect::<Result<Vec<_>>>()?;
        TableView::from_borrowed_column_views_in_domain_with_num_rows(
            views,
            self.row_count,
            Some(Arc::clone(&self.domain)),
            "dataframe::build_table_view",
        )
    }

    /// Create a DataFrame from a Table and column names, decomposing the
    /// table into Arc-wrapped columns.
    pub(crate) fn from_table_with_names(table: Table, names: Vec<String>) -> Result<Self> {
        dataframe_from_table_and_names(table, names)
    }

    pub(crate) fn column_names_owned(&self) -> Vec<String> {
        self.columns.keys().cloned().collect()
    }

    /// Returns a reference to the internal column map.
    ///
    /// This is a crate-internal accessor used by high-level types like
    /// [`GroupBy`][crate::ops::groupby::GroupBy].
    pub(crate) fn columns_map(&self) -> &FastIndexMap<String, Arc<Column>> {
        &self.columns
    }

    /// Return a diagnostic summary of this frame's retained execution placement.
    pub fn placement(&self) -> ExecutionPlacement {
        self.domain.placement()
    }

    /// The CUDA device this frame's columns live on.
    pub fn device(&self) -> DeviceId {
        self.domain.device_id()
    }

    pub(crate) fn execution_domain(&self) -> &Arc<ExecutionDomain> {
        &self.domain
    }

    /// The label a read of all this frame's columns goes by. It differs from
    /// [`Self::execution_domain`] only when every column has been published
    /// (see [`ReadPublication`](crate::ReadPublication)); pass it wherever the
    /// frame is an input of an operation.
    pub(crate) fn read_domain(&self) -> Arc<ExecutionDomain> {
        ExecutionDomain::reading(&self.domain, self.columns.values().map(|column| column.execution_domain()))
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_execution_domain_kind(&self) -> &'static str {
        self.domain.debug_kind()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_execution_domain_id(&self) -> u64 {
        self.domain.debug_id()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_execution_domain_stream_value(&self) -> usize {
        self.domain.debug_stream_value()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_execution_domain_mr_value(&self) -> usize {
        self.domain.debug_mr_value()
    }

    pub(crate) fn clone_or_copy_columns_into_domain(
        &self,
        output_domain: &Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<FastIndexMap<String, Arc<Column>>> {
        if ExecutionDomain::same_provenance(&self.domain, output_domain) {
            return Ok(self.columns.clone());
        }

        // copy_into_domain installs both fence directions per column.
        let mut copied: FastIndexMap<String, Arc<Column>> = fast_index_map_with_capacity(self.columns.len());
        for (name, column) in &self.columns {
            let rebound = column
                .copy_into_domain(Arc::clone(output_domain), operation)
                .map_err(|e| e.with_column(name.clone()).with_detail("target_domain", output_domain.debug_label()))?;
            copied.insert(name.clone(), Arc::new(rebound));
        }
        Ok(copied)
    }

    pub(crate) fn validate_series_insertion_domain(
        &self,
        series: &Series,
        operation: &'static str,
        column_name: &str,
    ) -> Result<()> {
        let series_domain = series.as_column().execution_domain();

        ExecutionDomain::require_same_device_for_mixed_inputs(&self.domain, series_domain, operation)
            .map_err(|error| error.with_column(column_name.to_string()))?;

        ExecutionDomain::require_same_provenance(
            &self.domain,
            series_domain,
            operation,
            "mixed-provenance dataframe column insertion requires explicit relocation into one runtime before insertion",
            "use copy_into_runtime(...) to relocate the DataFrame or incoming Series into one Runtime before inserting it",
        )
        .map_err(|error| error.with_column(column_name.to_string()))
    }

    /// Start a groupby operation.
    ///
    /// Returns a [`GroupBy`](crate::GroupBy); run it through
    /// [`GroupBy::on`](groupby::GroupBy::on) and call
    /// [`.agg()`][groupby::GroupByOps::agg] with [`AggSpec`][groupby::AggSpec]
    /// items, or use shortcut methods like `.sum()`, `.mean()`, `.count()`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use cudf::{GroupByAgg, AggSpec, DataFrame, Runtime};
    /// # let rt = Runtime::new().unwrap();
    /// # let keys = rt.series(&[1i32, 2]).unwrap();
    /// # let vals = rt.series(&[10i64, 20]).unwrap();
    /// # let df = DataFrame::from_series([("key", keys), ("val", vals)]).unwrap();
    /// let result =
    ///     df.groupby(&["key"]).on(rt.exec()).agg(&[AggSpec::new("val", GroupByAgg::Sum)]).unwrap();
    /// ```
    pub fn groupby<I, S>(&self, keys: I) -> groupby::GroupBy<'_>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        groupby::GroupBy::new(self, keys.into_iter().map(|s| s.as_ref().to_string()).collect())
    }
}

/// Construct a [`DataFrame`](crate::frame::dataframe::DataFrame) from named pairs.
///
/// This macro is a shorthand for [`DataFrame::from_series`]. Each value
/// must evaluate to a [`Series`](crate::Series). The pair key becomes the
/// DataFrame schema name, overriding any name carried by the Series.
///
/// # Example
///
/// ```no_run
/// use cudf::Runtime;
///
/// let rt = Runtime::new().unwrap();
/// let x = rt.series(&[1i32, 2, 3]).unwrap();
/// let y = rt.series(&[10.0f64, 20.0, 30.0]).unwrap();
/// let df = cudf::dataframe! { "x" => x, "y" => y }.unwrap();
/// ```
///
///
/// The macro accepts `Series` values. Convert lower-level columns with
/// [`Series::from_column`](crate::Series::from_column) before passing them to
/// the macro.
#[macro_export]
macro_rules! dataframe {
    ($($name:expr => $series:expr),+ $(,)?) => {{
        $crate::DataFrame::from_series(vec![
            $(($name.to_string(), $series)),+
        ])
    }};
}
