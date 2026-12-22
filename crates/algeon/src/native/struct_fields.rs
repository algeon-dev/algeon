//! Makes the struct fields a Parquet scan reads columns of their own.
//!
//! DataFusion evaluates `s.a` as `get_field(s, 'a')` in the projection or the
//! predicate of the scan. The native source reads the field instead of the
//! struct, so before normalization each field read this way joins the file
//! columns of the scan under its dotted path, and the scan's expressions name
//! that column. The rewritten tree exists only for lowering; DataFusion keeps
//! executing the original.

use std::{any::Any, sync::Arc};

use arrow::datatypes::Schema;
use datafusion::{
    common::{
        ColumnStatistics, Constraint, Constraints, Statistics,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{
        physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder, FileSource, ParquetSource},
        source::DataSourceExec,
        table_schema::TableSchema,
    },
    error::Result as DataFusionResult,
    functions::core::getfield::GetFieldFunc,
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, ScalarFunctionExpr,
        expressions::{Column, Literal},
    },
    physical_plan::ExecutionPlan,
};
use query_planning::parquet_stats::{StructFieldColumn, struct_field_columns};

/// Rewrites every Parquet scan that evaluates `get_field`. A field the source
/// cannot read by itself, such as a list or a nested struct, keeps its
/// expression, which lowering rejects.
pub(super) fn read_struct_fields_as_columns(plan: Arc<dyn ExecutionPlan>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        Ok(match node.downcast_ref::<DataSourceExec>().map(rewrite_scan).transpose()?.flatten() {
            Some(rewritten) => Transformed::yes(rewritten),
            None => Transformed::no(node),
        })
    })
    .map(|transformed| transformed.data)
}

fn rewrite_scan(scan: &DataSourceExec) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    let Some((file_scan, parquet_source)) = scan.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    let predicate = parquet_source.filter();
    let projection = parquet_source.projection();
    let mut columns = FieldColumns::new(file_scan.file_source().table_schema());
    for expr in projection.iter().flat_map(|projection| projection.iter()).map(|output| &output.expr).chain(&predicate)
    {
        columns.collect(expr)?;
    }
    if columns.read.is_empty() {
        return Ok(None);
    }

    let mut source = ParquetSource::new(columns.table_schema())
        .with_table_parquet_options(parquet_source.table_parquet_options().clone());
    if let Some(factory) = parquet_source.parquet_file_reader_factory() {
        source = source.with_parquet_file_reader_factory(Arc::clone(factory));
    }
    if let Some(predicate) = predicate {
        source = source.with_predicate(columns.rewrite(predicate)?);
    }
    let source = match projection {
        Some(projection) => {
            let projection = projection.clone().try_map_exprs(|expr| columns.rewrite(expr))?;
            source.try_pushdown_projection(&projection)?
        },
        None => None,
    };
    let Some(source) = source else {
        return Ok(None);
    };

    let mut config = FileScanConfigBuilder::from(file_scan.clone())
        .with_source(source)
        .with_statistics(columns.widen_statistics(&file_scan.statistics()))
        .with_constraints(columns.renumber_constraints(&file_scan.constraints))
        // Lowering does not read the declared partitioning.
        .with_output_partitioning(None)
        .build();
    config.output_ordering = file_scan
        .output_ordering
        .iter()
        .map(|ordering| columns.rewrite_ordering(ordering))
        .collect::<Result<_, _>>()?;
    config.file_groups = columns.widen_file_groups(file_scan)?;
    Ok(Some(DataSourceExec::from_data_source(config)))
}

/// The struct fields a scan reads, placed behind its file columns.
struct FieldColumns<'a> {
    table: &'a TableSchema,
    readable: Vec<StructFieldColumn>,
    /// Positions in `readable`, in the order of the added columns.
    read: Vec<usize>,
}

impl<'a> FieldColumns<'a> {
    fn new(table: &'a TableSchema) -> Self {
        let mut readable = struct_field_columns(table.file_schema());
        // A dotted path stands for one field only while no name on it has a
        // dot and no other column has the path as its name.
        readable.retain(|column| {
            column.path.iter().all(|name| !name.contains('.'))
                && table.table_schema().index_of(column.field.name()).is_err()
        });
        Self { table, readable, read: Vec::new() }
    }

    fn file_column_count(&self) -> usize {
        self.table.file_schema().fields().len()
    }

    /// The position in `readable` of the field `expr` reads.
    fn field(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<usize> {
        let path = field_path(expr)?;
        self.readable.iter().position(|column| column.path == path)
    }

    fn collect(&mut self, expr: &Arc<dyn PhysicalExpr>) -> DataFusionResult<()> {
        expr.apply(|expr| {
            let Some(field) = self.field(expr) else {
                return Ok(TreeNodeRecursion::Continue);
            };
            if !self.read.contains(&field) {
                self.read.push(field);
            }
            Ok(TreeNodeRecursion::Jump)
        })
        .map(|_| ())
    }

    fn table_schema(&self) -> TableSchema {
        let fields = self.read.iter().map(|field| Arc::new(self.readable[*field].field.clone()));
        let file_fields = self.table.file_schema().fields().iter().cloned().chain(fields).collect::<Vec<_>>();
        TableSchema::builder(Arc::new(Schema::new(file_fields)))
            .with_table_partition_cols(self.table.table_partition_cols().clone())
            .with_virtual_columns(self.table.virtual_columns().clone())
            .build()
    }

    /// The new index of a table column. Partition and virtual columns follow
    /// the file columns, so they move behind the added ones.
    fn renumber(&self, index: usize) -> usize {
        if index < self.file_column_count() { index } else { index + self.read.len() }
    }

    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> DataFusionResult<Arc<dyn PhysicalExpr>> {
        expr.transform_down(|expr| {
            if let Some(added) = self.field(&expr).and_then(|field| self.read.iter().position(|read| *read == field)) {
                let name = self.readable[self.read[added]].field.name();
                let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(name, self.file_column_count() + added));
                return Ok(Transformed::new(column, true, TreeNodeRecursion::Jump));
            }
            Ok(match expr.downcast_ref::<Column>() {
                Some(column) if self.renumber(column.index()) != column.index() => {
                    Transformed::yes(Arc::new(Column::new(column.name(), self.renumber(column.index()))))
                },
                _ => Transformed::no(expr),
            })
        })
        .map(|transformed| transformed.data)
    }

    fn rewrite_ordering(&self, ordering: &LexOrdering) -> DataFusionResult<LexOrdering> {
        let sorts = ordering
            .iter()
            .map(|sort| Ok(PhysicalSortExpr::new(self.rewrite(Arc::clone(&sort.expr))?, sort.options)))
            .collect::<DataFusionResult<Vec<_>>>()?;
        Ok(LexOrdering::new(sorts).expect("rewriting keeps every sort expression"))
    }

    fn renumber_constraints(&self, constraints: &Constraints) -> Constraints {
        let renumber = |indices: &Vec<usize>| indices.iter().map(|index| self.renumber(*index)).collect();
        Constraints::new_unverified(
            constraints
                .iter()
                .map(|constraint| match constraint {
                    Constraint::PrimaryKey(indices) => Constraint::PrimaryKey(renumber(indices)),
                    Constraint::Unique(indices) => Constraint::Unique(renumber(indices)),
                })
                .collect(),
        )
    }

    fn widen_statistics(&self, statistics: &Statistics) -> Statistics {
        let mut statistics = statistics.clone();
        let at = self.file_column_count().min(statistics.column_statistics.len());
        statistics.column_statistics.splice(at..at, self.read.iter().map(|_| ColumnStatistics::new_unknown()));
        statistics
    }

    fn widen_file_groups(&self, file_scan: &FileScanConfig) -> DataFusionResult<Vec<FileGroup>> {
        file_scan
            .file_groups
            .iter()
            .map(|group| {
                let files = group
                    .iter()
                    .map(|file| {
                        let mut file = file.clone();
                        file.statistics =
                            file.statistics.as_deref().map(|statistics| Arc::new(self.widen_statistics(statistics)));
                        file.ordering =
                            file.ordering.as_ref().map(|ordering| self.rewrite_ordering(ordering)).transpose()?;
                        Ok(file)
                    })
                    .collect::<DataFusionResult<Vec<_>>>()?;
                let widened = FileGroup::new(files);
                Ok(match group.file_statistics(None) {
                    Some(statistics) => widened.with_statistics(Arc::new(self.widen_statistics(statistics))),
                    None => widened,
                })
            })
            .collect()
    }
}

/// The names from the root column down that nested `get_field` calls read, or
/// the name of a bare column.
fn field_path(expr: &Arc<dyn PhysicalExpr>) -> Option<Vec<String>> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return Some(vec![column.name().to_string()]);
    }
    let function = expr.downcast_ref::<ScalarFunctionExpr>()?;
    (function.fun().inner().as_ref() as &dyn Any).downcast_ref::<GetFieldFunc>()?;
    let (parent, names) = function.args().split_first()?;
    let mut path = field_path(parent)?;
    for name in names {
        path.push(name.downcast_ref::<Literal>()?.value().try_as_str()??.to_string());
    }
    Some(path)
}
