use std::{any::Any, collections::BTreeSet, sync::Arc};

use arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion::{
    common::Constraint,
    datasource::{
        listing::PartitionedFile,
        memory::MemorySourceConfig,
        physical_plan::{FileGroup, FileScanConfig, ParquetSource},
        source::{DataSource, DataSourceExec},
    },
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, CastExpr, Column, Literal, NegativeExpr},
    },
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::sort::SortExec,
        union::UnionExec,
    },
};
use query_planning::plan::{edge_plan_has_reverse_edges, edge_plan_has_simple_directed_edge_topology};

use super::{
    CUGRAPH_EDGE_DESTINATION_COLUMN, CUGRAPH_EDGE_SOURCE_COLUMN, CugraphAlgorithmSpec, CugraphDuplicateEdges,
    CugraphGraphConstructionPolicy, Schema, admission::lowered_native_edge_plan,
};
use crate::native::{ParquetReadStrategyConfig, datafusion_local_parquet_scan_has_simple_directed_edge_topology};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CugraphEdgeCanonicalFacts {
    /// Every `(src, dst)` pair has its reverse in the edge relation. The proof
    /// reads only the endpoints, so it is absent for weights and edge IDs, which
    /// can differ between the two directions.
    add_reverse_present: bool,
    /// The edge relation holds each `(src, dst)` pair at most once. This
    /// proof depends only on the endpoints, including for weighted graphs.
    distinct_edge_pairs: bool,
}

impl CugraphEdgeCanonicalFacts {
    pub(super) fn distinct_edge_pairs(self) -> bool {
        self.distinct_edge_pairs
    }

    fn satisfies_python_options(self, spec: &CugraphAlgorithmSpec) -> bool {
        // An undirected graph counts both directions of an edge as duplicates,
        // which only the rule that keeps one of them can leave unnormalized.
        self.distinct_edge_pairs
            && !spec.has_weight
            && (spec.graph_options.directed
                || self.add_reverse_present && spec.duplicate_edges() == Some(CugraphDuplicateEdges::Last))
    }
}

pub(super) fn cugraph_edge_normalize_inserted(spec: &CugraphAlgorithmSpec, facts: &CugraphEdgeCanonicalFacts) -> bool {
    spec.graph_options.construction_policy == CugraphGraphConstructionPolicy::PythonCugraph
        && !facts.satisfies_python_options(spec)
}

pub(super) fn cugraph_edge_canonical_facts(
    plan: &dyn ExecutionPlan,
    spec: &CugraphAlgorithmSpec,
    source_reads: &ParquetReadStrategyConfig,
) -> CugraphEdgeCanonicalFacts {
    let Some([source, destination]) = edge_column_indices(plan.schema().as_ref()) else {
        return CugraphEdgeCanonicalFacts::default();
    };
    let distinct_edge_pairs = edge_columns_are_unique(plan, [Some(source), Some(destination)], source_reads);
    let add_reverse_present = distinct_edge_pairs
        && !spec.has_weight
        && !spec.graph_options.directed
        && !spec.has_edge_id
        && spec.duplicate_edges() == Some(CugraphDuplicateEdges::Last)
        && has_reverse_edges(plan, [source, destination]);

    CugraphEdgeCanonicalFacts { add_reverse_present, distinct_edge_pairs }
}

/// Trace each projected endpoint to an input column whose values it carries
/// injectively. Either endpoint can become unknown while the other still covers
/// a single-column key.
fn edge_columns_are_unique(
    plan: &dyn ExecutionPlan,
    columns: [Option<usize>; 2],
    source_reads: &ParquetReadStrategyConfig,
) -> bool {
    if columns == [None, None] {
        return false;
    }

    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let input = projection.input();
        let schema = input.schema();
        let columns = columns.map(|index| {
            let output = projection.expr().get(index?)?;
            injective_column(output.expr.as_ref(), schema.as_ref())
        });
        return edge_columns_are_unique(input.as_ref(), columns, source_reads);
    }

    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        return matches!(
            aggregate.mode(),
            AggregateMode::Single
                | AggregateMode::SinglePartitioned
                | AggregateMode::Final
                | AggregateMode::FinalPartitioned
        ) && ordinary_group_key_count(aggregate)
            .is_some_and(|count| (0..count).all(|index| columns.contains(&Some(index))));
    }

    if let Some(child) = canonical_passthrough_child(plan) {
        return edge_columns_are_unique(child, columns, source_reads);
    }

    let schema = plan.schema();
    let names = columns.map(|index| {
        let index = index?;
        let name = schema.fields().get(index)?.name();
        (unique_schema_column_index(schema.as_ref(), name) == Some(index)).then_some(name.as_str())
    });
    let footer_columns = match names {
        [Some(CUGRAPH_EDGE_DESTINATION_COLUMN), Some(CUGRAPH_EDGE_SOURCE_COLUMN)] => {
            Some((CUGRAPH_EDGE_SOURCE_COLUMN, CUGRAPH_EDGE_DESTINATION_COLUMN))
        },
        [Some(source), Some(destination)] if source != destination => Some((source, destination)),
        _ => None,
    };

    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        return scan_has_declared_key(source, schema.as_ref(), columns)
            || footer_columns.is_some_and(|(source_name, destination_name)| {
                datafusion_local_parquet_scan_has_simple_directed_edge_topology(
                    source,
                    source_name,
                    destination_name,
                    source_reads,
                )
            });
    }

    if let Some(native_plan) = lowered_native_edge_plan(plan) {
        return footer_columns.is_some_and(|(source_name, destination_name)| {
            edge_plan_has_simple_directed_edge_topology(native_plan, source_name, destination_name)
        }) || native_plan
            .root_output_is_unique_on(&names.into_iter().flatten().map(str::to_owned).collect::<BTreeSet<_>>());
    }

    false
}

fn scan_has_declared_key(source: &DataSourceExec, output_schema: &Schema, columns: [Option<usize>; 2]) -> bool {
    let data_source = source.data_source().as_ref() as &dyn Any;
    let (constraints, schema, columns) = if let Some(scan) = data_source.downcast_ref::<FileScanConfig>()
        && let Some(projection) = scan.file_source.projection()
    {
        // File scans can evaluate the projection themselves. Their declared
        // constraints refer to table columns before this projection.
        let schema = scan.file_source.table_schema().table_schema();
        let columns = columns.map(|index| {
            let output = projection.as_ref().get(index?)?;
            injective_column(output.expr.as_ref(), schema.as_ref())
        });
        (&scan.constraints, schema.as_ref(), columns)
    } else {
        (source.properties().equivalence_properties().constraints(), output_schema, columns)
    };

    constraints.iter().any(|constraint| {
        let (Constraint::PrimaryKey(indices) | Constraint::Unique(indices)) = constraint;
        // Match native source analysis. A nullable UNIQUE key permits repeated nulls.
        !indices.is_empty()
            && indices.len() <= columns.len()
            && (indices.len() != 2 || indices[0] != indices[1])
            && indices.iter().all(|index| {
                columns.contains(&Some(*index)) && schema.fields().get(*index).is_some_and(|field| !field.is_nullable())
            })
    })
}

fn injective_column(expr: &dyn PhysicalExpr, schema: &Schema) -> Option<usize> {
    if let Some(index) = physical_column_index(expr, schema) {
        return Some(index);
    }
    if let Some(negative) = expr.downcast_ref::<NegativeExpr>() {
        if expr.data_type(schema).ok()?.is_signed_integer() {
            return injective_column(negative.arg().as_ref(), schema);
        }
        return None;
    }

    let binary = expr.downcast_ref::<BinaryExpr>()?;
    if !matches!(binary.op(), Operator::Plus | Operator::Minus) {
        return None;
    }
    let (input, literal) = if let Some(literal) = binary.right().downcast_ref::<Literal>() {
        (binary.left().as_ref(), literal)
    } else {
        (binary.right().as_ref(), binary.left().downcast_ref::<Literal>()?)
    };
    let input_type = input.data_type(schema).ok()?;
    // Same-width integer arithmetic either wraps bijectively or reports
    // overflow. A successful value identifies its input in both cases.
    if input_type.is_integer() && literal.value().data_type() == input_type && !literal.value().is_null() {
        return injective_column(input, schema);
    }
    None
}

fn ordinary_group_key_count(aggregate: &AggregateExec) -> Option<usize> {
    let group_by = aggregate.group_expr();
    if group_by.has_grouping_set()
        || !group_by.null_expr().is_empty()
        || !matches!(group_by.groups(), [group] if group.iter().all(|is_null| !*is_null))
    {
        return None;
    }
    let count = group_by.expr().len();
    (count != 0).then_some(count)
}

/// Whether every `(source, destination)` pair of `plan` has its reverse in
/// `plan`. The two branches of a union must read the same rows of one scan and
/// swap its endpoint columns. Above the union, only operators that keep the set
/// of endpoint pairs are allowed. `endpoints` are output positions of `plan`.
fn has_reverse_edges(plan: &dyn ExecutionPlan, endpoints: [usize; 2]) -> bool {
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        return projection_input_endpoints(projection, endpoints)
            .is_some_and(|endpoints| has_reverse_edges(projection.input().as_ref(), endpoints));
    }

    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        if ordinary_group_key_count(aggregate).is_none() || aggregate.limit_options().is_some() {
            return false;
        }
        let input_schema = aggregate.input().schema();
        let group_exprs = aggregate.group_expr().expr();
        // Every group holds one or more rows with the same endpoints, even
        // during partial aggregation. A final stage establishes uniqueness.
        return carried_columns(endpoints, |index| group_exprs.get(index).map(|(expr, _)| expr), &input_schema)
            .is_some_and(|endpoints| has_reverse_edges(aggregate.input().as_ref(), endpoints));
    }

    if let Some(union) = plan.downcast_ref::<UnionExec>() {
        let [left, right] = union.inputs().as_slice() else {
            return false;
        };
        let (Some((left_rows, left_columns)), Some((right_rows, [source, destination]))) =
            (edge_rowset(left.as_ref(), endpoints), edge_rowset(right.as_ref(), endpoints))
        else {
            return false;
        };
        return left_rows == right_rows && left_columns == [destination, source];
    }

    if let Some(child) = canonical_passthrough_child(plan) {
        return has_reverse_edges(child, endpoints);
    }

    let schema = plan.schema();
    let [Some(source), Some(destination)] = endpoints.map(|index| schema.fields().get(index).map(|field| field.name()))
    else {
        return false;
    };
    lowered_native_edge_plan(plan)
        .is_some_and(|native_plan| edge_plan_has_reverse_edges(native_plan, source, destination))
}

/// The rows a scan reads, without the columns it returns.
#[derive(Debug, PartialEq)]
enum EdgeRowset {
    Parquet {
        object_store_url: String,
        file_groups: Vec<Vec<String>>,
        /// Gives the columns of `filter` and the endpoint positions a meaning.
        table_schema: SchemaRef,
        filter: String,
    },
    /// Addresses of the column buffers in each batch of each partition. Scans
    /// of one in-memory table share them, and the compared plans keep them
    /// allocated.
    Memory(Vec<Vec<Vec<*const ()>>>),
}

/// The rows one union branch reads and the table columns its endpoints return.
fn edge_rowset(plan: &dyn ExecutionPlan, endpoints: [usize; 2]) -> Option<(EdgeRowset, [usize; 2])> {
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let endpoints = projection_input_endpoints(projection, endpoints)?;
        return edge_rowset(projection.input().as_ref(), endpoints);
    }

    if let Some(child) = canonical_passthrough_child(plan) {
        return edge_rowset(child, endpoints);
    }

    // The optimizer moves a projection into the scan, so the scan itself can
    // hold the endpoint swap and the widening casts.
    let data_source = plan.downcast_ref::<DataSourceExec>()?.data_source().as_ref() as &dyn Any;
    if let Some(memory) = data_source.downcast_ref::<MemorySourceConfig>() {
        // Two scans with the same limit can keep different rows.
        if memory.fetch().is_some() {
            return None;
        }
        let [source, destination] = match memory.projection() {
            Some(projection) => endpoints.map(|index| projection.get(index).copied()),
            None => endpoints.map(Some),
        };
        let batch_columns = |batch: &RecordBatch| {
            batch.columns().iter().map(|column| Arc::as_ptr(column).cast::<()>()).collect::<Vec<_>>()
        };
        let partitions = memory.partitions().iter();
        let rows = partitions.map(|partition| partition.iter().map(batch_columns).collect()).collect();
        return Some((EdgeRowset::Memory(rows), [source?, destination?]));
    }

    let scan = data_source.downcast_ref::<FileScanConfig>()?;
    // An extension can exclude rows of its file, and an expression adapter can
    // change the values that a column returns.
    if scan.limit.is_some()
        || scan.expr_adapter_factory.is_some()
        || scan.file_source.downcast_ref::<ParquetSource>().is_none()
        || scan.file_groups.iter().flat_map(FileGroup::files).any(|file| !file.extensions.is_empty())
    {
        return None;
    }
    let table_schema = scan.file_source.table_schema().table_schema();
    let endpoints = match scan.file_source.projection() {
        Some(projection) => {
            carried_columns(endpoints, |index| projection.as_ref().get(index).map(|output| &output.expr), table_schema)?
        },
        None => endpoints,
    };
    let file_identity =
        |file: &PartitionedFile| format!("{:?}:{:?}:{:?}", file.object_meta, file.range, file.partition_values);
    let rows = EdgeRowset::Parquet {
        object_store_url: format!("{:?}", scan.object_store_url),
        file_groups: scan.file_groups.iter().map(|group| group.files().iter().map(file_identity).collect()).collect(),
        table_schema: Arc::clone(table_schema),
        filter: format!("{:?}", scan.file_source.filter()),
    };
    Some((rows, endpoints))
}

fn projection_input_endpoints(projection: &ProjectionExec, endpoints: [usize; 2]) -> Option<[usize; 2]> {
    let schema = projection.input().schema();
    carried_columns(endpoints, |index| projection.expr().get(index).map(|output| &output.expr), &schema)
}

/// Input positions of the columns whose values the expressions at `positions`
/// return.
fn carried_columns<'a>(
    positions: [usize; 2],
    expression: impl Fn(usize) -> Option<&'a Arc<dyn PhysicalExpr>>,
    input_schema: &Schema,
) -> Option<[usize; 2]> {
    let [source, destination] = positions.map(|index| physical_column_index(expression(index)?.as_ref(), input_schema));
    Some([source?, destination?])
}

fn canonical_passthrough_child(plan: &dyn ExecutionPlan) -> Option<&dyn ExecutionPlan> {
    if plan.downcast_ref::<RepartitionExec>().is_some()
        || plan.downcast_ref::<SortExec>().is_some_and(|sort| sort.fetch().is_none())
        || matches!(plan.name(), "CoalesceBatchesExec" | "CoalescePartitionsExec") && plan.fetch().is_none()
    {
        let children = plan.children();
        if let &[child] = children.as_slice() {
            return Some(child.as_ref());
        }
    }
    None
}

fn edge_column_indices(schema: &Schema) -> Option<[usize; 2]> {
    Some([
        unique_schema_column_index(schema, CUGRAPH_EDGE_SOURCE_COLUMN)?,
        unique_schema_column_index(schema, CUGRAPH_EDGE_DESTINATION_COLUMN)?,
    ])
}

fn unique_schema_column_index(schema: &Schema, name: &str) -> Option<usize> {
    let mut indices = schema.fields().iter().enumerate().filter(|(_, field)| field.name() == name);
    let (index, _) = indices.next()?;
    indices.next().is_none().then_some(index)
}

/// The input column whose values `expr` carries unchanged: a column, or an
/// `Int32` column cast to `Int64`.
fn physical_column_index(expr: &dyn PhysicalExpr, schema: &Schema) -> Option<usize> {
    let widened = expr
        .downcast_ref::<CastExpr>()
        .filter(|cast| cast.cast_type() == &DataType::Int64)
        .map(|cast| cast.expr().as_ref())
        .filter(|input| input.data_type(schema).is_ok_and(|data_type| data_type == DataType::Int32));
    let column = widened.unwrap_or(expr).downcast_ref::<Column>()?;
    (column.index() < schema.fields().len()).then_some(column.index())
}
