//! Split of a kNN dataset that is too large for one device matrix.
//!
//! One cuDF column holds a limited number of elements, and the vectors of a
//! search are one column of rows times dimensions. A larger dataset is searched
//! in shards, and [`vector_shard_merge_plan`] merges the neighbors.
//!
//! **Ordinals.** A shard is a contiguous run of the dataset's rows in dataset
//! order, and the shards follow each other without a gap. Row `i` of shard `s`
//! is therefore row `i + rows(0) + ... + rows(s - 1)` of the dataset, where
//! `rows(t)` counts the rows that shard `t` produces. Searches add that sum to
//! the ordinals that they return. A dataset ordinal is thus independent of the
//! split and selects the same row of the unsplit dataset.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use arrow::datatypes::{DataType, Schema};

use super::{VectorDistanceMetric, VectorRelationBinding};
use crate::{
    error::{QueryError, QueryErrorCode, Result},
    expr::{BinaryOp, Expr, LiteralValue, SortExpr, SortSpec},
    plan::{
        DenseVectorBinding, NodeId, PlanNode, ProjectionOutput, QueryNode, QueryPlan, QueryPlanBuilder, RewrittenNodes,
        SchemaRef, WindowFunction, WindowSpec, rowset_fingerprint::projection_source_column,
    },
    source::{GpuResidentSource, LocalParquetSource, SourceColumnRef, SourceNode},
};

const RANK_COLUMN: &str = "rank";
const MERGED_RANK_COLUMN: &str = "__algeon_merged_rank";

/// One part of a split dataset.
#[derive(Debug, Clone)]
pub struct VectorDatasetShard {
    /// The dataset plan, reading only the row groups of this shard.
    pub plan: QueryPlan,
    /// Rows of those row groups without deleted rows. A predicate in the plan
    /// can remove more of them.
    pub source_rows: u64,
}

/// Splits the dataset that `plan` produces into shards of at most
/// `max_elements` vector elements.
///
/// Shards are filled in dataset order with whole Parquet row groups, each up to
/// the limit. The split depends only on the row groups and their sizes, and
/// rows that are appended to the dataset leave every full shard as it is. A
/// row group above the limit is a shard of its own, which the scan rejects.
/// Rows that a predicate or a delete removes still count.
///
/// Returns `None` when the dataset fits into one shard, or when its rows cannot
/// be assigned to row groups: a source is not Parquet with known row counts,
/// is read twice, or has an operator other than a filter, a projection or an
/// ordered union above it.
pub fn vector_dataset_shards(
    plan: &QueryPlan,
    dataset: &VectorRelationBinding,
    max_elements: u64,
) -> Result<Option<Vec<VectorDatasetShard>>> {
    let Some(width) = VectorWidth::of(plan.output_schema(), &dataset.vector) else {
        return Ok(None);
    };
    let mut row_groups = Vec::new();
    if collect_row_groups(plan, plan.root_id(), &width, &mut row_groups).is_none() {
        return Ok(None);
    }
    let ranges = shard_ranges(&row_groups, max_elements);
    if ranges.len() < 2 {
        return Ok(None);
    }
    split_plan(plan, &row_groups, ranges).map(Some)
}

/// Splits `columns`, which reads other columns of the rows of `plan`, at the
/// rows where [`vector_dataset_shards`] splits `plan`.
///
/// Row `i` of a part is then row `i` of the shard with the same number. Returns
/// `None` when `plan` is not split, or when the two plans do not read the same
/// row groups in the same order.
pub fn vector_dataset_column_shards(
    columns: &QueryPlan,
    plan: &QueryPlan,
    dataset: &VectorRelationBinding,
    max_elements: u64,
) -> Result<Option<Vec<VectorDatasetShard>>> {
    let Some(width) = VectorWidth::of(plan.output_schema(), &dataset.vector) else {
        return Ok(None);
    };
    let (mut dataset_groups, mut column_groups) = (Vec::new(), Vec::new());
    let collected = collect_row_groups(plan, plan.root_id(), &width, &mut dataset_groups)
        .and_then(|()| collect_row_groups(columns, columns.root_id(), &VectorWidth::PerRow(0), &mut column_groups));
    let same_row_groups = dataset_groups.len() == column_groups.len()
        && dataset_groups
            .iter()
            .zip(&column_groups)
            .all(|(dataset, column)| (dataset.row_group, dataset.rows) == (column.row_group, column.rows));
    let ranges = shard_ranges(&dataset_groups, max_elements);
    if collected.is_none() || !same_row_groups || ranges.len() < 2 {
        return Ok(None);
    }
    split_plan(columns, &column_groups, ranges).map(Some)
}

/// Rows that `plan` produces, or `None` when a predicate selects among them or
/// the Parquet footers do not state them.
pub fn vector_dataset_rows(plan: &QueryPlan) -> Option<u64> {
    let selects_rows = |node: &QueryNode| match &node.kind {
        PlanNode::Filter(_) => true,
        PlanNode::Source(source) => {
            matches!(source.as_ref(), SourceNode::LocalParquet(source) if source.reader_predicate.is_some())
        },
        _ => false,
    };
    if plan.nodes().iter().any(selects_rows) {
        return None;
    }
    let mut row_groups = Vec::new();
    collect_row_groups(plan, plan.root_id(), &VectorWidth::PerRow(0), &mut row_groups)?;
    row_groups.iter().try_fold(0_u64, |rows, group| rows.checked_add(group.rows))
}

/// Estimates the device bytes of `rows` of the rows that `plan` reads from the
/// Parquet footers. Returns `None` when the footers do not describe the columns.
pub fn vector_dataset_column_bytes(plan: &QueryPlan, rows: u64) -> Option<u64> {
    let (mut read_rows, mut bytes) = (0_u64, 0_u64);
    for node in plan.nodes() {
        let PlanNode::Source(source) = &node.kind else { continue };
        let SourceNode::LocalParquet(source) = source.as_ref() else { return None };
        for file in &source.files {
            let (file_rows, decoded) = (file.row_group_rows.as_ref()?, file.row_group_decoded_bytes.as_ref()?);
            for row_group in file.selected_or_all_row_groups(file_rows.len()) {
                read_rows = read_rows.checked_add(*file_rows.get(row_group)?)?;
                bytes = bytes.checked_add(*decoded.get(row_group)?)?;
            }
        }
    }
    u64::try_from((u128::from(bytes) * u128::from(rows)).checked_div(u128::from(read_rows))?).ok()
}

/// One plan for each range of `row_groups`, which are those of `plan`.
fn split_plan(plan: &QueryPlan, row_groups: &[RowGroup], ranges: Vec<Range<usize>>) -> Result<Vec<VectorDatasetShard>> {
    ranges
        .into_iter()
        .map(|range| {
            let shard = &row_groups[range];
            Ok(VectorDatasetShard {
                plan: plan_over_row_groups(plan, row_groups, shard)?,
                source_rows: shard.iter().map(|group| group.rows).sum(),
            })
        })
        .collect()
}

/// How many elements the vectors of a relation hold.
enum VectorWidth {
    PerRow(u64),
    /// Variable-width list column, whose elements the Parquet footer counts.
    ListColumn(String),
}

impl VectorWidth {
    fn of(schema: &Schema, vector: &DenseVectorBinding) -> Option<Self> {
        let column = match vector {
            DenseVectorBinding::Columns(columns) => return Some(Self::PerRow(columns.len() as u64)),
            DenseVectorBinding::VectorColumn(column) => column,
        };
        match schema.field_with_name(column).ok()?.data_type() {
            DataType::FixedSizeList(_, dimension) => u64::try_from(*dimension).ok().map(Self::PerRow),
            DataType::List(_) | DataType::LargeList(_) => Some(Self::ListColumn(column.clone())),
            _ => None,
        }
    }

    fn try_map(&self, map: impl Fn(&str) -> Option<String>) -> Option<Self> {
        match self {
            Self::PerRow(elements) => Some(Self::PerRow(*elements)),
            Self::ListColumn(column) => map(column).map(Self::ListColumn),
        }
    }
}

struct RowGroup {
    source: NodeId,
    file: usize,
    row_group: usize,
    rows: u64,
    elements: u64,
}

/// Appends the row groups below `node_id` in the order in which their rows
/// reach its output.
fn collect_row_groups(
    plan: &QueryPlan,
    node_id: NodeId,
    width: &VectorWidth,
    row_groups: &mut Vec<RowGroup>,
) -> Option<()> {
    let node = plan.node(node_id)?;
    match &node.kind {
        PlanNode::Source(source) => match source.as_ref() {
            // One selection per source node cannot place its row groups twice.
            SourceNode::LocalParquet(source) if row_groups.iter().all(|group| group.source != node_id) => {
                collect_source_row_groups(source, node_id, width, row_groups)
            },
            _ => None,
        },
        PlanNode::Filter(filter) => collect_row_groups(plan, filter.input, width, row_groups),
        PlanNode::Projection(projection) => {
            let width = width.try_map(|column| projection_source_column(projection, column))?;
            collect_row_groups(plan, projection.input, &width, row_groups)
        },
        PlanNode::Union(union) => union.inputs.iter().try_for_each(|input| {
            // A union binds its inputs by position.
            let input_schema = plan.node(*input)?.output_schema();
            let width = width.try_map(|column| {
                let index = node.output_schema().index_of(column).ok()?;
                Some(input_schema.fields().get(index)?.name().clone())
            })?;
            collect_row_groups(plan, *input, &width, row_groups)
        }),
        _ => None,
    }
}

fn collect_source_row_groups(
    source: &LocalParquetSource,
    node_id: NodeId,
    width: &VectorWidth,
    row_groups: &mut Vec<RowGroup>,
) -> Option<()> {
    if source.scan_limit.is_some() || source.read_columns.is_empty() || source.is_count_star_probe_source() {
        return None;
    }
    let list_column = match width {
        VectorWidth::PerRow(_) => None,
        VectorWidth::ListColumn(column) => match source.source_column_ref(column)? {
            SourceColumnRef::File(index) => Some(index),
            SourceColumnRef::Partition(_) | SourceColumnRef::MissingNull(_) => return None,
        },
    };
    for (file_index, file) in source.files.iter().enumerate() {
        let group_rows = file.row_group_rows.as_ref()?;
        let list_elements = match list_column {
            Some(column) => Some(file.list_elements.get(&column)?),
            None => None,
        };
        let mut group_starts = Vec::with_capacity(group_rows.len());
        let mut file_rows = 0_u64;
        for rows in group_rows {
            group_starts.push(file_rows);
            file_rows = file_rows.checked_add(*rows)?;
        }
        for row_group in file.selected_or_all_row_groups(group_rows.len()) {
            let (start, rows) = (*group_starts.get(row_group)?, *group_rows.get(row_group)?);
            let excluded = file.excluded_rows.as_ref().map_or(0, |excluded| excluded.count_within(start..start + rows));
            let elements = match (width, list_elements) {
                (VectorWidth::PerRow(elements), _) => rows.checked_mul(*elements)?,
                (VectorWidth::ListColumn(_), Some(elements)) => *elements.get(row_group)?,
                (VectorWidth::ListColumn(_), None) => return None,
            };
            row_groups.push(RowGroup { source: node_id, file: file_index, row_group, rows: rows - excluded, elements });
        }
    }
    Some(())
}

fn shard_ranges(row_groups: &[RowGroup], max_elements: u64) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut elements) = (0, 0_u64);
    for (index, group) in row_groups.iter().enumerate() {
        if index > start && elements.saturating_add(group.elements) > max_elements {
            ranges.push(start..index);
            (start, elements) = (index, 0);
        }
        elements = elements.saturating_add(group.elements);
    }
    ranges.push(start..row_groups.len());
    ranges
}

/// `plan` with the sources of `dataset` reading only the row groups in `shard`.
fn plan_over_row_groups(plan: &QueryPlan, dataset: &[RowGroup], shard: &[RowGroup]) -> Result<QueryPlan> {
    let mut selections = BTreeMap::<(NodeId, usize), Vec<usize>>::new();
    for group in shard {
        selections.entry((group.source, group.file)).or_default().push(group.row_group);
    }
    let mut nodes = plan.nodes().to_vec();
    for node in &mut nodes {
        let node_id = node.id;
        if !dataset.iter().any(|group| group.source == node_id) {
            continue;
        }
        if let PlanNode::Source(source) = &mut node.kind
            && let SourceNode::LocalParquet(source) = source.as_mut()
        {
            for (file_index, file) in source.files.iter_mut().enumerate() {
                file.row_groups = Some(selections.remove(&(node_id, file_index)).unwrap_or_default());
            }
            source.refresh_diagnostics();
        }
    }
    plan.rewrite(RewrittenNodes::refined_sources(nodes, plan.root_id()))
}

/// Plans the merge of the kNN results of all shards into the `k` nearest
/// neighbors of each query.
///
/// Each input is a kNN result with the schema `output_schema`, and its
/// `neighbor_ordinal` counts the rows of the whole dataset. Neighbors at equal
/// distance are ordered by that ordinal, like those of a single search.
pub fn vector_shard_merge_plan(
    input_names: impl IntoIterator<Item = String>,
    k: usize,
    metric: VectorDistanceMetric,
    output_schema: &SchemaRef,
) -> Result<QueryPlan> {
    let mut builder = QueryPlanBuilder::new();
    let inputs = input_names
        .into_iter()
        .map(|name| {
            builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(name, Arc::clone(output_schema))))
        })
        .collect();
    let union = builder.add_union(inputs, Arc::clone(output_schema))?;
    let nearest_first = [
        SortExpr::new(Expr::column("distance"), metric == VectorDistanceMetric::InnerProduct, false),
        SortExpr::new(Expr::column("neighbor_ordinal"), false, false),
    ];
    let query = Expr::column("query_ordinal");
    let sorted = builder.add_sort(
        union,
        SortSpec::new([SortExpr::new(query.clone(), false, false)].into_iter().chain(nearest_first.clone()).collect()),
    )?;
    let ranked = builder.add_window(
        sorted,
        WindowSpec::new(vec![query], nearest_first.to_vec(), vec![WindowFunction::row_number(MERGED_RANK_COLUMN)]),
    )?;
    let k = u64::try_from(k).map_err(|_| {
        QueryError::new(QueryErrorCode::SizeOverflow, "query_engine.plan.vector_shard_merge", "k exceeds UInt64")
    })?;
    let nearest = builder.add_filter(
        ranked,
        Expr::binary(Expr::column(MERGED_RANK_COLUMN), BinaryOp::LtEq, Expr::literal(LiteralValue::UInt64(k))),
    )?;
    let outputs = output_schema
        .fields()
        .iter()
        .map(|field| {
            let value = if field.name() == RANK_COLUMN {
                Expr::cast(Expr::column(MERGED_RANK_COLUMN), field.data_type().clone())
            } else {
                Expr::column(field.name())
            };
            ProjectionOutput::new(value, field.as_ref().clone())
        })
        .collect();
    let merged = builder.add_projection(nearest, outputs)?;
    builder.finish_with_host_sink_schema(merged, Arc::clone(output_schema))
}
