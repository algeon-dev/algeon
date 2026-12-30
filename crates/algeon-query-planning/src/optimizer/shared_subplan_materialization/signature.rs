//! Family signatures for repeated aggregates.
//!
//! Two fingerprints describe each local Parquet source. The rowset fingerprint
//! covers what rows the source can produce: files, row groups, partition and
//! missing columns, scan limits. The abstract fingerprint adds what the source
//! reads and emits. Both wildcard the reader predicate, and each has an exact
//! twin that includes it. A grouped family keys on abstract fingerprints, so
//! members must read the same columns, and on the operators between the
//! aggregate and its sources, so a filter, join or computed projection that
//! differs between members keeps them apart while the names projections give
//! values that other projections read do not; a scalar filtered family keys on rowset
//! fingerprints, because its rewrite re-reads the source with the union of the
//! branches' columns. Signature strings are compared for equality only and are
//! never shown in reports except through `family_key`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use arrow::datatypes::{Field, Schema};

use super::{
    expr_helpers::{scalar_count_star_aggregate_expr, scalar_count_star_expr, scalar_filtered_aggregate_supported},
    lineage::materialized_column_lineage,
    rewrite::scalar_materialization_input_shape,
    source_widening::{local_parquet_source_node_occurrences_are_unique, scalar_source_occurrences_are_unique},
};
use crate::{
    expr::{AggregateExpr, AggregateFunction, AggregateSpec, CaseWhen, ColumnQualifier, Expr},
    optimizer::{
        access::projection_only_selects_columns,
        lineage::{peel_outer_alias, substitute_columns_through_projection},
        predicate_factoring::{GroupKeyDefinition, GroupKeyOutput},
    },
    plan::{JoinNode, JoinSide, JoinSpec, NodeId, PlanNode, ProjectionNode, ProjectionOutput, QueryPlan},
    source::{
        ExcludedRows, LocalParquetFile, LocalParquetSource, ParquetReaderDecimalType, ParquetSourceLocation,
        ResolvedParquetSource, SourceColumnRef, SourceNode,
    },
    util::{fnv1a64, sum_optional_u64},
};

/// One aggregate node described for family matching and rewrite planning.
#[derive(Debug, Clone)]
pub(super) struct AggregateMaterializationSignature {
    pub(super) aggregate_node_id: NodeId,
    /// Group outputs, by source fingerprint, that are a column the source
    /// emits unchanged under the same name. A grouped branch predicate is
    /// restated after the aggregate over these.
    pub(super) post_aggregate_group_keys_by_source: BTreeMap<String, Vec<GroupKeyOutput>>,
    /// Hash of the family signature: group keys, aggregate expressions, input
    /// operators and predicate-wildcarded sources (grouped), or input shape
    /// and rowsets (scalar). Equal keys mean the aggregates differ at most in
    /// reader predicates.
    pub(super) family_key: String,
    pub(super) group_exprs: Vec<String>,
    pub(super) aggregate_exprs: Vec<String>,
    pub(super) aggregate_expr_specs: Vec<AggregateExpr>,
    /// Per source, the fingerprint the family kind keys on, in fingerprint
    /// order.
    pub(super) source_fingerprints: Vec<String>,
    /// Whether every local Parquet source below the aggregate occurs once in
    /// the subtree; a source read twice could not be widened for one branch
    /// without changing the other read.
    pub(super) source_occurrences_unique: bool,
    pub(super) source_predicates: Vec<SourcePredicateSignature>,
    pub(super) source_columns: BTreeMap<String, BTreeMap<String, SourceColumnMaterialization>>,
    /// Sources with their reader predicates; members with equal values are
    /// exact duplicates and are counted as one variant in reports.
    pub(super) exact_source_signature: String,
    pub(super) source_bytes: Option<u64>,
    pub(super) source_rows: Option<u64>,
}

/// Describes the aggregate at `aggregate_node_id`, or `None` when its input
/// reads no local Parquet source or the scalar input shape has an operator
/// the scalar rewrite cannot clone.
pub(super) fn aggregate_materialization_signature(
    plan: &QueryPlan,
    aggregate_node_id: NodeId,
    input: NodeId,
    spec: &AggregateSpec,
) -> Option<AggregateMaterializationSignature> {
    let mut sources = Vec::new();
    collect_local_parquet_sources(plan, input, &mut BTreeSet::new(), &mut sources);
    if sources.is_empty() {
        return None;
    }
    sources.sort_by(|left, right| left.abstract_fingerprint.cmp(&right.abstract_fingerprint));

    let scalar_filtered_family = spec.group_exprs.is_empty() && scalar_filtered_aggregate_supported(spec);
    let source_occurrences_unique = if scalar_filtered_family {
        scalar_source_occurrences_are_unique(plan, input)?
    } else {
        local_parquet_source_node_occurrences_are_unique(plan, input)?
    };
    let source_fingerprints = sources
        .iter()
        .map(|source| {
            if scalar_filtered_family { source.rowset_fingerprint.clone() } else { source.abstract_fingerprint.clone() }
        })
        .collect::<Vec<_>>();
    let exact_source_signature = sources
        .iter()
        .map(|source| {
            if scalar_filtered_family {
                source.exact_rowset_fingerprint.as_str()
            } else {
                source.exact_fingerprint.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join("|");
    let source_bytes = sum_optional_u64(sources.iter().map(|source| source.selected_source_bytes));
    let source_rows = sum_optional_u64(sources.iter().map(|source| source.selected_rows));
    let group_exprs = spec.group_exprs.iter().map(ToString::to_string).collect::<Vec<_>>();
    let aggregate_exprs =
        spec.aggr_exprs.iter().map(|expr| aggregate_expr_signature(plan, input, expr)).collect::<Vec<_>>();
    let post_aggregate_group_keys_by_source =
        post_aggregate_group_keys_by_source(plan, input, plan.node(aggregate_node_id)?.output_schema(), spec);
    let source_predicates = sources
        .iter()
        .map(|source| SourcePredicateSignature {
            abstract_fingerprint: if scalar_filtered_family {
                source.rowset_fingerprint.clone()
            } else {
                source.abstract_fingerprint.clone()
            },
            predicate: source.predicate.clone(),
        })
        .collect::<Vec<_>>();
    let mut source_columns = BTreeMap::<String, BTreeMap<String, SourceColumnMaterialization>>::new();
    for source in &sources {
        let fingerprint = if scalar_filtered_family {
            source.rowset_fingerprint.clone()
        } else {
            source.abstract_fingerprint.clone()
        };
        source_columns.entry(fingerprint).or_default().extend(source.columns.clone());
    }
    // A family of count-star aggregates reads no value column, so a
    // projection below it may be dropped from the input shape as long as at
    // least one member counts through a projected column and so still needs
    // the projection's row set.
    let scalar_count_star_family = scalar_filtered_family
        && spec.aggr_exprs.iter().all(|expr| {
            expr.function == AggregateFunction::Count
                && !expr.distinct
                && scalar_count_star_aggregate_expr(plan, input, &expr.expr)
        });
    let allow_column_projection_elision =
        scalar_count_star_family && spec.aggr_exprs.iter().any(|expr| !scalar_count_star_expr(&expr.expr));
    let scalar_input_shape = if scalar_filtered_family {
        Some(scalar_materialization_input_shape(plan, input, allow_column_projection_elision)?)
    } else {
        None
    };
    let family_signature = if scalar_filtered_family {
        format!(
            "scalar_filtered;input_shape={};sources={}",
            scalar_input_shape.as_deref().unwrap_or(""),
            source_fingerprints.join("|")
        )
    } else {
        // Every member reads the representative's aggregate, so members must
        // compute the same rows apart from the reader predicates the rewrite
        // factors. Over projections and sorts of one source, the canonical
        // expressions already name source columns; any other input must match
        // operator for operator.
        let read = aggregate_read_columns(spec);
        let input_shape = if matches!(read, ReadColumns::Named(_))
            && aggregate_alias_canonicalization_input_is_rowset_preserving(plan, input)
        {
            "source_columns".to_string()
        } else {
            grouped_input_shape(plan, input, &read)?
        };
        let canonical_group_exprs =
            spec.group_exprs.iter().map(|expr| aggregate_input_expr_signature(plan, input, expr)).collect::<Vec<_>>();
        format!(
            "groups={};canonical_groups={};aggr={};input={input_shape};sources={}",
            group_exprs.join(","),
            canonical_group_exprs.join(","),
            aggregate_exprs.join(","),
            source_fingerprints.join("|")
        )
    };
    let family_key = format!("shared-subplan-v1-fnv64-{:016x}", fnv1a64(family_signature.as_bytes()));

    Some(AggregateMaterializationSignature {
        aggregate_node_id,
        post_aggregate_group_keys_by_source,
        family_key,
        group_exprs,
        aggregate_exprs,
        aggregate_expr_specs: spec.aggr_exprs.clone(),
        source_fingerprints,
        source_occurrences_unique,
        source_predicates,
        source_columns,
        exact_source_signature,
        source_bytes,
        source_rows,
    })
}

/// Columns of a node's output that the operators above it read.
enum ReadColumns {
    /// Every column, by name and position, and the row order: an operator
    /// above depends on more than the named values.
    All,
    /// Only these columns, and only as an unordered set of rows.
    Named(BTreeSet<String>),
}

/// The columns a grouped aggregate reads, or [`ReadColumns::All`] when one of
/// its functions depends on input order. Floating statistical aggregates
/// replay DataFusion's input order to stay bit-exact.
fn aggregate_read_columns(spec: &AggregateSpec) -> ReadColumns {
    let reads_row_order =
        |function: AggregateFunction| function.is_floating_statistical() || function.is_order_sensitive();
    if spec.aggr_exprs.iter().any(|aggregate| reads_row_order(aggregate.function)) {
        return ReadColumns::All;
    }
    let exprs = spec.group_exprs.iter().chain(spec.aggr_exprs.iter().flat_map(AggregateExpr::input_exprs));
    ReadColumns::Named(exprs.flat_map(Expr::columns).map(|column| column.name().to_string()).collect())
}

/// Operator structure below a grouped aggregate, with each local Parquet
/// source reduced to its predicate-wildcarded abstract fingerprint.
///
/// While only named columns of an unordered row set are read, the shape
/// describes those columns and nothing else: sorts and projections that only
/// select columns are left out, a join keeps its type, keys, residual
/// predicate and null equality plus the output columns read above it (with
/// the side and input column each comes from), a filter adds the columns it
/// reads, and a computed projection keeps the outputs read above it, each
/// restated through the projections and sorts below it over the columns of
/// the first other operator (`read_outputs_below_projections`). Branches over
/// the same rows differ in column pruning, in physical join choices that order
/// the output (TPC-DS q27's rollup branches), and in the names projections give
/// intermediate values (the `__common_expr_N` aliases DataFusion numbers per
/// inlined CTE copy); none of these reaches a read column. A filter or join
/// that reads such a name still keys on the name, so copies that differ there
/// stay apart. Below an operator that depends on order or positions (a limit,
/// window or union), and below anything else, the shape is exact operator for
/// operator.
fn grouped_input_shape(plan: &QueryPlan, node_id: NodeId, read: &ReadColumns) -> Option<String> {
    let ReadColumns::Named(read) = read else {
        return exact_input_shape(plan, node_id);
    };
    let node = plan.node(node_id)?;
    let (fingerprint, inputs) = match &node.kind {
        PlanNode::Source(_) => return exact_input_shape(plan, node_id),
        PlanNode::Sort(sort) => return grouped_input_shape(plan, sort.input, &ReadColumns::Named(read.clone())),
        PlanNode::Projection(projection) if projection_only_selects_columns(projection) => {
            return grouped_input_shape(plan, projection.input, &ReadColumns::Named(read.clone()));
        },
        PlanNode::Projection(projection) => {
            let (below, outputs) = read_outputs_below_projections(plan, projection, read)?;
            let input_read = outputs
                .iter()
                .flat_map(|output| output.expr.columns())
                .map(|column| column.name().to_string())
                .collect();
            (
                PlanNode::Projection(ProjectionNode::new(below, outputs)).detached_fingerprint(),
                vec![(below, ReadColumns::Named(input_read))],
            )
        },
        PlanNode::Filter(filter) => {
            let mut input_read = read.clone();
            input_read.extend(filter.predicate.columns().map(|column| column.name().to_string()));
            (node.kind.detached_fingerprint(), vec![(filter.input, ReadColumns::Named(input_read))])
        },
        PlanNode::Join(join) => {
            let spec = &join.spec;
            let mut outputs = spec
                .output_projection
                .iter()
                .filter(|output| read.contains(&output.output_name))
                .cloned()
                .collect::<Vec<_>>();
            outputs.sort_by(|left, right| left.output_name.cmp(&right.output_name));
            let mut side_reads = [BTreeSet::new(), BTreeSet::new()];
            for output in &outputs {
                let side = usize::from(output.side == JoinSide::Right);
                side_reads[side].insert(output.column.name().to_string());
            }
            for key in &spec.keys {
                side_reads[0].insert(key.left.name().to_string());
                side_reads[1].insert(key.right.name().to_string());
            }
            for column in spec.residual_predicate.iter().flat_map(Expr::columns) {
                match column.qualifier() {
                    Some(ColumnQualifier::Input { index }) if *index < 2 => {
                        side_reads[*index].insert(column.name().to_string());
                    },
                    _ => side_reads.iter_mut().for_each(|side| {
                        side.insert(column.name().to_string());
                    }),
                }
            }
            let mut rows = JoinSpec::new(spec.join_type.clone(), spec.keys.clone())
                .with_null_equality(spec.null_equality)
                .with_output_projection(outputs);
            if let Some(predicate) = &spec.residual_predicate {
                rows = rows.with_residual_predicate(predicate.clone());
            }
            let [left_read, right_read] = side_reads;
            (
                PlanNode::Join(JoinNode { inputs: join.inputs, spec: rows }).detached_fingerprint(),
                vec![(join.inputs[0], ReadColumns::Named(left_read)), (join.inputs[1], ReadColumns::Named(right_read))],
            )
        },
        _ => return exact_input_shape(plan, node_id),
    };
    let inputs = inputs
        .iter()
        .map(|(input, input_read)| grouped_input_shape(plan, *input, input_read))
        .collect::<Option<Vec<_>>>()?;
    Some(format!("{fingerprint}({})", inputs.join(",")))
}

/// The outputs of `projection` named in `read`, sorted by name and without
/// outer aliases, each restated over the columns of the first node below the
/// projections and sorts under `projection`, which is returned with them.
/// Projections and sorts keep the row set, so the restated outputs compute
/// the same values from that node. The restatement ends at a projection whose
/// outputs repeat a name, and before any projection while an output reads a
/// qualified column, which substitution leaves untouched; the shape then
/// describes that projection on its own.
fn read_outputs_below_projections(
    plan: &QueryPlan,
    projection: &ProjectionNode,
    read: &BTreeSet<String>,
) -> Option<(NodeId, Vec<ProjectionOutput>)> {
    let mut outputs = projection
        .outputs
        .iter()
        .filter(|output| read.contains(output.field.name()))
        .map(|output| ProjectionOutput::new(peel_outer_alias(output.expr.clone()), output.field.clone()))
        .collect::<Vec<_>>();
    outputs.sort_by(|left, right| left.field.name().cmp(right.field.name()));
    let mut below = projection.input;
    loop {
        match &plan.node(below)?.kind {
            PlanNode::Sort(sort) => below = sort.input,
            PlanNode::Projection(_)
                if outputs.iter().any(|output| output.expr.columns().any(|column| column.qualifier().is_some())) =>
            {
                break;
            },
            PlanNode::Projection(inner) => {
                let Some(restated) = outputs
                    .iter()
                    .map(|output| {
                        substitute_columns_through_projection(output.expr.clone(), inner)
                            .map(|expr| ProjectionOutput::new(expr, output.field.clone()))
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    break;
                };
                outputs = restated;
                below = inner.input;
            },
            _ => break,
        }
    }
    Some((below, outputs))
}

/// Operator-for-operator shape of the subtree at `node_id`, with each local
/// Parquet source reduced to its predicate-wildcarded abstract fingerprint.
fn exact_input_shape(plan: &QueryPlan, node_id: NodeId) -> Option<String> {
    let node = plan.node(node_id)?;
    if let PlanNode::Source(source) = &node.kind
        && let SourceNode::LocalParquet(source) = source.as_ref()
    {
        let fingerprint = local_source_materialization_signature(source).abstract_fingerprint;
        return Some(format!("local_parquet({fingerprint})"));
    }
    let inputs = node.input_ids().iter().map(|input| exact_input_shape(plan, *input)).collect::<Option<Vec<_>>>()?;
    Some(format!("{}({})", node.kind.detached_fingerprint(), inputs.join(",")))
}

/// Group outputs that are a source column under the same name, keyed by that
/// source's abstract fingerprint. A predicate over such a column selects the
/// same groups before or after the aggregate.
fn post_aggregate_group_keys_by_source(
    plan: &QueryPlan,
    input: NodeId,
    output_schema: &Arc<Schema>,
    spec: &AggregateSpec,
) -> BTreeMap<String, Vec<GroupKeyOutput>> {
    let mut outputs = BTreeMap::<String, Vec<GroupKeyOutput>>::new();
    for (expr, field) in spec.group_exprs.iter().zip(output_schema.fields().iter()) {
        let Some(column) = simple_group_column_name(expr) else {
            continue;
        };
        if field.name() != column {
            continue;
        }
        let Some(lineage) = materialized_column_lineage(plan, input, column) else {
            continue;
        };
        if lineage.source_column == column {
            outputs.entry(lineage.source_fingerprint).or_default().push(GroupKeyOutput {
                output: column.to_string(),
                definition: GroupKeyDefinition::Column(column.to_string()),
            });
        }
    }
    outputs
}

fn simple_group_column_name(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Column(column) => Some(column.name()),
        Expr::Alias { expr, alias } => {
            let Expr::Column(column) = expr.as_ref() else {
                return None;
            };
            (alias == column.name()).then_some(alias.as_str())
        },
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(super) struct MaterializedColumnLineage {
    pub(super) source_fingerprint: String,
    pub(super) source_column: String,
}

/// One local Parquet source as the family signature sees it. See the module
/// doc for how the four fingerprints relate.
#[derive(Debug, Clone)]
pub(super) struct LocalSourceMaterializationSignature {
    pub(super) rowset_fingerprint: String,
    pub(super) exact_rowset_fingerprint: String,
    pub(super) abstract_fingerprint: String,
    pub(super) exact_fingerprint: String,
    pub(super) predicate: Option<Expr>,
    pub(super) selected_source_bytes: Option<u64>,
    /// Selected row-group rows when footer statistics are known, otherwise
    /// the source's `max_rows` cap.
    pub(super) selected_rows: Option<u64>,
    /// Read columns with the file index and field a widened source needs to
    /// add them.
    pub(super) columns: BTreeMap<String, SourceColumnMaterialization>,
}

#[derive(Debug, Clone)]
pub(super) struct SourcePredicateSignature {
    pub(super) abstract_fingerprint: String,
    pub(super) predicate: Option<Expr>,
}

#[derive(Debug, Clone)]
pub(super) struct SourceColumnMaterialization {
    pub(super) name: String,
    pub(super) file_index: usize,
    pub(super) source_ref: SourceColumnRef,
    pub(super) field: Field,
}

/// Appends every local Parquet source below `node_id`, each once, in
/// traversal order; callers sort by fingerprint before comparing.
pub(super) fn collect_local_parquet_sources(
    plan: &QueryPlan,
    node_id: NodeId,
    visited: &mut BTreeSet<NodeId>,
    sources: &mut Vec<LocalSourceMaterializationSignature>,
) {
    if !visited.insert(node_id) {
        return;
    }
    let Some(node) = plan.node(node_id) else {
        return;
    };
    match &node.kind {
        PlanNode::Source(source) => {
            if let SourceNode::LocalParquet(source) = source.as_ref() {
                sources.push(local_source_materialization_signature(source));
            }
        },
        _ => {
            for input in node.input_ids() {
                collect_local_parquet_sources(plan, *input, visited, sources);
            }
        },
    }
}

pub(super) fn local_source_materialization_signature(
    source: &LocalParquetSource,
) -> LocalSourceMaterializationSignature {
    let mut file_signatures = source.files.iter().map(file_signature).collect::<Vec<_>>();
    file_signatures.sort();
    let files = file_signatures.join("+");
    let read_columns = source.read_columns.join(",");
    let projected_output_columns = source.projected_output_columns.join(",");
    let pure_filter_columns = source.pure_filter_columns.join(",");
    let partition_columns = source
        .partition_columns
        .iter()
        .map(|column| format!("{}:{:?}:nullable={}", column.name, column.data_type, column.nullable))
        .collect::<Vec<_>>()
        .join(",");
    let missing_columns = source
        .missing_columns
        .iter()
        .map(|column| format!("{}:{:?}:nullable={}", column.name, column.data_type, column.nullable))
        .collect::<Vec<_>>()
        .join(",");
    let rowset_common = format!(
        "files={files};partition={partition_columns};missing={missing_columns};scan_limit={};max_rows={}",
        source.scan_limit.map_or_else(|| "none".to_string(), |limit| limit.to_string()),
        source.max_rows.map_or_else(|| "none".to_string(), |rows| rows.to_string())
    );
    let common = format!(
        "{rowset_common};read={read_columns};projected={projected_output_columns};pure_filter={pure_filter_columns};unique_keys={:?}",
        source.unique_key_columns,
    );
    let predicate = source.reader_predicate.as_ref().map_or_else(|| "none".to_string(), ToString::to_string);
    let selected_source_bytes =
        source.diagnostics.selected_row_group_stats.as_ref().and_then(|stats| stats.selected_source_bytes());
    let selected_rows = source
        .diagnostics
        .selected_row_group_stats
        .as_ref()
        .and_then(|stats| stats.selected_rows)
        .or_else(|| source.max_rows.and_then(|rows| u64::try_from(rows).ok()));
    let columns = source
        .read_columns
        .iter()
        .zip(source.read_column_file_indices.iter())
        .filter_map(|(column, file_index)| {
            let field = source.schema.field_with_name(column).ok()?.as_ref().clone();
            let source_ref = source.source_column_ref(column)?;
            Some((
                column.clone(),
                SourceColumnMaterialization { name: column.clone(), file_index: *file_index, source_ref, field },
            ))
        })
        .collect();

    LocalSourceMaterializationSignature {
        rowset_fingerprint: format!("{rowset_common};predicate=*"),
        exact_rowset_fingerprint: format!("{rowset_common};predicate={predicate}"),
        abstract_fingerprint: format!("{common};predicate=*"),
        exact_fingerprint: format!("{common};predicate={predicate}"),
        predicate: source.reader_predicate.clone(),
        selected_source_bytes,
        selected_rows,
        columns,
    }
}

pub(super) fn source_column_ref_signature(source_ref: SourceColumnRef) -> String {
    match source_ref {
        SourceColumnRef::File(index) => format!("file:{index}"),
        SourceColumnRef::Partition(index) => format!("partition:{index}"),
        SourceColumnRef::MissingNull(index) => format!("missing_null:{index}"),
    }
}

fn file_signature(file: &LocalParquetFile) -> String {
    let partition_values = file.partition_values.iter().map(|value| format!("{value:?}")).collect::<Vec<_>>().join(",");
    format!(
        "stable_id={};location={};resolved_contract={};reader_decimal_contract={};row_groups={};row_group_rows={};partition_values={};excluded_rows={}",
        file.location.diagnostic_stable_id(file.stable_id.as_str()),
        location_signature(&file.location),
        resolved_source_contract_signature(&file.resolved_source),
        reader_decimal_contract_signature(&file.reader_decimal_types),
        file.row_groups
            .as_ref()
            .map(|row_groups| row_groups.iter().map(|value| value.to_string()).collect::<Vec<_>>().join(","))
            .unwrap_or_else(|| "all".to_string()),
        row_group_rows_signature(file),
        partition_values,
        file.excluded_rows.as_ref().map_or_else(|| "none".to_string(), ExcludedRows::digest_hex),
    )
}

/// Footer row counts of the file's groups. A count read from metadata
/// subtracts each group's deleted rows here, so the counts are part of the
/// rowset.
pub(super) fn row_group_rows_signature(file: &LocalParquetFile) -> String {
    file.row_group_rows.as_ref().map_or_else(
        || "unknown".to_string(),
        |rows| rows.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
    )
}

fn location_signature(location: &ParquetSourceLocation) -> String {
    match location {
        ParquetSourceLocation::LocalPath(path) => format!("local:{}", path.display()),
        ParquetSourceLocation::ObjectStoreUri { .. } => location.diagnostic_location(),
    }
}

fn reader_decimal_contract_signature(reader_decimal_types: &[ParquetReaderDecimalType]) -> String {
    let mut output = String::new();
    push_contract_value(&mut output, "reader_decimal_types.len", reader_decimal_types.len().to_string().as_str());
    for (index, decimal_type) in reader_decimal_types.iter().enumerate() {
        push_contract_value(
            &mut output,
            format!("reader_decimal_types.{index}.column_name").as_str(),
            decimal_type.column_name.as_str(),
        );
        push_contract_value(
            &mut output,
            format!("reader_decimal_types.{index}.type_id").as_str(),
            decimal_type.type_id.as_str(),
        );
        push_contract_value(
            &mut output,
            format!("reader_decimal_types.{index}.cudf_scale").as_str(),
            decimal_type.cudf_scale.to_string().as_str(),
        );
    }
    output
}

pub(super) fn resolved_source_contract_signature(resolved_source: &ResolvedParquetSource) -> String {
    let mut output = String::new();
    push_contract_hash(&mut output, "original_location", Some(resolved_source.original_location.as_str()));
    push_contract_hash(&mut output, "reader_location", Some(resolved_source.reader_location()));
    push_contract_hash(&mut output, "storage_domain", resolved_source.storage_domain.as_deref());
    push_contract_hash(&mut output, "content_identity", resolved_source.content_identity.as_deref());
    push_contract_hash(&mut output, "storage_profile_id", resolved_source.storage_profile_id());
    push_contract_value(&mut output, "read_strategy", resolved_source.read_strategy().as_str());
    push_contract_value(&mut output, "credential_mode", resolved_source.credential_mode().as_str());
    push_contract_value(&mut output, "cache_status", resolved_source.cache_status.as_str());
    push_contract_value(&mut output, "lakehouse_cache_read_mode", resolved_source.lakehouse_cache_read_mode.as_str());
    push_contract_hash(&mut output, "lakehouse_cache_root", resolved_source.lakehouse_cache_root.as_deref());
    push_contract_hash(&mut output, "lakehouse_cache_path", resolved_source.lakehouse_cache_path.as_deref());
    push_contract_value(
        &mut output,
        "lakehouse_cache_max_bytes",
        resolved_source
            .lakehouse_cache_max_bytes
            .map_or_else(|| "none".to_string(), |bytes| bytes.to_string())
            .as_str(),
    );
    push_contract_value(&mut output, "lakehouse_cache_fill_mode", resolved_source.lakehouse_cache_fill_mode.as_str());
    output
}

fn push_contract_hash(output: &mut String, key: &str, value: Option<&str>) {
    match value {
        Some(value) => push_contract_value(
            output,
            key,
            format!("fnv64:{:016x}:len:{}", fnv1a64(value.as_bytes()), value.len()).as_str(),
        ),
        None => push_contract_value(output, key, "none"),
    }
}

fn push_contract_value(output: &mut String, key: &str, value: &str) {
    output.push_str(key);
    output.push('=');
    output.push_str(value);
    output.push(';');
}

/// Signature of one aggregate expression with its argument and filter
/// inlined through alias-only projections, so two branches that name the same
/// source expression under different aliases compare equal.
pub(super) fn aggregate_expr_signature(plan: &QueryPlan, input: NodeId, expr: &AggregateExpr) -> String {
    let optional_input = |input_expr: &Option<Expr>| {
        input_expr.as_ref().map_or_else(|| "none".to_string(), |expr| aggregate_input_expr_signature(plan, input, expr))
    };
    format!(
        "fn={};distinct={};ignore_nulls={};row_position={};arg={};parameter={};filter={};alias={}",
        aggregate_function_signature(expr.function),
        expr.distinct,
        expr.ignore_nulls,
        optional_input(&expr.row_position),
        aggregate_input_expr_signature(plan, input, &expr.expr),
        expr.parameter
            .as_ref()
            .map_or_else(|| "none".to_string(), |parameter| Expr::literal(parameter.clone()).to_string()),
        optional_input(&expr.filter),
        expr.alias
    )
}

fn aggregate_function_signature(function: AggregateFunction) -> &'static str {
    function.as_str()
}

fn aggregate_input_expr_signature(plan: &QueryPlan, input: NodeId, expr: &Expr) -> String {
    canonicalize_aggregate_input_expr(plan, input, expr).to_string()
}

fn canonicalize_aggregate_input_expr(plan: &QueryPlan, input: NodeId, expr: &Expr) -> Expr {
    match expr {
        Expr::Column(column) => canonicalize_aggregate_input_column(plan, input, column.name())
            .unwrap_or_else(|| Expr::Column(column.clone())),
        Expr::Literal(value) => Expr::Literal(value.clone()),
        Expr::Not(expr) => Expr::Not(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::IsNull(expr) => Expr::IsNull(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::IsNotNull(expr) => Expr::IsNotNull(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::Cast { expr, target_type } => Expr::Cast {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            target_type: target_type.clone(),
        },
        Expr::TryCast { expr, target_type } => Expr::TryCast {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            target_type: target_type.clone(),
        },
        Expr::Binary { left, op, right, output_type } => Expr::Binary {
            left: Box::new(canonicalize_aggregate_input_expr(plan, input, left)),
            op: *op,
            right: Box::new(canonicalize_aggregate_input_expr(plan, input, right)),
            output_type: output_type.clone(),
        },
        Expr::Like { expr, pattern, escape, negated } => Expr::Like {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            pattern: pattern.clone(),
            escape: escape.clone(),
            negated: *negated,
        },
        Expr::Substring { expr, start, length } => Expr::Substring {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            start: *start,
            length: *length,
        },
        Expr::Lower(expr) => Expr::Lower(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::Upper(expr) => Expr::Upper(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::Trim { expr, trim_chars } => {
            Expr::trim(canonicalize_aggregate_input_expr(plan, input, expr), trim_chars.clone())
        },
        Expr::LTrim { expr, trim_chars } => {
            Expr::ltrim(canonicalize_aggregate_input_expr(plan, input, expr), trim_chars.clone())
        },
        Expr::RTrim { expr, trim_chars } => {
            Expr::rtrim(canonicalize_aggregate_input_expr(plan, input, expr), trim_chars.clone())
        },
        Expr::StringContains { expr, pattern } => {
            Expr::string_contains(canonicalize_aggregate_input_expr(plan, input, expr), pattern.clone())
        },
        Expr::StartsWith { expr, prefix } => {
            Expr::starts_with(canonicalize_aggregate_input_expr(plan, input, expr), prefix.clone())
        },
        Expr::EndsWith { expr, suffix } => {
            Expr::ends_with(canonicalize_aggregate_input_expr(plan, input, expr), suffix.clone())
        },
        Expr::StringFunction { function, expr, output_type } => Expr::string_function(
            function.clone(),
            canonicalize_aggregate_input_expr(plan, input, expr),
            output_type.clone(),
        ),
        Expr::ListFunction { function, expr, output_type } => {
            Expr::list_function(*function, canonicalize_aggregate_input_expr(plan, input, expr), output_type.clone())
        },
        Expr::StringLength { expr, unit, output_type } => Expr::StringLength {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            unit: *unit,
            output_type: output_type.clone(),
        },
        Expr::RegexpReplace { expr, pattern, replacement, replace_all, output_type } => Expr::RegexpReplace {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            pattern: pattern.clone(),
            replacement: replacement.clone(),
            replace_all: *replace_all,
            output_type: output_type.clone(),
        },
        Expr::Extremum { kind, exprs, output_type } => Expr::extremum(
            *kind,
            exprs.iter().map(|expr| canonicalize_aggregate_input_expr(plan, input, expr)).collect(),
            output_type.clone(),
        ),
        Expr::Concat(exprs) => {
            Expr::Concat(exprs.iter().map(|expr| canonicalize_aggregate_input_expr(plan, input, expr)).collect())
        },
        Expr::Abs(expr) => Expr::Abs(Box::new(canonicalize_aggregate_input_expr(plan, input, expr))),
        Expr::UnaryMath { op, expr, output_type } => Expr::UnaryMath {
            op: *op,
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            output_type: output_type.clone(),
        },
        Expr::Round { expr, decimal_places, output_type } => Expr::Round {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            decimal_places: *decimal_places,
            output_type: output_type.clone(),
        },
        Expr::InList { expr, list, negated } => Expr::InList {
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            list: list.iter().map(|expr| canonicalize_aggregate_input_expr(plan, input, expr)).collect(),
            negated: *negated,
        },
        Expr::IsDistinctFrom { left, right } => Expr::IsDistinctFrom {
            left: Box::new(canonicalize_aggregate_input_expr(plan, input, left)),
            right: Box::new(canonicalize_aggregate_input_expr(plan, input, right)),
        },
        Expr::IsNotDistinctFrom { left, right } => Expr::IsNotDistinctFrom {
            left: Box::new(canonicalize_aggregate_input_expr(plan, input, left)),
            right: Box::new(canonicalize_aggregate_input_expr(plan, input, right)),
        },
        Expr::Case { branches, else_expr } => Expr::Case {
            branches: branches
                .iter()
                .map(|branch| CaseWhen {
                    when: canonicalize_aggregate_input_expr(plan, input, &branch.when),
                    then: canonicalize_aggregate_input_expr(plan, input, &branch.then),
                })
                .collect(),
            else_expr: Box::new(canonicalize_aggregate_input_expr(plan, input, else_expr)),
        },
        Expr::Extract { field, expr } => {
            Expr::Extract { field: *field, expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)) }
        },
        Expr::DateTrunc { field, expr, output_type } => Expr::DateTrunc {
            field: *field,
            expr: Box::new(canonicalize_aggregate_input_expr(plan, input, expr)),
            output_type: output_type.clone(),
        },
        Expr::Alias { expr, .. } => canonicalize_aggregate_input_expr(plan, input, expr),
    }
}

/// Replaces a column by the projection expression that defines it, and so on
/// down to the source. Inlining stops at a projection whose input does not
/// preserve the row set: below a filter, limit or join the inlined expression
/// would describe a different relation from the one the alias names, and the
/// column is then kept by name.
fn canonicalize_aggregate_input_column(plan: &QueryPlan, input: NodeId, column: &str) -> Option<Expr> {
    let node = plan.node(input)?;
    match &node.kind {
        PlanNode::Projection(projection) => {
            if !aggregate_alias_canonicalization_input_is_rowset_preserving(plan, projection.input) {
                return None;
            }
            let output = projection.outputs.iter().find(|output| output.field.name() == column)?;
            Some(canonicalize_aggregate_input_expr(plan, projection.input, &output.expr))
        },
        PlanNode::Sort(sort) => canonicalize_aggregate_input_column(plan, sort.input, column),
        PlanNode::Source(_)
        | PlanNode::Filter(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Union(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => None,
    }
}

fn aggregate_alias_canonicalization_input_is_rowset_preserving(plan: &QueryPlan, input: NodeId) -> bool {
    let Some(node) = plan.node(input) else {
        return false;
    };
    match &node.kind {
        PlanNode::Source(_) => true,
        PlanNode::Projection(projection) => {
            aggregate_alias_canonicalization_input_is_rowset_preserving(plan, projection.input)
        },
        PlanNode::Sort(sort) => aggregate_alias_canonicalization_input_is_rowset_preserving(plan, sort.input),
        PlanNode::Filter(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Union(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => false,
    }
}
