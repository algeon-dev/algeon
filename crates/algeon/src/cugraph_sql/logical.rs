use std::{cmp::Ordering, fmt, hash::Hash, slice, sync::Arc};

use arrow::datatypes::{DataType, SchemaRef};
use datafusion::{
    common::{Column, DFSchema, DFSchemaRef, Result as DataFusionResult},
    logical_expr::{Expr, LogicalPlan, LogicalPlanBuilder, SortExpr, UserDefinedLogicalNodeCore, cast},
};
use serde_json::{Map, Value};

use super::{
    CugraphAlgorithm, CugraphAlgorithmParams, CugraphAlgorithmSpec, CugraphBfsOutputMode, CugraphBfsSource,
    CugraphBfsSourceVertex, CugraphForceAtlas2InitialPositionsTable, CugraphForceAtlas2VertexAttributesTable,
    CugraphGraphEdgePredicateTable, CugraphGraphPredicateTable, CugraphSqlConfig,
    definitions::{
        CugraphArgumentKind, CugraphRelationColumnDefinition, CugraphRelationColumnType, arguments_for_algorithm,
    },
    options, plan,
    planning::{validate_edge_source_schema, validate_predicate_source_schema},
    result_schema_for_params, result_schema_for_vertex_domain,
};
use crate::{
    error::{ClientDetail, Error, ErrorCode, Result},
    gpu_functions::{GpuFunctionInvocation, fmt_input_orderings},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CugraphRelationRole {
    Edges,
    Personalization,
    Sources,
    IncludeVertices,
    ExcludeVertices,
    TargetVertices,
    IncludeEdgeIds,
    IncludeEdges,
    VertexAttributes,
    InitialPositions,
    VertexPairs,
}

impl CugraphRelationRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Edges => "edges",
            Self::Personalization => "personalization",
            Self::Sources => "sources",
            Self::IncludeVertices => "include_vertices",
            Self::ExcludeVertices => "exclude_vertices",
            Self::TargetVertices => "target_vertices",
            Self::IncludeEdgeIds => "include_edge_ids",
            Self::IncludeEdges => "include_edges",
            Self::VertexAttributes => "vertex_attributes",
            Self::InitialPositions => "initial_positions",
            Self::VertexPairs => "vertex_pairs",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CugraphLogicalNode {
    spec: CugraphAlgorithmSpec,
    inputs: Vec<LogicalPlan>,
    roles: Vec<CugraphRelationRole>,
    edge_ordering: Vec<SortExpr>,
    binding_key: String,
    gpu_result_input_name: String,
    schema: DFSchemaRef,
}

impl CugraphLogicalNode {
    pub(crate) fn try_new(
        algorithm: CugraphAlgorithm,
        inputs: Vec<LogicalPlan>,
        roles: Vec<CugraphRelationRole>,
        mut values: Map<String, Value>,
        config: &CugraphSqlConfig,
        invocation: GpuFunctionInvocation,
    ) -> DataFusionResult<Self> {
        let source = options::take_source(algorithm, &mut values)?;
        let spec = call_spec(algorithm, &inputs, &roles, &values, source, &[], config)?;
        let schema = Arc::new(DFSchema::try_from(spec.output_schema.as_ref().clone())?);
        let binding_key = serde_json::to_string(&values).expect("cuGraph named values are JSON serializable");
        Ok(Self {
            spec,
            inputs,
            roles,
            edge_ordering: Vec::new(),
            binding_key,
            gpu_result_input_name: invocation.result_input_name(),
            schema,
        })
    }

    pub(super) fn with_edge_ordering(mut self, edge_ordering: Vec<SortExpr>) -> Self {
        self.edge_ordering = edge_ordering;
        self
    }

    #[cfg(feature = "cugraph")]
    pub(super) fn edge_ordering(&self) -> &[SortExpr] {
        &self.edge_ordering
    }

    pub fn spec(&self) -> &CugraphAlgorithmSpec {
        &self.spec
    }

    pub fn output_schema(&self) -> SchemaRef {
        Arc::clone(&self.spec.output_schema)
    }

    #[cfg(feature = "cugraph")]
    pub(crate) fn gpu_result_input_name(&self) -> &str {
        &self.gpu_result_input_name
    }

    /// The relation each logical input supplies, in input order.
    #[cfg(feature = "cugraph")]
    pub(crate) fn roles(&self) -> &[CugraphRelationRole] {
        &self.roles
    }
}

/// Gives every integer vertex column of a call one type.
///
/// A graph has one vertex type, so a call that mixes `Int32` and `Int64`
/// vertex columns reads all of them as `Int64`. cuGraph stores edge IDs in the
/// vertex type, so `Int32` edge IDs become `Int64` too, but edge IDs alone do
/// not widen the graph. Columns of other types stay as they are, and validation
/// decides whether the call accepts them.
pub(super) fn widen_vertex_ids(
    algorithm: CugraphAlgorithm,
    inputs: Vec<LogicalPlan>,
    roles: &[CugraphRelationRole],
) -> DataFusionResult<Vec<LogicalPlan>> {
    let column_type = |role: CugraphRelationRole, name: &str| {
        relation_columns(algorithm, role)?.iter().find(|column| column.name == name).map(|column| column.column_type)
    };
    let vertex_types = roles
        .iter()
        .zip(&inputs)
        .flat_map(|(role, input)| {
            let vertices = input.schema().fields().iter();
            vertices.filter(move |field| column_type(*role, field.name()) == Some(CugraphRelationColumnType::VertexId))
        })
        .map(|field| field.data_type())
        .collect::<Vec<_>>();
    if !vertex_types.contains(&&DataType::Int32) || !vertex_types.contains(&&DataType::Int64) {
        return Ok(inputs);
    }
    roles
        .iter()
        .zip(inputs)
        .map(|(role, input)| {
            let is_narrow = |name: &str, data_type: &DataType| {
                data_type == &DataType::Int32
                    && matches!(
                        column_type(*role, name),
                        Some(CugraphRelationColumnType::VertexId | CugraphRelationColumnType::EdgeId)
                    )
            };
            if !input.schema().fields().iter().any(|field| is_narrow(field.name(), field.data_type())) {
                return Ok(input);
            }
            // A widened column keeps its qualifier and name, which the edge
            // sort keys refer to.
            let columns = input
                .schema()
                .iter()
                .map(|(qualifier, field)| {
                    let column = Expr::Column(Column::from((qualifier, field)));
                    if is_narrow(field.name(), field.data_type()) {
                        cast(column, DataType::Int64).alias_qualified(qualifier.cloned(), field.name())
                    } else {
                        column
                    }
                })
                .collect::<Vec<_>>();
            LogicalPlanBuilder::from(input).project(columns)?.build()
        })
        .collect()
}

/// The result schema of a call whose options in `unbound` are parameters;
/// `values` has the literal ones.
pub(super) fn unbound_call_schema(
    algorithm: CugraphAlgorithm,
    inputs: &[LogicalPlan],
    roles: &[CugraphRelationRole],
    mut values: Map<String, Value>,
    unbound: &[&'static str],
    config: &CugraphSqlConfig,
) -> DataFusionResult<DFSchemaRef> {
    let mut source = options::take_source(algorithm, &mut values)?;
    if source.is_none() && options::SOURCE_OPTIONS.iter().any(|option| unbound.contains(option)) {
        // The bound source must have the vertex type of the edges, so a source
        // of that type gives the result schema of the bound call.
        let string_vertices = inputs.first().is_some_and(|edges| {
            edges.schema().field_with_unqualified_name("src").is_ok_and(|field| field.data_type().is_string())
        });
        source = Some(CugraphBfsSource::Scalar(if string_vertices {
            CugraphBfsSourceVertex::Utf8(String::new())
        } else {
            CugraphBfsSourceVertex::Int64(0)
        }));
    }
    let spec = call_spec(algorithm, inputs, roles, &values, source, unbound, config)?;
    Ok(Arc::new(DFSchema::try_from(spec.output_schema.as_ref().clone())?))
}

/// The specification of a call. Rules that relate two options are left out
/// while `unbound` names options without a value; binding them checks the call
/// again.
fn call_spec(
    algorithm: CugraphAlgorithm,
    inputs: &[LogicalPlan],
    roles: &[CugraphRelationRole],
    values: &Map<String, Value>,
    source: Option<CugraphBfsSource>,
    unbound: &[&'static str],
    config: &CugraphSqlConfig,
) -> Result<CugraphAlgorithmSpec> {
    if roles.first() != Some(&CugraphRelationRole::Edges) || roles.len() != inputs.len() {
        return Err(plan("cuGraph logical relation roles must begin with edges and match the child count"));
    }
    if algorithm == CugraphAlgorithm::Bfs && source.is_some() == roles.contains(&CugraphRelationRole::Sources) {
        return Err(options::exactly_one_source());
    }
    validate_contract_column_uniqueness(algorithm, inputs, roles)?;
    let (mut graph_options, mut params) = options::default_options(algorithm, config, source)?;
    let edge_schema = inputs[0].schema();
    let weight_policy = algorithm.native_algorithm().weight_policy();
    let has_weight = weight_policy.consumes_weight() && edge_schema.field_with_unqualified_name("weight").is_ok();
    let has_edge_id = edge_schema.field_with_unqualified_name("edge_id").is_ok();
    options::apply_options(algorithm, values, &mut graph_options, &mut params)?;
    if unbound.is_empty() {
        options::validate_option_combinations(algorithm, &params)?;
    }
    apply_relation_roles(roles, inputs, &mut params, has_edge_id)?;
    options::validate_graph_directedness(algorithm, &graph_options)
        .map_err(|error| error.with_fact("argument", "directed"))?;
    if weight_policy.requires_weight() && !has_weight {
        return Err(plan(format!(
            "{} requires the edges relation to contain a weight field",
            algorithm.function_name()
        ))
        .with_fact("relation_role", CugraphRelationRole::Edges.as_str()));
    }
    if unbound.is_empty() {
        options::validate_duplicate_edges(algorithm, &graph_options, has_weight, has_edge_id)
            .map_err(|error| error.with_fact("argument", "duplicate_edges"))?;
    }
    let mut spec = CugraphAlgorithmSpec {
        algorithm,
        has_weight,
        has_edge_id,
        graph_options,
        output_schema: result_schema_for_params(algorithm, &params),
        params,
    };
    let vertex_domain = validate_inputs(&spec, inputs, roles)?;
    spec.output_schema = result_schema_for_vertex_domain(algorithm, &spec.params, Some(&vertex_domain));
    Ok(spec)
}

fn validate_inputs(
    spec: &CugraphAlgorithmSpec,
    inputs: &[LogicalPlan],
    roles: &[CugraphRelationRole],
) -> Result<super::CugraphVertexIdDomain> {
    validate_contract_column_uniqueness(spec.algorithm, inputs, roles)?;
    let edge_schema = Arc::new(inputs[0].schema().as_arrow().clone());
    let vertex_domain = validate_edge_source_schema(spec, &edge_schema)
        .map_err(|error| error.with_fact("relation_role", CugraphRelationRole::Edges.as_str()))?;
    let source_specs = spec.predicate_source_specs();
    if source_specs.len() != inputs.len() - 1 {
        return Err(plan(format!(
            "{} expected {} side-input relation(s), received {}",
            spec.algorithm.function_name(),
            source_specs.len(),
            inputs.len() - 1
        )));
    }
    for ((source, input), role) in source_specs.iter().zip(&inputs[1..]).zip(&roles[1..]) {
        let schema = Arc::new(input.schema().as_arrow().clone());
        validate_predicate_source_schema(spec, source, &schema, &vertex_domain)
            .map_err(|error| error.with_fact("relation_role", role.as_str()))?;
    }
    reject_unrecognized_columns(spec.algorithm, inputs, roles)?;
    Ok(vertex_domain)
}

fn relation_columns(
    algorithm: CugraphAlgorithm,
    role: CugraphRelationRole,
) -> Option<&'static [CugraphRelationColumnDefinition]> {
    arguments_for_algorithm(algorithm).iter().find_map(|argument| match argument.kind {
        CugraphArgumentKind::Relation { columns } if argument.name == role.as_str() => Some(columns),
        _ => None,
    })
}

/// Contract columns are matched by unqualified name, so a relation child that
/// exposes the same name under two qualifiers (for example `a.weight` and
/// `b.weight` from a join) has no single binding. This function rejects such a
/// child and does not bind the column to the first match.
fn validate_contract_column_uniqueness(
    algorithm: CugraphAlgorithm,
    inputs: &[LogicalPlan],
    roles: &[CugraphRelationRole],
) -> Result<()> {
    for (role, input) in roles.iter().zip(inputs) {
        let Some(columns) = relation_columns(algorithm, *role) else { continue };
        for column in columns {
            let matches = input.schema().qualified_fields_with_unqualified_name(column.name);
            if matches.len() > 1 {
                let qualifiers = matches
                    .iter()
                    .map(|(qualifier, _)| qualifier.map_or_else(|| "<unqualified>".to_string(), ToString::to_string))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(plan(format!(
                    "cuGraph {} relation column '{}' is ambiguous across qualifiers [{qualifiers}]; project one column",
                    role.as_str(),
                    column.name
                ))
                .with_fact("relation_role", role.as_str()));
            }
        }
    }
    Ok(())
}

/// Rejects a column that a relation with optional columns does not declare. A
/// weight supplied under another name would otherwise leave the graph
/// unweighted without a diagnostic. A relation whose columns are all required
/// already reports a misnamed one as missing.
fn reject_unrecognized_columns(
    algorithm: CugraphAlgorithm,
    inputs: &[LogicalPlan],
    roles: &[CugraphRelationRole],
) -> Result<()> {
    for (role, input) in roles.iter().zip(inputs) {
        let Some(columns) = relation_columns(algorithm, *role) else { continue };
        if columns.iter().any(|column| !column.required)
            && let Some(field) =
                input.schema().fields().iter().find(|field| columns.iter().all(|column| column.name != field.name()))
        {
            return Err(unrecognized_column(algorithm, *role, columns, field.name()));
        }
    }
    Ok(())
}

fn unrecognized_column(
    algorithm: CugraphAlgorithm,
    role: CugraphRelationRole,
    columns: &[CugraphRelationColumnDefinition],
    name: &str,
) -> Error {
    let accepted = columns
        .iter()
        .map(|column| if column.required { column.name.to_string() } else { format!("{} (optional)", column.name) })
        .collect::<Vec<_>>()
        .join(", ");
    Error::new(
        ErrorCode::InvalidRequest,
        "algeon_datafusion.cugraph_sql.relation",
        format!(
            "{} does not recognize a column of its {} relation; it accepts {accepted}. Rename the column with AS or \
             remove it from the relation",
            algorithm.function_name(),
            role.as_str(),
        ),
    )
    .with_log_safe_fact("reason", "unrecognized_relation_column")
    .with_fact("relation_role", role.as_str())
    .with_client_detail(ClientDetail::Column { name: name.to_string() })
}

fn apply_relation_roles(
    roles: &[CugraphRelationRole],
    inputs: &[LogicalPlan],
    params: &mut CugraphAlgorithmParams,
    has_edge_id: bool,
) -> Result<()> {
    for (role, input) in roles.iter().copied().zip(inputs).skip(1) {
        apply_relation_role(role, input, params, has_edge_id)
            .map_err(|error| error.with_fact("relation_role", role.as_str()))?;
    }
    validate_relation_combinations(params)
}

fn apply_relation_role(
    role: CugraphRelationRole,
    input: &LogicalPlan,
    params: &mut CugraphAlgorithmParams,
    has_edge_id: bool,
) -> Result<()> {
    match role {
        CugraphRelationRole::Personalization => {},
        CugraphRelationRole::Sources => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("sources relation is only valid for cugraph_bfs"));
            };
            bfs.source = CugraphBfsSource::Relation(CugraphGraphPredicateTable::new());
        },
        CugraphRelationRole::IncludeVertices => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("include_vertices relation is only valid for cugraph_bfs"));
            };
            bfs.predicates.include_vertices = Some(CugraphGraphPredicateTable::new());
        },
        CugraphRelationRole::ExcludeVertices => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("exclude_vertices relation is only valid for cugraph_bfs"));
            };
            bfs.predicates.exclude_vertices = Some(CugraphGraphPredicateTable::new());
        },
        CugraphRelationRole::TargetVertices => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("target_vertices relation is only valid for cugraph_bfs"));
            };
            bfs.predicates.target_vertices = Some(CugraphGraphPredicateTable::new());
        },
        CugraphRelationRole::IncludeEdgeIds => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("include_edge_ids relation is only valid for cugraph_bfs"));
            };
            if !has_edge_id {
                return Err(plan("cugraph_bfs include_edge_ids requires edges.edge_id"));
            }
            bfs.predicates.include_edge_ids = Some(CugraphGraphPredicateTable::new());
        },
        CugraphRelationRole::IncludeEdges => {
            let CugraphAlgorithmParams::Bfs(bfs) = params else {
                return Err(plan("include_edges relation is only valid for cugraph_bfs"));
            };
            let predicate_has_edge_id = input.schema().field_with_unqualified_name("edge_id").is_ok();
            if predicate_has_edge_id && !has_edge_id {
                return Err(plan("cugraph_bfs include_edges.edge_id requires edges.edge_id"));
            }
            bfs.predicates.include_edges = Some(CugraphGraphEdgePredicateTable::new(predicate_has_edge_id));
        },
        CugraphRelationRole::VertexAttributes => {
            let CugraphAlgorithmParams::ForceAtlas2(force) = params else {
                return Err(plan("vertex_attributes relation is only valid for cugraph_force_atlas2"));
            };
            let attributes = CugraphForceAtlas2VertexAttributesTable {
                has_radius: input.schema().field_with_unqualified_name("radius").is_ok(),
                has_mobility: input.schema().field_with_unqualified_name("mobility").is_ok(),
                has_mass: input.schema().field_with_unqualified_name("mass").is_ok(),
            };
            if !attributes.has_radius && !attributes.has_mobility && !attributes.has_mass {
                return Err(plan("cugraph_force_atlas2 vertex_attributes requires radius, mobility, or mass"));
            }
            force.vertex_attributes = Some(attributes);
        },
        CugraphRelationRole::InitialPositions => {
            let CugraphAlgorithmParams::ForceAtlas2(force) = params else {
                return Err(plan("initial_positions relation is only valid for cugraph_force_atlas2"));
            };
            force.initial_positions = Some(CugraphForceAtlas2InitialPositionsTable::new());
        },
        CugraphRelationRole::VertexPairs => {},
        CugraphRelationRole::Edges => return Err(plan("edges may only be the first cuGraph relation role")),
    }
    Ok(())
}

fn validate_relation_combinations(params: &CugraphAlgorithmParams) -> Result<()> {
    match params {
        CugraphAlgorithmParams::Bfs(bfs) => {
            if bfs.predicates.include_vertices.is_some() && bfs.predicates.exclude_vertices.is_some() {
                return Err(plan("BFS include_vertices and exclude_vertices are mutually exclusive"));
            }
            match (bfs.output.mode, bfs.predicates.target_vertices.is_some()) {
                (CugraphBfsOutputMode::Vertices, true) => {
                    return Err(plan(
                        "BFS target_vertices requires output_mode='path'; join targets to vertices output for distances",
                    )
                    .with_fact("relation_role", CugraphRelationRole::TargetVertices.as_str()));
                },
                (CugraphBfsOutputMode::Path, false) => {
                    return Err(plan("BFS path output requires target_vertices")
                        .with_fact("relation_role", CugraphRelationRole::TargetVertices.as_str()));
                },
                _ => {},
            }
        },
        CugraphAlgorithmParams::ForceAtlas2(force)
            if force.prevent_overlapping && force.vertex_attributes.as_ref().is_none_or(|input| !input.has_radius) =>
        {
            return Err(plan("ForceAtlas2 prevent_overlapping=true requires vertex_attributes.radius"));
        },
        _ => {},
    }
    Ok(())
}

impl PartialEq for CugraphLogicalNode {
    fn eq(&self, other: &Self) -> bool {
        self.spec.algorithm == other.spec.algorithm
            && self.inputs == other.inputs
            && self.roles == other.roles
            && self.edge_ordering == other.edge_ordering
            && self.binding_key == other.binding_key
            && self.gpu_result_input_name == other.gpu_result_input_name
    }
}

impl Eq for CugraphLogicalNode {}

impl Hash for CugraphLogicalNode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.spec.algorithm.hash(state);
        self.inputs.hash(state);
        self.roles.hash(state);
        self.edge_ordering.hash(state);
        self.binding_key.hash(state);
        self.gpu_result_input_name.hash(state);
    }
}

impl PartialOrd for CugraphLogicalNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (
            &self.spec.algorithm,
            &self.inputs,
            &self.roles,
            &self.edge_ordering,
            &self.binding_key,
            &self.gpu_result_input_name,
        )
            .partial_cmp(&(
                &other.spec.algorithm,
                &other.inputs,
                &other.roles,
                &other.edge_ordering,
                &other.binding_key,
                &other.gpu_result_input_name,
            ))
    }
}

impl UserDefinedLogicalNodeCore for CugraphLogicalNode {
    fn name(&self) -> &str {
        "CugraphLogicalNode"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        #[cfg(feature = "cugraph")]
        {
            self.inputs.iter().collect()
        }
        #[cfg(not(feature = "cugraph"))]
        {
            Vec::new()
        }
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        #[cfg(feature = "cugraph")]
        {
            self.edge_ordering.iter().map(|sort| sort.expr.clone()).collect()
        }
        #[cfg(not(feature = "cugraph"))]
        {
            Vec::new()
        }
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "CugraphLogicalNode: algorithm={}, relation_roles=[{}], options={}",
            self.spec.algorithm.function_name(),
            self.roles.iter().map(|role| role.as_str()).collect::<Vec<_>>().join(","),
            self.binding_key
        )?;
        fmt_input_orderings(f, self.roles.iter().map(|role| role.as_str()), slice::from_ref(&self.edge_ordering))
    }

    fn with_exprs_and_inputs(&self, exprs: Vec<Expr>, inputs: Vec<LogicalPlan>) -> DataFusionResult<Self> {
        #[cfg(not(feature = "cugraph"))]
        {
            if !inputs.is_empty() || !exprs.is_empty() {
                return Err(
                    plan("feature-disabled cuGraph logical nodes must not receive children or expressions").into()
                );
            }
            Ok(self.clone())
        }
        #[cfg(feature = "cugraph")]
        {
            if exprs.len() != self.edge_ordering.len() {
                return Err(plan("cuGraph logical node expressions must match its edge sort keys").into());
            }
            let mut node = self.clone();
            for (sort, expr) in node.edge_ordering.iter_mut().zip(exprs) {
                sort.expr = expr;
            }
            let vertex_domain = validate_inputs(&node.spec, &inputs, &node.roles)?;
            node.spec.output_schema =
                result_schema_for_vertex_domain(node.spec.algorithm, &node.spec.params, Some(&vertex_domain));
            node.schema = Arc::new(DFSchema::try_from(node.spec.output_schema.as_ref().clone())?);
            node.inputs = inputs;
            Ok(node)
        }
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}
