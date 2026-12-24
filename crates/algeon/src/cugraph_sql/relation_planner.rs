use std::sync::Arc;

use arrow::{array::Array, datatypes::DataType};
use datafusion::{
    common::{DFSchema, DFSchemaRef, Result as DataFusionResult, ScalarValue},
    logical_expr::{
        Expr, Extension, LogicalPlan, UserDefinedLogicalNode,
        planner::{PlannedRelation, RelationPlanner, RelationPlannerContext, RelationPlanning},
    },
    sql::sqlparser::ast::{Query as SqlQuery, TableFactor},
};
use serde_json::{Map, Value};

use super::{
    CugraphAlgorithm, CugraphDuplicateEdges, CugraphLogicalNode, CugraphRelationRole, CugraphSqlConfig,
    definitions::{CugraphArgumentKind, CugraphArgumentType, arguments_for_algorithm},
    error::invalid_argument,
    logical::unbound_call_schema,
    options::{SOURCE_OPTIONS, declared_value_definition, exactly_one_source},
    plan,
};
use crate::{
    error::{ClientDetail, Error, Result},
    gpu_functions::{
        CallOption, CallRelations, GpuFunctionCallSite, GpuFunctionInvocation, NamedArgumentDefinition,
        NamedArgumentKind, RELATION_ARGUMENT, bind_named_arguments, plan_gpu_function_call, resolve_input_ordering,
        scalar_arguments::{scalar_json, scalar_literal},
    },
};

#[derive(Debug, Clone)]
pub struct CugraphRelationPlanner {
    config: CugraphSqlConfig,
}

impl CugraphRelationPlanner {
    pub fn new(config: CugraphSqlConfig) -> Self {
        Self { config }
    }
}

pub fn cugraph_relation_planner(config: CugraphSqlConfig) -> Arc<dyn RelationPlanner> {
    Arc::new(CugraphRelationPlanner::new(config))
}

impl RelationPlanner for CugraphRelationPlanner {
    fn plan_relation(
        &self,
        relation: TableFactor,
        context: &mut dyn RelationPlannerContext,
    ) -> DataFusionResult<RelationPlanning> {
        let Some(algorithm) = recognized_algorithm(&relation, context) else {
            return Ok(RelationPlanning::Original(Box::new(relation)));
        };
        let TableFactor::Table {
            alias,
            args: Some(function_args),
            with_hints,
            version,
            with_ordinality,
            partitions,
            json_path,
            sample,
            index_hints,
            ..
        } = relation
        else {
            unreachable!("recognized cuGraph relation is a table function")
        };
        if !with_hints.is_empty()
            || version.is_some()
            || with_ordinality
            || !partitions.is_empty()
            || json_path.is_some()
            || sample.is_some()
            || !index_hints.is_empty()
        {
            return Err(plan("cuGraph relation functions accept named arguments and a result alias").into());
        }

        let definitions = argument_definitions(algorithm);
        let mut arguments = bind_named_arguments(algorithm.function_name(), function_args, &definitions, |ident| {
            context.normalize_ident(ident)
        })?;
        let mut roles = vec![CugraphRelationRole::Edges];
        let edges =
            arguments.take_relation("edges").expect("required cuGraph edges argument was checked by the named binder");
        let edge_input = plan_relation_query(edges.clone(), context)?;
        // The bound policy decides whether the edge order matters. Delay an
        // unsupported sort key until binding, when the policy is known.
        let (edge_ordering, unsupported_edge_ordering) =
            match resolve_input_ordering(&edges, &edge_input, context, |key| key) {
                Ok(ordering) => (ordering, None),
                Err(key) => (Vec::new(), Some(key)),
            };
        let mut inputs = vec![edge_input];
        for definition in arguments_for_algorithm(algorithm) {
            let CugraphArgumentKind::Relation { .. } = definition.kind else {
                continue;
            };
            if definition.name == "edges" {
                continue;
            }
            let role = relation_role(definition.name)?;
            if let Some(query) = arguments.take_relation(definition.name) {
                roles.push(role);
                inputs.push(plan_relation_query(query, context)?);
            }
        }

        let mut options = Vec::new();
        for definition in definitions.iter().filter(|definition| definition.kind == NamedArgumentKind::Value) {
            if let Some(expression) = arguments.take_value(definition.name) {
                options.push((definition.name, context.sql_expr_to_logical_expr(expression, &DFSchema::empty())?));
            }
        }
        debug_assert!(arguments.is_empty());
        let supplied = |option: &str| options.iter().any(|(name, _)| *name == option);
        if SOURCE_OPTIONS.iter().all(|option| supplied(option)) {
            return Err(exactly_one_source().into());
        }
        let mut input_orderings = vec![Vec::new(); inputs.len()];
        input_orderings[0] = edge_ordering;
        let site = Arc::new(CugraphCallSite {
            algorithm,
            roles,
            config: self.config.clone(),
            invocation: GpuFunctionInvocation::mint("cugraph"),
            unsupported_edge_ordering,
        });
        let node = plan_gpu_function_call(site, CallRelations { inputs, input_orderings }, options)?;
        let plan = LogicalPlan::Extension(Extension { node });
        Ok(RelationPlanning::Planned(Box::new(PlannedRelation::new(plan, alias))))
    }
}

fn recognized_algorithm(relation: &TableFactor, context: &dyn RelationPlannerContext) -> Option<CugraphAlgorithm> {
    let TableFactor::Table { name, args: Some(_), .. } = relation else {
        return None;
    };
    if name.0.len() != 1 {
        return None;
    }
    let name = context.normalize_ident(name.0.first()?.as_ident()?.clone());
    CugraphAlgorithm::all().find(|algorithm| algorithm.function_name() == name)
}

fn plan_relation_query(
    query: Box<SqlQuery>,
    context: &mut dyn RelationPlannerContext,
) -> DataFusionResult<LogicalPlan> {
    context.plan(TableFactor::Derived { lateral: false, subquery: query, alias: None, sample: None })
}

pub(super) fn relation_role(name: &str) -> Result<CugraphRelationRole> {
    let role = match name {
        "personalization" => CugraphRelationRole::Personalization,
        "sources" => CugraphRelationRole::Sources,
        "include_vertices" => CugraphRelationRole::IncludeVertices,
        "exclude_vertices" => CugraphRelationRole::ExcludeVertices,
        "target_vertices" => CugraphRelationRole::TargetVertices,
        "include_edge_ids" => CugraphRelationRole::IncludeEdgeIds,
        "include_edges" => CugraphRelationRole::IncludeEdges,
        "vertex_attributes" => CugraphRelationRole::VertexAttributes,
        "initial_positions" => CugraphRelationRole::InitialPositions,
        "vertex_pairs" => CugraphRelationRole::VertexPairs,
        _ => return Err(plan(format!("unknown cuGraph relation role '{name}'"))),
    };
    Ok(role)
}

fn argument_definitions(algorithm: CugraphAlgorithm) -> Vec<NamedArgumentDefinition> {
    arguments_for_algorithm(algorithm)
        .iter()
        .map(|definition| NamedArgumentDefinition {
            name: definition.name,
            kind: match definition.kind {
                CugraphArgumentKind::Relation { .. } => NamedArgumentKind::Relation,
                CugraphArgumentKind::Value(_) => NamedArgumentKind::Value,
            },
            required: definition.required,
            accepted_values: match definition.kind {
                CugraphArgumentKind::Relation { .. } => RELATION_ARGUMENT.to_string(),
                CugraphArgumentKind::Value(value) => value.accepted_values(),
            },
        })
        .collect()
}

#[derive(Debug)]
struct CugraphCallSite {
    algorithm: CugraphAlgorithm,
    roles: Vec<CugraphRelationRole>,
    config: CugraphSqlConfig,
    invocation: GpuFunctionInvocation,
    unsupported_edge_ordering: Option<String>,
}

impl CugraphCallSite {
    /// The JSON values of literal option expressions.
    fn literal_values(&self, options: &[CallOption]) -> Result<Map<String, Value>> {
        options
            .iter()
            .map(|(name, expression)| {
                let accepted = declared_value_definition(self.algorithm, name)?.accepted_values();
                let invalid = || {
                    self.invalid_option(
                        name,
                        "missing_or_invalid_option",
                        format!(
                            "{} option '{name}' has an unsupported value; expected {accepted}",
                            self.function_name()
                        ),
                    )
                };
                Ok((name.to_string(), literal_json(&invalid, expression.clone())?))
            })
            .collect()
    }
}

impl GpuFunctionCallSite for CugraphCallSite {
    fn function_name(&self) -> &'static str {
        self.algorithm.function_name()
    }

    fn invocation(&self) -> GpuFunctionInvocation {
        self.invocation
    }

    fn invalid_option(&self, option: &'static str, reason: &'static str, message: String) -> Error {
        invalid_argument(self.algorithm, option, reason, message)
    }

    fn shapes_result(&self, option: &str) -> bool {
        self.algorithm == CugraphAlgorithm::Bfs && option == "output_mode"
    }

    fn parameter_type(&self, option: &str, inputs: &[LogicalPlan]) -> Option<DataType> {
        let vertex_type = || {
            let edges = inputs.first()?.schema();
            match edges.field_with_unqualified_name("src").ok()?.data_type() {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(DataType::Utf8),
                integer @ (DataType::Int32 | DataType::Int64) => Some(integer.clone()),
                _ => None,
            }
        };
        match declared_value_definition(self.algorithm, option).ok()?.value_type {
            CugraphArgumentType::Boolean => Some(DataType::Boolean),
            CugraphArgumentType::Int64 | CugraphArgumentType::UInt32 => Some(DataType::Int64),
            CugraphArgumentType::UInt64 => Some(DataType::UInt64),
            CugraphArgumentType::Float64 => Some(DataType::Float64),
            CugraphArgumentType::Utf8 => Some(DataType::Utf8),
            CugraphArgumentType::VertexId => vertex_type(),
            CugraphArgumentType::VertexIdArray => vertex_type().map(|vertex| DataType::new_list(vertex, true)),
        }
    }

    fn bind(
        &self,
        relations: CallRelations,
        options: &[CallOption],
    ) -> DataFusionResult<Arc<dyn UserDefinedLogicalNode>> {
        let mut node = CugraphLogicalNode::try_new(
            self.algorithm,
            relations.inputs,
            self.roles.clone(),
            self.literal_values(options)?,
            &self.config,
            self.invocation,
        )?;
        let spec = node.spec();
        if spec.duplicate_edges() == Some(CugraphDuplicateEdges::Last) && (spec.has_weight || spec.has_edge_id) {
            if let Some(key) = &self.unsupported_edge_ordering {
                return Err(self
                    .invalid_option(
                        "edges",
                        "input_ordering_key_not_projected",
                        "cuGraph edges ORDER BY key must name an output column or its position".to_string(),
                    )
                    .with_log_safe_fact("relation_role", CugraphRelationRole::Edges.as_str())
                    .with_client_detail(ClientDetail::OrderingKey { name: key.clone() })
                    .into());
            }
            let edge_ordering = relations.input_orderings.into_iter().next().expect("planned cuGraph edges input");
            node = node.with_edge_ordering(edge_ordering);
        }
        Ok(Arc::new(node))
    }

    fn unbound_schema(
        &self,
        relations: &CallRelations,
        literals: &[CallOption],
        parameters: &[&'static str],
    ) -> DataFusionResult<DFSchemaRef> {
        let values = self.literal_values(literals)?;
        unbound_call_schema(self.algorithm, &relations.inputs, &self.roles, values, parameters, &self.config)
    }
}

/// The JSON value of a literal, a `make_array` of literals or an array
/// constant.
fn literal_json(invalid: &impl Fn() -> Error, expression: Expr) -> Result<Value> {
    let array = match expression {
        Expr::ScalarFunction(function) if function.name().eq_ignore_ascii_case("make_array") => {
            return function.args.into_iter().map(|argument| literal_json(invalid, argument)).collect();
        },
        expression => match scalar_literal(invalid, expression)? {
            ScalarValue::List(array) if array.is_valid(0) => array.value(0),
            ScalarValue::LargeList(array) if array.is_valid(0) => array.value(0),
            value => return scalar_json(invalid, value),
        },
    };
    (0..array.len())
        .map(|row| {
            let value = ScalarValue::try_from_array(array.as_ref(), row).map_err(|_| invalid())?;
            scalar_json(invalid, value)
        })
        .collect()
}
