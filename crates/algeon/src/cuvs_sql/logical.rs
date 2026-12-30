use std::{cmp::Ordering, fmt, hash::Hash, sync::Arc};

use arrow::datatypes::{DataType, FieldRef, SchemaRef};
use datafusion::{
    common::{DFSchema, DFSchemaRef, DataFusionError, Result as DataFusionResult},
    logical_expr::{Expr, LogicalPlan, SortExpr, UserDefinedLogicalNodeCore},
};
use query_planning::plan::{
    RelationIdType, VectorAlgorithmParams, VectorDistanceMetric, VectorElementType, VectorIvfFlatParams,
    VectorIvfPqParams, quoted_alternatives, vector_kmeans_output_schema, vector_knn_output_schema,
    vector_pairwise_distance_output_schema, vector_pca_output_schema, vector_top_k_output_schema,
};
use serde_json::{Map, Value};

use super::{
    CuvsOperation, CuvsValidatedOptions, CuvsVectorRelationBinding, DenseVectorBinding,
    error::{invalid_call, invalid_option, invalid_relation, relation_field, unsupported_type},
    options::{dense_relation_function, validate_options},
};
use crate::{
    error::Result,
    gpu_functions::{
        GpuFunctionInvocation,
        dense_relation::{
            RelationPassthrough, feature_column_types, feature_list_types, known_row_count, single_feature,
        },
        fmt_input_orderings, input_ordering_expressions, input_orderings_with_expressions,
    },
};

#[derive(Debug, Clone)]
/// DataFusion logical extension for a statically validated cuVS relation call.
///
/// Input schemas and options determine its output schema before GPU execution.
pub struct CuvsLogicalNode {
    operation: CuvsOperation,
    inputs: Vec<LogicalPlan>,
    /// Top-level `ORDER BY` of each relation argument, in relation-role order;
    /// empty when the input declares no order.
    input_orderings: Vec<Vec<SortExpr>>,
    options: CuvsValidatedOptions,
    invocation: GpuFunctionInvocation,
    schema: DFSchemaRef,
}

impl CuvsLogicalNode {
    /// Validates relation count, option JSON, input schemas, and known cardinalities.
    ///
    /// Inputs follow the operation descriptor's relation-role order. Invalid options,
    /// missing columns, unsupported types, or incompatible cardinalities return typed
    /// Algeon errors through the DataFusion error boundary.
    pub fn try_new(operation: CuvsOperation, inputs: Vec<LogicalPlan>, options_json: &str) -> DataFusionResult<Self> {
        Self::try_new_for_invocation(operation, inputs, options_json, GpuFunctionInvocation::mint("cuvs"))
    }

    pub(super) fn try_new_for_invocation(
        operation: CuvsOperation,
        inputs: Vec<LogicalPlan>,
        options_json: &str,
        invocation: GpuFunctionInvocation,
    ) -> DataFusionResult<Self> {
        let descriptor = operation.descriptor();
        if inputs.len() != descriptor.relation_roles.len() {
            return Err(invalid_call(
                operation,
                "invalid_relation_count",
                format!(
                    "{} requires {} relation argument(s), received {}",
                    descriptor.sql_function_name,
                    descriptor.relation_roles.len(),
                    inputs.len()
                ),
            )
            .into());
        }
        let options = validate_options(operation, options_json)?;
        let facts = relation_facts(operation, &inputs, options.bindings())?;
        validate_options_for_relations(operation, &facts, &options)?;
        validate_known_cardinalities(operation, &inputs, &options)?;
        let schema = output_schema(operation, &inputs, &facts, options.value_options(), options.passthrough())?;
        let input_orderings = vec![Vec::new(); inputs.len()];
        Ok(Self { operation, inputs, input_orderings, options, invocation, schema })
    }

    /// Declares each relation argument's order, which fixes its `row_ordinal`
    /// numbering; `input_orderings` has one entry per relation role.
    pub(crate) fn with_input_orderings(mut self, input_orderings: Vec<Vec<SortExpr>>) -> Result<Self> {
        if input_orderings.len() != self.inputs.len() {
            return Err(invalid_call(
                self.operation,
                "input_ordering_count_mismatch",
                "cuVS input orderings do not match the relation arguments",
            ));
        }
        self.input_orderings = input_orderings;
        Ok(self)
    }

    pub(crate) fn input_orderings(&self) -> &[Vec<SortExpr>] {
        &self.input_orderings
    }

    /// Returns the registered operation represented by this logical node.
    pub fn operation(&self) -> CuvsOperation {
        self.operation
    }

    /// Borrows options parsed and validated during node construction.
    pub fn validated_options(&self) -> &CuvsValidatedOptions {
        &self.options
    }

    /// Returns the Arrow result schema established by call validation.
    pub fn output_schema(&self) -> SchemaRef {
        Arc::clone(self.schema.inner())
    }

    pub(crate) fn invocation(&self) -> GpuFunctionInvocation {
        self.invocation
    }
}

impl PartialEq for CuvsLogicalNode {
    fn eq(&self, other: &Self) -> bool {
        self.operation == other.operation
            && self.inputs == other.inputs
            && self.input_orderings == other.input_orderings
            && self.options == other.options
            && self.invocation == other.invocation
    }
}

impl Eq for CuvsLogicalNode {}

impl Hash for CuvsLogicalNode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.operation.hash(state);
        self.inputs.hash(state);
        self.input_orderings.hash(state);
        self.options.hash(state);
        self.invocation.hash(state);
    }
}

impl PartialOrd for CuvsLogicalNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (&self.operation, &self.inputs, &self.input_orderings, &self.options, &self.invocation).partial_cmp(&(
            &other.operation,
            &other.inputs,
            &other.input_orderings,
            &other.options,
            &other.invocation,
        ))
    }
}

impl UserDefinedLogicalNodeCore for CuvsLogicalNode {
    fn name(&self) -> &str {
        "CuvsLogicalNode"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        self.inputs.iter().collect()
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    /// The input sort keys, flattened in relation-role order.
    fn expressions(&self) -> Vec<Expr> {
        input_ordering_expressions(&self.input_orderings)
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "CuvsLogicalNode: operation={}, relation_count={}, options={}",
            self.operation.descriptor().sql_function_name,
            self.inputs.len(),
            self.options.canonical_json()
        )?;
        fmt_input_orderings(
            f,
            self.operation.descriptor().relation_roles.iter().map(|role| role.as_str()),
            &self.input_orderings,
        )
    }

    fn with_exprs_and_inputs(&self, exprs: Vec<Expr>, inputs: Vec<LogicalPlan>) -> DataFusionResult<Self> {
        let Some(input_orderings) = input_orderings_with_expressions(&self.input_orderings, exprs) else {
            return Err(invalid_call(
                self.operation,
                "unexpected_logical_expressions",
                "cuVS logical node expressions must be its input sort keys",
            )
            .into());
        };
        let options_json =
            dense_relation_function(self.operation).options_json(&inputs, self.options.value_options().clone())?;
        Self::try_new_for_invocation(self.operation, inputs, &options_json, self.invocation)?
            .with_input_orderings(input_orderings)
            .map_err(DataFusionError::from)
    }

    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

/// What the relations of a call determine before any option value is known.
pub(super) struct RelationFacts {
    /// Type of each relation's `id`, in relation-role order.
    id_types: Vec<DataType>,
    /// Vector dimension of each relation; `None` for a variable-size list.
    dimensions: Vec<Option<usize>>,
    element: VectorElementType,
}

pub(super) fn relation_facts(
    operation: CuvsOperation,
    inputs: &[LogicalPlan],
    bindings: &[CuvsVectorRelationBinding],
) -> Result<RelationFacts> {
    let mut id_types = Vec::with_capacity(inputs.len());
    let mut dimensions = Vec::with_capacity(inputs.len());
    let mut elements = Vec::with_capacity(inputs.len());
    let roles = operation.descriptor().relation_roles;
    for ((input, role), binding) in inputs.iter().zip(roles.iter().copied()).zip(bindings) {
        if binding.relation_role() != role {
            return Err(invalid_call(
                operation,
                "binding_relation_mismatch",
                "cuVS options binding order does not match the relation arguments",
            ));
        }
        let first = bindings.first().filter(|first| first.relation_role() != role);
        let (id_type, dimension, element) = validate_relation_binding(operation, input.schema(), binding, first)?;
        id_types.push(id_type);
        dimensions.push(dimension);
        elements.push(element);
    }
    if elements.len() == 2 && elements[0] != elements[1] {
        return Err(invalid_relation(
            operation,
            roles[1].as_str(),
            single_feature(bindings[1].vector()),
            "vector_element_type_mismatch",
            format!(
                "{} element {} does not match {} element {}",
                roles[0].as_str(),
                elements[0].as_str(),
                roles[1].as_str(),
                elements[1].as_str()
            ),
        ));
    }
    if let [Some(first), Some(second)] = dimensions.as_slice()
        && first != second
    {
        return Err(invalid_relation(
            operation,
            roles[1].as_str(),
            single_feature(bindings[1].vector()),
            "vector_dimension_mismatch",
            format!("{} dimension {first} does not match {} dimension {second}", roles[0].as_str(), roles[1].as_str()),
        ));
    }
    if operation == CuvsOperation::Pca
        && let [Some(0 | 1)] = dimensions.as_slice()
    {
        return Err(invalid_call(
            operation,
            "insufficient_feature_dimension",
            "cuVS PCA requires at least two input feature columns",
        ));
    }
    Ok(RelationFacts { id_types, dimensions, element: elements[0] })
}

fn validate_options_for_relations(
    operation: CuvsOperation,
    facts: &RelationFacts,
    options: &CuvsValidatedOptions,
) -> Result<()> {
    let descriptor = operation.descriptor();
    if let Some(metric) = options.value_options().get("metric").and_then(Value::as_str)
        && let Some(supported) = descriptor.element_support(facts.element)
        && !supported.metrics.contains(&metric)
    {
        return Err(invalid_option(
            operation,
            "unsupported_vector_element_metric",
            Some("metric"),
            format!(
                "{} option 'metric' must be {} for {} vectors",
                descriptor.sql_function_name,
                quoted_alternatives(supported.metrics),
                facts.element.as_str()
            ),
        ));
    }
    let Some(dimension) = facts.dimensions[0] else {
        return Ok(());
    };
    match options.params() {
        VectorAlgorithmParams::IvfFlat(VectorIvfFlatParams { metric: VectorDistanceMetric::Cosine, .. })
        | VectorAlgorithmParams::IvfPq(VectorIvfPqParams { metric: VectorDistanceMetric::Cosine, .. })
            if dimension < 2 =>
        {
            Err(invalid_call(
                operation,
                "insufficient_feature_dimension",
                "cosine IVF search requires at least two dimensions",
            ))
        },
        VectorAlgorithmParams::TopK(params) if params.k > dimension => Err(invalid_option(
            operation,
            "k_exceeds_dimension",
            Some("k"),
            format!("k must not exceed the vector dimension ({dimension})"),
        )),
        _ => Ok(()),
    }
}

fn validate_relation_binding(
    operation: CuvsOperation,
    schema: &DFSchema,
    binding: &CuvsVectorRelationBinding,
    first: Option<&CuvsVectorRelationBinding>,
) -> Result<(DataType, Option<usize>, VectorElementType)> {
    let role = binding.relation_role().as_str();
    let id = relation_field(operation, role, schema, binding.id())?;
    if RelationIdType::from_data_type(id.data_type()).is_none() {
        return Err(unsupported_type(
            operation,
            role,
            binding.id(),
            id.data_type(),
            "Int32, Int64, Utf8, LargeUtf8, or Utf8View",
        ));
    }
    let id_type = id.data_type().clone();

    match binding.vector() {
        DenseVectorBinding::Columns(columns) => {
            let first = first.map(CuvsVectorRelationBinding::vector);
            let expected = feature_column_types(&supported_vector_elements(operation), columns, first);
            let mut element = None;
            for column in columns {
                let field = relation_field(operation, role, schema, column)?;
                let current = require_supported_vector_element(operation, role, field, field, &expected)?;
                if element.is_some_and(|element| element != current) {
                    return Err(invalid_relation(
                        operation,
                        role,
                        Some(column),
                        "vector_element_type_mismatch",
                        format!(
                            "cuVS {role} feature field '{column}' must have the same element type as the other feature fields"
                        ),
                    ));
                }
                element = Some(current);
            }
            Ok((id_type, Some(columns.len()), element.expect("validated non-empty columns")))
        },
        DenseVectorBinding::VectorColumn(column) => {
            let field = relation_field(operation, role, schema, column)?;
            let expected = feature_list_types(&supported_vector_elements(operation));
            match field.data_type() {
                DataType::FixedSizeList(element, dimension) if *dimension > 0 => {
                    let element = require_supported_vector_element(operation, role, field, element, &expected)?;
                    Ok((id_type, Some(*dimension as usize), element))
                },
                DataType::List(element) | DataType::LargeList(element) => {
                    let element = require_supported_vector_element(operation, role, field, element, &expected)?;
                    Ok((id_type, None, element))
                },
                actual => Err(unsupported_type(operation, role, column, actual, expected)),
            }
        },
    }
}

fn supported_vector_elements(operation: CuvsOperation) -> String {
    operation
        .descriptor()
        .vector_element_support
        .iter()
        .map(|support| support.element.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The element type of the feature column `field`, whose elements have the type
/// of `element`: the column itself, or the values of its lists.
fn require_supported_vector_element(
    operation: CuvsOperation,
    role: &'static str,
    field: &FieldRef,
    element: &FieldRef,
    expected: &str,
) -> Result<VectorElementType> {
    let element = VectorElementType::from_data_type(element.data_type())
        .filter(|element| operation.descriptor().element_support(*element).is_some())
        .ok_or_else(|| unsupported_type(operation, role, field.name(), field.data_type(), expected))?;
    Ok(element)
}

fn validate_known_cardinalities(
    operation: CuvsOperation,
    inputs: &[LogicalPlan],
    options: &CuvsValidatedOptions,
) -> Result<()> {
    let Some(input_rows) = known_row_count(&inputs[0]) else {
        return Ok(());
    };
    match options.params() {
        // A search over no rows finds no neighbors, whatever the index settings are.
        VectorAlgorithmParams::BruteForceKnn(_)
        | VectorAlgorithmParams::IvfFlat(_)
        | VectorAlgorithmParams::IvfPq(_)
        | VectorAlgorithmParams::Cagra(_)
            if input_rows == 0 => {},
        VectorAlgorithmParams::BruteForceKnn(_) => {},
        VectorAlgorithmParams::IvfFlat(VectorIvfFlatParams { n_lists, .. })
        | VectorAlgorithmParams::IvfPq(VectorIvfPqParams { n_lists, .. }) => {
            if *n_lists as usize > input_rows {
                return Err(invalid_option(
                    operation,
                    "invalid_dataset_cardinality",
                    Some("n_lists"),
                    format!("n_lists must not exceed the {input_rows} dataset rows"),
                ));
            }
        },
        VectorAlgorithmParams::Cagra(params) => {
            if params.intermediate_graph_degree as usize >= input_rows {
                return Err(invalid_option(
                    operation,
                    "invalid_dataset_cardinality",
                    Some("intermediate_graph_degree"),
                    format!(
                        "intermediate_graph_degree must be less than the {input_rows} dataset rows; lower it together \
                         with graph_degree, or use cuvs_brute_force_knn"
                    ),
                ));
            }
        },
        VectorAlgorithmParams::ResidentIndexSearch(_)
        | VectorAlgorithmParams::ExactSearch(_)
        | VectorAlgorithmParams::PairwiseDistance(_)
        | VectorAlgorithmParams::TopK(_) => {},
        VectorAlgorithmParams::KMeans(params) => {
            if input_rows == 0 {
                return Err(invalid_call(operation, "empty_input", "cuvs_kmeans requires a non-empty input relation"));
            }
            if params.n_clusters > input_rows {
                return Err(invalid_option(
                    operation,
                    "cluster_count_exceeds_input_rows",
                    Some("n_clusters"),
                    format!("n_clusters must not exceed the {input_rows} input rows"),
                ));
            }
        },
        VectorAlgorithmParams::Pca(_) => {
            if input_rows < 2 {
                return Err(invalid_call(
                    operation,
                    "insufficient_input_rows",
                    "cuvs_pca requires at least two input rows",
                ));
            }
        },
    }
    Ok(())
}

/// The result schema of a call with `values`, which holds at least every
/// option that decides result columns or has a default for them.
pub(super) fn output_schema(
    operation: CuvsOperation,
    inputs: &[LogicalPlan],
    facts: &RelationFacts,
    values: &Map<String, Value>,
    passthrough: &[RelationPassthrough],
) -> DataFusionResult<DFSchemaRef> {
    let id_type = |ordinal: usize| facts.id_types[ordinal].clone();
    let schema = match operation {
        CuvsOperation::BruteForceKnn | CuvsOperation::IvfFlat | CuvsOperation::IvfPq | CuvsOperation::Cagra => {
            vector_knn_output_schema(id_type(1), id_type(0))
        },
        CuvsOperation::PairwiseDistance => vector_pairwise_distance_output_schema(
            id_type(0),
            id_type(1),
            match facts.element {
                VectorElementType::Float64 => DataType::Float64,
                _ => DataType::Float32,
            },
        ),
        CuvsOperation::TopK => vector_top_k_output_schema(id_type(0)),
        CuvsOperation::KMeans => vector_kmeans_output_schema(id_type(0)),
        CuvsOperation::Pca => {
            let n_components = dense_relation_function(operation).column_count(values, "n_components")?;
            if let Some(dimension) = facts.dimensions[0].filter(|dimension| n_components > *dimension) {
                return Err(invalid_option(
                    operation,
                    "component_count_exceeds_dimension",
                    Some("n_components"),
                    format!("n_components must not exceed the feature dimension ({dimension})"),
                )
                .into());
            }
            vector_pca_output_schema(id_type(0), n_components)
        },
    };
    let schema = dense_relation_function(operation).schema_with_passthrough(schema, inputs, passthrough)?;
    Ok(Arc::new(DFSchema::try_from(schema.as_ref().clone())?))
}
