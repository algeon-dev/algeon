use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
#[cfg(feature = "cugraph")]
use arrow::{
    array::{ArrayRef, Int32Array, Int64Array},
    record_batch::RecordBatch,
};
#[cfg(feature = "cugraph")]
use datafusion::catalog::Session;
#[cfg(feature = "cugraph")]
use datafusion::datasource::{MemTable, TableProvider};
use datafusion::{common::Result as DataFusionResult, physical_plan::ExecutionPlan};
#[cfg(not(feature = "cugraph"))]
use datafusion::{
    common::tree_node::TreeNodeRecursion,
    execution::context::TaskContext,
    physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, PlanProperties, SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
};
#[cfg(not(feature = "cugraph"))]
use futures::stream;

use super::{
    CUGRAPH_EDGE_DESTINATION_COLUMN, CUGRAPH_EDGE_ID_COLUMN, CUGRAPH_EDGE_SOURCE_COLUMN, CUGRAPH_EDGE_WEIGHT_COLUMN,
    CugraphAlgorithmSpec, CugraphRelationRole, CugraphVertexIdDomain, PredicateSourceColumnRole,
    error::{VERTEX_DTYPE_MISMATCH, missing_column, unsupported_column_type},
    input_types::FLOAT_VALUE_DTYPES,
    types::NUMERIC_VERTEX_DTYPES,
    vertex_id_domain_for_call,
};
#[cfg(not(feature = "cugraph"))]
use super::{CugraphAlgorithm, plan};
#[cfg(feature = "cugraph")]
use super::{CugraphAlgorithmParams, CugraphBfsSource, CugraphBfsSourceVertex, error::invalid_argument, plan};
use crate::error::{Error, ErrorCode, Result};

#[cfg(not(feature = "cugraph"))]
#[derive(Debug)]
pub(super) struct CugraphFeatureDisabledExec {
    algorithm: CugraphAlgorithm,
    cache: Arc<PlanProperties>,
}

/// Whether this plan can only terminate at the zero-child executor for an
/// unavailable cuGraph feature. DataFusion may add output wrappers above that
/// executor, but every path still ends at the same typed rejection before any
/// CPU or GPU data execution can begin.
#[cfg(not(feature = "cugraph"))]
pub(crate) fn is_feature_disabled_execution_plan(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<CugraphFeatureDisabledExec>().is_some() || {
        let children = plan.children();
        !children.is_empty() && children.into_iter().all(|child| is_feature_disabled_execution_plan(child.as_ref()))
    }
}

#[cfg(feature = "cugraph")]
pub(crate) fn is_feature_disabled_execution_plan(_plan: &dyn ExecutionPlan) -> bool {
    false
}

#[cfg(not(feature = "cugraph"))]
impl CugraphFeatureDisabledExec {
    pub(super) fn new(
        algorithm: CugraphAlgorithm,
        schema: SchemaRef,
        projection: Option<Vec<usize>>,
        _limit: Option<usize>,
    ) -> Result<Self> {
        let schema = match projection {
            Some(projection) => Arc::new(Schema::new(
                projection
                    .iter()
                    .map(|index| {
                        schema
                            .fields()
                            .get(*index)
                            .cloned()
                            .ok_or_else(|| plan(format!("cuGraph output projection index {index} is out of range")))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )),
            None => schema,
        };
        Ok(Self {
            algorithm,
            cache: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
        })
    }
}

#[cfg(not(feature = "cugraph"))]
impl DisplayAs for CugraphFeatureDisabledExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CugraphFeatureDisabledExec: algorithm={}, reason=required_feature_disabled, required_feature=cugraph",
            self.algorithm.function_name()
        )
    }
}

#[cfg(not(feature = "cugraph"))]
impl ExecutionPlan for CugraphFeatureDisabledExec {
    fn name(&self) -> &str {
        "CugraphFeatureDisabledExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(plan("feature-disabled cuGraph SQL execution must not have input children").into())
        }
    }

    fn execute(
        &self,
        _partition: usize,
        _task_context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        // Flight SQL has already issued a ticket when physical execution
        // starts. The feature-gate error stays on that ticket's result stream,
        // and stream construction does not reject it. The stream still performs
        // no source scan, staging, or GPU work.
        let schema = self.schema();
        let error = super::feature_disabled(self.algorithm);
        let stream = stream::once(async move { Err(error.into()) });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

#[cfg(feature = "cugraph")]
pub(super) async fn literal_bfs_source_plan(
    state: &dyn Session,
    spec: &CugraphAlgorithmSpec,
    vertex_domain: &CugraphVertexIdDomain,
) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    let CugraphAlgorithmParams::Bfs(params) = &spec.params else {
        return Ok(None);
    };
    let CugraphBfsSource::LiteralList(values) = &params.source else {
        return Ok(None);
    };
    if !values.first().is_some_and(|value| matches!(value, CugraphBfsSourceVertex::Int64(_))) {
        return Ok(None);
    }
    let values = values
        .iter()
        .map(|value| match value {
            CugraphBfsSourceVertex::Int64(value) => Ok(*value),
            CugraphBfsSourceVertex::Utf8(_) => Err(plan("numeric BFS source list contained a string value")),
        })
        .collect::<Result<Vec<_>>>()?;
    let (data_type, array): (DataType, ArrayRef) = match vertex_domain {
        CugraphVertexIdDomain::Int32 => {
            let values = values
                .into_iter()
                .map(|value| {
                    i32::try_from(value).map_err(|_| {
                        invalid_argument(
                            spec.algorithm,
                            "source_vertices",
                            "missing_or_invalid_option",
                            "cugraph_bfs option 'source_vertices' holds a vertex outside the Int32 range of the edge \
                             columns",
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (DataType::Int32, Arc::new(Int32Array::from(values)) as ArrayRef)
        },
        CugraphVertexIdDomain::Int64 => (DataType::Int64, Arc::new(Int64Array::from(values)) as ArrayRef),
        CugraphVertexIdDomain::StringLogical => return Ok(None),
    };
    let schema = Arc::new(Schema::new(vec![Field::new("__source_vertex", data_type, false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array])?;
    let table = MemTable::try_new(schema, vec![vec![batch]])?;
    table.scan(state, None, &[], None).await.map(Some)
}

pub(super) fn validate_edge_source_schema(
    spec: &CugraphAlgorithmSpec,
    schema: &SchemaRef,
) -> Result<CugraphVertexIdDomain> {
    let role = CugraphRelationRole::Edges.as_str();
    let missing_edge_column = |field, message| {
        missing_column(
            ErrorCode::FieldNotFound,
            "algeon_datafusion.cugraph_sql.edge_source_schema",
            spec.algorithm,
            role,
            field,
            message,
        )
    };
    let src = schema.field_with_name(CUGRAPH_EDGE_SOURCE_COLUMN).map_err(|_| {
        missing_edge_column(CUGRAPH_EDGE_SOURCE_COLUMN, "cuGraph edge child is missing canonical source column 'src'")
    })?;
    let dst = schema.field_with_name(CUGRAPH_EDGE_DESTINATION_COLUMN).map_err(|_| {
        missing_edge_column(
            CUGRAPH_EDGE_DESTINATION_COLUMN,
            "cuGraph edge child is missing canonical destination column 'dst'",
        )
    })?;
    let domain = vertex_id_domain_for_call(spec.algorithm, &spec.params, src.data_type(), dst.data_type())?;
    // Graph admission rejects any other weight dtype; checking here keeps
    // `gpu_validate_call` in agreement with execution.
    if let Ok(weight) = schema.field_with_name(CUGRAPH_EDGE_WEIGHT_COLUMN)
        && !FLOAT_VALUE_DTYPES.contains(weight.data_type())
    {
        return Err(unsupported_value_type(spec, role, weight, "unsupported_weight_dtype"));
    }
    if spec.has_edge_id {
        let edge_id = schema.field_with_name(CUGRAPH_EDGE_ID_COLUMN).map_err(|_| {
            missing_edge_column(
                CUGRAPH_EDGE_ID_COLUMN,
                "cuGraph edge child is missing canonical edge-id column 'edge_id'",
            )
        })?;
        validate_edge_id_type(spec, role, edge_id, &domain)?;
    }
    Ok(domain)
}

pub(super) fn validate_predicate_source_schema(
    spec: &CugraphAlgorithmSpec,
    relation_role: &'static str,
    source: &[PredicateSourceColumnRole],
    schema: &SchemaRef,
    vertex_domain: &CugraphVertexIdDomain,
) -> Result<()> {
    for role in source {
        let name = role.canonical_name();
        let field = schema.field_with_name(name).map_err(|_| {
            missing_column(
                ErrorCode::FieldNotFound,
                "algeon_datafusion.cugraph_sql.side_input_schema",
                spec.algorithm,
                relation_role,
                name,
                format!("cuGraph side-input child is missing canonical column '{name}'"),
            )
        })?;
        match role {
            PredicateSourceColumnRole::Vertex
            | PredicateSourceColumnRole::Source
            | PredicateSourceColumnRole::Destination
            | PredicateSourceColumnRole::FirstVertex
            | PredicateSourceColumnRole::SecondVertex => {
                if !vertex_domain.accepts(field.data_type()) {
                    return Err(unsupported_column_type(
                        spec.algorithm,
                        relation_role,
                        name,
                        field.data_type(),
                        vertex_domain.compatible_dtypes(),
                        VERTEX_DTYPE_MISMATCH,
                        " to match the vertices of the edges relation",
                    ));
                }
            },
            PredicateSourceColumnRole::EdgeId => validate_edge_id_type(spec, relation_role, field, vertex_domain)?,
            PredicateSourceColumnRole::FloatValue => {
                if !FLOAT_VALUE_DTYPES.contains(field.data_type()) {
                    return Err(unsupported_value_type(spec, relation_role, field, "unsupported_value_dtype"));
                }
            },
            PredicateSourceColumnRole::Radius
            | PredicateSourceColumnRole::Mobility
            | PredicateSourceColumnRole::Mass
            | PredicateSourceColumnRole::X
            | PredicateSourceColumnRole::Y => {
                if field.data_type() != &DataType::Float32 {
                    return Err(unsupported_column_type(
                        spec.algorithm,
                        relation_role,
                        name,
                        field.data_type(),
                        &[DataType::Float32],
                        "unsupported_value_dtype",
                        "",
                    ));
                }
            },
        }
    }
    Ok(())
}

/// Rejection of a weight or value column that [`super::input_types`] could not
/// convert. It converts a narrow integer column, but no cast target is an
/// integer type: `expected_types` names the types to cast to.
fn unsupported_value_type(
    spec: &CugraphAlgorithmSpec,
    relation_role: &'static str,
    field: &Field,
    reason: &'static str,
) -> Error {
    unsupported_column_type(
        spec.algorithm,
        relation_role,
        field.name(),
        field.data_type(),
        &FLOAT_VALUE_DTYPES,
        reason,
        ", or an integer type of up to 32 bits",
    )
}

/// Checks an edge ID against the vertices, whose type cuGraph stores it in. A
/// call that maps its vertices through a codebook has no edge IDs.
fn validate_edge_id_type(
    spec: &CugraphAlgorithmSpec,
    relation_role: &'static str,
    edge_id: &Field,
    vertex_domain: &CugraphVertexIdDomain,
) -> Result<()> {
    let actual = edge_id.data_type();
    if vertex_domain.requires_mapping(spec.algorithm) {
        let vertices = if vertex_domain.is_string_logical() { "string" } else { "Int64" };
        return Err(unsupported_column_type(
            spec.algorithm,
            relation_role,
            CUGRAPH_EDGE_ID_COLUMN,
            actual,
            &[],
            "edge_id_with_mapped_vertices",
            &format!(" when the edges relation has {vertices} vertices"),
        ));
    }
    if vertex_domain.accepts(actual) {
        return Ok(());
    }
    // An Int64 edge ID widens Int32 vertices, unless the algorithm would then
    // map them.
    let accepted: &[DataType] = if CugraphVertexIdDomain::Int64.requires_mapping(spec.algorithm) {
        &[DataType::Int32]
    } else {
        &NUMERIC_VERTEX_DTYPES
    };
    Err(unsupported_column_type(
        spec.algorithm,
        relation_role,
        CUGRAPH_EDGE_ID_COLUMN,
        actual,
        accepted,
        "unsupported_edge_id_dtype",
        "",
    ))
}
