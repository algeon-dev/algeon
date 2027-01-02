//! Shared dense-relation device packing for GPU UDTF executors.

#[cfg(feature = "cuml")]
use std::slice;
use std::{collections::BTreeMap, sync::Arc};

use arrow::datatypes::{DataType, SchemaRef};
use cudf::{
    DenseMatrixLayout, PackedMatrix, Runtime, Series, TypeId, core::error::FactKeyName,
    frame::dataframe::GpuRecordBatch,
};
use query_planning::{
    backend::BackendCapabilities,
    error::{QueryError, QueryErrorCode, RAPIDS_LIBRARY_FACT, Result},
    plan::{DenseVectorBinding, NodeId, QueryPlan, VectorRowIdBinding},
};
use query_runtime::{
    observability::{
        RuntimeOperatorStageGuard, RuntimeOperatorStageIdentity, RuntimeOperatorStageKind, stage_context_from_execution,
    },
    runtime::{ExecutionContext, resident::GpuDataFrame},
};

use crate::{
    exec::{cudf_query_error, invalid_node_reference},
    rapids_backend::rapids_backend,
};

/// Evaluated relation frames of one dense-relation node. Bindings name a
/// relation by its position in the node's `inputs`; the frames are keyed by
/// node id because inputs that share a plan node share one evaluated frame.
#[derive(Clone, Copy)]
pub(super) struct DenseRelationInputs<'a> {
    node_ids: &'a [NodeId],
    frames: &'a BTreeMap<NodeId, GpuDataFrame>,
    /// Position and rows of the one relation that replaces its evaluated frame.
    #[cfg(feature = "cuvs")]
    replaced: Option<(usize, &'a GpuDataFrame)>,
}

impl<'a> DenseRelationInputs<'a> {
    pub(super) fn new(node_ids: &'a [NodeId], frames: &'a BTreeMap<NodeId, GpuDataFrame>) -> Self {
        Self {
            node_ids,
            frames,
            #[cfg(feature = "cuvs")]
            replaced: None,
        }
    }

    /// Reads the relation at `ordinal` from `frame`, which has the schema of
    /// the evaluated relation.
    #[cfg(feature = "cuvs")]
    pub(super) fn with_relation(self, ordinal: usize, frame: &'a GpuDataFrame) -> Self {
        Self { replaced: Some((ordinal, frame)), ..self }
    }

    /// Plan construction proves that every binding ordinal indexes `inputs`.
    pub(super) fn node_id(&self, ordinal: usize) -> NodeId {
        self.node_ids[ordinal]
    }
}

pub(super) struct DenseRelationOperations {
    /// RAPIDS library whose input contract the packed relation feeds,
    /// recorded as the `rapids_library` fact of its input and output errors.
    pub(super) library: &'static str,
    pub(super) pack: &'static str,
    pub(super) before_pack: &'static str,
    pub(super) before_uniform_list_pack: &'static str,
    pub(super) execute: &'static str,
    pub(super) assemble: &'static str,
}

pub(super) const VECTOR_OPERATIONS: DenseRelationOperations = DenseRelationOperations {
    library: "cuvs",
    pack: "query_engine.vector_algorithm.pack",
    before_pack: "query_engine.vector_algorithm.before_pack",
    before_uniform_list_pack: "query_engine.vector_algorithm.before_uniform_list_pack",
    execute: "query_engine.vector_algorithm.execute",
    assemble: "query_engine.vector_algorithm.assemble",
};
#[cfg(feature = "cuml")]
pub(super) const ML_OPERATIONS: DenseRelationOperations = DenseRelationOperations {
    library: "cuml",
    pack: "query_engine.ml_algorithm.pack",
    before_pack: "query_engine.ml_algorithm.before_pack",
    before_uniform_list_pack: "query_engine.ml_algorithm.before_uniform_list_pack",
    execute: "query_engine.ml_algorithm.execute",
    assemble: "query_engine.ml_algorithm.assemble",
};
pub(super) fn relation_row_ordinals_for(
    ops: &DenseRelationOperations,
    runtime: &Runtime,
    rows: usize,
    message: &'static str,
) -> Result<Series> {
    runtime.sequence(0_u64, 1_u64, rows).map_err(|error| cudf_query_error(ops.assemble, message, error))
}

pub(super) fn relation_id_series_for(
    ops: &DenseRelationOperations,
    binding: &VectorRowIdBinding,
    input: &GpuDataFrame,
    relation_role: &'static str,
) -> Result<Series> {
    let VectorRowIdBinding::Column(column) = binding else {
        return Err(QueryError::new(
            QueryErrorCode::Internal,
            ops.assemble,
            "validated vector result relation is missing its logical row-id column",
        )
        .with_fact("relation_role", relation_role)
        .with_fact("reason", "missing_logical_row_id_column"));
    };
    input.frame().series(column).map_err(|error| {
        cudf_query_error(ops.assemble, "failed to access vector relation logical ids", error)
            .with_fact("relation_role", relation_role)
            .with_fact("column", column)
    })
}

/// Which feature values of a relation the consumer accepts.
#[derive(Clone, Copy)]
pub(super) enum FeatureRule {
    /// Neither null nor, for floating-point features, NaN or infinite.
    Finite,
    /// Null and NaN are missing values. The features convert to this floating
    /// type, in which every other value must be finite.
    #[cfg(feature = "cuml")]
    MissingAsNan(TypeId),
}

/// Columns of one dense relation whose values the executor validates. IDs and
/// labels must not be null, and floating-point labels must be finite.
#[derive(Clone, Copy)]
pub(super) struct RelationColumns<'a> {
    pub(super) role: &'static str,
    /// Position of the relation among the node's inputs.
    pub(super) input: usize,
    pub(super) row_id: &'a VectorRowIdBinding,
    pub(super) vector: &'a DenseVectorBinding,
    pub(super) feature_rule: FeatureRule,
    pub(super) label: Option<&'a str>,
}

/// The NaN or infinite value a relation rejects, with the reason it reports.
#[derive(Clone, Copy)]
enum NonFiniteValues {
    Feature,
    #[cfg(feature = "cuml")]
    Label,
    VectorValue,
    /// A feature that is infinite after conversion to the given type.
    #[cfg(feature = "cuml")]
    InfiniteFeature(TypeId),
    /// The list element form of `InfiniteFeature`.
    #[cfg(feature = "cuml")]
    InfiniteVectorValue(TypeId),
}

impl NonFiniteValues {
    const fn reason(self) -> &'static str {
        match self {
            Self::Feature => "non_finite_feature_value",
            #[cfg(feature = "cuml")]
            Self::Label => "non_finite_label_value",
            Self::VectorValue => "non_finite_vector_value",
            #[cfg(feature = "cuml")]
            Self::InfiniteFeature(_) => "infinite_feature_value",
            #[cfg(feature = "cuml")]
            Self::InfiniteVectorValue(_) => "infinite_vector_value",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::Feature => "relation feature column contains NaN or infinite values",
            #[cfg(feature = "cuml")]
            Self::Label => "relation label column contains NaN or infinite values",
            Self::VectorValue => "relation vector column contains NaN or infinite elements",
            #[cfg(feature = "cuml")]
            Self::InfiniteFeature(TypeId::Float32) => {
                "relation feature column contains infinite values or values beyond the Float32 range"
            },
            #[cfg(feature = "cuml")]
            Self::InfiniteFeature(_) => "relation feature column contains infinite values",
            #[cfg(feature = "cuml")]
            Self::InfiniteVectorValue(TypeId::Float32) => {
                "relation vector column contains infinite elements or elements beyond the Float32 range"
            },
            #[cfg(feature = "cuml")]
            Self::InfiniteVectorValue(_) => "relation vector column contains infinite elements",
        }
    }

    /// Fact that counts the rejected values. A rule that accepts NaN counts
    /// only the infinite ones.
    const fn count_fact(self) -> &'static str {
        match self {
            #[cfg(feature = "cuml")]
            Self::InfiniteFeature(_) | Self::InfiniteVectorValue(_) => "infinite_count",
            _ => "non_finite_count",
        }
    }
}

/// `validation_reason` of every cuDF rejection of NaN and infinite values.
const CUDF_NON_FINITE_REASON: &str = "non_finite_vector_value";
/// `validation_reason` of the cuDF rejection that accepts NaN.
const CUDF_INFINITE_REASON: &str = "infinite_feature_value";

fn non_finite_values_error(
    ops: &DenseRelationOperations,
    node_id: NodeId,
    algorithm: &str,
    role: &'static str,
    column: &str,
    values: NonFiniteValues,
    count: Option<&str>,
) -> QueryError {
    let error = QueryError::new(QueryErrorCode::RapidsInvalidInput, ops.pack, values.message())
        .with_fact(RAPIDS_LIBRARY_FACT, ops.library)
        .with_fact("node_id", node_id)
        .with_fact("algorithm", algorithm)
        .with_fact("relation_role", role)
        .with_fact("column", column)
        .with_fact("reason", values.reason())
        .with_fact("remedy", "remove these rows or replace the values in the relation subquery");
    match count {
        Some(count) => error.with_fact(values.count_fact(), count),
        None => error,
    }
}

/// Names the relation and column behind a rejection of NaN or infinite values.
///
/// Packing validates one matrix over all wide feature columns, so its error
/// knows only the relation and the value count. This function runs after such
/// a failure and validates the columns one at a time in relation order, each
/// under the relation's [`FeatureRule`]. Any other error, and a rejection no
/// input column explains, such as a Float64 value outside the Float32 range
/// under [`FeatureRule::Finite`], is returned unchanged.
#[expect(clippy::too_many_arguments, reason = "the failed operator and its inputs identify the rejected column")]
pub(super) fn locate_rejected_input<'a>(
    ops: &DenseRelationOperations,
    runtime: &Runtime,
    plan: &QueryPlan,
    inputs: DenseRelationInputs<'_>,
    node_id: NodeId,
    algorithm: &str,
    relations: impl Iterator<Item = RelationColumns<'a>>,
    error: QueryError,
) -> QueryError {
    if !matches!(error.fact_value("validation_reason"), Some(CUDF_NON_FINITE_REASON | CUDF_INFINITE_REASON)) {
        return error;
    }
    for relation in relations {
        let Ok(input) = relation_input_for(ops, inputs, relation.input, node_id, relation.role) else {
            continue;
        };
        let features = match (relation.vector, relation.feature_rule) {
            (DenseVectorBinding::Columns(columns), _) => columns.as_slice(),
            // Exporting the list already named the column.
            (DenseVectorBinding::VectorColumn(_), FeatureRule::Finite) => &[],
            #[cfg(feature = "cuml")]
            (DenseVectorBinding::VectorColumn(column), FeatureRule::MissingAsNan(_)) => slice::from_ref(column),
        }
        .iter()
        .map(|column| {
            let values = match (relation.vector, relation.feature_rule) {
                (_, FeatureRule::Finite) => NonFiniteValues::Feature,
                #[cfg(feature = "cuml")]
                (DenseVectorBinding::Columns(_), FeatureRule::MissingAsNan(element)) => {
                    NonFiniteValues::InfiniteFeature(element)
                },
                #[cfg(feature = "cuml")]
                (DenseVectorBinding::VectorColumn(_), FeatureRule::MissingAsNan(element)) => {
                    NonFiniteValues::InfiniteVectorValue(element)
                },
            };
            (column.as_str(), values)
        });
        #[cfg(feature = "cuml")]
        let features = features.chain(relation.label.map(|column| (column, NonFiniteValues::Label)));
        for (column, values) in features {
            let count = match values {
                #[cfg(feature = "cuml")]
                NonFiniteValues::InfiniteFeature(element) | NonFiniteValues::InfiniteVectorValue(element) => plan
                    .node(inputs.node_id(relation.input))
                    .and_then(|node| infinite_count(runtime, input, node.output_schema(), column, element)),
                _ => non_finite_count(runtime, input, column),
            };
            if let Some(count) = count {
                return non_finite_values_error(
                    ops,
                    node_id,
                    algorithm,
                    relation.role,
                    column,
                    values,
                    Some(count.as_str()),
                )
                .with_source(error);
            }
        }
    }
    error
}

/// The number of NaN and infinite values in a floating-point column, or `None`
/// when it has none, holds another type, or cannot be read.
fn non_finite_count(runtime: &Runtime, input: &GpuDataFrame, column: &str) -> Option<String> {
    let series = input.frame().series(column).ok()?;
    if !matches!(series.dtype().ok()?.id(), TypeId::Float32 | TypeId::Float64) {
        return None;
    }
    let packed = runtime.pack_columns(&[series.as_column()], DenseMatrixLayout::ColumnMajor).ok()?;
    let rejection = packed.validate().err()?;
    rejection.detail_value("non_finite_count").map(str::to_owned)
}

/// The number of values in a feature or list column that are infinite after
/// conversion to `element`, or `None` when it has none or cannot be read.
#[cfg(feature = "cuml")]
fn infinite_count(
    runtime: &Runtime,
    input: &GpuDataFrame,
    schema: &SchemaRef,
    column: &str,
    element: TypeId,
) -> Option<String> {
    let (field_index, field) = schema.column_with_name(column)?;
    let packed = if field.data_type().is_list() {
        GpuRecordBatch::new_on(input.frame().clone(), Arc::clone(schema), runtime.exec())
            .and_then(|batch| batch.pack_list_nulls_as_nan(runtime, field_index, element))
    } else {
        input
            .frame()
            .series(column)
            .and_then(|series| runtime.pack_columns_nulls_as_nan(&[series.as_column()], element))
    }
    .ok()?;
    let rejection = packed.validate_missing_as_nan().err()?;
    rejection.detail_value("infinite_count").map(str::to_owned)
}

/// The null-bearing value a relation rejects, with the reason it reports.
#[derive(Clone, Copy)]
enum NullValues {
    Id,
    Feature,
    Label,
    VectorRow,
    VectorValue,
}

impl NullValues {
    const fn reason(self) -> &'static str {
        match self {
            Self::Id => "null_id_value",
            Self::Feature => "null_feature_value",
            Self::Label => "null_label_value",
            Self::VectorRow => "null_vector_row",
            Self::VectorValue => "null_vector_value",
        }
    }

    const fn message(self) -> &'static str {
        match self {
            Self::Id => "relation ID column contains null values",
            Self::Feature => "relation feature column contains null values",
            Self::Label => "relation label column contains null values",
            Self::VectorRow => "relation vector column contains null rows",
            Self::VectorValue => "relation vector column contains null elements",
        }
    }
}

/// The caller's data holds a null where the function accepts none, so the
/// failure is an input error naming the relation role and column. Schema
/// nullability is not part of this contract; only values are.
fn null_values_error(
    ops: &DenseRelationOperations,
    node_id: NodeId,
    algorithm: &str,
    role: &'static str,
    column: &str,
    values: NullValues,
    null_count: Option<usize>,
) -> QueryError {
    let error = QueryError::new(QueryErrorCode::RapidsInvalidInput, ops.pack, values.message()).with_fact(RAPIDS_LIBRARY_FACT, ops.library)
        .with_fact("node_id", node_id)
        .with_fact("algorithm", algorithm)
        .with_fact("relation_role", role)
        .with_fact("column", column)
        .with_fact("reason", values.reason())
        .with_fact(
            "remedy",
            "remove the null rows with WHERE column IS NOT NULL or replace the nulls with COALESCE in the relation subquery",
        );
    match null_count {
        Some(null_count) => error.with_fact("null_count", null_count),
        None => error,
    }
}

/// Whether `error` rejects rows that filtering can remove before packing.
/// Variable-width lists can become uniform and positive-width after filtering.
#[cfg(feature = "cuvs")]
pub(super) fn rejects_relation_rows(error: &QueryError) -> bool {
    let null_values =
        [NullValues::Id, NullValues::Feature, NullValues::VectorRow, NullValues::VectorValue].map(NullValues::reason);
    let non_finite_values = [NonFiniteValues::Feature, NonFiniteValues::VectorValue].map(NonFiniteValues::reason);
    error
        .fact_value("reason")
        .is_some_and(|reason| null_values.contains(&reason) || non_finite_values.contains(&reason))
        || matches!(
            error.fact_value("validation_reason"),
            Some(CUDF_NON_FINITE_REASON | "non_positive_vector_dimension" | "non_uniform_vector_dimension")
        )
}

/// Rejects null ids, labels and, under [`FeatureRule::Finite`], wide feature
/// values of one relation. List vector columns are proven while their export
/// is prepared, and [`list_export_error`] names the column for those failures.
pub(super) fn require_null_free_relation(
    ops: &DenseRelationOperations,
    inputs: DenseRelationInputs<'_>,
    node_id: NodeId,
    algorithm: &str,
    relation: RelationColumns<'_>,
) -> Result<()> {
    let RelationColumns { role, input, row_id, vector, feature_rule, label } = relation;
    let frame = relation_input_for(ops, inputs, input, node_id, role)?.frame();
    let ids = match row_id {
        VectorRowIdBinding::Column(column) => Some((column.as_str(), NullValues::Id)),
        VectorRowIdBinding::RowIndex => None,
    };
    let features = match (vector, feature_rule) {
        (DenseVectorBinding::Columns(columns), FeatureRule::Finite) => columns.as_slice(),
        _ => &[],
    }
    .iter()
    .map(|column| (column.as_str(), NullValues::Feature));
    let labels = label.map(|column| (column, NullValues::Label));
    for (column, values) in ids.into_iter().chain(features).chain(labels) {
        let series = frame.series(column).map_err(|error| {
            cudf_query_error(ops.pack, "failed to read a relation column for null validation", error)
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
        })?;
        let null_count = series.null_count();
        if null_count != 0 {
            return Err(null_values_error(ops, node_id, algorithm, role, column, values, Some(null_count)));
        }
    }
    Ok(())
}

/// Projects a failure to prove a list vector column for export. cuDF rejects
/// null rows, null elements, and NaN or infinite elements by reason; the
/// relation role and column name are known only here.
pub(super) fn list_export_error(
    ops: &DenseRelationOperations,
    message: &'static str,
    error: cudf::Error,
    node_id: NodeId,
    algorithm: &str,
    relation: (&'static str, &str),
) -> QueryError {
    let (role, column) = relation;
    if error
        .fact_value(FactKeyName::ValidationReason)
        .is_some_and(|reason| reason.to_string() == CUDF_NON_FINITE_REASON)
    {
        let count = error.detail_value("non_finite_count");
        return non_finite_values_error(ops, node_id, algorithm, role, column, NonFiniteValues::VectorValue, count)
            .with_source(error);
    }
    let values = match error.detail_value("reason") {
        Some("null_vector_row") => Some(NullValues::VectorRow),
        Some("null_vector_value") => Some(NullValues::VectorValue),
        _ => None,
    };
    match values {
        Some(values) => null_values_error(ops, node_id, algorithm, role, column, values, None).with_source(error),
        None => cudf_query_error(ops.pack, message, error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column),
    }
}

pub(super) fn require_series_contract_for(
    ops: &DenseRelationOperations,
    series: &Series,
    expected_type: TypeId,
    expected_rows: usize,
    output: &str,
) -> Result<()> {
    let actual_type = series.dtype().map_err(|error| {
        cudf_query_error(ops.assemble, "failed to inspect vector native output type", error).with_fact("output", output)
    })?;
    if actual_type.id() != expected_type || series.len() != expected_rows || series.null_count() != 0 {
        return Err(QueryError::new(
            QueryErrorCode::RapidsInvariantViolation,
            ops.assemble,
            "vector native output does not match its device assembly contract",
        )
        .with_fact(RAPIDS_LIBRARY_FACT, ops.library)
        .with_fact("output", output)
        .with_fact("expected_type", expected_type.name())
        .with_fact("actual_type", actual_type.id().name())
        .with_fact("expected_rows", expected_rows)
        .with_fact("actual_rows", series.len())
        .with_fact("null_count", series.null_count())
        .with_fact("reason", "invalid_native_output_contract"));
    }
    Ok(())
}

#[cfg(feature = "cuvs")]
pub(super) fn require_libcudf_row_count(rows: usize, algorithm: &'static str) -> Result<()> {
    if rows <= i32::MAX as usize {
        return Ok(());
    }
    Err(QueryError::new(
        QueryErrorCode::RapidsInvalidInput,
        VECTOR_OPERATIONS.assemble,
        "vector result row count exceeds libcudf size_type range",
    )
    .with_fact(RAPIDS_LIBRARY_FACT, "cudf")
    .with_fact("algorithm", algorithm)
    .with_fact("rows", rows)
    .with_fact("maximum_rows", i32::MAX)
    .with_fact("reason", "row_count_exceeds_libcudf_size_type"))
}

#[cfg(feature = "cuvs")]
#[expect(clippy::too_many_arguments, reason = "the relation binding and family identity identify the failure")]
pub(super) fn relation_element_type_for(
    ops: &DenseRelationOperations,
    plan: &QueryPlan,
    inputs: DenseRelationInputs<'_>,
    ordinal: usize,
    binding: &DenseVectorBinding,
    node_id: NodeId,
    algorithm: &str,
    role: &'static str,
) -> Result<TypeId> {
    let input_id = inputs.node_id(ordinal);
    let schema = plan
        .node(input_id)
        .ok_or_else(|| invalid_node_reference(input_id, "vector relation references a missing input"))?
        .output_schema();
    let column = match binding {
        DenseVectorBinding::Columns(columns) => {
            let input = relation_input_for(ops, inputs, ordinal, node_id, role)?;
            return input
                .frame()
                .series(&columns[0])
                .and_then(|series| series.dtype())
                .map(|dtype| dtype.id())
                .map_err(|error| {
                    cudf_query_error(ops.pack, "failed to inspect evaluated vector element type", error)
                        .with_fact("relation_role", role)
                });
        },
        DenseVectorBinding::VectorColumn(column) => column,
    };
    let field = schema.field_with_name(column).map_err(|_| {
        QueryError::new(QueryErrorCode::RapidsInvalidInput, ops.execute, "vector column is absent from input schema")
            .with_fact(RAPIDS_LIBRARY_FACT, ops.library)
            .with_fact("node_id", node_id)
            .with_fact("algorithm", algorithm)
            .with_fact("reason", "missing_feature_column")
    })?;
    let element = match field.data_type() {
        DataType::FixedSizeList(element, _) | DataType::List(element) | DataType::LargeList(element) => {
            element.data_type()
        },
        other => other,
    };
    match element {
        DataType::Float32 => Ok(TypeId::Float32),
        DataType::Float64 => Ok(TypeId::Float64),
        DataType::Int8 => Ok(TypeId::Int8),
        DataType::UInt8 => Ok(TypeId::UInt8),
        _ => Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            ops.pack,
            "vector element type is not supported by this operation",
        )
        .with_fact("node_id", node_id)
        .with_fact("algorithm", algorithm)
        .with_fact("relation_role", role)
        .with_fact("reason", "unsupported_vector_element_type")
        .with_fact("arrow_type", format!("{element:?}"))),
    }
}

pub(super) fn matrix_layout_name(layout: DenseMatrixLayout) -> &'static str {
    match layout {
        DenseMatrixLayout::RowMajor => "row_major",
        DenseMatrixLayout::ColumnMajor => "column_major",
    }
}

/// Packs one relation into a matrix of `element`, the type its native
/// consumer reads. A Float64 relation packed for a Float32 consumer is packed
/// as Float64 and narrowed on the device inside the same pack stage; any other
/// element mismatch is an unsupported-type error.
#[expect(clippy::too_many_arguments, reason = "the caller supplies its relation binding and observation identity")]
pub(super) fn pack_dense_relation_for(
    ops: &DenseRelationOperations,
    context: &ExecutionContext,
    runtime: &Runtime,
    plan: &QueryPlan,
    node_id: NodeId,
    role: &'static str,
    algorithm: &'static str,
    input_id: NodeId,
    binding: &DenseVectorBinding,
    input: &GpuDataFrame,
    element: TypeId,
    layout: DenseMatrixLayout,
    identity: RuntimeOperatorStageIdentity,
    stage: RuntimeOperatorStageKind,
) -> Result<(PackedMatrix, usize)> {
    let schema = plan
        .node(input_id)
        .ok_or_else(|| invalid_node_reference(input_id, "vector relation references a missing input"))?
        .output_schema();
    let pack_operation = ops.pack;
    let column = match binding {
        DenseVectorBinding::Columns(_) => None,
        DenseVectorBinding::VectorColumn(column) => Some(column.as_str()),
    };
    let uniform = column.is_some_and(|name| {
        matches!(
            schema.field_with_name(name).map(|field| field.data_type()),
            Ok(DataType::List(_) | DataType::LargeList(_))
        )
    });
    if uniform {
        context.check_cancellation(ops.before_pack)?;
        let column = column.expect("uniform binding is a vector column");
        let batch =
            GpuRecordBatch::new_on(input.frame().clone(), Arc::clone(schema), runtime.exec()).map_err(|error| {
                cudf_query_error(
                    pack_operation,
                    "failed to bind the vector relation to its variable-width List schema",
                    error,
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
            })?;
        let field_index = field_index(schema, column, node_id, role, pack_operation)?;
        let validated = batch.try_prepare_uniform_list_export_on(field_index, runtime.exec()).map_err(|error| {
            list_export_error(
                ops,
                "failed to prove uniform List vector offsets and finite values",
                error,
                node_id,
                algorithm,
                (role, column),
            )
        })?;
        let narrow = requires_narrowing(validated.element(), element, node_id, algorithm, role, pack_operation)?;
        let dimension = validated.dimension();
        let rows = validated.rows();
        let bytes = packed_bytes(rows, dimension, element, node_id, role, ops)?;
        let guard = pack_guard(context, stage, identity, role, dimension, layout, rows, input)?;
        if let Err(error) = context.check_cancellation(ops.before_uniform_list_pack) {
            guard.fail(&error);
            return Err(error);
        }
        let result = validated
            .pack_active_child_into_runtime(runtime, layout)
            .map_err(|error| {
                cudf_query_error(
                    pack_operation,
                    "failed to pack the validated uniform List vector child into an owned matrix",
                    error,
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
            })
            .and_then(|packed| narrow_packed(runtime, packed, narrow, node_id, role, pack_operation));
        return finish_pack(guard, result, rows, dimension, bytes);
    }
    let dimension = relation_dimension_for(binding, schema, node_id, role, pack_operation)?;
    let rows = input.num_rows();
    let bytes = packed_bytes(rows, dimension, element, node_id, role, ops)?;
    let guard = pack_guard(context, stage, identity, role, dimension, layout, rows, input)?;
    if let Err(error) = context.check_cancellation(ops.before_pack) {
        guard.fail(&error);
        return Err(error);
    }
    let result = match binding {
        DenseVectorBinding::Columns(columns) => {
            let selected = input.frame().select(columns.iter().map(String::as_str)).map_err(|error| {
                cudf_query_error(pack_operation, "failed to select vector feature columns", error)
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
            });
            selected.and_then(|selected| {
                let series =
                    columns.iter().map(|column| selected.series(column)).collect::<cudf::Result<Vec<_>>>().map_err(
                        |error| {
                            cudf_query_error(pack_operation, "failed to access vector feature columns", error)
                                .with_fact("node_id", node_id)
                                .with_fact("relation_role", role)
                        },
                    )?;
                let actual = series[0].dtype().map_err(|error| {
                    cudf_query_error(pack_operation, "failed to inspect vector feature element type", error)
                })?;
                let narrow = requires_narrowing(actual.id(), element, node_id, algorithm, role, pack_operation)?;
                let packed = runtime
                    .pack_columns(&series.iter().map(Series::as_column).collect::<Vec<_>>(), layout)
                    .map_err(|error| {
                        cudf_query_error(
                            pack_operation,
                            "failed to pack the wide feature columns into an owned matrix",
                            error,
                        )
                        .with_fact("node_id", node_id)
                        .with_fact("relation_role", role)
                    })?;
                narrow_packed(runtime, packed, narrow, node_id, role, pack_operation)
            })
        },
        DenseVectorBinding::VectorColumn(column) => (|| {
            let batch =
                GpuRecordBatch::new_on(input.frame().clone(), Arc::clone(schema), runtime.exec()).map_err(|error| {
                    cudf_query_error(
                        pack_operation,
                        "failed to bind the vector relation to its FixedSizeList schema",
                        error,
                    )
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
                    .with_fact("column", column)
                })?;
            let field_index = field_index(schema, column, node_id, role, pack_operation)?;
            let validated =
                batch.try_prepare_fixed_size_list_export_on(field_index, runtime.exec()).map_err(|error| {
                    list_export_error(
                        ops,
                        "failed to prove the FixedSizeList vector child range and finite values",
                        error,
                        node_id,
                        algorithm,
                        (role, column),
                    )
                })?;
            let narrow = requires_narrowing(validated.element(), element, node_id, algorithm, role, pack_operation)?;
            let packed = validated.pack_active_child_into_runtime(runtime, layout).map_err(|error| {
                cudf_query_error(
                    pack_operation,
                    "failed to pack the validated FixedSizeList vector child into an owned matrix",
                    error,
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
            })?;
            narrow_packed(runtime, packed, narrow, node_id, role, pack_operation)
        })(),
    };
    finish_pack(guard, result, rows, dimension, bytes)
}

/// Packs one relation into a row-major matrix of the floating type `element`,
/// with NaN in place of each null feature value.
///
/// Every feature column converts on its own on the device. A null list row
/// still fails, because it has no features at all.
#[cfg(feature = "cuml")]
#[expect(clippy::too_many_arguments, reason = "the caller supplies its relation binding and observation identity")]
pub(super) fn pack_relation_nulls_as_nan_for(
    ops: &DenseRelationOperations,
    context: &ExecutionContext,
    runtime: &Runtime,
    plan: &QueryPlan,
    node_id: NodeId,
    role: &'static str,
    algorithm: &'static str,
    input_id: NodeId,
    binding: &DenseVectorBinding,
    input: &GpuDataFrame,
    (element, dimension): (TypeId, usize),
    identity: RuntimeOperatorStageIdentity,
    stage: RuntimeOperatorStageKind,
) -> Result<PackedMatrix> {
    let schema = plan
        .node(input_id)
        .ok_or_else(|| invalid_node_reference(input_id, "vector relation references a missing input"))?
        .output_schema();
    let rows = input.num_rows();
    let bytes = packed_bytes(rows, dimension, element, node_id, role, ops)?;
    let guard = pack_guard(context, stage, identity, role, dimension, DenseMatrixLayout::RowMajor, rows, input)?;
    let result = context.check_cancellation(ops.before_pack).and_then(|()| match binding {
        DenseVectorBinding::Columns(columns) => columns
            .iter()
            .map(|column| input.frame().series(column))
            .collect::<cudf::Result<Vec<_>>>()
            .and_then(|series| {
                runtime.pack_columns_nulls_as_nan(&series.iter().map(Series::as_column).collect::<Vec<_>>(), element)
            })
            .map_err(|error| {
                cudf_query_error(ops.pack, "failed to pack the wide feature columns into an owned matrix", error)
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
            }),
        DenseVectorBinding::VectorColumn(column) => {
            let field_index = field_index(schema, column, node_id, role, ops.pack)?;
            GpuRecordBatch::new_on(input.frame().clone(), Arc::clone(schema), runtime.exec())
                .and_then(|batch| batch.pack_list_nulls_as_nan(runtime, field_index, element))
                .map_err(|error| {
                    list_export_error(
                        ops,
                        "failed to pack the list feature column into an owned matrix",
                        error,
                        node_id,
                        algorithm,
                        (role, column),
                    )
                })
        },
    });
    finish_pack(guard, result, rows, dimension, bytes).map(|(packed, _)| packed)
}

/// Returns whether a relation of `actual` elements packs for a consumer of
/// `expected` elements only through Float64 to Float32 narrowing.
fn requires_narrowing(
    actual: TypeId,
    expected: TypeId,
    node_id: NodeId,
    algorithm: &str,
    role: &'static str,
    pack_operation: &'static str,
) -> Result<bool> {
    if actual == expected {
        return Ok(false);
    }
    if (actual, expected) == (TypeId::Float64, TypeId::Float32) {
        return Ok(true);
    }
    Err(QueryError::new(
        QueryErrorCode::UnsupportedType,
        pack_operation,
        "vector element type is not supported by this operation",
    )
    .with_fact("node_id", node_id)
    .with_fact("algorithm", algorithm)
    .with_fact("relation_role", role)
    .with_fact("reason", "unsupported_vector_element_type")
    .with_fact("element", actual.name()))
}

fn narrow_packed(
    runtime: &Runtime,
    packed: PackedMatrix,
    narrow: bool,
    node_id: NodeId,
    role: &'static str,
    pack_operation: &'static str,
) -> Result<PackedMatrix> {
    if !narrow {
        return Ok(packed);
    }
    runtime.convert_packed_matrix_to_float32(&packed).map_err(|error| {
        cudf_query_error(pack_operation, "failed to narrow the packed Float64 features to Float32", error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
    })
}

fn field_index(
    schema: &SchemaRef,
    column: &str,
    node_id: NodeId,
    role: &'static str,
    pack_operation: &'static str,
) -> Result<usize> {
    schema.index_of(column).map_err(|_| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            pack_operation,
            "vector column is absent from the evaluated relation schema",
        )
        .with_fact("node_id", node_id)
        .with_fact("relation_role", role)
        .with_fact("column", column)
        .with_fact("reason", "missing_feature_column")
    })
}

#[cfg(feature = "cuvs")]
pub(super) fn relation_dimension(
    binding: &DenseVectorBinding,
    schema: &SchemaRef,
    node_id: NodeId,
    role: &'static str,
) -> Result<usize> {
    relation_dimension_for(binding, schema, node_id, role, VECTOR_OPERATIONS.pack)
}

fn relation_dimension_for(
    binding: &DenseVectorBinding,
    schema: &SchemaRef,
    node_id: NodeId,
    role: &'static str,
    pack_operation: &'static str,
) -> Result<usize> {
    match binding {
        DenseVectorBinding::Columns(columns) => Ok(columns.len()),
        DenseVectorBinding::VectorColumn(column) => match schema
            .field_with_name(column)
            .map_err(|_| {
                QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    pack_operation,
                    "vector column is absent from its input schema",
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
                .with_fact("reason", "missing_feature_column")
            })?
            .data_type()
        {
            DataType::FixedSizeList(_, dimension) if *dimension > 0 => Ok(*dimension as usize),
            DataType::List(_) | DataType::LargeList(_) => Err(QueryError::new(
                QueryErrorCode::UnsupportedType,
                pack_operation,
                "variable List<Float32> vector columns require a uniform-dimension device witness",
            )
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column)
            .with_fact("reason", "uniform_list_dimension_witness_unavailable")
            .with_fact("host_fallback", "disabled")),
            actual => Err(QueryError::new(
                QueryErrorCode::UnsupportedType,
                pack_operation,
                "vector column is not a positive-width FixedSizeList",
            )
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column)
            .with_fact("data_type", format!("{actual:?}"))
            .with_fact("reason", "unsupported_feature_type")),
        },
    }
}

#[expect(clippy::too_many_arguments, reason = "the stage identity and relation facts are supplied by the caller")]
fn pack_guard(
    context: &ExecutionContext,
    stage: RuntimeOperatorStageKind,
    identity: RuntimeOperatorStageIdentity,
    role: &'static str,
    dimension: usize,
    layout: DenseMatrixLayout,
    rows: usize,
    input: &GpuDataFrame,
) -> Result<RuntimeOperatorStageGuard> {
    let input_bytes = input.device_allocated_size_bytes()?;
    let identity = identity
        .with_vector_relation_role(role)
        .with_vector_dimension(dimension)
        .with_matrix_layout(matrix_layout_name(layout))
        .with_input_rows(rows as u64)
        .with_input_bytes(input_bytes);
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(context);
    Ok(RuntimeOperatorStageGuard::start(observation, plan_execution_id, parent_span_id, stage, identity))
}

fn finish_pack(
    guard: RuntimeOperatorStageGuard,
    result: Result<PackedMatrix>,
    rows: usize,
    dimension: usize,
    bytes: u64,
) -> Result<(PackedMatrix, usize)> {
    match result {
        Ok(packed) => {
            guard.finish(Some(rows as u64), Some(bytes));
            Ok((packed, dimension))
        },
        Err(error) => {
            guard.fail(&error);
            Err(error)
        },
    }
}

fn packed_bytes(
    rows: usize,
    dimension: usize,
    element: TypeId,
    node_id: NodeId,
    role: &'static str,
    ops: &DenseRelationOperations,
) -> Result<u64> {
    let width = match element {
        TypeId::Float32 => 4,
        TypeId::Float64 => 8,
        TypeId::Int8 | TypeId::UInt8 => 1,
        _ => return Err(size_overflow_for(ops, node_id, role)),
    };
    Ok(matrix_elements(ops, rows, dimension, node_id, role)? * width)
}

/// Elements of a dense matrix, which is one cuDF column on the device.
fn matrix_elements(
    ops: &DenseRelationOperations,
    rows: usize,
    dimension: usize,
    node_id: NodeId,
    role: &'static str,
) -> Result<u64> {
    let elements = (rows as u64).checked_mul(dimension as u64).ok_or_else(|| size_overflow_for(ops, node_id, role))?;
    let limit = rapids_backend().max_column_elements();
    if elements <= limit {
        return Ok(elements);
    }
    Err(QueryError::new(
        QueryErrorCode::SizeOverflow,
        ops.pack,
        "a dense matrix has more elements than one backend column holds",
    )
    .with_fact("node_id", node_id)
    .with_fact("relation_role", role)
    .with_fact("reason", "matrix_elements_exceed_backend_limit")
    .with_fact("element_count", elements)
    .with_fact("element_limit", limit)
    .with_fact("row_cap", limit / dimension.max(1) as u64))
}

pub(super) fn relation_input_for<'a>(
    ops: &DenseRelationOperations,
    inputs: DenseRelationInputs<'a>,
    ordinal: usize,
    node_id: NodeId,
    role: &'static str,
) -> Result<&'a GpuDataFrame> {
    #[cfg(feature = "cuvs")]
    if let Some((replaced, frame)) = inputs.replaced
        && replaced == ordinal
    {
        return Ok(frame);
    }
    let input_id = inputs.node_id(ordinal);
    inputs.frames.get(&input_id).ok_or_else(|| {
        QueryError::new(QueryErrorCode::InvalidPlan, ops.execute, "evaluated vector relation input is missing")
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("input_node_id", input_id)
            .with_fact("reason", "missing_evaluated_relation")
    })
}

#[cfg(feature = "cuvs")]
pub(super) fn checked_output_rows(rows: usize, factor: usize, node_id: NodeId, algorithm: &str) -> Result<usize> {
    let output_rows = rows.checked_mul(factor).ok_or_else(|| {
        QueryError::new(QueryErrorCode::SizeOverflow, VECTOR_OPERATIONS.execute, "vector output row count overflowed")
            .with_fact("node_id", node_id)
            .with_fact("algorithm", algorithm)
            .with_fact("reason", "output_row_count_overflow")
    })?;
    if output_rows > i32::MAX as usize {
        return Err(QueryError::new(
            QueryErrorCode::RapidsInvalidInput,
            VECTOR_OPERATIONS.execute,
            "vector output row count exceeds libcudf size_type range",
        )
        .with_fact(RAPIDS_LIBRARY_FACT, "cudf")
        .with_fact("node_id", node_id)
        .with_fact("algorithm", algorithm)
        .with_fact("input_rows", rows)
        .with_fact("factor", factor)
        .with_fact("output_rows", output_rows)
        .with_fact("maximum_rows", i32::MAX)
        .with_fact("reason", "row_count_exceeds_libcudf_size_type"));
    }
    Ok(output_rows)
}

pub(super) fn matrix_bytes_for<T>(
    ops: &DenseRelationOperations,
    rows: usize,
    dimension: usize,
    node_id: NodeId,
    role: &'static str,
) -> Result<u64> {
    Ok(matrix_elements(ops, rows, dimension, node_id, role)? * std::mem::size_of::<T>() as u64)
}

pub(super) fn size_overflow_for(ops: &DenseRelationOperations, node_id: NodeId, resource: &'static str) -> QueryError {
    let error =
        QueryError::new(QueryErrorCode::SizeOverflow, ops.execute, "vector execution size calculation overflowed")
            .with_fact("node_id", node_id)
            .with_fact("resource", resource)
            .with_fact("reason", "size_calculation_overflow");
    if ops.execute == VECTOR_OPERATIONS.execute { error.with_fact("algorithm", "brute_force_knn") } else { error }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{Field, Schema};
    use query_planning::{
        plan::QueryPlanBuilder,
        source::{GpuResidentSource, SourceNode},
    };

    use super::*;

    /// The client text names the limit and the row cap from these facts.
    #[test]
    fn a_matrix_above_the_column_limit_names_the_limit_and_the_rows_that_fit() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float32, false)]));
        let node_id =
            QueryPlanBuilder::new().add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
        let bytes = |rows| packed_bytes(rows, 768, TypeId::Float32, node_id, "input", &VECTOR_OPERATIONS);
        assert_eq!(bytes(2_796_202).expect("fits"), 2_796_202 * 768 * 4);
        let error = bytes(2_796_203).expect_err("one row too many");
        assert_eq!(error.code(), QueryErrorCode::SizeOverflow);
        assert_eq!(error.fact_value("element_count"), Some("2147483904"));
        assert_eq!(error.fact_value("element_limit"), Some("2147483647"));
        assert_eq!(error.fact_value("row_cap"), Some("2796202"));
    }
}
