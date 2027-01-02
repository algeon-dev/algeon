//! Device tensors and matrices of vector relations.
//!
//! A borrowed tensor stays valid only inside the `body` of the function that
//! binds it. An owned matrix passes to `body`.

use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use cudf::{DenseMatrixLayout, PackedMatrix, TypeId, frame::dataframe::GpuRecordBatch};
use cuvs::{CuvsResources, DeviceElement, MatrixLayout, OwnedMatrix, ValidatedDeviceTensor};
use query_planning::{
    error::RAPIDS_LIBRARY_FACT,
    plan::{DenseVectorBinding, QueryPlan, VectorAlgorithm, VectorRelationBinding},
};
use query_runtime::observability::{RuntimeOperatorStageGuard, RuntimeOperatorStageKind, stage_context_from_execution};

use super::{EXECUTE_OPERATION, vector_identity};
use crate::exec::{
    ExecutionContext, GpuDataFrame, NodeId, QueryError, QueryErrorCode, Result, cudf_interop_query_error,
    cudf_query_error, cuvs_query_error,
    dense_relation::{
        DenseRelationInputs, VECTOR_OPERATIONS, list_export_error, matrix_bytes_for, pack_dense_relation_for,
        relation_dimension, relation_element_type_for, relation_input_for,
    },
    invalid_node_reference,
};

const PACK_OPERATION: &str = "query_engine.vector_algorithm.pack";

pub(super) fn unsupported_vector_element(
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
    element: Option<TypeId>,
) -> QueryError {
    let error = QueryError::new(
        QueryErrorCode::UnsupportedType,
        PACK_OPERATION,
        "vector element type is not supported by this operation",
    )
    .with_fact("node_id", node_id)
    .with_fact("algorithm", algorithm.as_str())
    .with_fact("relation_role", role)
    .with_fact("reason", "unsupported_vector_element_type");
    match element {
        Some(element) => error.with_fact("element", element.name()),
        None => error,
    }
}

pub(super) fn relation_element(
    plan: &QueryPlan,
    inputs: DenseRelationInputs<'_>,
    binding: &VectorRelationBinding,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
) -> Result<TypeId> {
    relation_element_type_for(
        &VECTOR_OPERATIONS,
        plan,
        inputs,
        binding.input,
        &binding.vector,
        node_id,
        algorithm.as_str(),
        role,
    )
}

/// [`with_relation_tensor`] for the relations of a neighbor search.
///
/// The exact search is the only caller whose relations can hold other
/// elements than `E`: cuVS brute force takes Float32, which represents every
/// Int8 and UInt8 value.
#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
pub(super) fn with_search_tensor<E: DeviceElement, T>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
    binding: &VectorRelationBinding,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    body: impl FnOnce(&ValidatedDeviceTensor<'_, E>) -> Result<T>,
) -> Result<T> {
    let element = relation_element(plan, inputs, binding, node_id, algorithm, role)?;
    if element == E::TYPE_ID {
        return with_relation_tensor(
            context,
            plan,
            node_id,
            algorithm,
            role,
            binding,
            inputs,
            resources,
            native_version,
            body,
        );
    }
    let (packed, _dimension) = pack_dense_relation_for(
        &VECTOR_OPERATIONS,
        context,
        resources.runtime(),
        plan,
        node_id,
        role,
        algorithm.as_str(),
        inputs.node_id(binding.input),
        &binding.vector,
        relation_input_for(&VECTOR_OPERATIONS, inputs, binding.input, node_id, role)?,
        element,
        MatrixLayout::RowMajor.into(),
        vector_identity(node_id, algorithm, resources, native_version),
        RuntimeOperatorStageKind::VectorPack,
    )?;
    let converted = resources.runtime().convert_packed_matrix_to_float32(&packed).map_err(|error| {
        cudf_query_error(PACK_OPERATION, "failed to convert the packed vectors to Float32", error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
    })?;
    let matrix = OwnedMatrix::<E>::from_packed(resources, converted).map_err(|error| {
        cuvs_query_error(PACK_OPERATION, "failed to bind the converted vectors", error).with_fact("relation_role", role)
    })?;
    let tensor = matrix.as_validated_tensor(resources).map_err(|error| {
        cuvs_query_error(PACK_OPERATION, "failed to bind the converted vectors", error).with_fact("relation_role", role)
    })?;
    body(&tensor)
}

#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
pub(super) fn with_relation_tensor<E: DeviceElement, T>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
    binding: &VectorRelationBinding,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    body: impl FnOnce(&ValidatedDeviceTensor<'_, E>) -> Result<T>,
) -> Result<T> {
    let input_id = inputs.node_id(binding.input);
    let input = relation_input_for(&VECTOR_OPERATIONS, inputs, binding.input, node_id, role)?;
    let input_schema = plan
        .node(input_id)
        .ok_or_else(|| invalid_node_reference(input_id, "vector relation references a missing input"))?
        .output_schema();
    if matches!(
        &binding.vector,
        DenseVectorBinding::VectorColumn(column)
            if matches!(
                input_schema.field_with_name(column).map(|field| field.data_type()),
                Ok(DataType::List(_) | DataType::LargeList(_))
            )
    ) {
        return with_uniform_list_relation_tensor(
            context,
            node_id,
            algorithm,
            role,
            binding,
            input,
            input_schema,
            resources,
            native_version,
            body,
        );
    }
    let dimension = relation_dimension(&binding.vector, input_schema, node_id, role)?;
    let input_rows = input.num_rows();
    let input_bytes = input.device_allocated_size_bytes()?;
    let packed_bytes = matrix_bytes_for::<E>(&VECTOR_OPERATIONS, input_rows, dimension, node_id, role)?;
    let identity = vector_identity(node_id, algorithm, resources, native_version)
        .with_vector_relation_role(role)
        .with_vector_dimension(dimension)
        .with_matrix_layout("row_major")
        .with_input_rows(input_rows as u64)
        .with_input_bytes(input_bytes);
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(context);
    let guard = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::VectorPack,
        identity,
    );
    if let Err(error) = context.check_cancellation("query_engine.vector_algorithm.before_pack") {
        guard.fail(&error);
        return Err(error);
    }

    match &binding.vector {
        DenseVectorBinding::Columns(columns) => {
            let packed = (|| {
                let selected = input.frame().select(columns.iter().map(String::as_str)).map_err(|error| {
                    cudf_query_error(PACK_OPERATION, "failed to select the vector feature columns", error)
                        .with_fact("node_id", node_id)
                        .with_fact("relation_role", role)
                })?;
                let export = selected.try_prepare_device_table_export().map_err(|error| {
                    cudf_interop_query_error(
                        PACK_OPERATION,
                        "failed to prepare one atomic vector feature-table export",
                        format!("{:?}", error.kind()),
                        error,
                    )
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
                })?;
                let element = selected.series(&columns[0]).and_then(|series| series.dtype()).map_err(|error| {
                    cudf_query_error(PACK_OPERATION, "failed to inspect vector feature element type", error)
                })?;
                require_vector_element::<E>(element.id(), node_id, algorithm, role)?;
                resources.pack_prepared_table::<E>(&export, MatrixLayout::RowMajor).map_err(|error| {
                    cuvs_query_error(PACK_OPERATION, "failed to pack the prepared vector feature table", error)
                        .with_fact("node_id", node_id)
                        .with_fact("relation_role", role)
                })
            })();
            let packed = match packed {
                Ok(packed) => packed,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            let tensor = match packed.as_validated_tensor(resources).map_err(|error| {
                cuvs_query_error(PACK_OPERATION, "failed to bind the validated packed kNN matrix", error)
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
            }) {
                Ok(tensor) => tensor,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            guard.finish(Some(input_rows as u64), Some(packed_bytes));
            body(&tensor)
        },
        DenseVectorBinding::VectorColumn(column) => {
            let batch = match GpuRecordBatch::new_on(
                input.frame().clone(),
                Arc::clone(input_schema),
                resources.runtime().exec(),
            )
            .map_err(|error| {
                cudf_query_error(
                    PACK_OPERATION,
                    "failed to bind the vector relation to its FixedSizeList schema",
                    error,
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
            }) {
                Ok(batch) => batch,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            let field_index = input_schema.index_of(column).map_err(|_| {
                QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    PACK_OPERATION,
                    "vector column is absent from the evaluated relation schema",
                )
                .with_fact("node_id", node_id)
                .with_fact("relation_role", role)
                .with_fact("column", column)
                .with_fact("reason", "missing_feature_column")
            });
            let field_index = match field_index {
                Ok(field_index) => field_index,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            let validated = match batch
                .try_prepare_fixed_size_list_export_on(field_index, resources.runtime().exec())
                .map_err(|error| {
                    list_export_error(
                        &VECTOR_OPERATIONS,
                        "failed to prove the FixedSizeList vector child range and finite values",
                        error,
                        node_id,
                        algorithm.as_str(),
                        (role, column),
                    )
                }) {
                Ok(validated) => validated,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            require_vector_element::<E>(validated.element(), node_id, algorithm, role)?;
            if validated.binding_id() != resources.binding_id() {
                let packed = validated.pack_active_child_into_runtime(resources.runtime(), DenseMatrixLayout::RowMajor);
                return with_copied_list_child_tensor(
                    resources,
                    packed,
                    node_id,
                    role,
                    column,
                    guard,
                    input_rows,
                    packed_bytes,
                    body,
                );
            }
            let lease = match resources.activate_validated_fixed_size_list_tensor::<E>(&validated).map_err(|error| {
                cuvs_query_error(PACK_OPERATION, "failed to activate the validated FixedSizeList tensor", error)
                    .with_fact("node_id", node_id)
                    .with_fact("relation_role", role)
                    .with_fact("column", column)
            }) {
                Ok(lease) => lease,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            guard.finish(Some(input_rows as u64), Some(packed_bytes));
            let result = body(lease.tensor());
            let message = "failed to complete the FixedSizeList producer read lifetime";
            let completion = lease
                .complete()
                .map_err(|error| cuvs_query_error(PACK_OPERATION, message, error))
                .and_then(|mut completion| {
                    completion.synchronize().map_err(|error| {
                        cudf_interop_query_error(PACK_OPERATION, message, format!("{:?}", error.kind()), error)
                    })
                })
                .map_err(|error| error.with_fact("node_id", node_id).with_fact("relation_role", role));
            match (result, completion) {
                (Err(error), _) => Err(error),
                (Ok(value), Ok(())) => Ok(value),
                (Ok(_), Err(error)) => Err(error),
            }
        },
    }
}

#[expect(clippy::too_many_arguments, reason = "the native call owns the exact cuVS binding and matrix layout")]
pub(super) fn with_owned_relation_matrix<E: DeviceElement, T>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
    binding: &VectorRelationBinding,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    layout: MatrixLayout,
    body: impl FnOnce(OwnedMatrix<E>, usize) -> Result<T>,
) -> Result<T> {
    let input = relation_input_for(&VECTOR_OPERATIONS, inputs, binding.input, node_id, role)?;
    let (packed, dimension) = pack_dense_relation_for(
        &VECTOR_OPERATIONS,
        context,
        resources.runtime(),
        plan,
        node_id,
        role,
        algorithm.as_str(),
        inputs.node_id(binding.input),
        &binding.vector,
        input,
        E::TYPE_ID,
        layout.into(),
        vector_identity(node_id, algorithm, resources, native_version),
        RuntimeOperatorStageKind::VectorPack,
    )?;
    let owned = OwnedMatrix::from_packed(resources, packed).map_err(|error| {
        cuvs_query_error(PACK_OPERATION, "failed to pack the prepared vector feature table", error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
    })?;
    body(owned, dimension)
}

#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
fn with_uniform_list_relation_tensor<E: DeviceElement, T>(
    context: &ExecutionContext,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
    binding: &VectorRelationBinding,
    input: &GpuDataFrame,
    input_schema: &SchemaRef,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    body: impl FnOnce(&ValidatedDeviceTensor<'_, E>) -> Result<T>,
) -> Result<T> {
    let column = uniform_list_vector_column(binding, node_id, role)?;
    context.check_cancellation("query_engine.vector_algorithm.before_pack")?;
    let batch = GpuRecordBatch::new_on(input.frame().clone(), Arc::clone(input_schema), resources.runtime().exec())
        .map_err(|error| {
            cudf_query_error(
                PACK_OPERATION,
                "failed to bind the vector relation to its variable-width List schema",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column)
        })?;
    let field_index = uniform_list_field_index(input_schema, column, node_id, role)?;
    let validated =
        batch.try_prepare_uniform_list_export_on(field_index, resources.runtime().exec()).map_err(|error| {
            list_export_error(
                &VECTOR_OPERATIONS,
                "failed to prove uniform List vector offsets and finite values",
                error,
                node_id,
                algorithm.as_str(),
                (role, column),
            )
        })?;
    require_vector_element::<E>(validated.element(), node_id, algorithm, role)?;
    let rows = validated.rows();
    let dimension = validated.dimension();
    let input_bytes = input.device_allocated_size_bytes()?;
    let packed_bytes = matrix_bytes_for::<E>(&VECTOR_OPERATIONS, rows, dimension, node_id, role)?;
    let identity = vector_identity(node_id, algorithm, resources, native_version)
        .with_vector_relation_role(role)
        .with_vector_dimension(dimension)
        .with_matrix_layout("row_major")
        .with_input_rows(rows as u64)
        .with_input_bytes(input_bytes);
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(context);
    let guard = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::VectorPack,
        identity,
    );
    if let Err(error) = context.check_cancellation("query_engine.vector_algorithm.before_uniform_list_activation") {
        guard.fail(&error);
        return Err(error);
    }
    if validated.binding_id() != resources.binding_id() {
        let packed = validated.pack_active_child_into_runtime(resources.runtime(), DenseMatrixLayout::RowMajor);
        return with_copied_list_child_tensor(
            resources,
            packed,
            node_id,
            role,
            column,
            guard,
            rows,
            packed_bytes,
            body,
        );
    }
    let lease = match resources.activate_validated_uniform_list_tensor::<E>(&validated).map_err(|error| {
        cuvs_query_error(PACK_OPERATION, "failed to activate the validated uniform List tensor", error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column)
    }) {
        Ok(lease) => lease,
        Err(error) => {
            guard.fail(&error);
            return Err(error);
        },
    };
    guard.finish(Some(rows as u64), Some(packed_bytes));
    let result = body(lease.tensor());
    let message = "failed to complete the uniform List producer read lifetime";
    let completion = lease
        .complete()
        .map_err(|error| cuvs_query_error(PACK_OPERATION, message, error))
        .and_then(|mut completion| {
            completion.synchronize().map_err(|error| {
                cudf_interop_query_error(PACK_OPERATION, message, format!("{:?}", error.kind()), error)
            })
        })
        .map_err(|error| {
            error.with_fact("node_id", node_id).with_fact("relation_role", role).with_fact("column", column)
        });
    match (result, completion) {
        (Err(error), _) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(error)) => Err(error),
    }
}

/// Copies a validated list child into the execution binding of `resources`.
///
/// Zero-copy tensor activation requires the list to be owned by the cuVS
/// binding. A GPU-resident producer that ran on another execution lane owns
/// its output on that lane's binding, so its active child is packed into the
/// cuVS binding instead.
#[expect(clippy::too_many_arguments, reason = "the copy keeps the caller's stage guard and diagnostics identity")]
fn with_copied_list_child_tensor<E: DeviceElement, T>(
    resources: &CuvsResources,
    packed: cudf::Result<PackedMatrix>,
    node_id: NodeId,
    role: &'static str,
    column: &str,
    guard: RuntimeOperatorStageGuard,
    rows: usize,
    packed_bytes: u64,
    body: impl FnOnce(&ValidatedDeviceTensor<'_, E>) -> Result<T>,
) -> Result<T> {
    let owned = packed
        .map_err(|error| {
            cudf_query_error(
                PACK_OPERATION,
                "failed to copy the vector list child into the cuVS execution binding",
                error,
            )
        })
        .and_then(|packed| {
            OwnedMatrix::<E>::from_packed(resources, packed).map_err(|error| {
                cuvs_query_error(PACK_OPERATION, "failed to adopt the copied vector list child", error)
            })
        })
        .map_err(|error| {
            error.with_fact("node_id", node_id).with_fact("relation_role", role).with_fact("column", column)
        });
    let owned = match owned {
        Ok(owned) => owned,
        Err(error) => {
            guard.fail(&error);
            return Err(error);
        },
    };
    let tensor = match owned.as_validated_tensor(resources).map_err(|error| {
        cuvs_query_error(PACK_OPERATION, "failed to bind the copied vector list matrix", error)
            .with_fact("node_id", node_id)
            .with_fact("relation_role", role)
            .with_fact("column", column)
    }) {
        Ok(tensor) => tensor,
        Err(error) => {
            guard.fail(&error);
            return Err(error);
        },
    };
    guard.finish(Some(rows as u64), Some(packed_bytes));
    body(&tensor)
}

fn uniform_list_vector_column<'a>(
    binding: &'a VectorRelationBinding,
    node_id: NodeId,
    role: &'static str,
) -> Result<&'a str> {
    match &binding.vector {
        DenseVectorBinding::VectorColumn(column) => Ok(column),
        DenseVectorBinding::Columns(_) => Err(QueryError::new(
            QueryErrorCode::RapidsInvariantViolation,
            PACK_OPERATION,
            "uniform List vector packing received a scalar-column binding",
        )
        .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
        .with_fact("node_id", node_id)
        .with_fact("relation_role", role)
        .with_fact("reason", "uniform_list_binding_kind_mismatch")),
    }
}

fn uniform_list_field_index(
    input_schema: &SchemaRef,
    column: &str,
    node_id: NodeId,
    role: &'static str,
) -> Result<usize> {
    input_schema.index_of(column).map_err(|_| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            PACK_OPERATION,
            "vector column is absent from the evaluated relation schema",
        )
        .with_fact("node_id", node_id)
        .with_fact("relation_role", role)
        .with_fact("column", column)
        .with_fact("reason", "missing_feature_column")
    })
}

pub(super) fn require_vector_element<E: DeviceElement>(
    element: TypeId,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    role: &'static str,
) -> Result<()> {
    if element == E::TYPE_ID {
        return Ok(());
    }
    Err(unsupported_vector_element(node_id, algorithm, role, Some(element)))
}

pub(super) fn tensor_dimension<E: DeviceElement>(
    tensor: &ValidatedDeviceTensor<'_, E>,
    node_id: NodeId,
    role: &'static str,
    algorithm: &'static str,
) -> Result<usize> {
    tensor.columns().map_err(|error| {
        cuvs_query_error(
            EXECUTE_OPERATION,
            format!("failed to inspect the validated {algorithm} {role} feature dimension"),
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("relation_role", role)
    })
}
