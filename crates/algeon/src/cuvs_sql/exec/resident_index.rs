//! Which kNN calls can reuse an index across queries.

use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use datafusion::physical_plan::ExecutionPlan;
use query_planning::plan::{
    SourceRowsetFingerprint, VectorAlgorithmParams, VectorAlgorithmSpec, VectorIndexCacheBypass, VectorRelationBinding,
    VectorResidentIndexSearchParams, VectorRowIdBinding, vector_dataset_fingerprint,
};

use crate::native_exec::{AlgeonNativeExec, gpu_resident_producer, relation_function::ResidentIndexCall};

/// Describes the index that a call builds, or returns `None` when the call
/// builds none.
pub(super) fn resident_index_call(
    params: &VectorAlgorithmParams,
    inputs: &[Arc<dyn ExecutionPlan>],
    output_schema: &SchemaRef,
) -> Option<ResidentIndexCall> {
    let dataset = params.index_dataset()?;
    let input = inputs.get(dataset.input)?;
    let neighbor_id_type = match &dataset.row_id {
        VectorRowIdBinding::RowIndex => DataType::Int64,
        VectorRowIdBinding::Column(column) => input.schema().field_with_name(column).ok()?.data_type().clone(),
    };
    let search = VectorResidentIndexSearchParams::from_params(params, neighbor_id_type)?;
    Some(ResidentIndexCall {
        dataset_input: dataset.input,
        dataset: dataset_fingerprint(input.as_ref(), dataset),
        build: params.clone(),
        search: VectorAlgorithmSpec::new(
            search.algorithm(),
            VectorAlgorithmParams::ResidentIndexSearch(search),
            Arc::clone(output_schema),
        ),
    })
}

/// A dataset has an identity when one native unit reads it from its files. A
/// dataset staged on the host is read before admission, so an index lookup
/// could not avoid the read.
fn dataset_fingerprint(
    input: &dyn ExecutionPlan,
    dataset: &VectorRelationBinding,
) -> std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass> {
    if gpu_resident_producer(input).is_none() {
        return Err(VectorIndexCacheBypass::HostStagedInput);
    }
    let native = input.downcast_ref::<AlgeonNativeExec>().ok_or(VectorIndexCacheBypass::NonParquetSource)?;
    vector_dataset_fingerprint(native.native_plan(), dataset, |input_name| {
        native
            .gpu_inputs()
            .iter()
            .filter_map(|input| input.downcast_ref::<AlgeonNativeExec>())
            .find(|producer| producer.gpu_resident_input_name() == Some(input_name))
            .map(AlgeonNativeExec::native_plan)
    })
}
