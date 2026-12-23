//! Which kNN calls can reuse an index across queries.

use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use datafusion::physical_plan::ExecutionPlan;
use query_planning::plan::{
    QueryPlan, SourceRowsetFingerprint, VectorAlgorithmParams, VectorAlgorithmSpec, VectorExactSearchParams,
    VectorIndexCacheBypass, VectorRelationBinding, VectorResidentIndexSearchParams, VectorRowFilter,
    VectorRowIdBinding, vector_dataset_fingerprint, vector_rowset_fingerprint,
};

use crate::{
    cuvs_sql::row_filter::RowFilterRelations,
    native_exec::{
        AlgeonNativeExec, gpu_resident_producer,
        relation_function::{ExactSearchCall, FilteredIndexCall, IndexCallPlan, ResidentIndexCall},
    },
};

/// Describes the index that a call builds, or returns `None` when the call
/// builds none.
///
/// `filtered` tells whether a predicate selects the dataset rows. Children
/// after the arguments hold the relations of [`RowFilterRelations`]. The index
/// then covers the unfiltered dataset.
pub(super) fn resident_index_call(
    params: &VectorAlgorithmParams,
    inputs: &[Arc<dyn ExecutionPlan>],
    output_schema: &SchemaRef,
    filtered: bool,
) -> Option<ResidentIndexCall> {
    let dataset = params.index_dataset()?;
    let input = inputs.get(dataset.input)?;
    let neighbor_id_type = match &dataset.row_id {
        VectorRowIdBinding::RowIndex => DataType::Int64,
        VectorRowIdBinding::Column(column) => input.schema().field_with_name(column).ok()?.data_type().clone(),
    };
    let search = VectorResidentIndexSearchParams::from_params(params, neighbor_id_type.clone())?;
    let algorithm = search.algorithm();
    let plan = |inputs: Vec<usize>, params, filter_input: Option<usize>| {
        let spec = VectorAlgorithmSpec::new(algorithm, params, Arc::clone(output_schema));
        let spec = match filter_input {
            Some(input) => {
                spec.with_row_filter(VectorRowFilter { input, column: RowFilterRelations::KEPT_COLUMN.to_string() })
            },
            None => spec,
        };
        IndexCallPlan { inputs, spec }
    };
    let arguments = (0..inputs.len()).take(params.relation_bindings().count()).collect::<Vec<_>>();
    let search_inputs = arguments.iter().copied().filter(|input| *input != dataset.input).collect::<Vec<_>>();
    let search = VectorAlgorithmParams::ResidentIndexSearch(search);
    let exact = VectorExactSearchParams::from_params(params).filter(|_| filtered).map(|exact| ExactSearchCall {
        dataset_input: exact.dataset.input,
        queries_input: exact.queries.input,
        queries: exact.queries.clone(),
        k: exact.k,
        neighbor_id_type,
        plan: plan(arguments.clone(), VectorAlgorithmParams::ExactSearch(exact), None),
    });
    let Some(indexed) = row_filter_dataset(params, inputs) else {
        return Some(ResidentIndexCall {
            dataset: dataset_fingerprint(input.as_ref(), dataset),
            dataset_input: dataset.input,
            build_params: params.clone(),
            search: plan(search_inputs, search, None),
            row_filter: None,
            exact,
        });
    };
    let (dataset_input, filter_input) = (arguments.len(), arguments.len() + 1);
    let mut build_inputs = arguments;
    build_inputs[dataset.input] = dataset_input;
    build_inputs.push(filter_input);
    let mut filtered_search_inputs = search_inputs;
    filtered_search_inputs.push(filter_input);
    Some(ResidentIndexCall {
        dataset: Ok(indexed),
        dataset_input,
        build_params: params.clone(),
        search: plan(filtered_search_inputs.clone(), search, Some(filtered_search_inputs.len() - 1)),
        row_filter: Some(FilteredIndexCall {
            filter_input,
            column: RowFilterRelations::KEPT_COLUMN.to_string(),
            build: plan(build_inputs.clone(), params.clone(), Some(build_inputs.len() - 1)),
        }),
        exact,
    })
}

/// Identity of the unfiltered dataset among `inputs`, or `None` when the call
/// has no such input or its row filter does not cover the same rows in the
/// same order.
pub(super) fn row_filter_dataset(
    params: &VectorAlgorithmParams,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Option<SourceRowsetFingerprint> {
    let arguments = params.relation_bindings().count();
    let [dataset, kept_rows] = inputs.get(arguments..)? else {
        return None;
    };
    // The filtered relation must run natively as well: an exact search reads it.
    let binding = params.index_dataset()?;
    gpu_resident_producer(inputs.get(binding.input)?.as_ref())?;
    let rowset = |input: &dyn ExecutionPlan| {
        native_dataset(input).and_then(|native| {
            vector_rowset_fingerprint(native.native_plan(), |input_name| resident_input_plan(native, input_name))
        })
    };
    let same_rows = rowset(dataset.as_ref()).ok()? == rowset(kept_rows.as_ref()).ok()?;
    let fingerprint = dataset_fingerprint(dataset.as_ref(), binding).ok()?;
    same_rows.then_some(fingerprint)
}

/// A dataset has an identity when one native unit reads it from its files. A
/// dataset staged on the host is read before admission, so an index lookup
/// could not avoid the read.
fn dataset_fingerprint(
    input: &dyn ExecutionPlan,
    dataset: &VectorRelationBinding,
) -> std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass> {
    let native = native_dataset(input)?;
    vector_dataset_fingerprint(native.native_plan(), dataset, |input_name| resident_input_plan(native, input_name))
}

fn native_dataset(input: &dyn ExecutionPlan) -> std::result::Result<&AlgeonNativeExec, VectorIndexCacheBypass> {
    if gpu_resident_producer(input).is_none() {
        return Err(VectorIndexCacheBypass::HostStagedInput);
    }
    input.downcast_ref::<AlgeonNativeExec>().ok_or(VectorIndexCacheBypass::NonParquetSource)
}

fn resident_input_plan<'a>(native: &'a AlgeonNativeExec, input_name: &str) -> Option<&'a QueryPlan> {
    native
        .gpu_inputs()
        .iter()
        .filter_map(|input| input.downcast_ref::<AlgeonNativeExec>())
        .find(|producer| producer.gpu_resident_input_name() == Some(input_name))
        .map(AlgeonNativeExec::native_plan)
}
