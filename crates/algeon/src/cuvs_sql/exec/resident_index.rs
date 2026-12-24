//! Which kNN calls can reuse an index across queries.

use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use datafusion::physical_plan::ExecutionPlan;
use query_engine::exec::vector_shard_element_limit;
use query_planning::plan::{
    NEIGHBOR_ORDINAL_COLUMN, PassthroughColumns, QueryPlan, SourceRowsetFingerprint, VectorAlgorithmParams,
    VectorAlgorithmSpec, VectorExactSearchParams, VectorIndexCacheBypass, VectorRelationBinding,
    VectorResidentIndexSearchParams, VectorRowFilter, VectorRowIdBinding, vector_dataset_column_shards,
    vector_dataset_fingerprint, vector_dataset_shards, vector_rowset_fingerprint,
};

use crate::{
    cuvs_sql::row_filter::{DATASET_COLUMNS_ROLE, RowFilterRelations},
    gpu_functions::dense_relation::{RelationPassthrough, argument_passthrough},
    native_exec::{
        AlgeonNativeExec, gpu_resident_producer,
        relation_function::{ExactSearchCall, FilteredIndexCall, IndexCallPlan, ResidentIndexCall},
    },
};

/// Which relations the planner derived from the dataset of a call. They follow
/// the arguments, in the order of these fields.
///
/// Only the lowered plans tell which rows a relation reads. A predicate can turn
/// out to select whole files, and then the argument itself is the indexed
/// dataset. A filtered call therefore gets its dataset columns for both cases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DerivedInputs {
    /// The two relations of [`RowFilterRelations`].
    pub(super) row_filter: bool,
    /// The dataset columns for the dataset without its predicates.
    pub(super) whole_columns: bool,
    /// The dataset columns for the dataset argument.
    pub(super) argument_columns: bool,
}

impl DerivedInputs {
    pub(super) fn roles(self) -> impl Iterator<Item = &'static str> {
        let row_filter = RowFilterRelations::ROLES.into_iter().filter(move |_| self.row_filter);
        let columns = [self.whole_columns, self.argument_columns].into_iter().filter(|exists| *exists);
        row_filter.chain(columns.map(|_| DATASET_COLUMNS_ROLE))
    }

    /// Position of the dataset without its predicates in a call with `arguments`
    /// relation arguments.
    pub(super) fn indexed_dataset(self, arguments: usize) -> Option<usize> {
        self.row_filter.then_some(arguments)
    }

    fn kept_rows(self, arguments: usize) -> Option<usize> {
        self.row_filter.then_some(arguments + 1)
    }

    pub(super) fn whole_columns(self, arguments: usize) -> Option<usize> {
        self.whole_columns.then_some(arguments + 2 * usize::from(self.row_filter))
    }

    pub(super) fn argument_columns(self, arguments: usize) -> Option<usize> {
        let before = 2 * usize::from(self.row_filter) + usize::from(self.whole_columns);
        self.argument_columns.then_some(arguments + before)
    }

    /// Positions of the relations that `kept` keeps.
    pub(super) fn positions_of(self, kept: Self, arguments: usize) -> impl Iterator<Item = usize> {
        [
            self.indexed_dataset(arguments).filter(|_| kept.row_filter),
            self.kept_rows(arguments).filter(|_| kept.row_filter),
            self.whole_columns(arguments).filter(|_| kept.whole_columns),
            self.argument_columns(arguments).filter(|_| kept.argument_columns),
        ]
        .into_iter()
        .flatten()
    }

    /// The relations that let the call search an index. An index holds no
    /// dataset columns, so without them a call that passes them through uses
    /// none.
    pub(super) fn usable(
        self,
        params: &VectorAlgorithmParams,
        passes_dataset_through: bool,
        inputs: &[Arc<dyn ExecutionPlan>],
    ) -> Self {
        let arguments = params.relation_bindings().count();
        let row_filter = Self { row_filter: row_filter_dataset(params, self, inputs).is_some(), ..Self::default() };
        if !passes_dataset_through {
            return row_filter;
        }
        let Some(dataset) = params.index_dataset() else {
            return Self::default();
        };
        let has_rows_of = |columns: Option<usize>, indexed: Option<usize>| {
            let children =
                columns.and_then(|columns| inputs.get(columns)).zip(indexed.and_then(|input| inputs.get(input)));
            children.is_some_and(|(columns, indexed)| has_indexed_rows(columns.as_ref(), indexed.as_ref(), dataset))
        };
        if row_filter.row_filter && has_rows_of(self.whole_columns(arguments), self.indexed_dataset(arguments)) {
            return Self { whole_columns: true, ..row_filter };
        }
        let argument_columns = has_rows_of(self.argument_columns(arguments), Some(dataset.input));
        Self { argument_columns, ..Self::default() }
    }
}

/// Whether `columns` has one row per row of the indexed dataset `indexed`, in
/// the same order and with the same shards.
fn has_indexed_rows(columns: &dyn ExecutionPlan, indexed: &dyn ExecutionPlan, dataset: &VectorRelationBinding) -> bool {
    let (Ok(column_rows), Ok(indexed_rows)) = (rowset(columns), rowset(indexed)) else {
        return false;
    };
    let (Ok(columns), Ok(indexed)) = (native_dataset(columns), native_dataset(indexed)) else {
        return false;
    };
    let (columns, indexed) = (columns.native_plan(), indexed.native_plan());
    let limit = vector_shard_element_limit();
    let is_split = !matches!(vector_dataset_shards(indexed, dataset, limit), Ok(None));
    column_rows == indexed_rows
        && (!is_split || matches!(vector_dataset_column_shards(columns, indexed, dataset, limit), Ok(Some(_))))
}

/// Describes the index that a call builds, or returns `None` when the call
/// builds none.
///
/// `filtered` tells whether a predicate selects the dataset rows. With the
/// relations of [`RowFilterRelations`], the index covers the unfiltered dataset.
pub(super) fn resident_index_call(
    params: &VectorAlgorithmParams,
    passthrough: &[RelationPassthrough],
    derived: DerivedInputs,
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
    let passthrough_types = passthrough
        .iter()
        .filter(|part| reads_dataset(&part.columns))
        .flat_map(|part| &part.columns.columns)
        .filter_map(|column| input.schema().field_with_name(column).ok().map(|field| field.data_type().clone()))
        .collect();
    let search = VectorResidentIndexSearchParams::from_params(params, neighbor_id_type.clone())?;
    let algorithm = search.algorithm();
    let passthrough = argument_passthrough(passthrough);
    // Every plan below that reads the dataset has its relations in argument order.
    let plan = |inputs: Vec<usize>, params, filter_input: Option<usize>, passthrough: Vec<PassthroughColumns>| {
        let spec = VectorAlgorithmSpec::new(algorithm, params, Arc::clone(output_schema)).with_passthrough(passthrough);
        let spec = match filter_input {
            Some(input) => {
                spec.with_row_filter(VectorRowFilter { input, column: RowFilterRelations::KEPT_COLUMN.to_string() })
            },
            None => spec,
        };
        IndexCallPlan { inputs, spec }
    };
    let arguments = (0..inputs.len()).take(params.relation_bindings().count()).collect::<Vec<_>>();
    let usable = derived.usable(params, passthrough.iter().any(reads_dataset), inputs);
    let whole_columns = derived.whole_columns(arguments.len()).filter(|_| usable.whole_columns);
    let argument_columns = derived.argument_columns(arguments.len()).filter(|_| usable.argument_columns);
    let dataset_columns = whole_columns.or(argument_columns);
    let search = VectorAlgorithmParams::ResidentIndexSearch(search);
    // The search reads the queries, then the filter and last the dataset columns.
    let search_plan = |filter_input: Option<usize>| {
        let queries = arguments.iter().copied().filter(|input| *input != dataset.input);
        let inputs = queries.chain(filter_input).chain(dataset_columns).collect::<Vec<_>>();
        let position = |child: Option<usize>| child.and_then(|child| inputs.iter().position(|input| *input == child));
        let passthrough = passthrough
            .iter()
            .map(|part| {
                let child = if reads_dataset(part) { dataset_columns } else { Some(part.input) };
                PassthroughColumns { input: position(child).unwrap_or(part.input), ..part.clone() }
            })
            .collect();
        let filter_input = position(filter_input);
        plan(inputs, search.clone(), filter_input, passthrough)
    };
    let exact = VectorExactSearchParams::from_params(params).filter(|_| filtered).map(|exact| ExactSearchCall {
        dataset_input: exact.dataset.input,
        queries_input: exact.queries.input,
        queries: exact.queries.clone(),
        k: exact.k,
        neighbor_id_type,
        passthrough_types,
        plan: plan(arguments.clone(), VectorAlgorithmParams::ExactSearch(exact), None, passthrough.clone()),
    });
    let indexed = row_filter_dataset(params, derived, inputs).filter(|_| usable.row_filter);
    let (Some(indexed), Some(dataset_input), Some(filter_input)) =
        (indexed, derived.indexed_dataset(arguments.len()), derived.kept_rows(arguments.len()))
    else {
        return Some(ResidentIndexCall {
            dataset: dataset_fingerprint(input.as_ref(), dataset),
            dataset_input: dataset.input,
            dataset_columns,
            build_params: params.clone(),
            search: search_plan(None),
            row_filter: None,
            exact,
        });
    };
    let mut build_inputs = arguments.clone();
    build_inputs[dataset.input] = dataset_input;
    build_inputs.push(filter_input);
    Some(ResidentIndexCall {
        dataset: Ok(indexed),
        dataset_input,
        dataset_columns,
        build_params: params.clone(),
        search: search_plan(Some(filter_input)),
        row_filter: Some(FilteredIndexCall {
            filter_input,
            column: RowFilterRelations::KEPT_COLUMN.to_string(),
            build: plan(build_inputs.clone(), params.clone(), Some(build_inputs.len() - 1), passthrough.clone()),
        }),
        exact,
    })
}

fn reads_dataset(part: &PassthroughColumns) -> bool {
    part.ordinal == NEIGHBOR_ORDINAL_COLUMN
}

/// Identity of the unfiltered dataset among `inputs`, or `None` when the call
/// has no such input or its row filter does not cover the same rows in the
/// same order.
fn row_filter_dataset(
    params: &VectorAlgorithmParams,
    derived: DerivedInputs,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Option<SourceRowsetFingerprint> {
    let arguments = params.relation_bindings().count();
    let dataset = inputs.get(derived.indexed_dataset(arguments)?)?;
    let kept_rows = inputs.get(derived.kept_rows(arguments)?)?;
    // The filtered relation must run natively as well: an exact search reads it.
    let binding = params.index_dataset()?;
    gpu_resident_producer(inputs.get(binding.input)?.as_ref())?;
    let same_rows = rowset(dataset.as_ref()).ok()? == rowset(kept_rows.as_ref()).ok()?;
    let fingerprint = dataset_fingerprint(dataset.as_ref(), binding).ok()?;
    same_rows.then_some(fingerprint)
}

/// Identity of the rows that `input` reads and of their order.
fn rowset(input: &dyn ExecutionPlan) -> std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass> {
    let native = native_dataset(input)?;
    vector_rowset_fingerprint(native.native_plan(), |input_name| resident_input_plan(native, input_name))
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
