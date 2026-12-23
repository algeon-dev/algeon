use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use arrow::datatypes::SchemaRef;
use datafusion::{common::Result as DataFusionResult, physical_expr::LexOrdering, physical_plan::ExecutionPlan};
use query_planning::plan::{QueryPlan, VectorIndexCacheBypass};

use super::{
    super::{
        CuvsLogicalNode, CuvsOperation, CuvsValidatedOptions, CuvsVectorRelationBinding, DenseVectorBinding,
        error::{feature_disabled, invalid_call},
        row_filter::{DatasetColumnRelations, RowFilterRelations},
    },
    lowering::lower_cuvs_query_plan,
    resident_index::{DerivedInputs, resident_index_call},
};
use crate::{
    error::{Error, Result},
    gpu_functions::dense_relation::{RelationPassthrough, passthrough_display, passthrough_names},
    native_exec::{
        NativeExecutionConfig,
        child_inputs::NativeChildBinding,
        relation_function::{
            RelationFunctionExec, RelationFunctionMessages, RelationFunctionOperations, RelationFunctionSpec,
            RelationFunctionText, ResidentIndexCall, SplittableSearch,
        },
    },
};

#[derive(Clone, Debug)]
/// Validated operation settings retained by the specialized physical execution wrapper.
pub struct CuvsRelationFunctionSpec {
    operation: CuvsOperation,
    options: CuvsValidatedOptions,
    /// Whether a predicate selects the rows of the dataset that an index covers.
    filtered: bool,
    /// Whether the call can use an index in a GPU cache.
    can_use_indexes: bool,
    /// Relations that the planner derived from the dataset.
    derived: DerivedInputs,
}

/// How the dataset of a call that builds an index is selected.
pub(crate) struct DatasetSelection {
    /// Whether a predicate selects the rows of the dataset.
    pub(crate) filtered: bool,
    /// Whether the call can use an index in a GPU cache.
    pub(crate) can_use_indexes: bool,
    /// The relations that let a call over a filtered dataset search the index
    /// of the whole dataset, if they exist.
    pub(crate) row_filter: Option<RowFilterRelations>,
    /// The dataset columns that the result repeats.
    pub(crate) columns: DatasetColumnRelations,
}

/// Physical execution wrapper for one cuVS call with validated input relations.
///
/// Native execution stages the declared inputs and exposes the operation's Arrow result schema.
pub type CuvsAlgoExec = RelationFunctionExec<CuvsRelationFunctionSpec>;

impl RelationFunctionExec<CuvsRelationFunctionSpec> {
    /// Plans `node`'s call over its physical `inputs`; the input and result
    /// names derive from the node's invocation.
    pub(crate) fn try_new(
        node: &CuvsLogicalNode,
        mut inputs: Vec<Arc<dyn ExecutionPlan>>,
        dataset: DatasetSelection,
        mut input_orderings: Vec<Option<LexOrdering>>,
        native_execution_config: NativeExecutionConfig,
    ) -> DataFusionResult<Self> {
        let invocation = node.invocation();
        let DatasetSelection { filtered, can_use_indexes, row_filter, columns } = dataset;
        let derived = DerivedInputs {
            row_filter: row_filter.is_some(),
            whole_columns: columns.whole.is_some(),
            argument_columns: columns.argument.is_some(),
        };
        if let Some(RowFilterRelations { dataset, kept_rows }) = row_filter {
            inputs.extend([dataset, kept_rows]);
        }
        inputs.extend(columns.whole.into_iter().chain(columns.argument));
        // Derived relations are read in file order, which no ordering can express.
        input_orderings.resize(inputs.len(), None);
        let input_names = (0..inputs.len()).map(|index| invocation.relation_input_name(index)).collect();
        Self::try_new_with_names(
            CuvsRelationFunctionSpec {
                operation: node.operation(),
                options: node.validated_options().clone(),
                filtered,
                can_use_indexes,
                derived,
            },
            inputs,
            node.output_schema(),
            native_execution_config,
            input_names,
            input_orderings,
            invocation.result_input_name(),
        )
    }

    /// Returns the registered operation executed by this physical wrapper.
    pub fn operation(&self) -> CuvsOperation {
        self.spec().operation
    }
}

impl CuvsRelationFunctionSpec {
    fn passes_dataset_through(&self) -> bool {
        self.options.dataset_passthrough().next().is_some()
    }
}

impl RelationFunctionSpec for CuvsRelationFunctionSpec {
    const EXEC_NAME: &'static str = "CuvsAlgoExec";
    const HOST_OUTPUT_MEMORY_CONSUMER: &'static str = "CuvsAlgoExec[host-output-staging]";
    fn operation_name(&self) -> &'static str {
        self.operation.descriptor().sql_function_name
    }
    fn binding_count(&self) -> usize {
        self.options.bindings().len()
    }
    fn derived_input_count(&self) -> usize {
        self.derived.roles().count()
    }
    fn without_unusable_inputs(&self, inputs: &[Arc<dyn ExecutionPlan>]) -> Option<(Self, Vec<usize>)> {
        let usable = self.derived.usable(self.options.params(), self.passes_dataset_through(), inputs);
        (usable != self.derived).then(|| {
            let arguments = self.binding_count();
            let kept = (0..arguments).chain(self.derived.positions_of(usable, arguments)).collect();
            (Self { derived: usable, ..self.clone() }, kept)
        })
    }
    fn roles(&self) -> Vec<&'static str> {
        let arguments = self.operation.descriptor().relation_roles.iter().map(|role| role.as_str());
        arguments.chain(self.derived.roles()).collect()
    }
    fn required_projection(&self, index: usize, schema: SchemaRef) -> Result<Vec<usize>> {
        let bindings = self.options.bindings();
        let indexed = self.options.params().index_dataset().map(|dataset| dataset.input);
        let binding = match self.derived.indexed_dataset(bindings.len()) {
            Some(input) if input == index => indexed,
            _ => Some(index),
        };
        match binding.and_then(|binding| bindings.get(binding)) {
            Some(binding) => required_projection(self.operation, schema, binding, self.options.passthrough()),
            None => Ok((0..schema.fields().len()).collect()),
        }
    }
    fn lower(&self, bindings: &[NativeChildBinding], schema: SchemaRef) -> Result<QueryPlan> {
        lower_cuvs_query_plan(self.operation, &self.options, bindings, schema)
    }
    fn resident_index(
        &self,
        inputs: &[Arc<dyn ExecutionPlan>],
        output_schema: &SchemaRef,
    ) -> Option<ResidentIndexCall> {
        let mut call = resident_index_call(
            self.options.params(),
            self.options.passthrough(),
            self.derived,
            inputs,
            output_schema,
            self.filtered,
        )?;
        // The predicate was not evaluated apart because no index could be used.
        if !self.can_use_indexes && call.dataset == Err(VectorIndexCacheBypass::FilteredInput) {
            call.dataset = Err(VectorIndexCacheBypass::CacheDisabled);
        }
        // An index holds no dataset columns, and the call cannot read them apart.
        if self.passes_dataset_through() && call.dataset.is_ok() && call.dataset_columns.is_none() {
            call.dataset = Err(if self.can_use_indexes {
                VectorIndexCacheBypass::TransformedInput
            } else {
                VectorIndexCacheBypass::CacheDisabled
            });
        }
        Some(call)
    }
    fn splittable_search(&self) -> Option<SplittableSearch> {
        let params = self.options.params();
        let (dataset, _k, _metric) = params.neighbor_search()?;
        let arguments = self.binding_count();
        let indexed = self.derived.indexed_dataset(arguments);
        Some(SplittableSearch {
            params: params.clone(),
            dataset_inputs: [dataset.input].into_iter().chain(indexed).collect(),
            dataset_columns: [
                self.derived.whole_columns(arguments).zip(indexed),
                self.derived.argument_columns(arguments).map(|columns| (columns, dataset.input)),
            ]
            .into_iter()
            .flatten()
            .collect(),
        })
    }
    fn passthrough_display(&self) -> Option<String> {
        passthrough_display(self.options.passthrough())
    }
    fn feature_available(&self) -> bool {
        cfg!(feature = "cuvs")
    }
    fn feature_disabled(&self) -> Error {
        feature_disabled(self.operation)
    }
    fn invalid_child_count(&self) -> Error {
        invalid_call(
            self.operation,
            "physical_child_count_mismatch",
            "cuVS physical inputs do not match validated relation bindings",
        )
    }
    const TEXT: RelationFunctionText = RelationFunctionText {
        operations: RelationFunctionOperations {
            execute: "algeon_datafusion.cuvs_sql.execute",
            execute_gpu: "algeon_datafusion.cuvs_sql.execute_gpu",
            gpu_execution_pool: "algeon_datafusion.cuvs_sql.gpu_execution_pool",
            host_batch_cursor: "algeon_datafusion.cuvs_sql.host_batch_cursor",
            preflight: "algeon_datafusion.cuvs_sql.preflight",
            with_new_children: "algeon_datafusion.cuvs_sql.with_new_children",
        },
        messages: RelationFunctionMessages {
            preflight_failed: "native cuVS query-plan preflight failed",
            staged_inputs_missing: "cuVS GPU-resident producer inputs were not prepared before native context acquisition",
            staged_inputs_poisoned: "cuVS staged-input ownership was poisoned",
            staged_inputs_consumed: "cuVS staged inputs were already consumed",
            execution_failed: "native cuVS vector query execution failed",
            gpu_partition: "cuVS GPU-resident producer exposes exactly one output partition",
            unexpected_host_result: "native cuVS producer materialized an unexpected host result",
            child_count: "cuVS execution received an unexpected child count",
            host_partition: "cuVS execution exposes exactly one output partition",
            gpu_pool_closed: "query service closed before cuVS acquired its GPU execution pool",
            deferred_result: "deferred cuVS host execution did not produce a GPU-resident cursor input",
            cursor_failed: "failed to bind the deferred cuVS host-output cursor",
        },
    };
}

fn required_projection(
    operation: CuvsOperation,
    schema: SchemaRef,
    binding: &CuvsVectorRelationBinding,
    passthrough: &[RelationPassthrough],
) -> Result<Vec<usize>> {
    let mut names = Vec::new();
    names.push(binding.id());
    match binding.vector() {
        DenseVectorBinding::Columns(columns) => names.extend(columns.iter().map(String::as_str)),
        DenseVectorBinding::VectorColumn(column) => names.push(column),
    }
    names.extend(passthrough_names(passthrough, binding.relation_role().as_str()).map(String::as_str));
    let mut field_indexes = HashMap::with_capacity(schema.fields().len());
    for (index, field) in schema.fields().iter().enumerate() {
        field_indexes.entry(field.name().as_str()).or_insert(index);
    }
    let mut seen = HashSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(*name))
        .map(|name| {
            field_indexes.get(name).copied().ok_or_else(|| {
                invalid_call(
                    operation,
                    "physical_projection_field_missing",
                    format!("cuVS physical input has no field named '{name}'"),
                )
            })
        })
        .collect()
}
