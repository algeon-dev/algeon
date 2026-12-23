use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion::{
    common::{DFSchema, DFSchemaRef, Result as DataFusionResult},
    logical_expr::{
        Extension, LogicalPlan, UserDefinedLogicalNode,
        planner::{PlannedRelation, RelationPlanner, RelationPlannerContext, RelationPlanning},
    },
    sql::sqlparser::ast::TableFactor,
};

use super::{
    CumlLogicalNode, CumlOperation,
    error::invalid_option,
    logical::{output_schema, relation_facts},
    model_store::{CumlModelStore, bind_operation_model, require_model_store},
    options::{dense_relation_function, relation_bindings, validate_options},
};
use crate::{
    error::Error,
    gpu_functions::{
        CallOption, CallRelations, GpuFunctionCallSite, GpuFunctionInvocation, dense_relation::table_function_name,
        plan_gpu_function_call,
    },
};

#[derive(Debug, Default)]
/// DataFusion SQL relation planner that binds named cuML function arguments.
///
/// Unrecognized relations retain their original DataFusion planning path.
pub struct CumlRelationPlanner {
    model_store: Option<Arc<CumlModelStore>>,
}

/// Planner without a models root; `cuml_forest_predict` reports
/// `model_root_unconfigured`.
pub fn cuml_relation_planner() -> Arc<dyn RelationPlanner> {
    cuml_relation_planner_with_store(None)
}

pub(crate) fn cuml_relation_planner_with_store(model_store: Option<Arc<CumlModelStore>>) -> Arc<dyn RelationPlanner> {
    Arc::new(CumlRelationPlanner { model_store })
}

impl RelationPlanner for CumlRelationPlanner {
    fn plan_relation(
        &self,
        relation: TableFactor,
        context: &mut dyn RelationPlannerContext,
    ) -> DataFusionResult<RelationPlanning> {
        let Some(operation) =
            table_function_name(&relation, context).and_then(|name| CumlOperation::from_sql_function_name(&name))
        else {
            return Ok(RelationPlanning::Original(Box::new(relation)));
        };
        require_model_store(operation, self.model_store.as_deref())?;
        let call = dense_relation_function(operation).plan_call(relation, context)?;
        let site = Arc::new(CumlCallSite {
            operation,
            invocation: GpuFunctionInvocation::mint("cuml"),
            model_store: self.model_store.clone(),
        });
        let node = plan_gpu_function_call(site, call.relations, call.options)?;
        let plan = LogicalPlan::Extension(Extension { node });
        Ok(RelationPlanning::Planned(Box::new(PlannedRelation::new(plan, call.alias))))
    }
}

#[derive(Debug)]
struct CumlCallSite {
    operation: CumlOperation,
    invocation: GpuFunctionInvocation,
    model_store: Option<Arc<CumlModelStore>>,
}

impl GpuFunctionCallSite for CumlCallSite {
    fn function_name(&self) -> &'static str {
        self.operation.descriptor().sql_function_name
    }

    fn invocation(&self) -> GpuFunctionInvocation {
        self.invocation
    }

    fn invalid_option(&self, option: &'static str, reason: &'static str, message: String) -> Error {
        invalid_option(self.operation, reason, Some(option), message)
    }

    /// Planning loads the forest model, so it needs every option that names
    /// the model or says how to read it.
    fn shapes_result(&self, option: &str) -> bool {
        self.operation == CumlOperation::ForestPredict
            || dense_relation_function(self.operation).names_passthrough_columns(option)
            || self.operation.descriptor().output_fields.iter().any(|field| field.repeats == Some(option))
    }

    fn parameter_type(&self, option: &str, _inputs: &[LogicalPlan]) -> Option<DataType> {
        dense_relation_function(self.operation).parameter_type(option)
    }

    fn bind(
        &self,
        relations: CallRelations,
        options: &[CallOption],
    ) -> DataFusionResult<Arc<dyn UserDefinedLogicalNode>> {
        let function = dense_relation_function(self.operation);
        let options_json = function.options_json(&relations.inputs, function.literal_values(options)?)?;
        let model = bind_operation_model(
            self.operation,
            self.model_store.as_deref(),
            &validate_options(self.operation, &options_json)?,
        )?;
        let node = CumlLogicalNode::try_new_for_invocation(
            self.operation,
            relations.inputs,
            &options_json,
            model,
            self.invocation,
        )?
        .with_input_orderings(relations.input_orderings)?;
        Ok(Arc::new(node))
    }

    fn unbound_schema(
        &self,
        relations: &CallRelations,
        literals: &[CallOption],
        _parameters: &[&'static str],
    ) -> DataFusionResult<DFSchemaRef> {
        let function = dense_relation_function(self.operation);
        let values = function.validated_literal_values(literals)?;
        let passthrough = function.passthrough(&values)?;
        let bindings =
            function.relation_bindings(&relations.inputs, &values).map_err(|mut errors| errors.swap_remove(0))?;
        let bindings = relation_bindings(self.operation, &function.canonical_options(&bindings))?;
        let facts = relation_facts(self.operation, &relations.inputs, &bindings, &passthrough)?;
        let schema = output_schema(self.operation, &facts, &values, None)?;
        let schema = function.schema_with_passthrough(schema, &relations.inputs, &passthrough)?;
        Ok(Arc::new(DFSchema::try_from(schema.as_ref().clone())?))
    }
}
