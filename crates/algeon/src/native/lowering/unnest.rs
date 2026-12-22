use std::{collections::BTreeSet, sync::Arc};

use arrow::datatypes::Schema;
use datafusion::physical_plan::ExecutionPlan;
use query_planning::plan::QueryPlanBuilder as NativeQueryPlanBuilder;

use super::{
    Demand, FieldBinding, LoweredNativeInput, RequiredFields, executable_schema_and_bindings, lower_native_input,
    naming::unique_name_with_suffix, project_bindings_to_schema, rename_field,
};
use crate::{
    capability::CapabilityReason,
    native::{LoweringFailure, ParquetReadStrategyConfig, normalize::NormalizedNativeUnnest},
};

/// Lowers an unnest of one list column. The output columns keep the positions
/// of the input columns, so one index names a column on both sides. The list
/// decides the output rows, so the input always emits it, also when the parent
/// reads no element.
pub(super) fn lower_unnest_input(
    unnest: &NormalizedNativeUnnest<'_>,
    builder: &mut NativeQueryPlanBuilder,
    demand: &Demand,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<LoweredNativeInput, LoweringFailure> {
    let output_schema = unnest.unnest.schema();
    let field_count = output_schema.fields().len();
    let mut input_fields = demand.fields.requested_indices(field_count)?.into_iter().collect::<BTreeSet<_>>();
    input_fields.insert(unnest.list_index);
    let mut predicate_fields = demand.fields.predicate_indices(field_count)?.into_iter().collect::<BTreeSet<_>>();
    // A predicate on the elements reads another column than the list below.
    predicate_fields.remove(&unnest.list_index);
    let input_demand = Demand {
        fields: RequiredFields::only_with_predicates(input_fields, predicate_fields),
        ordered: demand.ordered,
        ..Demand::all()
    };
    let input = lower_native_input(&unnest.input, builder, &input_demand, source_reads)?;

    let list = input.binding_for_frontend_index(unnest.list_index)?.native_name.clone();
    let element = output_schema.field(unnest.list_index);
    let element_name = unique_name_with_suffix(element.name(), |candidate| {
        input.bindings.iter().all(|binding| binding.native_name == list || binding.native_name != candidate)
    });
    let element = rename_field(element, &element_name).with_nullable(true);
    let node = builder.add_unnest(input.node, list.as_str(), element.clone(), unnest.keep_empty_lists)?;

    let fields = input
        .schema
        .fields()
        .iter()
        .map(|field| if *field.name() == list { element.clone() } else { field.as_ref().clone() });
    let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
    let bindings = input
        .bindings
        .iter()
        .map(|binding| {
            let output =
                output_schema.fields().get(binding.frontend_index).ok_or(CapabilityReason::UnsupportedExpression)?;
            let native_name =
                if binding.native_name == list { element_name.clone() } else { binding.native_name.clone() };
            Ok(FieldBinding {
                frontend_index: binding.frontend_index,
                frontend_name: output.name().clone(),
                native_name,
            })
        })
        .collect::<Result<Vec<_>, CapabilityReason>>()?;
    let output = LoweredNativeInput::with_bindings(node, schema, bindings);
    if demand.fields.contains(unnest.list_index) {
        return Ok(output);
    }
    let (schema, bindings) = executable_schema_and_bindings(&output_schema, &demand.fields)?;
    project_bindings_to_schema(builder, output, schema, bindings)
}
