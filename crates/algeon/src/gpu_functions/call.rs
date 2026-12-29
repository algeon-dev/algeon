//! Logical node of one GPU table-function call, before and after its statement
//! parameters are bound.
//!
//! A call with only literal options becomes its family's validated node at
//! planning. A call with `$1` in an option becomes a [`ParameterizedCall`],
//! which exposes the option expressions to DataFusion. Binding the parameters
//! rebuilds the node from the literal values, and that build runs the same
//! validation as a call written with literals.

use std::{
    any::Any,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use arrow::datatypes::{DataType, Field};
use datafusion::{
    common::{DFSchemaRef, DataFusionError, Result as DataFusionResult, tree_node::TreeNode},
    logical_expr::{
        Distinct, Expr, Extension, InvariantLevel, LogicalPlan, SortExpr, UserDefinedLogicalNode,
        expr::Placeholder,
        planner::{PlannedRelation, RelationPlanning},
    },
    sql::sqlparser::ast::{Ident, TableAlias},
};

use super::{GpuFunctionInvocation, input_ordering_expressions, input_orderings_with_expressions};
use crate::error::{ClientDetail, DataFusionErrorExt, Error};

/// The planned relation arguments of one call.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash)]
pub(crate) struct CallRelations {
    pub(crate) inputs: Vec<LogicalPlan>,
    /// Top-level `ORDER BY` of each input; empty for a family that does not
    /// read its inputs in order.
    pub(crate) input_orderings: Vec<Vec<SortExpr>>,
}

/// One supplied value option: its declared name and its expression.
pub(crate) type CallOption = (&'static str, Expr);

/// One SQL call site of a function family. Every plan copy of the call shares
/// it, so all of them keep its invocation identity.
pub(crate) trait GpuFunctionCallSite: fmt::Debug + Send + Sync {
    fn function_name(&self) -> &'static str;

    fn invocation(&self) -> GpuFunctionInvocation;

    /// The family's rejection of the value supplied for `option`.
    fn invalid_option(&self, option: &'static str, reason: &'static str, message: String) -> Error;

    /// The relation argument that supplies the `input`-th relation of the call.
    fn relation_role(&self, input: usize) -> Option<&'static str>;

    /// Whether planning needs the value of `option` to derive the result
    /// columns, so a value bound later comes too late.
    fn shapes_result(&self, option: &str) -> bool;

    /// The type a client should bind for `option`; `None` when several types
    /// are accepted and the relations do not decide between them.
    fn parameter_type(&self, option: &str, inputs: &[LogicalPlan]) -> Option<DataType>;

    /// The validated node of a call whose options are all literals.
    fn bind(
        &self,
        relations: CallRelations,
        options: &[CallOption],
    ) -> DataFusionResult<Arc<dyn UserDefinedLogicalNode>>;

    /// Checks the relations and the literal options of a call that also takes
    /// `parameters`, and derives its result schema from them. Rules that relate
    /// two options wait for the bound values.
    fn unbound_schema(
        &self,
        relations: &CallRelations,
        literals: &[CallOption],
        parameters: &[&'static str],
    ) -> DataFusionResult<DFSchemaRef>;
}

/// Plans the call as a relation of the query. Its columns are qualified by
/// `alias`, or by the function name when the SQL gives no alias.
pub(crate) fn plan_gpu_function_relation(
    site: Arc<dyn GpuFunctionCallSite>,
    relations: CallRelations,
    options: Vec<CallOption>,
    alias: Option<TableAlias>,
) -> DataFusionResult<RelationPlanning> {
    // DataFusion keeps a quoted name as it is, whatever its identifier
    // normalization setting.
    let alias = alias.unwrap_or_else(|| TableAlias {
        explicit: false,
        name: Ident::with_quote('"', site.function_name()),
        columns: Vec::new(),
        at: None,
    });
    let node = plan_gpu_function_call(site, relations, options)?;
    let plan = LogicalPlan::Extension(Extension { node });
    Ok(RelationPlanning::Planned(Box::new(PlannedRelation::new(plan, Some(alias)))))
}

/// Plans the call: the family's node, or a [`ParameterizedCall`] when an
/// option contains a statement parameter.
fn plan_gpu_function_call(
    site: Arc<dyn GpuFunctionCallSite>,
    relations: CallRelations,
    mut options: Vec<CallOption>,
) -> DataFusionResult<Arc<dyn UserDefinedLogicalNode>> {
    let mut literals = Vec::with_capacity(options.len());
    let mut parameters = Vec::new();
    for (name, expression) in &mut options {
        let shapes_result = site.shapes_result(name);
        if !becomes_literal(expression) {
            let accepted = if shapes_result { "a literal" } else { "a literal, a parameter, or a CAST of one" };
            return Err(site
                .invalid_option(
                    name,
                    "value_argument_not_literal",
                    format!("{} option '{name}' must be {accepted}", site.function_name()),
                )
                .into());
        }
        if !has_parameter(expression) {
            literals.push((*name, expression.clone()));
            continue;
        }
        if shapes_result {
            return Err(site
                .invalid_option(
                    name,
                    "option_requires_literal",
                    format!(
                        "{} reads '{name}' when the statement is planned, so it cannot be a parameter; write its value \
                         in the SQL",
                        site.function_name()
                    ),
                )
                .into());
        }
        parameters.push(*name);
        *expression = with_parameter_type(expression.clone(), site.parameter_type(name, &relations.inputs))?;
    }
    let untyped = untyped_parameter_columns(site.as_ref(), &relations.inputs);
    let name_parameter = |error| name_untyped_parameter(error, &untyped);
    if parameters.is_empty() {
        return site.bind(relations, &options).map_err(name_parameter);
    }
    let schema = site.unbound_schema(&relations, &literals, &parameters).map_err(name_parameter)?;
    Ok(Arc::new(ParameterizedCall { site, relations, options, parameters, schema }))
}

fn has_parameter(expression: &Expr) -> bool {
    contains(expression, |expression| matches!(expression, Expr::Placeholder(_)))
}

fn contains(expression: &Expr, matches: impl Fn(&Expr) -> bool) -> bool {
    expression.exists(|expression| Ok(matches(expression))).expect("the search returns no error of its own")
}

/// The role and the name of each relation column whose type is unknown because
/// its value is a statement parameter without a cast.
fn untyped_parameter_columns(site: &dyn GpuFunctionCallSite, inputs: &[LogicalPlan]) -> Vec<(&'static str, String)> {
    let columns = inputs.iter().enumerate().filter_map(|(input, plan)| Some((site.relation_role(input)?, plan)));
    columns
        .flat_map(|(role, plan)| {
            let fields = plan.schema().fields().iter().enumerate();
            fields
                .filter(|(index, field)| has_null_type(field.data_type()) && is_untyped_parameter(plan, *index))
                .map(move |(_, field)| (role, field.name().clone()))
        })
        .collect()
}

fn has_null_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(element) | DataType::LargeList(element) | DataType::FixedSizeList(element, _) => {
            has_null_type(element.data_type())
        },
        data_type => data_type.is_null(),
    }
}

/// Whether column `index` of `plan` takes its value from a parameter that has
/// no type.
fn is_untyped_parameter(plan: &LogicalPlan, index: usize) -> bool {
    let untyped = |expression: &Expr| {
        contains(expression, |expression| matches!(expression, Expr::Placeholder(Placeholder { field: None, .. })))
    };
    match plan {
        LogicalPlan::Projection(projection) => match projection.expr[index].clone().unalias() {
            Expr::Column(column) => projection
                .input
                .schema()
                .maybe_index_of_column(&column)
                .is_some_and(|index| is_untyped_parameter(&projection.input, index)),
            expression => untyped(&expression),
        },
        LogicalPlan::Values(values) => values.values.iter().any(|row| untyped(&row[index])),
        LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Distinct(Distinct::All(_))
        | LogicalPlan::Union(_) => plan.inputs().into_iter().any(|input| is_untyped_parameter(input, index)),
        _ => false,
    }
}

/// `error`, or its rejection for a parameter without a type when it rejects the
/// type of one of the `untyped` columns.
fn name_untyped_parameter(error: DataFusionError, untyped: &[(&'static str, String)]) -> DataFusionError {
    let Some(rejection) = error.find_algeon_error() else { return error };
    match rejection.client_detail() {
        Some(ClientDetail::RelationField { relation_role, field, .. })
            if untyped.iter().any(|(role, name)| role == relation_role && name == field) =>
        {
            rejection.of_untyped_parameter().into()
        },
        _ => error,
    }
}

/// Whether `expression` is a literal once its parameters are bound.
fn becomes_literal(expression: &Expr) -> bool {
    match expression {
        Expr::Literal(..) | Expr::Placeholder(_) => true,
        Expr::Negative(inner) => becomes_literal(inner),
        Expr::Cast(cast) => becomes_literal(&cast.expr),
        Expr::ScalarFunction(function) if function.name().eq_ignore_ascii_case("make_array") => {
            function.args.iter().all(becomes_literal)
        },
        _ => false,
    }
}

/// Declares `data_type` for the parameters that `expression` passes to the
/// option unchanged. A parameter under a CAST accepts whatever the CAST does,
/// and a type from `PREPARE` stays.
fn with_parameter_type(expression: Expr, data_type: Option<DataType>) -> DataFusionResult<Expr> {
    let Some(data_type) = data_type else {
        return Ok(expression);
    };
    Ok(match expression {
        Expr::Placeholder(Placeholder { id, field: None }) => {
            let field = Arc::new(Field::new(&id, data_type, true));
            Expr::Placeholder(Placeholder::new_with_field(id, Some(field)))
        },
        Expr::Negative(inner) => Expr::Negative(Box::new(with_parameter_type(*inner, Some(data_type))?)),
        Expr::ScalarFunction(mut function) => {
            let element = match data_type {
                DataType::List(element) => Some(element.data_type().clone()),
                _ => None,
            };
            function.args = function
                .args
                .into_iter()
                .map(|argument| with_parameter_type(argument, element.clone()))
                .collect::<DataFusionResult<_>>()?;
            Expr::ScalarFunction(function)
        },
        other => other,
    })
}

/// Rejects a call that reaches physical planning with unbound parameters.
pub(crate) fn require_bound_call(node: &dyn UserDefinedLogicalNode) -> DataFusionResult<()> {
    let Some(call) = node.as_any().downcast_ref::<ParameterizedCall>() else {
        return Ok(());
    };
    let name = call.parameters[0];
    Err(call
        .site
        .invalid_option(
            name,
            "parameter_not_bound",
            format!("{} option '{name}' is a parameter without a value; bind it first", call.site.function_name()),
        )
        .into())
}

/// A call with at least one statement parameter among its options.
#[derive(Debug)]
struct ParameterizedCall {
    site: Arc<dyn GpuFunctionCallSite>,
    relations: CallRelations,
    options: Vec<CallOption>,
    /// The names in `options` whose expressions contain a parameter.
    parameters: Vec<&'static str>,
    schema: DFSchemaRef,
}

impl ParameterizedCall {
    fn identity(&self) -> (GpuFunctionInvocation, &CallRelations, &[CallOption]) {
        (self.site.invocation(), &self.relations, &self.options)
    }
}

impl UserDefinedLogicalNode for ParameterizedCall {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        "ParameterizedGpuFunctionCall"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        self.relations.inputs.iter().collect()
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn check_invariants(&self, _check: InvariantLevel) -> DataFusionResult<()> {
        Ok(())
    }

    /// The input sort keys, then the option expressions.
    fn expressions(&self) -> Vec<Expr> {
        let mut expressions = input_ordering_expressions(&self.relations.input_orderings);
        expressions.extend(self.options.iter().map(|(_, expression)| expression.clone()));
        expressions
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{}: function={}, parameters=[{}]",
            self.name(),
            self.site.function_name(),
            self.parameters.join(", ")
        )
    }

    fn with_exprs_and_inputs(
        &self,
        mut exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> DataFusionResult<Arc<dyn UserDefinedLogicalNode>> {
        let values = exprs.split_off(exprs.len().saturating_sub(self.options.len()));
        let input_orderings = input_orderings_with_expressions(&self.relations.input_orderings, exprs)
            .filter(|_| values.len() == self.options.len())
            .ok_or_else(|| {
                DataFusionError::Internal(format!("{} received another number of expressions", self.name()))
            })?;
        // DataFusion wraps a replaced expression in an alias that keeps its
        // former name.
        let options = self.options.iter().zip(values).map(|((name, _), value)| (*name, value.unalias())).collect();
        plan_gpu_function_call(Arc::clone(&self.site), CallRelations { inputs, input_orderings }, options)
    }

    fn dyn_hash(&self, mut state: &mut dyn Hasher) {
        self.identity().hash(&mut state);
    }

    fn dyn_eq(&self, other: &dyn UserDefinedLogicalNode) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| self.identity() == other.identity())
    }

    fn dyn_ord(&self, other: &dyn UserDefinedLogicalNode) -> Option<Ordering> {
        self.identity().partial_cmp(&other.as_any().downcast_ref::<Self>()?.identity())
    }
}
