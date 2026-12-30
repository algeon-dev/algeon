use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use datafusion::{logical_expr::Operator, physical_expr::PhysicalExpr};

use super::{capability::has_native_cast, rendered_sql::RenderedSql, validation::physical_expr_data_type};

/// Longest SQL rendering a rejection keeps. Reports and client messages carry
/// the text, so a very large expression is cut at a character boundary.
const MAX_RENDERED_SQL_CHARS: usize = 160;

/// The expression capability whose contract rejected a physical expression.
///
/// These variants are adapter-internal machine facts. They deliberately do
/// not contain report labels or formatting so validation and lowering can
/// share the contract without depending on reporting surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpressionCapability {
    PhysicalExpression,
    NegativeExpression,
    DynamicFilter,
    DataFusionTypeResolution,
    Literal,
    CompatibleTypes,
    CastPair,
    TryCastPair,
    BinaryOperator,
    BinaryOperandTypes,
    IntervalArithmetic,
    LikePattern,
    RegexPattern,
    InList,
    ScalarFunction,
    ScalarFunctionArguments,
    SubstringArguments,
    ExtractField,
    JoinResidualShape,
    JoinResidualSides,
    JoinResidualSideSchema,
    JoinResidualCastTarget,
    JoinResidualScalarFunction,
    JoinResidualCaseSize,
    CaseActivationSize,
}

/// Stable coarse classification retained when the expression rejection is
/// projected to the public planning fallback contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpressionRejectionKind {
    UnsupportedExpression,
    UnsupportedType,
}

/// The offending part of a rejected expression, when the rejecting contract
/// can name it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExpressionRejectionSubject {
    Unnamed,
    /// DataFusion scalar function name.
    ScalarFunction(String),
    /// Source and target types of a rejected `CAST` or `TRY_CAST`.
    Cast {
        source: DataType,
        target: DataType,
    },
    LiteralType(DataType),
    DynamicFilterError(String),
    /// Binary operator and the operand types the contract refused.
    BinaryOperator {
        operator: Operator,
        left: DataType,
        right: DataType,
    },
    /// Unary operator spelling and the operand type the contract refused.
    UnaryOperator {
        operator: &'static str,
        operand: DataType,
    },
    /// The type of an expression that the operator it feeds (an aggregate,
    /// sort, window, or join key) cannot accept.
    ValueType(DataType),
}

/// Structured rejection emitted by the shared expression contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpressionRejection {
    kind: ExpressionRejectionKind,
    capability: ExpressionCapability,
    subject: ExpressionRejectionSubject,
    /// The innermost rejected expression in SQL form, without column indexes.
    sql: Option<RenderedSql>,
    /// Whether the expression is part of a condition that a join evaluates
    /// while it matches rows.
    in_join_condition: bool,
    /// Whether native lowering can cast every operand of the rejected
    /// expression to another type.
    operands_have_casts: bool,
}

impl ExpressionRejection {
    pub(super) const fn unsupported_expression(capability: ExpressionCapability) -> Self {
        Self {
            kind: ExpressionRejectionKind::UnsupportedExpression,
            capability,
            subject: ExpressionRejectionSubject::Unnamed,
            sql: None,
            in_join_condition: false,
            operands_have_casts: false,
        }
    }

    pub(super) const fn unsupported_type(capability: ExpressionCapability) -> Self {
        Self {
            kind: ExpressionRejectionKind::UnsupportedType,
            capability,
            subject: ExpressionRejectionSubject::Unnamed,
            sql: None,
            in_join_condition: false,
            operands_have_casts: false,
        }
    }

    /// Rejects `expr`, whose `data_type` the operator it feeds cannot accept.
    pub(in crate::native) fn unsupported_value_type(expr: &Arc<dyn PhysicalExpr>, data_type: DataType) -> Self {
        let has_cast = has_native_cast(&data_type);
        let rejection = Self::unsupported_type(ExpressionCapability::PhysicalExpression)
            .with_subject(ExpressionRejectionSubject::ValueType(data_type))
            .at_expression(expr);
        Self { operands_have_casts: has_cast, ..rejection }
    }

    pub(super) fn with_subject(mut self, subject: ExpressionRejectionSubject) -> Self {
        self.subject = subject;
        self
    }

    /// Names `subject` for a rejection raised by an operator's own checks: one
    /// that no nested expression located and that no contract named already.
    pub(super) fn named_by_operator(self, subject: Option<ExpressionRejectionSubject>) -> Self {
        match subject {
            Some(subject) if self.sql.is_none() && self.subject == ExpressionRejectionSubject::Unnamed => {
                self.with_subject(subject)
            },
            _ => self,
        }
    }

    /// Records `expr` as the rejected expression unless a nested expression
    /// was already recorded. Validation recurses into children first, so the
    /// innermost rejected expression is the one kept.
    pub(super) fn at_expression(mut self, expr: &Arc<dyn PhysicalExpr>) -> Self {
        if self.sql.is_none() {
            self.sql = Some(RenderedSql::of(expr).map(truncate_sql));
        }
        self
    }

    /// [`Self::at_expression`] over the columns of `input_schema`.
    pub(super) fn at_expression_over(self, expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> Self {
        if self.sql.is_some() {
            return self;
        }
        let has_cast = |operand: &Arc<dyn PhysicalExpr>| {
            physical_expr_data_type(operand, input_schema).is_ok_and(|data_type| has_native_cast(&data_type))
        };
        let operands = expr.children();
        let operands_have_casts = if operands.is_empty() { has_cast(expr) } else { operands.into_iter().all(has_cast) };
        Self { operands_have_casts, ..self.at_expression(expr) }
    }

    /// Names the enclosing scalar function on an argument-contract rejection
    /// that does not already carry a subject.
    pub(super) fn for_scalar_function(self, name: &str) -> Self {
        if self.capability == ExpressionCapability::ScalarFunctionArguments
            && self.subject == ExpressionRejectionSubject::Unnamed
        {
            self.with_subject(ExpressionRejectionSubject::ScalarFunction(name.to_string()))
        } else {
            self
        }
    }

    pub(super) fn of_join_condition(mut self) -> Self {
        self.in_join_condition = true;
        self
    }

    pub(crate) const fn is_in_join_condition(&self) -> bool {
        self.in_join_condition
    }

    /// Whether a cast of the operands can give the expression types that native
    /// lowering supports. No other cast replaces a rejected cast.
    pub(crate) const fn a_cast_can_help(&self) -> bool {
        self.operands_have_casts && !matches!(self.subject, ExpressionRejectionSubject::Cast { .. })
    }

    pub(crate) const fn kind(&self) -> ExpressionRejectionKind {
        self.kind
    }

    pub(crate) const fn capability(&self) -> ExpressionCapability {
        self.capability
    }

    pub(crate) const fn subject(&self) -> &ExpressionRejectionSubject {
        &self.subject
    }

    pub(crate) const fn sql(&self) -> Option<&RenderedSql> {
        self.sql.as_ref()
    }
}

/// Cuts expression text to the length reports show.
pub(crate) fn truncate_sql(sql: String) -> String {
    match sql.char_indices().nth(MAX_RENDERED_SQL_CHARS) {
        Some((end, _)) => format!("{}...", &sql[..end]),
        None => sql,
    }
}
