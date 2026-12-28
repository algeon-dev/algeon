//! Expression IR for native plan nodes.
//!
//! Expressions use Arrow datatypes and native column references but do not
//! depend on DataFusion physical-expression objects. Unsupported expression
//! forms should be rejected during capability analysis or validation before
//! reaching cudf execution.

use std::{fmt, iter, ops::Not};

use arrow::datatypes::DataType;

mod column;
mod evaluation;
mod literal;

pub(crate) use self::evaluation::input_column_type;
pub use self::{
    column::{ColumnQualifier, ColumnRef},
    evaluation::power_can_fail,
    literal::LiteralValue,
};

/// Resolves a projection expression that only renames one existing column.
///
/// Nested aliases do not evaluate or allocate a new device column. Callers
/// that rely on this for a zero-copy path must still verify that the declared
/// output type matches the referenced input field.
#[doc(hidden)]
pub fn alias_wrapped_column(expr: &Expr) -> Option<&ColumnRef> {
    match expr {
        Expr::Column(column) => Some(column),
        Expr::Alias { expr, .. } => alias_wrapped_column(expr),
        _ => None,
    }
}

pub(crate) fn representation_cast_preserves_identity(source_type: &DataType, target_type: &DataType) -> bool {
    source_type == target_type
        || matches!(
            (source_type, target_type),
            (DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View, DataType::Utf8View)
                | (DataType::Utf8View, DataType::Utf8 | DataType::LargeUtf8)
                | (DataType::Utf8, DataType::LargeUtf8)
                | (DataType::LargeUtf8, DataType::Utf8)
        )
}

/// The column and target type of a cast, itself possibly aliased, whose operand
/// is a bare or aliased column. Paired with
/// [`representation_cast_preserves_identity`] it finds casts that change only
/// the string representation and keep row identity.
#[doc(hidden)]
pub fn representation_cast_column(expr: &Expr) -> Option<(&ColumnRef, &DataType)> {
    match expr {
        Expr::Alias { expr, .. } => representation_cast_column(expr),
        Expr::Cast { expr, target_type } => alias_wrapped_column(expr).map(|column| (column, target_type)),
        _ => None,
    }
}

/// The `(months, days, nanoseconds)` of a month-day-nano interval literal, when
/// `expr` is one.
#[doc(hidden)]
pub fn interval_month_day_nano(expr: &Expr) -> Option<(i32, i32, i64)> {
    let Expr::Literal(LiteralValue::IntervalMonthDayNano { months, days, nanoseconds }) = expr else {
        return None;
    };
    Some((*months, *days, *nanoseconds))
}

/// Splits `date + interval`, `interval + date` or `date - interval` into the
/// date operand and a signed day count, when the interval has one
/// ([`LiteralValue::fixed_interval_days`]).
///
/// The join AST compares `a` with `b + days` by comparing `a - b` with `days`.
#[doc(hidden)]
pub fn fixed_day_date_offset(expr: &Expr) -> Option<(&Expr, i32)> {
    let fixed_days = |expr: &Expr| match expr {
        Expr::Literal(value) => value.fixed_interval_days(),
        _ => None,
    };
    match expr {
        Expr::Alias { expr, .. } => fixed_day_date_offset(expr),
        Expr::Binary { left, op: BinaryOp::Add, right, .. } => match (fixed_days(left), fixed_days(right)) {
            (Some(days), None) => Some((right, days)),
            (None, Some(days)) => Some((left, days)),
            _ => None,
        },
        Expr::Binary { left, op: BinaryOp::Subtract, right, .. } => Some((left, -fixed_days(right)?)),
        _ => None,
    }
}

/// Scalar expression IR used by native query-plan nodes.
///
/// `Expr` describes logical expression structure independently of DataFusion's
/// physical-expression APIs. It is intentionally compact: it names input
/// columns, literals, SQL-style predicates, scalar operations, and aliases that
/// a native executor or validator can either lower directly or reject with a
/// structured diagnostic. The `Display` implementation is part of the
/// human-readable diagnostics contract; keep it stable unless the displayed IR
/// is misleading.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A column reference resolved against the current node input schema.
    Column(ColumnRef),
    /// A typed literal value.
    Literal(LiteralValue),
    /// SQL `NOT`; a null operand yields null.
    Not(Box<Expr>),
    /// SQL `IS NULL`; the result is never null.
    IsNull(Box<Expr>),
    /// SQL `IS NOT NULL`; the result is never null.
    IsNotNull(Box<Expr>),
    /// Explicit cast to an Arrow data type.
    Cast {
        /// Expression whose result is cast.
        expr: Box<Expr>,
        /// Desired output type after the cast.
        target_type: DataType,
    },
    /// SQL `TRY_CAST` to an Arrow data type. Rows whose value cannot be
    /// represented in `target_type` evaluate to null and do not raise an error.
    ///
    /// Native execution currently admits only `Utf8` → integer targets;
    /// other type pairs are rejected during validation/lowering.
    TryCast {
        /// Expression whose result is try-cast.
        expr: Box<Expr>,
        /// Desired output type after the try-cast.
        target_type: DataType,
    },
    /// Binary infix operation such as arithmetic, comparison, or boolean logic.
    Binary {
        /// Left operand.
        left: Box<Expr>,
        /// Operation to apply.
        op: BinaryOp,
        /// Right operand.
        right: Box<Expr>,
        /// Optional declared output type for operators whose result type is a
        /// frontend contract. The native backend cannot infer that type from
        /// operands alone.
        output_type: Option<DataType>,
    },
    /// SQL `LIKE` or `NOT LIKE` string predicate.
    Like {
        /// String expression being matched.
        expr: Box<Expr>,
        /// SQL LIKE pattern. `%` and `_` keep their SQL wildcard meaning.
        pattern: String,
        /// Optional SQL escape marker. `None` means no explicit escape clause.
        escape: Option<String>,
        /// `true` for `NOT LIKE`; `false` for `LIKE`.
        negated: bool,
    },
    /// SQL substring expression.
    ///
    /// Current native support uses a one-based `start` with `start >= 1`.
    /// When `length` is present, it must be nonnegative and
    /// `(start - 1) + length` must fit in `i32`.
    Substring {
        /// String expression being sliced.
        expr: Box<Expr>,
        /// One-based start position. Current native execution requires `start >= 1`.
        start: i32,
        /// Optional character count. When present, it must be nonnegative and
        /// `(start - 1) + length` must fit in `i32`.
        length: Option<i32>,
    },
    /// SQL `LOWER`; requires a string input and keeps its type.
    Lower(Box<Expr>),
    /// SQL `UPPER`; requires a string input and keeps its type.
    Upper(Box<Expr>),
    /// SQL `TRIM(trim_chars FROM expr)`.
    ///
    /// `trim_chars` is a set: every leading or trailing character that appears
    /// in it is removed. An empty set is the identity. The DataFusion frontend
    /// lowers the one-argument SQL form with a single space and omits the node
    /// when the set is empty.
    Trim {
        /// String expression trimmed at both ends.
        expr: Box<Expr>,
        /// Characters removed from both ends.
        trim_chars: String,
    },
    /// Leading-only form of [`Self::Trim`], with the same set semantics.
    LTrim {
        /// String expression trimmed at its start.
        expr: Box<Expr>,
        /// Characters removed from the start.
        trim_chars: String,
    },
    /// Trailing-only form of [`Self::Trim`], with the same set semantics.
    RTrim {
        /// String expression trimmed at its end.
        expr: Box<Expr>,
        /// Characters removed from the end.
        trim_chars: String,
    },
    /// Literal substring containment test.
    StringContains {
        /// String expression searched.
        expr: Box<Expr>,
        /// Literal substring; wildcards have no meaning here.
        pattern: String,
    },
    /// Literal prefix test.
    StartsWith {
        /// String expression tested.
        expr: Box<Expr>,
        /// Literal prefix.
        prefix: String,
    },
    /// Literal suffix test.
    EndsWith {
        /// String expression tested.
        expr: Box<Expr>,
        /// Literal suffix.
        suffix: String,
    },
    /// SQL `CHARACTER_LENGTH(expr)` or `OCTET_LENGTH(expr)` string expression.
    StringLength {
        /// String expression whose length is measured.
        expr: Box<Expr>,
        /// Whether the length counts characters or UTF-8 bytes.
        unit: StringLengthUnit,
        /// Declared frontend output type.
        output_type: DataType,
    },
    /// A string function of one string expression whose other arguments are
    /// literals. A null input produces null.
    StringFunction {
        /// Function applied to each row, with its literal arguments.
        function: StringFunction,
        /// String expression the function reads.
        expr: Box<Expr>,
        /// Declared frontend output type.
        output_type: DataType,
    },
    /// A function of one list column. A null list produces null.
    ListFunction {
        /// Function applied to each list.
        function: ListFunction,
        /// List expression the function reads.
        expr: Box<Expr>,
        /// Declared frontend output type.
        output_type: DataType,
    },
    /// SQL `REGEXP_REPLACE(expr, pattern, replacement[, 'g'])` string expression.
    RegexpReplace {
        /// String expression being transformed.
        expr: Box<Expr>,
        /// Regex pattern.
        pattern: String,
        /// Replacement template, including optional back-references.
        replacement: String,
        /// Whether the replacement applies to all matches (`'g'`).
        replace_all: bool,
        /// Declared frontend output type.
        output_type: DataType,
    },
    /// SQL `CONCAT(expr, ...)` string expression.
    ///
    /// Native execution follows DataFusion semantics: null inputs contribute
    /// empty strings and do not produce a null output row.
    Concat(Vec<Expr>),
    /// SQL `GREATEST(expr, ...)` or `LEAST(expr, ...)` over one type.
    ///
    /// Null inputs are skipped, so the result is null only when every input
    /// is. As in DataFusion, NaN is larger than every other value.
    Extremum {
        /// Which end of the order is returned.
        kind: ExtremumKind,
        /// Compared expressions. Must not be empty.
        exprs: Vec<Expr>,
        /// Type of every input and of the result.
        output_type: DataType,
    },
    /// SQL `ABS` over a numeric input.
    Abs(Box<Expr>),
    /// SQL unary arithmetic or math function.
    ///
    /// The `output_type` is the frontend-declared result type. It is part of
    /// the native contract because cudf's expression builder can infer a
    /// physical type that still needs to be aligned with DataFusion's exposed
    /// schema. Results follow IEEE 754: domain errors produce NaN or an
    /// infinity without raising an error, and null inputs produce null.
    UnaryMath {
        /// Function applied to each row.
        op: UnaryMathOp,
        /// Numeric expression the function is applied to.
        expr: Box<Expr>,
        /// Declared output type after evaluation.
        output_type: DataType,
    },
    /// SQL `ROUND(expr, decimal_places)` numeric expression.
    ///
    /// The `output_type` is the frontend-declared DataFusion result type. It
    /// is part of the native contract because decimal `ROUND` may reduce scale
    /// even when the lower-level cuDF operation preserves the input storage
    /// type.
    Round {
        /// Numeric or decimal expression being rounded.
        expr: Box<Expr>,
        /// Number of decimal places. Half-way ties round away from zero.
        decimal_places: i32,
        /// Declared output type after rounding.
        output_type: DataType,
    },
    /// SQL `IN` or `NOT IN` membership predicate.
    ///
    /// The IR can represent general SQL `IN` lists. Runnable native plans
    /// currently require a non-empty list of literal, non-null candidate
    /// values.
    InList {
        /// Expression whose value is compared with the list.
        expr: Box<Expr>,
        /// Candidate expressions in SQL list order. Runnable native plans
        /// currently require this list to be non-empty and contain only
        /// literal, non-null values.
        list: Vec<Expr>,
        /// `true` for `NOT IN`; `false` for `IN`.
        negated: bool,
    },
    /// SQL `IS DISTINCT FROM` null-aware comparison.
    ///
    /// Unlike ordinary inequality this always produces a non-null boolean:
    /// two nulls are not distinct, and exactly one null is distinct.
    IsDistinctFrom {
        /// Left comparison operand.
        left: Box<Expr>,
        /// Right comparison operand.
        right: Box<Expr>,
    },
    /// SQL `IS NOT DISTINCT FROM` null-aware comparison.
    ///
    /// Unlike ordinary equality this always produces a non-null boolean:
    /// two nulls are not distinct and therefore compare true.
    IsNotDistinctFrom {
        /// Left comparison operand.
        left: Box<Expr>,
        /// Right comparison operand.
        right: Box<Expr>,
    },
    /// Searched SQL `CASE WHEN ... THEN ... ELSE ... END`.
    Case {
        /// Ordered branches. The first branch whose predicate evaluates true is selected.
        branches: Vec<CaseWhen>,
        /// Result expression used when no branch predicate evaluates true.
        else_expr: Box<Expr>,
    },
    /// SQL date/time field extraction.
    Extract {
        /// Field to extract from the input expression.
        field: DatePart,
        /// Date, timestamp, or compatible temporal expression.
        expr: Box<Expr>,
    },
    /// SQL `DATE_TRUNC(field, expr)` expression.
    DateTrunc {
        /// Field to truncate the input expression to.
        field: DatePart,
        /// Timestamp expression being truncated.
        expr: Box<Expr>,
        /// Declared frontend output type.
        output_type: DataType,
    },
    /// Output alias for projection and aggregate argument naming.
    Alias {
        /// Expression being renamed.
        expr: Box<Expr>,
        /// Field name exposed to downstream schemas and diagnostics.
        alias: String,
    },
}

impl Expr {
    /// Direct child expressions in evaluation order.
    pub fn children(&self) -> impl Iterator<Item = &Expr> {
        let children: Vec<&Expr> = match self {
            Self::Column(_) | Self::Literal(_) => Vec::new(),
            Self::Not(expr)
            | Self::IsNull(expr)
            | Self::IsNotNull(expr)
            | Self::Cast { expr, .. }
            | Self::TryCast { expr, .. }
            | Self::Like { expr, .. }
            | Self::Substring { expr, .. }
            | Self::Lower(expr)
            | Self::Upper(expr)
            | Self::Trim { expr, .. }
            | Self::LTrim { expr, .. }
            | Self::RTrim { expr, .. }
            | Self::StringContains { expr, .. }
            | Self::StartsWith { expr, .. }
            | Self::EndsWith { expr, .. }
            | Self::StringLength { expr, .. }
            | Self::StringFunction { expr, .. }
            | Self::ListFunction { expr, .. }
            | Self::RegexpReplace { expr, .. }
            | Self::Abs(expr)
            | Self::UnaryMath { expr, .. }
            | Self::Round { expr, .. }
            | Self::Extract { expr, .. }
            | Self::DateTrunc { expr, .. }
            | Self::Alias { expr, .. } => vec![expr.as_ref()],
            Self::Binary { left, right, .. }
            | Self::IsDistinctFrom { left, right }
            | Self::IsNotDistinctFrom { left, right } => vec![left.as_ref(), right.as_ref()],
            Self::Concat(exprs) | Self::Extremum { exprs, .. } => exprs.iter().collect(),
            Self::InList { expr, list, .. } => iter::once(expr.as_ref()).chain(list).collect(),
            Self::Case { branches, else_expr } => branches
                .iter()
                .flat_map(|branch| [&branch.when, &branch.then])
                .chain(iter::once(else_expr.as_ref()))
                .collect(),
        };
        children.into_iter()
    }

    /// Mutable direct child expressions, in [`Self::children`] order.
    pub(crate) fn children_mut(&mut self) -> impl Iterator<Item = &mut Expr> {
        let children: Vec<&mut Expr> = match self {
            Self::Column(_) | Self::Literal(_) => Vec::new(),
            Self::Not(expr)
            | Self::IsNull(expr)
            | Self::IsNotNull(expr)
            | Self::Cast { expr, .. }
            | Self::TryCast { expr, .. }
            | Self::Like { expr, .. }
            | Self::Substring { expr, .. }
            | Self::Lower(expr)
            | Self::Upper(expr)
            | Self::Trim { expr, .. }
            | Self::LTrim { expr, .. }
            | Self::RTrim { expr, .. }
            | Self::StringContains { expr, .. }
            | Self::StartsWith { expr, .. }
            | Self::EndsWith { expr, .. }
            | Self::StringLength { expr, .. }
            | Self::StringFunction { expr, .. }
            | Self::ListFunction { expr, .. }
            | Self::RegexpReplace { expr, .. }
            | Self::Abs(expr)
            | Self::UnaryMath { expr, .. }
            | Self::Round { expr, .. }
            | Self::Extract { expr, .. }
            | Self::DateTrunc { expr, .. }
            | Self::Alias { expr, .. } => vec![expr.as_mut()],
            Self::Binary { left, right, .. }
            | Self::IsDistinctFrom { left, right }
            | Self::IsNotDistinctFrom { left, right } => vec![left.as_mut(), right.as_mut()],
            Self::Concat(exprs) | Self::Extremum { exprs, .. } => exprs.iter_mut().collect(),
            Self::InList { expr, list, .. } => iter::once(expr.as_mut()).chain(list).collect(),
            Self::Case { branches, else_expr } => branches
                .iter_mut()
                .flat_map(|branch| [&mut branch.when, &mut branch.then])
                .chain(iter::once(else_expr.as_mut()))
                .collect(),
        };
        children.into_iter()
    }

    /// Whether `predicate` holds for this expression or any expression below
    /// it, visited depth first.
    pub fn any(&self, mut predicate: impl FnMut(&Expr) -> bool) -> bool {
        let mut pending = vec![self];
        while let Some(expr) = pending.pop() {
            if predicate(expr) {
                return true;
            }
            pending.extend(expr.children());
        }
        false
    }

    /// The operands of this expression's top-level `AND` chain, left to right.
    /// An expression that is not an `AND` is its own single conjunct.
    pub fn conjuncts(&self) -> Vec<&Expr> {
        let mut conjuncts = Vec::new();
        let mut pending = vec![self];
        while let Some(expr) = pending.pop() {
            match expr {
                Self::Binary { left, op: BinaryOp::And, right, .. } => {
                    pending.push(right);
                    pending.push(left);
                },
                _ => conjuncts.push(expr),
            }
        }
        conjuncts
    }

    /// Every column this expression references, in depth-first order.
    pub fn columns(&self) -> impl Iterator<Item = &ColumnRef> {
        let mut pending = vec![self];
        iter::from_fn(move || {
            while let Some(expr) = pending.pop() {
                if let Self::Column(column) = expr {
                    return Some(column);
                }
                let first = pending.len();
                pending.extend(expr.children());
                pending[first..].reverse();
            }
            None
        })
    }

    /// Unqualified reference resolved by name against the node's single input.
    /// Multi-input nodes use [`Self::input_column`], since the same leaf name
    /// may appear on both sides.
    pub fn column(name: impl Into<String>) -> Self {
        Self::Column(ColumnRef::unqualified(name))
    }

    /// Build a column expression qualified by a positional input.
    ///
    /// Use this for multi-input nodes such as joins, where equal leaf column
    /// names may appear on both sides. `name` is the source/input field name;
    /// `display_name` is the projected or user-visible name.
    pub fn input_column(input: usize, name: impl Into<String>, display_name: impl Into<String>) -> Self {
        Self::Column(ColumnRef::input(input, name, display_name))
    }

    /// Typed literal; the Arrow type travels with the value.
    pub fn literal(value: LiteralValue) -> Self {
        Self::Literal(value)
    }

    /// Binary operation whose result type the backend infers from the
    /// operands. Use [`Self::binary_with_output_type`] when the frontend
    /// declares a type the backend cannot infer, such as a decimal division's
    /// result scale.
    pub fn binary(left: Self, op: BinaryOp, right: Self) -> Self {
        Self::Binary { left: Box::new(left), op, right: Box::new(right), output_type: None }
    }

    /// Build a binary operation expression with a declared result type.
    pub fn binary_with_output_type(left: Self, op: BinaryOp, right: Self, output_type: DataType) -> Self {
        Self::Binary { left: Box::new(left), op, right: Box::new(right), output_type: Some(output_type) }
    }

    /// SQL `NOT`; the [`Not`] operator impl builds the same node.
    pub fn logical_not(expr: Self) -> Self {
        Self::Not(Box::new(expr))
    }

    /// SQL `IS NULL`; the result is never null.
    pub fn is_null(expr: Self) -> Self {
        Self::IsNull(Box::new(expr))
    }

    /// SQL `IS NOT NULL`; the result is never null.
    pub fn is_not_null(expr: Self) -> Self {
        Self::IsNotNull(Box::new(expr))
    }

    /// Explicit cast to `target_type`. See [`Self::try_cast`] for the form
    /// that yields null for values the target cannot represent.
    pub fn cast(expr: Self, target_type: DataType) -> Self {
        Self::Cast { expr: Box::new(expr), target_type }
    }

    /// SQL `TRY_CAST`; native execution admits only `Utf8` to integer targets.
    pub fn try_cast(expr: Self, target_type: DataType) -> Self {
        Self::TryCast { expr: Box::new(expr), target_type }
    }

    /// SQL `LIKE` without an `ESCAPE` clause; `%` and `_` are wildcards.
    pub fn like(expr: Self, pattern: impl Into<String>) -> Self {
        Self::Like { expr: Box::new(expr), pattern: pattern.into(), escape: None, negated: false }
    }

    /// SQL `NOT LIKE` without an `ESCAPE` clause.
    pub fn not_like(expr: Self, pattern: impl Into<String>) -> Self {
        Self::Like { expr: Box::new(expr), pattern: pattern.into(), escape: None, negated: true }
    }

    /// SQL `LIKE ... ESCAPE escape`; validation checks the escape clause
    /// before execution.
    pub fn like_escape(expr: Self, pattern: impl Into<String>, escape: impl Into<String>) -> Self {
        Self::Like { expr: Box::new(expr), pattern: pattern.into(), escape: Some(escape.into()), negated: false }
    }

    /// SQL `NOT LIKE ... ESCAPE escape`.
    pub fn not_like_escape(expr: Self, pattern: impl Into<String>, escape: impl Into<String>) -> Self {
        Self::Like { expr: Box::new(expr), pattern: pattern.into(), escape: Some(escape.into()), negated: true }
    }

    /// Build a SQL substring expression.
    ///
    /// Current native support requires `start >= 1`, nonnegative `length` when
    /// present, and `(start - 1) + length` to fit in `i32`.
    pub fn substring(expr: Self, start: i32, length: Option<i32>) -> Self {
        Self::Substring { expr: Box::new(expr), start, length }
    }

    /// SQL `LOWER`; requires a string input and keeps its type.
    pub fn lower(expr: Self) -> Self {
        Self::Lower(Box::new(expr))
    }

    /// SQL `UPPER`; requires a string input and keeps its type.
    pub fn upper(expr: Self) -> Self {
        Self::Upper(Box::new(expr))
    }

    /// SQL `TRIM(trim_chars FROM expr)`; see [`Self::Trim`] for the set
    /// semantics of `trim_chars`.
    pub fn trim(expr: Self, trim_chars: impl Into<String>) -> Self {
        Self::Trim { expr: Box::new(expr), trim_chars: trim_chars.into() }
    }

    /// Leading-only trim; see [`Self::Trim`].
    pub fn ltrim(expr: Self, trim_chars: impl Into<String>) -> Self {
        Self::LTrim { expr: Box::new(expr), trim_chars: trim_chars.into() }
    }

    /// Trailing-only trim; see [`Self::Trim`].
    pub fn rtrim(expr: Self, trim_chars: impl Into<String>) -> Self {
        Self::RTrim { expr: Box::new(expr), trim_chars: trim_chars.into() }
    }

    /// Boolean test that `expr` contains the literal `pattern`; no wildcard
    /// interpretation.
    pub fn string_contains(expr: Self, pattern: impl Into<String>) -> Self {
        Self::StringContains { expr: Box::new(expr), pattern: pattern.into() }
    }

    /// Boolean test that `expr` starts with the literal `prefix`.
    pub fn starts_with(expr: Self, prefix: impl Into<String>) -> Self {
        Self::StartsWith { expr: Box::new(expr), prefix: prefix.into() }
    }

    /// Boolean test that `expr` ends with the literal `suffix`.
    pub fn ends_with(expr: Self, suffix: impl Into<String>) -> Self {
        Self::EndsWith { expr: Box::new(expr), suffix: suffix.into() }
    }

    /// SQL `CHARACTER_LENGTH` with the frontend-declared `output_type`.
    pub fn string_length(expr: Self, output_type: DataType) -> Self {
        Self::StringLength { expr: Box::new(expr), unit: StringLengthUnit::Characters, output_type }
    }

    /// SQL `OCTET_LENGTH` with the frontend-declared `output_type`.
    pub fn octet_length(expr: Self, output_type: DataType) -> Self {
        Self::StringLength { expr: Box::new(expr), unit: StringLengthUnit::Bytes, output_type }
    }

    /// Build an [`Expr::StringFunction`] node.
    pub fn string_function(function: StringFunction, expr: Self, output_type: DataType) -> Self {
        Self::StringFunction { function, expr: Box::new(expr), output_type }
    }

    /// Build an [`Expr::ListFunction`] node.
    pub fn list_function(function: ListFunction, expr: Self, output_type: DataType) -> Self {
        Self::ListFunction { function, expr: Box::new(expr), output_type }
    }

    /// SQL `REGEXP_REPLACE` of the first match. `replacement` may contain back-references.
    pub fn regexp_replace(
        expr: Self,
        pattern: impl Into<String>,
        replacement: impl Into<String>,
        output_type: DataType,
    ) -> Self {
        Self::regexp_replace_with_mode(expr, pattern, replacement, false, output_type)
    }

    /// SQL `REGEXP_REPLACE`, with `replace_all` for the optional `'g'` flag.
    #[doc(hidden)]
    pub fn regexp_replace_with_mode(
        expr: Self,
        pattern: impl Into<String>,
        replacement: impl Into<String>,
        replace_all: bool,
        output_type: DataType,
    ) -> Self {
        Self::RegexpReplace {
            expr: Box::new(expr),
            pattern: pattern.into(),
            replacement: replacement.into(),
            replace_all,
            output_type,
        }
    }

    /// SQL `CONCAT`; null inputs contribute empty strings, as in DataFusion.
    pub fn concat(exprs: Vec<Self>) -> Self {
        Self::Concat(exprs)
    }

    /// Build an [`Expr::Extremum`] node.
    pub fn extremum(kind: ExtremumKind, exprs: Vec<Self>, output_type: DataType) -> Self {
        Self::Extremum { kind, exprs, output_type }
    }

    /// SQL `ABS` over a numeric input.
    pub fn abs(expr: Self) -> Self {
        Self::Abs(Box::new(expr))
    }

    /// Unary math function with the frontend-declared `output_type`; see
    /// [`UnaryMathOp`] for the IEEE 754 domain behavior of each function.
    pub fn unary_math(op: UnaryMathOp, expr: Self, output_type: DataType) -> Self {
        Self::UnaryMath { op, expr: Box::new(expr), output_type }
    }

    /// SQL `ROUND`; ties round away from zero, and `output_type` carries the
    /// decimal scale the frontend declared.
    pub fn round(expr: Self, decimal_places: i32, output_type: DataType) -> Self {
        Self::Round { expr: Box::new(expr), decimal_places, output_type }
    }

    /// Build a SQL `IN` predicate.
    ///
    /// The IR accepts expression candidates, but runnable native plans require
    /// a non-empty list of literal, non-null candidate values.
    pub fn in_list(expr: Self, list: Vec<Self>) -> Self {
        Self::InList { expr: Box::new(expr), list, negated: false }
    }

    /// Build a SQL `NOT IN` predicate.
    ///
    /// The IR accepts expression candidates, but runnable native plans require
    /// a non-empty list of literal, non-null candidate values.
    pub fn not_in_list(expr: Self, list: Vec<Self>) -> Self {
        Self::InList { expr: Box::new(expr), list, negated: true }
    }

    /// Null-aware inequality; the result is never null.
    pub fn is_distinct_from(left: Self, right: Self) -> Self {
        Self::IsDistinctFrom { left: Box::new(left), right: Box::new(right) }
    }

    /// Null-aware equality; the result is never null.
    pub fn is_not_distinct_from(left: Self, right: Self) -> Self {
        Self::IsNotDistinctFrom { left: Box::new(left), right: Box::new(right) }
    }

    /// Searched `CASE`. The IR requires an `ELSE` expression; a frontend
    /// supplies one for a SQL `CASE` that omits it.
    pub fn case(branches: Vec<CaseWhen>, else_expr: Self) -> Self {
        Self::Case { branches, else_expr: Box::new(else_expr) }
    }

    /// SQL `EXTRACT(field FROM expr)`; native execution supports the fields in
    /// [`DatePart::EXTRACT_FIELDS`].
    pub fn extract(field: DatePart, expr: Self) -> Self {
        Self::Extract { field, expr: Box::new(expr) }
    }

    /// SQL `DATE_TRUNC`; native execution supports the fields in
    /// [`DatePart::DATE_TRUNC_FIELDS`].
    pub fn date_trunc(field: DatePart, expr: Self, output_type: DataType) -> Self {
        Self::DateTrunc { field, expr: Box::new(expr), output_type }
    }

    /// Renames the output field without changing evaluation. See
    /// [`alias_wrapped_column`] for the rename that stays zero-copy.
    pub fn alias(self, alias: impl Into<String>) -> Self {
        Self::Alias { expr: Box::new(self), alias: alias.into() }
    }

    /// Returns true when this expression tree contains a `REGEXP_REPLACE`.
    ///
    /// Used by capability labeling and runtime preflight paths that size
    /// replace-with-backrefs via the owning cudf output-size contract.
    pub fn contains_regexp_replace(&self) -> bool {
        self.any(|expr| matches!(expr, Self::RegexpReplace { .. }))
    }

    /// The input column, pattern, replacement and mode when this expression is,
    /// below any aliases, a `REGEXP_REPLACE` whose input is a bare or aliased
    /// column. A native projection sizes a replacement from its input column
    /// before running it, so it evaluates a replacement only in this shape.
    #[doc(hidden)]
    pub fn regexp_replace_over_column(&self) -> Option<(&ColumnRef, &str, &str, bool)> {
        match self {
            Self::Alias { expr, .. } => expr.regexp_replace_over_column(),
            Self::RegexpReplace { expr, pattern, replacement, replace_all, .. } => {
                alias_wrapped_column(expr).map(|column| (column, pattern.as_str(), replacement.as_str(), *replace_all))
            },
            _ => None,
        }
    }

    /// Whether a native projection evaluates every `REGEXP_REPLACE` in this
    /// output expression: it holds none, or is exactly one over a column.
    pub(crate) fn projection_evaluates_regexp_replace(&self) -> bool {
        self.regexp_replace_over_column().is_some() || !self.contains_regexp_replace()
    }
}

impl Not for Expr {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::Not(Box::new(self))
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Column(column) => write!(f, "{column}"),
            Self::Literal(value) => write!(f, "{value}"),
            Self::Not(expr) => write!(f, "NOT {expr}"),
            Self::IsNull(expr) => write!(f, "{expr} IS NULL"),
            Self::IsNotNull(expr) => write!(f, "{expr} IS NOT NULL"),
            Self::Cast { expr, target_type } => write!(f, "CAST({expr} AS {target_type})"),
            Self::TryCast { expr, target_type } => write!(f, "TRY_CAST({expr} AS {target_type})"),
            Self::Binary { left, op: BinaryOp::Power, right, output_type: None } => {
                write!(f, "POWER({left}, {right})")
            },
            Self::Binary { left, op, right, output_type } => {
                write!(f, "({left} {op} {right})")?;
                if let Some(output_type) = output_type {
                    write!(f, "::{output_type}")?;
                }
                Ok(())
            },
            Self::Like { expr, pattern, escape, negated } => {
                let operator = if *negated { "NOT LIKE" } else { "LIKE" };
                write!(f, "{expr} {operator} {pattern:?}")?;
                if let Some(escape) = escape {
                    write!(f, " ESCAPE {escape:?}")?;
                }
                Ok(())
            },
            Self::Substring { expr, start, length } => match length {
                Some(length) => write!(f, "SUBSTRING({expr} FROM {start} FOR {length})"),
                None => write!(f, "SUBSTRING({expr} FROM {start})"),
            },
            Self::Lower(expr) => write!(f, "LOWER({expr})"),
            Self::Upper(expr) => write!(f, "UPPER({expr})"),
            Self::Trim { expr, trim_chars } => write!(f, "TRIM({trim_chars:?} FROM {expr})"),
            Self::LTrim { expr, trim_chars } => write!(f, "LTRIM({expr}, {trim_chars:?})"),
            Self::RTrim { expr, trim_chars } => write!(f, "RTRIM({expr}, {trim_chars:?})"),
            Self::StringContains { expr, pattern } => write!(f, "CONTAINS({expr}, {pattern:?})"),
            Self::StartsWith { expr, prefix } => write!(f, "STARTS_WITH({expr}, {prefix:?})"),
            Self::EndsWith { expr, suffix } => write!(f, "ENDS_WITH({expr}, {suffix:?})"),
            Self::StringLength { expr, unit: StringLengthUnit::Characters, output_type } => {
                write!(f, "CHARACTER_LENGTH({expr})::{output_type}")
            },
            Self::StringLength { expr, unit: StringLengthUnit::Bytes, output_type } => {
                write!(f, "OCTET_LENGTH({expr})::{output_type}")
            },
            Self::StringFunction { function, expr, output_type } => {
                match function {
                    StringFunction::RegexpMatch { pattern } => write!(f, "REGEXP_LIKE({expr}, {pattern:?})"),
                    StringFunction::Replace { target, replacement } => {
                        write!(f, "REPLACE({expr}, {target:?}, {replacement:?})")
                    },
                    StringFunction::SplitPart { delimiter, position } => {
                        write!(f, "SPLIT_PART({expr}, {delimiter:?}, {position})")
                    },
                    StringFunction::Position { substring } => write!(f, "STRPOS({expr}, {substring:?})"),
                    StringFunction::Left { count } => write!(f, "LEFT({expr}, {count})"),
                    StringFunction::Right { count } => write!(f, "RIGHT({expr}, {count})"),
                }?;
                write!(f, "::{output_type}")
            },
            Self::ListFunction { function, expr, output_type } => match function {
                ListFunction::Element { index } => write!(f, "{expr}[{index}]::{output_type}"),
                ListFunction::Length => write!(f, "ARRAY_LENGTH({expr})::{output_type}"),
            },
            Self::RegexpReplace { expr, pattern, replacement, replace_all, output_type } => {
                let flag = if *replace_all { ", 'g'" } else { "" };
                write!(f, "REGEXP_REPLACE({expr}, {pattern:?}, {replacement:?}{flag})::{output_type}")
            },
            Self::Concat(exprs) => write_call(f, "CONCAT", exprs),
            Self::Extremum { kind: ExtremumKind::Greatest, exprs, .. } => write_call(f, "GREATEST", exprs),
            Self::Extremum { kind: ExtremumKind::Least, exprs, .. } => write_call(f, "LEAST", exprs),
            Self::Abs(expr) => write!(f, "ABS({expr})"),
            Self::UnaryMath { op, expr, output_type } => write!(f, "{op}({expr})::{output_type}"),
            Self::Round { expr, decimal_places, output_type } => {
                write!(f, "ROUND({expr}, {decimal_places})::{output_type}")
            },
            Self::InList { expr, list, negated } => {
                let operator = if *negated { "NOT IN" } else { "IN" };
                write!(f, "{expr} {operator} (")?;
                for (index, item) in list.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str(")")
            },
            Self::IsDistinctFrom { left, right } => write!(f, "({left} IS DISTINCT FROM {right})"),
            Self::IsNotDistinctFrom { left, right } => write!(f, "({left} IS NOT DISTINCT FROM {right})"),
            Self::Case { branches, else_expr } => {
                f.write_str("CASE")?;
                for branch in branches {
                    write!(f, " WHEN {} THEN {}", branch.when, branch.then)?;
                }
                write!(f, " ELSE {else_expr} END")
            },
            Self::Extract { field, expr } => write!(f, "EXTRACT({field} FROM {expr})"),
            Self::DateTrunc { field, expr, output_type } => {
                write!(f, "DATE_TRUNC({field}, {expr})::{output_type}")
            },
            Self::Alias { expr, alias } => write!(f, "{expr} AS {alias}"),
        }
    }
}

fn write_call(f: &mut fmt::Formatter<'_>, name: &str, args: &[Expr]) -> fmt::Result {
    write!(f, "{name}(")?;
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            f.write_str(", ")?;
        }
        write!(f, "{arg}")?;
    }
    f.write_str(")")
}

/// Value returned by [`Expr::Extremum`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtremumKind {
    /// The largest input.
    Greatest,
    /// The smallest input.
    Least,
}

/// One `WHEN predicate THEN value` branch of a searched SQL `CASE` expression.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseWhen {
    /// Boolean predicate for this branch.
    pub when: Expr,
    /// Result expression chosen when `when` evaluates true.
    pub then: Expr,
}

impl CaseWhen {
    /// Build one searched-case branch.
    pub fn new(when: Expr, then: Expr) -> Self {
        Self { when, then }
    }
}

/// Function applied by [`Expr::StringFunction`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StringFunction {
    /// Whether a regular expression matches anywhere in the string. Produces
    /// `Boolean`.
    RegexpMatch {
        /// Pattern in the syntax and with the semantics of the Rust `regex`
        /// crate, which DataFusion uses.
        pattern: String,
    },
    /// Replaces every occurrence of a literal substring.
    Replace {
        /// Substring to replace. Must not be empty.
        target: String,
        /// Text put in its place.
        replacement: String,
    },
    /// The field at a position after splitting on a literal delimiter, or an
    /// empty string when the string has fewer fields.
    SplitPart {
        /// Text between two fields. Must not be empty.
        delimiter: String,
        /// One-based field position. Must be positive.
        position: i32,
    },
    /// The one-based character position of the first occurrence of a literal
    /// substring, or zero. Produces an integer.
    Position {
        /// Substring to find.
        substring: String,
    },
    /// The first `count` characters, or for a negative count all but the last
    /// `-count`.
    Left {
        /// Number of characters.
        count: i32,
    },
    /// The last `count` characters, or for a negative count all but the first
    /// `-count`.
    Right {
        /// Number of characters.
        count: i32,
    },
}

/// Function applied by [`Expr::ListFunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ListFunction {
    /// The element at a position. Produces the list's element type, and null
    /// when the list has no such position.
    Element {
        /// One-based position from the start, or from the end when negative.
        /// No list has a position `0`.
        index: i32,
    },
    /// The number of elements, null elements included. Produces an integer.
    Length,
}

/// Unit counted by [`Expr::StringLength`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StringLengthUnit {
    /// Unicode scalar values, as SQL `CHARACTER_LENGTH` counts them.
    Characters,
    /// UTF-8 bytes, as SQL `OCTET_LENGTH` counts them.
    Bytes,
}

/// Date or timestamp field named by `EXTRACT` or `DATE_TRUNC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DatePart {
    /// Calendar year field.
    Year,
    /// Calendar month field.
    Month,
    /// Day of month for extraction, or day boundary for truncation.
    Day,
    /// Hour field for extraction, or hour boundary for truncation.
    Hour,
    /// Minute field for extraction, or minute boundary for truncation.
    Minute,
    /// Second field for extraction, or second boundary for truncation.
    Second,
    /// Millisecond field for extraction, or millisecond boundary for truncation.
    Millisecond,
    /// Microsecond field for extraction, or microsecond boundary for truncation.
    Microsecond,
    /// Nanosecond boundary for timestamp truncation.
    Nanosecond,
    /// Calendar quarter field for extraction, 1 through 4.
    Quarter,
    /// Boundary of a week that starts on Monday, for truncation.
    Week,
}

impl DatePart {
    /// Fields native `EXTRACT` reads from a `Date32` or a timezone-free
    /// timestamp.
    pub const EXTRACT_DATE_FIELDS: [Self; 4] = [Self::Year, Self::Quarter, Self::Month, Self::Day];
    /// Fields native `EXTRACT` reads from a timezone-free timestamp only. As in
    /// DataFusion, `MILLISECOND` and `MICROSECOND` include the whole seconds
    /// of the minute, and sub-unit remainders are dropped.
    pub const EXTRACT_TIME_FIELDS: [Self; 5] =
        [Self::Hour, Self::Minute, Self::Second, Self::Millisecond, Self::Microsecond];
    /// Fields native `EXTRACT` returns: [`Self::EXTRACT_DATE_FIELDS`] and
    /// [`Self::EXTRACT_TIME_FIELDS`]. `NANOSECOND` is not native.
    pub const EXTRACT_FIELDS: [Self; 9] = [
        Self::Year,
        Self::Quarter,
        Self::Month,
        Self::Day,
        Self::Hour,
        Self::Minute,
        Self::Second,
        Self::Millisecond,
        Self::Microsecond,
    ];
    /// Fields `EXTRACT` returns inside a post-join residual filter.
    pub(crate) const POST_JOIN_EXTRACT_FIELDS: [Self; 3] = [Self::Year, Self::Month, Self::Day];
    /// Fields native `DATE_TRUNC` floors a timestamp to.
    pub const DATE_TRUNC_FIELDS: [Self; 11] = [
        Self::Year,
        Self::Quarter,
        Self::Month,
        Self::Week,
        Self::Day,
        Self::Hour,
        Self::Minute,
        Self::Second,
        Self::Millisecond,
        Self::Microsecond,
        Self::Nanosecond,
    ];

    /// The field a SQL field name names, ignoring case.
    pub fn from_sql_name(name: &str) -> Option<Self> {
        [
            Self::Year,
            Self::Quarter,
            Self::Month,
            Self::Week,
            Self::Day,
            Self::Hour,
            Self::Minute,
            Self::Second,
            Self::Millisecond,
            Self::Microsecond,
            Self::Nanosecond,
        ]
        .into_iter()
        .find(|field| field.to_string().eq_ignore_ascii_case(name))
    }
}

impl fmt::Display for DatePart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Year => "YEAR",
            Self::Quarter => "QUARTER",
            Self::Month => "MONTH",
            Self::Week => "WEEK",
            Self::Day => "DAY",
            Self::Hour => "HOUR",
            Self::Minute => "MINUTE",
            Self::Second => "SECOND",
            Self::Millisecond => "MILLISECOND",
            Self::Microsecond => "MICROSECOND",
            Self::Nanosecond => "NANOSECOND",
        })
    }
}

/// Unary arithmetic or math function in native expression IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryMathOp {
    /// Arithmetic negation of signed integers or floating-point values.
    /// Integer arrays wrap at the minimum value; floating-point zero changes sign.
    Negate,
    /// Square root; negative inputs produce NaN.
    Sqrt,
    /// Natural logarithm; zero produces negative infinity and negative inputs
    /// produce NaN.
    Ln,
    /// Natural exponential `e ^ x`.
    Exp,
    /// Largest integral floating-point value not above the input. NaN and
    /// infinities pass through; the output type equals the floating-point input type.
    Floor,
    /// Smallest integral floating-point value not below the input. NaN and
    /// infinities pass through; the output type equals the floating-point input type.
    Ceil,
}

impl fmt::Display for UnaryMathOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Negate => "NEGATE",
            Self::Sqrt => "SQRT",
            Self::Ln => "LN",
            Self::Exp => "EXP",
            Self::Floor => "FLOOR",
            Self::Ceil => "CEIL",
        })
    }
}

/// Binary operator in native expression IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// Arithmetic addition. Temporal handling is context/type-dependent.
    Add,
    /// Arithmetic subtraction. Temporal handling is context/type-dependent.
    Subtract,
    /// Arithmetic multiplication under the operands' admitted dtype contract.
    Multiply,
    /// Arithmetic division under the operands' admitted dtype contract.
    Divide,
    /// Arithmetic remainder.
    Modulo,
    /// SQL `POWER` of a `Float64` base and a `Float64` exponent, producing
    /// `Float64`. A result that `Float64` represents is exact for an exponent that
    /// is a multiple of 0.5. Fails where both operands are valid, the base is
    /// zero of either sign and the exponent is negative ([`power_can_fail`]).
    /// The cuDF join AST does not evaluate it.
    Power,
    /// Integer bitwise AND.
    BitwiseAnd,
    /// Integer bitwise OR.
    BitwiseOr,
    /// Integer bitwise exclusive OR.
    BitwiseXor,
    /// Integer shift left by the right operand.
    ShiftLeft,
    /// Integer shift right by the right operand.
    ShiftRight,
    /// SQL equality; a null operand produces null.
    Eq,
    /// SQL inequality; a null operand produces null.
    NotEq,
    /// Strict less-than comparison.
    Lt,
    /// Less-than-or-equal comparison.
    LtEq,
    /// Strict greater-than comparison.
    Gt,
    /// Greater-than-or-equal comparison.
    GtEq,
    /// SQL three-valued boolean conjunction.
    And,
    /// SQL three-valued boolean disjunction.
    Or,
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Add => "+",
            Self::Subtract => "-",
            Self::Multiply => "*",
            Self::Divide => "/",
            Self::Modulo => "%",
            Self::Power => "POWER",
            Self::BitwiseAnd => "&",
            Self::BitwiseOr => "|",
            Self::BitwiseXor => "^",
            Self::ShiftLeft => "<<",
            Self::ShiftRight => ">>",
            Self::Eq => "=",
            Self::NotEq => "!=",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::And => "AND",
            Self::Or => "OR",
        })
    }
}

/// Aggregate operation descriptor for a native aggregate node.
///
/// `group_exprs` names the grouping keys. An empty key list represents a
/// global aggregate. `aggr_exprs` lists logical aggregate outputs in output
/// schema order, using each expression's `alias` as the externally visible
/// field name.
///
/// Logical `AVG` is intentionally represented here as one aggregate expression.
/// Execution code must expand it into explicit `SUM` plus non-null `COUNT`
/// state whenever partial/final aggregation is involved, and finalize with
/// `SUM / COUNT`. It must never merge AVG states by averaging partial averages.
///
/// Logical `StddevSamp` defaults to DataFusion sample standard-deviation
/// semantics: null inputs are ignored, inputs are accumulated as Float64
/// Welford state (`count`, `mean`, `m2`), counts 0 and 1 produce null, and
/// finalization is `sqrt(m2 / (count - 1))`. Execution may explicitly select
/// the GPU-native tolerant contract, which keeps SQL null/ddof semantics but
/// does not preserve DataFusion's order-sensitive final bits.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateSpec {
    /// Grouping key expressions in output key order.
    pub group_exprs: Vec<Expr>,
    /// Aggregate expressions in output aggregate order.
    pub aggr_exprs: Vec<AggregateExpr>,
    /// Optional grouping-set masks appended to the group expression contract.
    pub grouping_sets: Option<GroupingSetsSpec>,
}

impl AggregateSpec {
    /// Creates a standard aggregate without grouping sets.
    pub fn new(group_exprs: Vec<Expr>, aggr_exprs: Vec<AggregateExpr>) -> Self {
        Self { group_exprs, aggr_exprs, grouping_sets: None }
    }

    /// Attaches GROUPING SETS / ROLLUP / CUBE masks to this aggregate.
    pub fn with_grouping_sets(mut self, grouping_sets: GroupingSetsSpec) -> Self {
        self.grouping_sets = Some(grouping_sets);
        self
    }
}

/// GROUPING SETS / ROLLUP / CUBE grouping masks.
///
/// `groups` follows DataFusion's physical `PhysicalGroupBy` convention: each
/// mask has one entry per `group_exprs` item, and `true` means that grouping
/// key is replaced by a typed NULL for this grouping set. `grouping_id_alias`
/// names the generated grouping id key appended after the group expressions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupingSetsSpec {
    /// Grouping-set masks; `true` means the corresponding key is nulled.
    pub groups: Vec<Vec<bool>>,
    /// Output alias for the generated grouping-id column.
    pub grouping_id_alias: String,
}

impl GroupingSetsSpec {
    /// Creates grouping-set metadata from masks and a grouping-id alias.
    pub fn new(groups: Vec<Vec<bool>>, grouping_id_alias: impl Into<String>) -> Self {
        Self { groups, grouping_id_alias: grouping_id_alias.into() }
    }
}

/// One logical aggregate expression and its output alias.
///
/// `expr` is the aggregate argument. For `COUNT`, normal column expressions
/// count non-null values. Planner-produced count-star forms use a non-null
/// literal or the native zero-column count source representation.
///
/// When `filter` is present, it is evaluated for every input row before this
/// aggregate is updated. Only rows where the predicate evaluates true
/// contribute to this aggregate; false and null predicate values are ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateExpr {
    /// Aggregate function to apply.
    pub function: AggregateFunction,
    /// Aggregate argument expression.
    pub expr: Expr,
    /// Output field alias for this aggregate.
    pub alias: String,
    /// Whether SQL DISTINCT semantics are requested for the argument.
    pub distinct: bool,
    /// Optional per-aggregate SQL `FILTER (WHERE ...)` predicate.
    pub filter: Option<Expr>,
    /// Whether [`AggregateFunction::FirstValue`] or
    /// [`AggregateFunction::LastValue`] passes over null inputs. No other
    /// function sets it.
    pub ignore_nulls: bool,
    /// Int32 column that numbers the input rows for
    /// [`AggregateFunction::FirstValue`] or [`AggregateFunction::LastValue`].
    ///
    /// The first row of a group is then the one with the smallest number, and
    /// the last row the one with the largest, whatever order the rows arrive
    /// in. The numbers are not null, not negative and unique within a group.
    /// `None` reads the input row order. No other function sets it.
    pub row_position: Option<Expr>,
    /// Constant second argument of the function; see
    /// [`AggregateFunction::Percentile`] and [`AggregateFunction::StringAgg`].
    /// Every other function has none.
    pub parameter: Option<LiteralValue>,
}

impl AggregateExpr {
    /// Creates a non-DISTINCT aggregate expression.
    pub fn new(function: AggregateFunction, expr: Expr, alias: impl Into<String>) -> Self {
        Self {
            function,
            expr,
            alias: alias.into(),
            distinct: false,
            filter: None,
            ignore_nulls: false,
            row_position: None,
            parameter: None,
        }
    }

    /// Sets the SQL DISTINCT flag.
    pub fn with_distinct(mut self, distinct: bool) -> Self {
        self.distinct = distinct;
        self
    }

    /// Sets an optional SQL aggregate filter predicate.
    pub fn with_filter(mut self, filter: Option<Expr>) -> Self {
        self.filter = filter;
        self
    }

    /// Sets whether a first or last value passes over null inputs.
    pub fn with_ignore_nulls(mut self, ignore_nulls: bool) -> Self {
        self.ignore_nulls = ignore_nulls;
        self
    }

    /// Sets the column that numbers the rows for a first or last value.
    pub fn with_row_position(mut self, row_position: Option<Expr>) -> Self {
        self.row_position = row_position;
        self
    }

    /// Sets the constant second argument of the function.
    pub fn with_parameter(mut self, parameter: Option<LiteralValue>) -> Self {
        self.parameter = parameter;
        self
    }

    /// The expressions the aggregate evaluates over its input.
    pub(crate) fn input_exprs(&self) -> impl Iterator<Item = &Expr> {
        iter::once(&self.expr).chain(&self.filter).chain(&self.row_position)
    }
}

/// Logical aggregate functions supported by the native IR.
///
/// `Avg` carries SQL AVG semantics: null inputs are ignored, an all-null or
/// empty input produces null, and distributed execution must track SUM and
/// non-null COUNT as state before final division.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateFunction {
    /// SQL SUM over non-null inputs.
    Sum,
    /// SQL MIN over non-null inputs.
    Min,
    /// SQL MAX over non-null inputs.
    Max,
    /// SQL COUNT over non-null inputs or count-star representation.
    Count,
    /// Exact SQL count-distinct over non-null inputs.
    ///
    /// Nulls do not contribute to the count. The logical output is a count
    /// integer and must be explicitly cast to the frontend-declared output
    /// dtype when libcudf returns a different integer width. Partial/final
    /// execution must not merge per-partition `NUnique` counts by summing
    /// them; bounded execution must aggregate over the complete raw input for
    /// the distinct scope.
    NUnique,
    /// SQL AVG represented logically; execution expands it to sum/count state.
    Avg,
    /// SQL median over non-null inputs.
    ///
    /// Median is not mergeable through the existing partial/final aggregate
    /// state model and must remain single-stage unless an explicit state
    /// representation is added.
    Median,
    /// Value at a fraction of the sorted non-null inputs, interpolated between
    /// the two nearest values.
    ///
    /// The parameter is the fraction as a `Float64` in `[0, 1]`, counted from
    /// the smallest value; a descending percentile `p` is the fraction `1 - p`.
    /// `Median` is the fraction 0.5.
    Percentile,
    /// The inputs of a group as a list in input row order, nulls included.
    ///
    /// A group without a retained row produces null instead of an empty list.
    ArrayAgg,
    /// The non-null string inputs of a group joined in input row order.
    ///
    /// The parameter is the delimiter as a `Utf8` literal. A group without a
    /// non-null input produces null.
    StringAgg,
    /// The input of the first row of a group in input row order, null included.
    ///
    /// Calls with the same filter read the same row, unless one of them has
    /// [`AggregateExpr::ignore_nulls`]. A group without a retained row
    /// produces null.
    FirstValue,
    /// The input of the last row of a group, with the rules of `FirstValue`.
    LastValue,
    /// SQL sample standard deviation.
    StddevSamp,
    /// SQL population standard deviation.
    StddevPop,
    /// SQL sample variance.
    VarSamp,
    /// SQL population variance.
    VarPop,
}

impl AggregateFunction {
    /// Returns true for floating statistical aggregates whose SQL result is
    /// governed by the statistical aggregate execution contract.
    pub const fn is_floating_statistical(self) -> bool {
        matches!(self, Self::StddevSamp | Self::StddevPop | Self::VarSamp | Self::VarPop)
    }

    /// Returns true for a function without mergeable partial state: every value
    /// of a group must reach one aggregation.
    ///
    /// An exact distinct count reads whole groups too. It is described by
    /// [`AggregateExpr::distinct`] and [`Self::NUnique`], because it runs in
    /// grouping sets and beside other functions these cannot join.
    pub const fn reads_whole_group(self) -> bool {
        matches!(self, Self::Median | Self::Percentile | Self::ArrayAgg | Self::StringAgg) || self.selects_row()
    }

    /// Returns true when the result is the input of one row of the group.
    pub const fn selects_row(self) -> bool {
        matches!(self, Self::FirstValue | Self::LastValue)
    }

    /// Returns true when the result depends on the order of the input rows.
    pub const fn is_order_sensitive(self) -> bool {
        matches!(self, Self::ArrayAgg | Self::StringAgg) || self.selects_row()
    }

    /// Degrees-of-freedom correction for floating statistical aggregates.
    pub const fn statistical_ddof(self) -> Option<u32> {
        match self {
            Self::StddevSamp | Self::VarSamp => Some(1),
            Self::StddevPop | Self::VarPop => Some(0),
            _ => None,
        }
    }

    /// Stable lower-case function label used in native diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Count => "count",
            Self::NUnique => "nunique",
            Self::Avg => "avg",
            Self::Median => "median",
            Self::Percentile => "percentile",
            Self::ArrayAgg => "array_agg",
            Self::StringAgg => "string_agg",
            Self::FirstValue => "first_value",
            Self::LastValue => "last_value",
            Self::StddevSamp => "stddev_samp",
            Self::StddevPop => "stddev_pop",
            Self::VarSamp => "var_samp",
            Self::VarPop => "var_pop",
        }
    }
}

/// Ordered list of sort keys for a native sort node.
///
/// Sort expressions are evaluated in list order: later keys break ties from
/// earlier keys. A runnable sort node is expected to contain at least one key;
/// an empty list is useful only as an invalid/transient state before validation.
#[derive(Debug, Clone, PartialEq)]
pub struct SortSpec {
    /// Sort keys in precedence order.
    pub expressions: Vec<SortExpr>,
}

impl SortSpec {
    /// Build a sort specification from ordered key expressions.
    pub fn new(expressions: Vec<SortExpr>) -> Self {
        Self { expressions }
    }
}

/// One sort key and its ordering options.
#[derive(Debug, Clone, PartialEq)]
pub struct SortExpr {
    /// Expression that produces the key value for each row.
    pub expr: Expr,
    /// `true` for descending order, `false` for ascending order.
    pub descending: bool,
    /// `true` places nulls before non-nulls, `false` places nulls after them.
    ///
    /// Null placement is explicit and independent of sort direction.
    pub nulls_first: bool,
}

impl SortExpr {
    /// Build one sort key.
    pub fn new(expr: Expr, descending: bool, nulls_first: bool) -> Self {
        Self { expr, descending, nulls_first }
    }
}

/// Row-count limit with SQL offset/fetch semantics.
///
/// `skip` rows are discarded first. When `fetch` is `Some`, at most that many
/// rows are returned after `skip`; when `fetch` is `None`, all remaining rows
/// are returned. If `skip` is greater than the input row count, the result is
/// empty. Finite top-k planning is valid only when `fetch` is `Some` and
/// `skip + fetch` fits in `usize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LimitSpec {
    /// Number of leading rows to discard.
    pub skip: usize,
    /// Maximum number of rows to return after `skip`; `None` means no fetch bound.
    pub fetch: Option<usize>,
}

impl LimitSpec {
    /// Build a limit with explicit `skip` and `fetch` values.
    pub fn new(skip: usize, fetch: impl Into<Option<usize>>) -> Self {
        Self { skip, fetch: fetch.into() }
    }

    /// Build a limit that returns at most `fetch` rows from the start.
    pub fn fetch(fetch: usize) -> Self {
        Self { skip: 0, fetch: Some(fetch) }
    }

    /// Build an offset-only limit that returns all rows after `skip`.
    pub fn offset(skip: usize) -> Self {
        Self { skip, fetch: None }
    }
}
