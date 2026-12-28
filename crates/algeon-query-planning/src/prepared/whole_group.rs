//! Aggregates that read every value of a group in one step.
//!
//! [`AggregateFunction::reads_whole_group`] names them. A libcudf groupby
//! computes the states listed here from the complete input of a group, and the
//! final value comes from those states alone. No state merges with the state
//! of another part of the group.
//!
//! A percentile reads the two neighboring values of its position and the
//! non-null count, and interpolates as DataFusion 56 `percentile_cont` does:
//!
//! - The position is `fraction * (count - 1)`. An integral position returns
//!   the value there without arithmetic, which matters for infinities.
//! - Otherwise the weight of the upper value is the fractional part of the
//!   position, truncated to six decimal digits, and the arithmetic runs in
//!   Float64. libcudf's own linear interpolation keeps the full weight and
//!   multiplies both neighbors, so its results differ.
//!
//! A first or last value reads the position of one row of the group. The
//! position counts the rows of the frame that is aggregated, so it is a state
//! of that frame alone.

use super::{AggregateExpr, AggregateFunction, ArrowDataType, Expr};
use crate::expr::{BinaryOp, CaseWhen, LiteralValue, UnaryMathOp};

/// Steps DataFusion truncates an interpolation weight to.
const DATAFUSION_INTERPOLATION_STEPS: f64 = 1_000_000.0;

/// Returns the fraction of the sorted non-null values an aggregate selects, or
/// `None` when the function is not a percentile.
pub fn percentile_fraction(expr: &AggregateExpr) -> Option<f64> {
    match (expr.function, &expr.parameter) {
        (AggregateFunction::Median, _) => Some(0.5),
        (AggregateFunction::Percentile, Some(LiteralValue::Float64(fraction))) => Some(*fraction),
        _ => None,
    }
}

/// Final value of a percentile from the value below its position, the value
/// above it and the non-null count.
pub fn percentile_final_expr(
    lower: Expr,
    upper: Expr,
    count: Expr,
    fraction: f64,
    output_type: &ArrowDataType,
) -> Expr {
    let float = |value| Expr::literal(LiteralValue::Float64(value));
    let floor = |value| Expr::unary_math(UnaryMathOp::Floor, value, ArrowDataType::Float64);
    let position = Expr::binary(
        float(fraction),
        BinaryOp::Multiply,
        Expr::binary(Expr::cast(count, ArrowDataType::Float64), BinaryOp::Subtract, float(1.0)),
    );
    let distance = Expr::binary(position.clone(), BinaryOp::Subtract, floor(position));
    let steps = floor(Expr::binary(distance.clone(), BinaryOp::Multiply, float(DATAFUSION_INTERPOLATION_STEPS)));
    let weight = Expr::binary(steps, BinaryOp::Divide, float(DATAFUSION_INTERPOLATION_STEPS));
    let interpolated = Expr::binary(
        lower.clone(),
        BinaryOp::Add,
        Expr::binary(Expr::binary(upper, BinaryOp::Subtract, lower.clone()), BinaryOp::Multiply, weight),
    );
    let value = Expr::case(vec![CaseWhen::new(Expr::binary(distance, BinaryOp::Eq, float(0.0)), lower)], interpolated);
    Expr::cast(value, output_type.clone())
}

/// Names of the state columns one aggregate reads its final value from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WholeGroupStateAliases {
    index: usize,
}

impl WholeGroupStateAliases {
    /// Names for the aggregate at `index` of its spec.
    pub fn for_aggregate_index(index: usize) -> Self {
        Self { index }
    }

    /// Value below the percentile position.
    pub fn lower(&self) -> String {
        self.name("lower")
    }

    /// Value above the percentile position.
    pub fn upper(&self) -> String {
        self.name("upper")
    }

    /// Non-null values of the group.
    pub fn count(&self) -> String {
        self.name("count")
    }

    /// Collected argument values.
    pub fn values(&self) -> String {
        self.name("values")
    }

    /// Collected filter results, one for each collected value.
    pub fn retained(&self) -> String {
        self.name("retained")
    }

    fn name(&self, state: &str) -> String {
        format!("__algeon_native_whole_group_{}_{state}", self.index)
    }

    /// Position of the row a first or last value reads.
    pub fn row(&self) -> String {
        self.name("row")
    }

    /// Every name this aggregate can use.
    pub(crate) fn output_names(&self) -> [String; 6] {
        [self.lower(), self.upper(), self.count(), self.values(), self.retained(), self.row()]
    }
}
