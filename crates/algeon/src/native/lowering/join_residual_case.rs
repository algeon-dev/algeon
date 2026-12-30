//! Rewrites a join condition that holds a `CASE` or a NULL literal as a
//! predicate without them, because the cuDF join AST has neither.
//!
//! The rewrite moves every operator above a `CASE` into its branches and then
//! combines conditions and results with `AND`, `OR`, `NOT` and null tests:
//!
//! - `a < CASE WHEN w THEN v ELSE e END` is `CASE WHEN w THEN a < v ELSE a < e END`.
//! - `CASE WHEN w THEN v ELSE e END` is `(w AND v) OR (w IS DISTINCT FROM TRUE AND e)`.
//!
//! The AST evaluates every operator on every candidate pair, and the rewrite
//! can repeat an operand. The residual contract
//! (`expression_contract::validate_join_residual`) admits neither an operation
//! that can fail nor a volatile function to a residual the AST runs, so
//! neither changes a result.

use arrow::datatypes::DataType;
use query_planning::expr::{BinaryOp, CaseWhen, Expr, LiteralValue};

use crate::native::expression_contract::MAX_CASE_REWRITE_NODES;

/// What a rewritten predicate returns on a pair where it is not true.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NullResult {
    /// NULL or false. The join keeps a pair only when the residual is true, so
    /// NULL has the effect of false. This holds for the residual itself and
    /// through `AND`, `OR` and the results of a `CASE`.
    False,
    /// Only false, because an enclosing `NOT` tells NULL from false.
    Distinct,
}

/// The value of an expression a rewritten predicate tests for. Only a Boolean
/// expression is tested for `True` or `False`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    True,
    False,
    Null,
}

/// `condition`, a residual or one of its `AND` operands, without `CASE` and
/// without the NULL operands of `AND` and `OR`: true on the same pairs, and
/// false or NULL on every other one. `None` when the result would exceed
/// [`MAX_CASE_REWRITE_NODES`].
pub(super) fn rewrite_case(condition: Expr) -> Option<Expr> {
    if !contains_case_or_null(&condition) {
        return Some(condition);
    }
    CaseRewrite { nodes: 0 }.holds(&condition, Outcome::True, NullResult::False)
}

struct CaseRewrite {
    /// Nodes built so far.
    nodes: usize,
}

impl CaseRewrite {
    fn spend(&mut self, nodes: usize) -> Option<()> {
        self.nodes += nodes;
        (self.nodes <= MAX_CASE_REWRITE_NODES).then_some(())
    }

    fn copy(&mut self, expr: &Expr) -> Option<Expr> {
        self.spend(node_count(expr))?;
        Some(expr.clone())
    }

    /// A predicate without `CASE` that is true exactly on the pairs where
    /// `expr` has `outcome`.
    fn holds(&mut self, expr: &Expr, outcome: Outcome, null_result: NullResult) -> Option<Expr> {
        self.spend(1)?;
        if !contains_case_or_null(expr) {
            return self.operand_holds(expr, outcome, null_result);
        }
        match (expr, outcome) {
            (Expr::Case { branches, else_expr }, _) => self.case_holds(branches, else_expr, outcome, null_result),
            (Expr::Not(inner), Outcome::True) => self.holds(inner, Outcome::False, null_result),
            (Expr::Not(inner), Outcome::False) => self.holds(inner, Outcome::True, null_result),
            (Expr::Not(inner), Outcome::Null) => self.holds(inner, Outcome::Null, null_result),
            (Expr::IsNull(inner), Outcome::True) | (Expr::IsNotNull(inner), Outcome::False) => {
                self.holds(inner, Outcome::Null, null_result)
            },
            (Expr::IsNull(inner), Outcome::False) | (Expr::IsNotNull(inner), Outcome::True) => {
                Some(not(self.holds(inner, Outcome::Null, NullResult::Distinct)?))
            },
            (Expr::IsNull(_) | Expr::IsNotNull(_), Outcome::Null) => Some(boolean(false)),
            (Expr::Binary { op: BinaryOp::And | BinaryOp::Or, .. }, Outcome::Null) => {
                let is_true = self.holds(expr, Outcome::True, NullResult::Distinct)?;
                let is_false = self.holds(expr, Outcome::False, NullResult::Distinct)?;
                Some(and(not(is_true), not(is_false)))
            },
            (Expr::Binary { left, op: op @ (BinaryOp::And | BinaryOp::Or), right, .. }, _) => {
                let left = self.holds(left, outcome, null_result)?;
                let right = self.holds(right, outcome, null_result)?;
                // `AND` is true when both operands are and false when one is.
                Some(if (*op == BinaryOp::And) == (outcome == Outcome::True) {
                    and(left, right)
                } else {
                    or(left, right)
                })
            },
            _ => {
                let Some(case) = outermost_case(expr) else {
                    return self.operand_holds(expr, outcome, null_result);
                };
                let Expr::Case { branches, else_expr } = case else { unreachable!("outermost_case returns a CASE") };
                self.spend(node_count(expr) * (branches.len() + 1))?;
                let branches = branches
                    .iter()
                    .map(|branch| CaseWhen::new(branch.when.clone(), with_operand(expr, case, &branch.then)))
                    .collect::<Vec<_>>();
                self.case_holds(&branches, &with_operand(expr, case, else_expr), outcome, null_result)
            },
        }
    }

    /// [`Self::holds`] for an `expr` that is kept as it is or a constant.
    fn operand_holds(&mut self, expr: &Expr, outcome: Outcome, null_result: NullResult) -> Option<Expr> {
        let value = match expr {
            Expr::Literal(LiteralValue::Null(_)) => Some(Outcome::Null),
            Expr::Literal(LiteralValue::Boolean(true)) => Some(Outcome::True),
            Expr::Literal(LiteralValue::Boolean(false)) => Some(Outcome::False),
            _ => None,
        };
        if let Some(value) = value {
            return Some(boolean(value == outcome));
        }
        let never_null = is_never_null(expr);
        Some(match outcome {
            Outcome::Null if never_null => boolean(false),
            Outcome::Null => Expr::is_null(self.copy(expr)?),
            _ if !never_null && null_result == NullResult::Distinct => {
                Expr::is_not_distinct_from(self.copy(expr)?, boolean(outcome == Outcome::True))
            },
            Outcome::True => self.copy(expr)?,
            Outcome::False => not(self.copy(expr)?),
        })
    }

    /// [`Self::holds`] for `CASE branches ELSE else_expr END`: the first
    /// branch whose condition is true has `outcome`, or none is true and
    /// `else_expr` has it.
    fn case_holds(
        &mut self,
        branches: &[CaseWhen],
        else_expr: &Expr,
        outcome: Outcome,
        null_result: NullResult,
    ) -> Option<Expr> {
        let mut predicate = self.holds(else_expr, outcome, null_result)?;
        // Conditions that compare one base with distinct constants exclude
        // each other, so only `ELSE` has to rule the branches out.
        let exclusive = exclusive_constants(branches);
        if let Some((base, constants)) = &exclusive
            && !is_boolean(&predicate, false)
        {
            self.spend(2 * node_count(base) + constants.len() + 3)?;
            let no_match = or(Expr::is_null((*base).clone()), Expr::not_in_list((*base).clone(), constants.clone()));
            predicate = and(no_match, predicate);
        }
        for branch in branches.iter().rev() {
            let value = self.holds(&branch.then, outcome, null_result)?;
            // `w OR rest` needs no `NOT w` before `rest`.
            if exclusive.is_none() && !is_boolean(&value, true) && !is_boolean(&predicate, false) {
                predicate = and(not(self.holds(&branch.when, Outcome::True, NullResult::Distinct)?), predicate);
            }
            if !is_boolean(&value, false) {
                let selected = self.holds(&branch.when, Outcome::True, null_result)?;
                predicate = or(and(selected, value), predicate);
            }
        }
        Some(predicate)
    }
}

/// `expr` with `case`, a `CASE` inside it, replaced by `value` wherever it
/// occurs: a `power` lowers to a product that repeats its base. An operator
/// that is NULL for a NULL operand is folded, because the AST has no NULL
/// literal.
fn with_operand(expr: &Expr, case: &Expr, value: &Expr) -> Expr {
    if matches!(expr, Expr::Case { .. }) && expr == case {
        return value.clone();
    }
    let operand = |operand: &Expr| with_operand(operand, case, value);
    let unary = |inner: &Expr, build: fn(Expr) -> Expr| {
        let inner = operand(inner);
        if is_null_literal(&inner) { null() } else { build(inner) }
    };
    match expr {
        Expr::Not(inner) => unary(inner, not),
        Expr::IsNull(inner) => is_null(operand(inner)),
        Expr::IsNotNull(inner) => not(is_null(operand(inner))),
        Expr::Cast { expr: inner, target_type } => {
            let inner = operand(inner);
            if is_null_literal(&inner) { null() } else { Expr::cast(inner, target_type.clone()) }
        },
        Expr::InList { expr: inner, list, negated } => {
            let inner = operand(inner);
            if is_null_literal(&inner) {
                null()
            } else {
                Expr::InList { expr: Box::new(inner), list: list.clone(), negated: *negated }
            }
        },
        Expr::IsNotDistinctFrom { left, right } => is_not_distinct_from(operand(left), operand(right)),
        Expr::IsDistinctFrom { left, right } => not(is_not_distinct_from(operand(left), operand(right))),
        Expr::Binary { left, op: BinaryOp::And, right, .. } => match (operand(left), operand(right)) {
            (value, other) | (other, value) if is_null_literal(&value) => null_unless(not(other), false),
            (left, right) => and(left, right),
        },
        Expr::Binary { left, op: BinaryOp::Or, right, .. } => match (operand(left), operand(right)) {
            (value, other) | (other, value) if is_null_literal(&value) => null_unless(other, true),
            (left, right) => or(left, right),
        },
        Expr::Binary { left, op, right, output_type } => {
            let (left, right) = (operand(left), operand(right));
            if is_null_literal(&left) || is_null_literal(&right) {
                null()
            } else {
                Expr::Binary { left: Box::new(left), op: *op, right: Box::new(right), output_type: output_type.clone() }
            }
        },
        _ => expr.clone(),
    }
}

/// `value` where `condition` is true and NULL elsewhere.
fn null_unless(condition: Expr, value: bool) -> Expr {
    if is_null_literal(&condition) {
        return null();
    }
    Expr::case(vec![CaseWhen::new(condition, boolean(value))], null())
}

fn is_not_distinct_from(left: Expr, right: Expr) -> Expr {
    match (is_null_literal(&left), is_null_literal(&right)) {
        (true, _) => is_null(right),
        (_, true) => is_null(left),
        _ => Expr::is_not_distinct_from(left, right),
    }
}

/// The first `CASE` in `expr` that no other `CASE` contains, below operators
/// [`with_operand`] rebuilds.
fn outermost_case(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Case { .. } => Some(expr),
        Expr::Not(_)
        | Expr::IsNull(_)
        | Expr::IsNotNull(_)
        | Expr::Cast { .. }
        | Expr::InList { .. }
        | Expr::Binary { .. }
        | Expr::IsDistinctFrom { .. }
        | Expr::IsNotDistinctFrom { .. } => expr.children().find_map(outermost_case),
        _ => None,
    }
}

/// The base and constants of `branches` when every condition is
/// `base = constant` and no value equals two of the constants. Floating-point
/// constants do not qualify: `0.0` and `-0.0` are different constants that SQL
/// compares as equal.
fn exclusive_constants(branches: &[CaseWhen]) -> Option<(&Expr, Vec<Expr>)> {
    let mut base = None;
    let mut constants = Vec::<Expr>::with_capacity(branches.len());
    for branch in branches {
        let Expr::Binary { left, op: BinaryOp::Eq, right, .. } = &branch.when else {
            return None;
        };
        let Expr::Literal(value) = right.as_ref() else {
            return None;
        };
        let distinct = !matches!(value, LiteralValue::Null(_))
            && !value.data_type().is_floating()
            && !constants.contains(right)
            && !contains_case(left);
        if !distinct || base.is_some_and(|base: &Expr| *base != **left) {
            return None;
        }
        base = Some(left.as_ref());
        constants.push(right.as_ref().clone());
    }
    Some((base?, constants))
}

fn contains_case(expr: &Expr) -> bool {
    expr.any(|expr| matches!(expr, Expr::Case { .. }))
}

fn contains_case_or_null(expr: &Expr) -> bool {
    expr.any(|expr| matches!(expr, Expr::Case { .. }) || is_null_literal(expr))
}

fn node_count(expr: &Expr) -> usize {
    let mut nodes = 0;
    expr.any(|_| {
        nodes += 1;
        false
    });
    nodes
}

/// Whether `expr` is NULL on no pair, whatever its columns hold.
fn is_never_null(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(value) => !matches!(value, LiteralValue::Null(_)),
        Expr::IsNull(_) | Expr::IsNotNull(_) | Expr::IsDistinctFrom { .. } | Expr::IsNotDistinctFrom { .. } => true,
        Expr::Not(inner) => is_never_null(inner),
        Expr::Binary { left, op: BinaryOp::And | BinaryOp::Or, right, .. } => {
            is_never_null(left) && is_never_null(right)
        },
        _ => false,
    }
}

fn is_null_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(LiteralValue::Null(_)))
}

fn is_boolean(expr: &Expr, value: bool) -> bool {
    matches!(expr, Expr::Literal(LiteralValue::Boolean(actual)) if *actual == value)
}

fn boolean(value: bool) -> Expr {
    Expr::literal(LiteralValue::Boolean(value))
}

/// The NULL that [`with_operand`] folds. It never reaches the rewritten
/// predicate, so its type is not used.
fn null() -> Expr {
    Expr::literal(LiteralValue::Null(DataType::Null))
}

fn is_null(expr: Expr) -> Expr {
    if is_null_literal(&expr) { boolean(true) } else { Expr::is_null(expr) }
}

fn not(expr: Expr) -> Expr {
    match expr {
        Expr::Literal(LiteralValue::Boolean(value)) => boolean(!value),
        Expr::Not(inner) => *inner,
        Expr::IsNull(inner) => Expr::IsNotNull(inner),
        Expr::IsNotNull(inner) => Expr::IsNull(inner),
        Expr::IsDistinctFrom { left, right } => Expr::IsNotDistinctFrom { left, right },
        Expr::IsNotDistinctFrom { left, right } => Expr::IsDistinctFrom { left, right },
        expr => !expr,
    }
}

fn and(left: Expr, right: Expr) -> Expr {
    if is_boolean(&left, false) || is_boolean(&right, true) {
        left
    } else if is_boolean(&right, false) || is_boolean(&left, true) {
        right
    } else {
        Expr::binary(left, BinaryOp::And, right)
    }
}

fn or(left: Expr, right: Expr) -> Expr {
    if is_boolean(&left, true) || is_boolean(&right, false) {
        left
    } else if is_boolean(&right, true) || is_boolean(&left, false) {
        right
    } else {
        Expr::binary(left, BinaryOp::Or, right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Columns `0` and `1` are Boolean, `2` and `3` are integers.
    const COLUMNS: [&[Option<i64>]; 4] =
        [&[None, Some(0), Some(1)], &[None, Some(0), Some(1)], &[None, Some(0), Some(2)], &[None, Some(1), Some(2)]];

    fn column(index: usize) -> Expr {
        Expr::input_column(index % 2, index.to_string(), index.to_string())
    }

    fn integer(value: i64) -> Expr {
        Expr::literal(LiteralValue::Int64(value))
    }

    /// The SQL value of `expr`, with Booleans as 0 and 1.
    fn evaluate(expr: &Expr, row: &[Option<i64>; 4]) -> Option<i64> {
        let value = |expr: &Expr| evaluate(expr, row);
        match expr {
            Expr::Column(column) => row[column.name().parse::<usize>().unwrap()],
            Expr::Literal(LiteralValue::Null(_)) => None,
            Expr::Literal(LiteralValue::Boolean(value)) => Some(i64::from(*value)),
            Expr::Literal(LiteralValue::Int64(value)) => Some(*value),
            Expr::Not(inner) => value(inner).map(|value| 1 - value),
            Expr::IsNull(inner) => Some(i64::from(value(inner).is_none())),
            Expr::IsNotNull(inner) => Some(i64::from(value(inner).is_some())),
            Expr::IsDistinctFrom { left, right } => Some(i64::from(value(left) != value(right))),
            Expr::IsNotDistinctFrom { left, right } => Some(i64::from(value(left) == value(right))),
            Expr::InList { expr, list, negated } => {
                let inner = value(expr)?;
                Some(i64::from(list.iter().any(|item| value(item) == Some(inner)) != *negated))
            },
            Expr::Case { branches, else_expr } => {
                let selected = branches.iter().find(|branch| value(&branch.when) == Some(1));
                value(selected.map_or(else_expr.as_ref(), |branch| &branch.then))
            },
            Expr::Binary { left, op, right, .. } => match (op, value(left), value(right)) {
                (BinaryOp::And, Some(0), _) | (BinaryOp::And, _, Some(0)) => Some(0),
                (BinaryOp::Or, Some(1), _) | (BinaryOp::Or, _, Some(1)) => Some(1),
                (_, left, right) => {
                    let (left, right) = (left?, right?);
                    Some(match op {
                        BinaryOp::And => left & right,
                        BinaryOp::Or => left | right,
                        BinaryOp::Eq => i64::from(left == right),
                        BinaryOp::Lt => i64::from(left < right),
                        BinaryOp::Subtract => left - right,
                        op => panic!("the generator does not build {op:?}"),
                    })
                },
            },
            expr => panic!("the generator does not build {expr}"),
        }
    }

    /// Deterministic source of expressions over [`COLUMNS`].
    struct Generator(u64);

    impl Generator {
        fn pick(&mut self, choices: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % choices
        }

        fn case(&mut self, depth: u32, result: fn(&mut Self, u32) -> Expr) -> Expr {
            let null = |this: &mut Self| if this.pick(4) == 0 { null() } else { result(this, depth - 1) };
            let constants = self.pick(3) == 0;
            let branches = (0..=self.pick(3))
                .map(|label| {
                    let when = if constants {
                        Expr::binary(column(2), BinaryOp::Eq, integer(label as i64))
                    } else {
                        self.boolean(depth - 1)
                    };
                    CaseWhen::new(when, null(self))
                })
                .collect();
            Expr::case(branches, null(self))
        }

        fn boolean(&mut self, depth: u32) -> Expr {
            if depth == 0 {
                return match self.pick(5) {
                    0 => Expr::binary(column(2), BinaryOp::Lt, column(3)),
                    1 => boolean(self.pick(2) == 0),
                    4 => null(),
                    index => column(index as usize - 2),
                };
            }
            let depth = depth - 1;
            match self.pick(9) {
                0 => Expr::binary(self.boolean(depth), BinaryOp::And, self.boolean(depth)),
                1 => Expr::binary(self.boolean(depth), BinaryOp::Or, self.boolean(depth)),
                2 => !self.boolean(depth),
                3 => Expr::is_null(self.boolean(depth)),
                4 => Expr::is_not_null(self.integer(depth)),
                5 => Expr::binary(self.integer(depth), BinaryOp::Lt, self.integer(depth)),
                6 => Expr::is_distinct_from(self.integer(depth), self.integer(depth)),
                7 => Expr::not_in_list(self.integer(depth), vec![integer(0), integer(2)]),
                _ => self.case(depth + 1, Self::boolean),
            }
        }

        fn integer(&mut self, depth: u32) -> Expr {
            match self.pick(if depth == 0 { 3 } else { 6 }) {
                0 => integer(1),
                index @ (1 | 2) => column(index as usize + 1),
                3 => Expr::binary(self.integer(depth - 1), BinaryOp::Subtract, self.integer(depth - 1)),
                _ => self.case(depth, Self::integer),
            }
        }
    }

    #[test]
    fn rewritten_condition_is_true_on_the_same_rows() {
        let mut rows = Vec::new();
        for (a, b) in COLUMNS[0].iter().flat_map(|a| COLUMNS[1].iter().map(move |b| (*a, *b))) {
            for (c, d) in COLUMNS[2].iter().flat_map(|c| COLUMNS[3].iter().map(move |d| (*c, *d))) {
                rows.push([a, b, c, d]);
            }
        }
        let mut generator = Generator(7);
        let mut rewritten = 0;
        while rewritten < 5_000 {
            let condition = generator.boolean(4);
            if !contains_case_or_null(&condition) {
                continue;
            }
            let Some(predicate) = rewrite_case(condition.clone()) else {
                continue;
            };
            rewritten += 1;
            assert!(
                !predicate.any(|expr| matches!(expr, Expr::Case { .. }) || is_null_literal(expr)),
                "{condition}\n{predicate}"
            );
            for row in &rows {
                assert_eq!(
                    evaluate(&predicate, row) == Some(1),
                    evaluate(&condition, row) == Some(1),
                    "{condition}\n{predicate}\n{row:?}"
                );
            }
        }
    }

    #[test]
    fn rewrite_stops_at_its_size_limit() {
        let case = |branches: i64| {
            let branch = |index| {
                let when =
                    Expr::binary(Expr::binary(column(2), BinaryOp::Subtract, column(3)), BinaryOp::Lt, integer(index));
                CaseWhen::new(when, Expr::binary(column(3), BinaryOp::Subtract, integer(index)))
            };
            Expr::case((0..branches).map(branch).collect(), null())
        };
        let compare = |left, right| Expr::binary(left, BinaryOp::Lt, right);
        assert!(rewrite_case(compare(case(8), column(2))).is_some());
        assert!(rewrite_case(compare(case(8), case(2))).is_some());
        // 40 * 40 comparisons, each behind both conditions.
        assert!(rewrite_case(compare(case(40), case(40))).is_none());
        assert!(rewrite_case(compare(case(100_000), column(2))).is_none());
    }
}
