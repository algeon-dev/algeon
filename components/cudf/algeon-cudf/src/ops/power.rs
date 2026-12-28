//! SQL `POWER` over `Float64` columns.
//!
//! libcudf raises to a power with the CUDA device `pow`. NVIDIA states a
//! maximum error of 2 units in the last place for it (CUDA Programming Guide,
//! "Power Functions" in the floating-point appendix), so `pow(2.0, 11.0)` is
//! 2047.9999999999998. A cast to an integer, `FLOOR`, an equality or a group key turns
//! that last bit into another row.
//!
//! A power with an integral or half-integral exponent is therefore also formed
//! as a product. Write the exponent as `h / 2` for an integer `h`, and let the
//! exact result `x^(h/2)` be a nonzero `Float64`. Then every factor and every
//! partial product below is a `Float64` too, so each IEEE operation is exact:
//!
//! - `h` even, `n = h / 2 > 0`: `x = m * 2^e` with `m` odd, and `x^n` has the odd
//!   part `m^n` and the exponent `e * n`. For `0 < k < n`, `m^k` has no more
//!   bits, `e * k` lies between 0 and `e * n`, and `|x^k|` lies between 1 and
//!   `|x^n|`.
//! - `h` even and negative: `m^-|n|` is a `Float64` only for `m = 1`. Then `1 / x`
//!   is a power of two between 1 and the result, and the first case applies to it.
//! - `h` odd: `x^h` is a square of a binary fraction, so `m` is a square and `e`
//!   is even. `sqrt` is correctly rounded and returns the exact root `t`, and
//!   every partial product is a power `t^k` with `0 < k <= |h|`.
//!
//! Where the exact result is no `Float64`, the rounding errors of the product
//! grow with `|h|`. The product replaces `pow` only where the two are as close
//! as the error of `pow` allows ([`PowerKernels::prefer_product`]).

use std::sync::Arc;

use super::{
    binary::{self, BinaryOperator},
    copying,
    reduction::{self, ReduceAgg},
    unary::{self, UnaryOperator},
};
use crate::{
    core::{
        column::{Column, ColumnView, copy_view_in},
        error::{Error, ErrorCode, FACT_LEFT_TYPE_ID, FACT_RIGHT_TYPE_ID, Result},
        scalar::{Scalar, ScalarValue},
        types::{DataType, TypeId},
    },
    frame::series::reduction::scalar_to_optional_value,
    runtime::execution_domain::ExecutionDomain,
};

/// The largest `|h|` for which `x^(h/2)` can be a nonzero `Float64` when `x` is not
/// 1 or -1, for which `pow` is exact. An odd part `m >= 3` leaves `|h| <= 66`, because
/// `m^(h/2)` has at most 53 bits. For a power of two, the exponent of the result is
/// a nonzero multiple of `h / 2` and at least -1074.
const MAX_HALF_STEPS: f64 = 2.0 * 1074.0;

/// How far a product may be from `pow`, relative to `pow`, to replace it.
///
/// 2 units in the last place are at most `2 * f64::EPSILON` of the value. The
/// margin covers the rounding of the comparison. A product that is not exact is
/// then at most 4 units from `pow`, and 6 from the exact result.
const PRODUCT_TOLERANCE: f64 = 2.25 * f64::EPSILON;

/// The distance to stay below where the relative one is smaller: 3 times the
/// smallest positive `Float64`, which is the unit of every subnormal result.
const SUBNORMAL_PRODUCT_TOLERANCE: f64 = f64::from_bits(3);

/// Raises a `Float64` column to a `Float64` column with the row semantics of SQL
/// `POWER`.
///
/// `POWER` fails where both operands are valid, the base is zero and the
/// exponent is negative. [`BinaryOperator::Pow`] gives the IEEE infinity there,
/// so the check runs before it. For an integral or half-integral exponent, a
/// result that `Float64` represents is exact.
pub(crate) fn pow_checked_vv_impl(
    base: &ColumnView<'_>,
    exponent: &ColumnView<'_>,
    domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    require_float64_operands(base.data_type()?, exponent.data_type()?, operation)?;
    let kernels = PowerKernels { domain, exec_options, operation };
    if base.len()? == 0 {
        return kernels.columns(base, BinaryOperator::Pow, exponent);
    }
    let negative = kernels.compare(exponent, BinaryOperator::Less, 0.0)?;
    let negative = kernels.any(&negative)?.then_some(negative);
    if let Some(negative) = &negative {
        let zero = kernels.compare(base, BinaryOperator::Equal, 0.0)?;
        // Null where either operand is null, so a null row never fails.
        if kernels.any(&kernels.and(&zero, negative)?)? {
            return Err(zero_to_negative_power(operation));
        }
    }
    kernels.column_power(base, exponent, negative.as_ref())
}

/// [`pow_checked_vv_impl`] with one exponent for every row.
pub(crate) fn pow_checked_vs_impl(
    base: &ColumnView<'_>,
    exponent: &Scalar,
    domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    require_float64_operands(base.data_type()?, exponent.data_type()?, operation)?;
    let kernels = PowerKernels { domain, exec_options, operation };
    if !exponent.is_valid()? || base.len()? == 0 {
        return kernels.scalar_pow(base, exponent);
    }
    let value = exponent.value::<f64>()?;
    if value < 0.0 && kernels.any(&kernels.compare(base, BinaryOperator::Equal, 0.0)?)? {
        return Err(zero_to_negative_power(operation));
    }
    let half_steps = (value * 2.0).abs();
    if value == 0.0 || half_steps.fract() != 0.0 || half_steps > MAX_HALF_STEPS {
        return kernels.scalar_pow(base, exponent);
    }
    let product = kernels.product(base, half_steps as u32, value < 0.0)?;
    // These products are within 2 units in the last place of the exact result,
    // and give `pow`'s zeros, infinities and `NaN`.
    if value.fract() == 0.0 && (-2.0..=4.0).contains(&value) {
        return Ok(product);
    }
    kernels.prefer_product(&product, None, &kernels.scalar_pow(base, exponent)?)
}

/// The libcudf calls of one `POWER`, over columns of one length.
struct PowerKernels<'a> {
    domain: &'a Arc<ExecutionDomain>,
    exec_options: &'a cudf_sys::cudf_exec_options_t,
    operation: &'static str,
}

impl PowerKernels<'_> {
    /// `base^(half_steps / 2)`, or its reciprocal where `negative`, by repeated
    /// squaring. `half_steps` is not zero.
    fn product(&self, base: &ColumnView<'_>, half_steps: u32, negative: bool) -> Result<Column> {
        // `pow` ignores the sign of a zero or infinite base under a
        // half-integral exponent, and is `NaN` for any other negative base.
        let half = half_steps % 2 == 1;
        let magnitude = if half { Some(self.unary(base, UnaryOperator::Abs)?) } else { None };
        let magnitude_view;
        let base = match &magnitude {
            Some(magnitude) => {
                magnitude_view = magnitude.view()?;
                &magnitude_view
            },
            None => base,
        };
        let mut product = None;
        if half {
            // The root comes first: `1 / x` overflows for the smallest bases,
            // whose inverse root does not.
            let root = self.unary(base, UnaryOperator::Sqrt)?;
            product = Some(if negative { self.reciprocal(&root.view()?)? } else { root });
        }
        // `None` stands for `base` itself.
        let mut factor = if negative && half_steps > 1 { Some(self.reciprocal(base)?) } else { None };
        let mut remaining = half_steps / 2;
        while remaining > 0 {
            let square = {
                let factor_view;
                let current = match &factor {
                    Some(factor) => {
                        factor_view = factor.view()?;
                        &factor_view
                    },
                    None => base,
                };
                if remaining % 2 == 1 {
                    product = Some(match &product {
                        Some(product) => self.columns(&product.view()?, BinaryOperator::Mul, current)?,
                        None => copy_view_in(current, self.domain, self.exec_options)?,
                    });
                }
                if remaining > 1 { Some(self.columns(current, BinaryOperator::Mul, current)?) } else { None }
            };
            factor = square;
            remaining /= 2;
        }
        Ok(product.expect("a power with a nonzero exponent has a factor"))
    }

    /// `base` to the `exponent` of its row. `negative` marks the rows with a
    /// negative exponent, and is `None` where there are none.
    fn column_power(
        &self,
        base: &ColumnView<'_>,
        exponent: &ColumnView<'_>,
        negative: Option<&Column>,
    ) -> Result<Column> {
        let (half_steps, formed) = self.half_steps(exponent)?;
        let largest = self.largest(&half_steps)?;
        if largest == 0 {
            return self.columns(base, BinaryOperator::Pow, exponent);
        }

        let invert_negative = |values: Column| match negative {
            Some(negative) => self.select(negative, &self.reciprocal(&values.view()?)?, &values),
            None => Ok(values),
        };
        let one = self.constant(1.0, base.len()?)?;
        let halves = self.has_step(&half_steps, 0)?;
        // As in `product`, a half-integral exponent reads the magnitude of the
        // base and takes the root before the reciprocal.
        let (mut product, factor) = if self.any(&halves)? {
            let magnitude = self.unary(base, UnaryOperator::Abs)?;
            let root = invert_negative(self.unary(&magnitude.view()?, UnaryOperator::Sqrt)?)?;
            (self.select(&halves, &root, &one)?, self.select_view(&halves, &magnitude.view()?, base)?)
        } else {
            (one, copy_view_in(base, self.domain, self.exec_options)?)
        };
        let mut factor = invert_negative(factor)?;
        let steps = u32::BITS - largest.leading_zeros();
        for step in 1..steps {
            if step > 1 {
                let square = self.columns(&factor.view()?, BinaryOperator::Mul, &factor.view()?)?;
                factor = square;
            }
            let multiplied = self.columns(&product.view()?, BinaryOperator::Mul, &factor.view()?)?;
            product = self.select(&self.has_step(&half_steps, step)?, &multiplied, &product)?;
        }
        self.prefer_product(&product, Some(&formed), &self.columns(base, BinaryOperator::Pow, exponent)?)
    }

    /// Twice the magnitude of each exponent, and the rows where that is a step
    /// count a product is formed for. The count is zero, which selects no
    /// factor, on every other row.
    fn half_steps(&self, exponent: &ColumnView<'_>) -> Result<(Column, Column)> {
        let magnitude = self.unary(exponent, UnaryOperator::Abs)?;
        let doubled = self.with_value(&magnitude.view()?, BinaryOperator::Mul, 2.0)?;
        let rounded = self.unary(&doubled.view()?, UnaryOperator::Rint)?;
        let whole = self.compare_columns(&rounded.view()?, BinaryOperator::Equal, &doubled.view()?)?;
        let bounded = self.compare(&doubled.view()?, BinaryOperator::LessEqual, MAX_HALF_STEPS)?;
        let formed = self.and(&whole, &bounded)?;
        let half_steps = self.select(&formed, &doubled, &self.constant(0.0, exponent.len()?)?)?;
        Ok((half_steps, formed))
    }

    /// `product` on the rows of `formed` where it is close to `power`, and
    /// `power` elsewhere.
    ///
    /// `pow` is within its error bound of an exact product, so an exact product
    /// is always taken. `power` stays where it is infinite or `NaN`, and where
    /// a product with many factors drifted, overflowed or lost its value to an
    /// early underflow.
    fn prefer_product(&self, product: &Column, formed: Option<&Column>, power: &Column) -> Result<Column> {
        let distance = {
            let difference = self.columns(&product.view()?, BinaryOperator::Sub, &power.view()?)?;
            self.unary(&difference.view()?, UnaryOperator::Abs)?
        };
        let allowed = {
            let magnitude = self.unary(&power.view()?, UnaryOperator::Abs)?;
            let relative = self.with_value(&magnitude.view()?, BinaryOperator::Mul, PRODUCT_TOLERANCE)?;
            self.with_value(&relative.view()?, BinaryOperator::NullMax, SUBNORMAL_PRODUCT_TOLERANCE)?
        };
        // Strict, so an infinite `power` allows no distance.
        let near = self.compare_columns(&distance.view()?, BinaryOperator::Less, &allowed.view()?)?;
        match formed {
            Some(formed) => self.select(&self.and(&near, formed)?, product, power),
            None => self.select(&near, product, power),
        }
    }

    /// Whether the binary form of each row's step count has the bit `step`.
    fn has_step(&self, half_steps: &Column, step: u32) -> Result<Column> {
        let bit = f64::from(1u32 << step);
        let low = self.with_value(&half_steps.view()?, BinaryOperator::Mod, 2.0 * bit)?;
        self.compare(&low.view()?, BinaryOperator::GreaterEqual, bit)
    }

    fn largest(&self, half_steps: &Column) -> Result<u32> {
        let largest = reduction::reduce_impl(
            &half_steps.view()?,
            &ReduceAgg::Max,
            &float64(),
            self.domain,
            self.exec_options,
            self.operation,
        )?;
        // At most `MAX_HALF_STEPS`, so the conversion is exact.
        Ok(scalar_to_optional_value::<f64>(largest)?.map_or(0, |largest| largest as u32))
    }

    fn any(&self, mask: &Column) -> Result<bool> {
        binary::any_valid_row_true(&mask.view()?, self.domain, self.exec_options, self.operation)
    }

    fn and(&self, lhs: &Column, rhs: &Column) -> Result<Column> {
        self.typed_columns(&lhs.view()?, BinaryOperator::LogicalAnd, &rhs.view()?, &bool8())
    }

    fn select(&self, mask: &Column, on_true: &Column, on_false: &Column) -> Result<Column> {
        self.select_view(mask, &on_true.view()?, &on_false.view()?)
    }

    fn select_view(&self, mask: &Column, on_true: &ColumnView<'_>, on_false: &ColumnView<'_>) -> Result<Column> {
        copying::copy_if_else_impl(on_true, on_false, &mask.view()?, self.domain, self.exec_options, self.operation)
    }

    fn reciprocal(&self, values: &ColumnView<'_>) -> Result<Column> {
        let one = self.constant(1.0, values.len()?)?;
        self.columns(&one.view()?, BinaryOperator::TrueDiv, values)
    }

    fn unary(&self, values: &ColumnView<'_>, op: UnaryOperator) -> Result<Column> {
        unary::unary_operation_impl(values, op, self.domain, self.exec_options, self.operation)
    }

    fn columns(&self, lhs: &ColumnView<'_>, op: BinaryOperator, rhs: &ColumnView<'_>) -> Result<Column> {
        self.typed_columns(lhs, op, rhs, &float64())
    }

    fn compare_columns(&self, lhs: &ColumnView<'_>, op: BinaryOperator, rhs: &ColumnView<'_>) -> Result<Column> {
        self.typed_columns(lhs, op, rhs, &bool8())
    }

    fn typed_columns(
        &self,
        lhs: &ColumnView<'_>,
        op: BinaryOperator,
        rhs: &ColumnView<'_>,
        output: &DataType,
    ) -> Result<Column> {
        binary::binary_operation_vv_impl(lhs, rhs, op, output, self.domain, self.exec_options, self.operation)
    }

    fn with_value(&self, lhs: &ColumnView<'_>, op: BinaryOperator, value: f64) -> Result<Column> {
        self.with_scalar(lhs, op, &self.scalar(value)?, &float64())
    }

    fn compare(&self, lhs: &ColumnView<'_>, op: BinaryOperator, value: f64) -> Result<Column> {
        self.with_scalar(lhs, op, &self.scalar(value)?, &bool8())
    }

    fn scalar_pow(&self, base: &ColumnView<'_>, exponent: &Scalar) -> Result<Column> {
        self.with_scalar(base, BinaryOperator::Pow, exponent, &float64())
    }

    fn with_scalar(&self, lhs: &ColumnView<'_>, op: BinaryOperator, rhs: &Scalar, output: &DataType) -> Result<Column> {
        binary::binary_operation_vs_impl(lhs, rhs, op, output, self.domain, self.exec_options, self.operation)
    }

    fn constant(&self, value: f64, rows: usize) -> Result<Column> {
        Column::from_scalar(&self.scalar(value)?, rows)
    }

    fn scalar(&self, value: f64) -> Result<Scalar> {
        Scalar::from_scalar_value_in_domain(&ScalarValue::Float64(value), self.domain)
    }
}

fn float64() -> DataType {
    DataType::new(TypeId::Float64)
}

fn bool8() -> DataType {
    DataType::new(TypeId::Bool8)
}

fn require_float64_operands(base: DataType, exponent: DataType, operation: &'static str) -> Result<()> {
    if base.id() == TypeId::Float64 && exponent.id() == TypeId::Float64 {
        return Ok(());
    }
    Err(Error::new_with(ErrorCode::TypeMismatch, operation, "checked power requires Float64 operands")
        .with_fact(FACT_LEFT_TYPE_ID, base.id())
        .with_fact(FACT_RIGHT_TYPE_ID, exponent.id())
        .with_detail("operator", BinaryOperator::Pow.name()))
}

fn zero_to_negative_power(operation: &'static str) -> Error {
    Error::new_with(
        ErrorCode::DivisionByZero,
        operation,
        "zero raised to a negative power in a row where both operands are valid",
    )
    .with_detail("reason", "zero_to_negative_power")
    .with_detail("operator", BinaryOperator::Pow.name())
}
