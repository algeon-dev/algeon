#include "cudf_rust/binary.h"

#include "execution_context_internal.hpp"
#include "scalar_handle.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <thrust/count.h>
#include <thrust/transform.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>

namespace {
// `odd * 2^exponent`, with an odd integer below 2^53.
struct odd_binary {
  double odd;
  int32_t exponent;
};

// Splits the magnitude of a finite nonzero value.
__device__ odd_binary split_magnitude(double value)
{
  constexpr int32_t fraction_bits = 52;
  auto const bits                 = cuda::std::bit_cast<uint64_t>(value);
  auto const biased               = static_cast<int32_t>((bits >> fraction_bits) & 0x7ff);
  uint64_t significand            = bits & ((uint64_t{1} << fraction_bits) - 1);
  if (biased != 0) { significand |= uint64_t{1} << fraction_bits; }
  auto const zeros = cuda::std::countr_zero(significand);
  // A subnormal has the exponent of the smallest normal and no implicit bit.
  auto const exponent = (biased != 0 ? biased : 1) - 1023 - fraction_bits;
  return {static_cast<double>(significand >> zeros), exponent + zeros};
}

// What the functions below return where the result is more than one operation away from exact
// operands. No result they form is NaN.
constexpr double no_result = cuda::std::numeric_limits<double>::quiet_NaN();

// `2^(exponent * power)`, exact or as one square root. `exponent` is not zero.
__device__ double power_of_two(int32_t exponent, double power)
{
  auto const doubled = 2.0 * exponent * power;
  // The smallest normal result and the largest finite one. A square root is never subnormal.
  if (doubled != std::rint(doubled) || std::fma(2.0 * exponent, power, -doubled) != 0.0 ||
      !(doubled >= -2148.0 && doubled <= 2047.0)) {
    return no_result;
  }
  auto const halves = static_cast<int32_t>(doubled);
  if (halves % 2 == 0) { return std::ldexp(1.0, halves / 2); }
  return halves >= -2044 ? std::ldexp(std::sqrt(2.0), (halves - 1) / 2) : no_result;
}

// `value^count` for an odd integer `value`, or zero from 2^53 on.
//
// A product of odd integers is odd. Below 2^53 it is exact, and a larger one has too many bits.
__device__ double exact_product(double value, uint32_t count)
{
  constexpr double limit = 0x1p53;
  auto product           = 1.0;
  while (count > 0) {
    if (count % 2 == 1) {
      product *= value;
      if (product >= limit) { return 0.0; }
    }
    count /= 2;
    if (count > 0) {
      value *= value;
      if (value >= limit) { return 0.0; }
    }
  }
  return product;
}

// `(odd * 2^exponent)^power` for `odd >= 3` and `power != 0`, where one IEEE operation gives it from
// exact operands.
//
// Write `|power|` as `k / 2^j` in lowest terms. Where the base has an exact `2^j`-th root, the
// result is a product of two powers of that root, or 1 divided by one. Where only the last of the
// `j` square roots is not exact, it is the square root of a power. The operands are odd integers
// below 2^53 times a power of two, which gives `j <= 6` and `k <= 66`. The power of two stays apart
// until the last operation, so no earlier step overflows or underflows.
__device__ double one_operation_power(odd_binary base, double power)
{
  constexpr int32_t max_root_steps = 6;
  constexpr int32_t max_factors    = 66;

  auto const scaled = std::fabs(power) * (1 << max_root_steps);
  if (!(scaled <= max_factors << max_root_steps) || scaled != std::rint(scaled)) {
    return no_result;
  }
  auto factors    = static_cast<uint32_t>(scaled);
  auto root_steps = max_root_steps;
  for (; root_steps > 0 && factors % 2 == 0; --root_steps) { factors /= 2; }
  if (factors > max_factors) { return no_result; }

  auto root = base;
  for (; root_steps > 0; --root_steps) {
    auto const next = std::sqrt(root.odd);
    // The residual of an integer below 2^53 cannot underflow, so zero proves an exact root.
    if (root.exponent % 2 != 0 || std::fma(next, next, -root.odd) != 0.0) { break; }
    root = {next, root.exponent / 2};
  }
  auto const exponent = root.exponent * static_cast<int32_t>(factors);
  if (root_steps > 0) {
    auto const square = exact_product(root.odd, factors);
    // Below 2^-2044 the result can be subnormal, and the last shift would round it again.
    if (root_steps > 1 || power < 0.0 || square == 0.0 || exponent < -2044) { return no_result; }
    auto const odd_exponent = exponent & 1;
    return std::ldexp(std::sqrt(std::ldexp(square, odd_exponent)), (exponent - odd_exponent) / 2);
  }

  auto const left  = exact_product(root.odd, factors / 2);
  auto const right = exact_product(root.odd, factors - factors / 2);
  if (right == 0.0) { return no_result; }
  // Each operand takes half of the power of two. An operand that overflows or loses bits then has a
  // result far outside the range of a double, which the operation still gives as infinity or zero.
  auto const half = exponent / 2;
  if (power > 0.0) { return std::ldexp(left, half) * std::ldexp(right, exponent - half); }
  auto const divisor = exact_product(root.odd, factors);
  if (divisor == 0.0) { return no_result; }
  return std::ldexp(1.0, -half) / std::ldexp(divisor, exponent - half);
}

// The CUDA `pow` is within 2 units in the last place, which misses results that a double holds:
// 2^11 is 2047.9999999999998. A result that one IEEE operation gives from exact operands is
// correctly rounded, and exact where a double holds it. `pow` gives every other result.
__device__ double power(double base, double exponent)
{
  // `pow` is exact where an operand is zero, infinite or NaN, and for bases of 1 and -1.
  if (base != 0.0 && std::isfinite(base) && exponent != 0.0 && std::isfinite(exponent) &&
      (base > 0.0 || exponent == std::rint(exponent))) {
    auto const parts = split_magnitude(base);
    auto magnitude   = no_result;
    if (parts.odd != 1.0) {
      magnitude = one_operation_power(parts, exponent);
    } else if (parts.exponent != 0) {
      magnitude = power_of_two(parts.exponent, exponent);
    }
    if (!std::isnan(magnitude)) {
      return base < 0.0 && std::fmod(exponent, 2.0) != 0.0 ? -magnitude : magnitude;
    }
  }
  return std::pow(base, exponent);
}

struct exponent_column {
  cudf::column_device_view values;

  bool may_be_negative() const { return true; }
  __device__ bool is_null(cudf::size_type row) const { return values.is_null(row); }
  __device__ double operator()(cudf::size_type row) const { return values.element<double>(row); }
};

struct exponent_value {
  double value;

  bool may_be_negative() const { return value < 0.0; }
  __device__ bool is_null(cudf::size_type) const { return false; }
  __device__ double operator()(cudf::size_type) const { return value; }
};

template <typename Exponent>
struct zero_to_negative_power {
  cudf::column_device_view bases;
  Exponent exponents;

  __device__ bool operator()(cudf::size_type row) const
  {
    return !bases.is_null(row) && !exponents.is_null(row) && bases.element<double>(row) == 0.0 &&
           exponents(row) < 0.0;
  }
};

template <typename Exponent>
struct row_power {
  cudf::column_device_view bases;
  Exponent exponents;

  __device__ double operator()(cudf::size_type row) const
  {
    if (bases.is_null(row) || exponents.is_null(row)) { return 0.0; }
    return power(bases.element<double>(row), exponents(row));
  }
};

// A row is null where a column of `operands` is null. Returns null when a valid row raises zero to
// a negative power.
template <typename Exponent>
std::unique_ptr<cudf::column> checked_power(cudf::column_view const& bases,
                                            Exponent exponents,
                                            cudf::table_view const& operands,
                                            cudf_exec_context const& exec)
{
  auto const device_bases = cudf::column_device_view::create(bases, exec.stream, exec_mrs(exec));
  auto const policy       = rmm::exec_policy(exec.stream, *exec.mr);
  auto const rows         = cuda::counting_iterator<cudf::size_type>{0};
  if (exponents.may_be_negative() &&
      thrust::count_if(policy,
                       rows,
                       rows + bases.size(),
                       zero_to_negative_power<Exponent>{*device_bases, exponents}) != 0) {
    return nullptr;
  }
  auto [null_mask, null_count] = cudf::bitmask_and(operands, exec.stream, exec_mrs(exec));
  auto result                  = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT64},
                                          bases.size(),
                                          std::move(null_mask),
                                          null_count,
                                          exec.stream,
                                          exec_mrs(exec));
  thrust::transform(policy,
                    rows,
                    rows + bases.size(),
                    result->mutable_view().begin<double>(),
                    row_power<Exponent>{*device_bases, exponents});
  return result;
}

cudf_status_t finish(std::unique_ptr<cudf::column> result,
                     int32_t* out_zero_to_negative,
                     cudf_column_handle* out,
                     cudf_exec_context const& exec)
{
  if (result == nullptr) {
    *out_zero_to_negative = 1;
  } else {
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(exec));
  }
  return CUDF_SUCCESS;
}
}  // namespace

extern "C" cudf_status_t cudf_float64_power_vv_ex(cudf_column_view_handle base,
                                                  cudf_column_view_handle exponent,
                                                  int32_t* out_zero_to_negative,
                                                  cudf_column_handle* out,
                                                  cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(out_zero_to_negative, "out_zero_to_negative is null");
  *out_zero_to_negative = 0;
  CUDF_RUST_NULL_CHECK(base, "base is null");
  CUDF_RUST_NULL_CHECK(exponent, "exponent is null");
  CUDF_RUST_TRY
  {
    auto exec         = std::unique_ptr<cudf_exec_context>{};
    auto const status = cudf_resolve_required_exec_options(options, &exec);
    if (status != CUDF_SUCCESS) { return status; }

    auto const& bases     = *reinterpret_cast<cudf::column_view*>(base);
    auto const& exponents = *reinterpret_cast<cudf::column_view*>(exponent);
    if (bases.type().id() != cudf::type_id::FLOAT64 ||
        exponents.type().id() != cudf::type_id::FLOAT64) {
      set_error("power operands must be FLOAT64");
      return CUDF_ERROR_TYPE;
    }
    if (bases.size() != exponents.size()) {
      set_error("power operands must have the same number of rows");
      return CUDF_ERROR_INVALID_ARGUMENT;
    }
    auto const device_exponents =
      cudf::column_device_view::create(exponents, exec->stream, exec_mrs(*exec));
    return finish(
      checked_power(
        bases, exponent_column{*device_exponents}, cudf::table_view{{bases, exponents}}, *exec),
      out_zero_to_negative,
      out,
      *exec);
  }
  CUDF_RUST_CATCH
}

extern "C" cudf_status_t cudf_float64_power_vs_ex(cudf_column_view_handle base,
                                                  cudf_scalar_handle exponent,
                                                  int32_t* out_zero_to_negative,
                                                  cudf_column_handle* out,
                                                  cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(out_zero_to_negative, "out_zero_to_negative is null");
  *out_zero_to_negative = 0;
  CUDF_RUST_NULL_CHECK(base, "base is null");
  CUDF_RUST_NULL_CHECK(exponent, "exponent is null");
  CUDF_RUST_TRY
  {
    auto exec         = std::unique_ptr<cudf_exec_context>{};
    auto const status = cudf_resolve_required_exec_options(options, &exec);
    if (status != CUDF_SUCCESS) { return status; }

    auto const& bases  = *reinterpret_cast<cudf::column_view*>(base);
    auto const& scalar = cudf_scalar_from_handle_const(exponent);
    if (bases.type().id() != cudf::type_id::FLOAT64 ||
        scalar.type().id() != cudf::type_id::FLOAT64) {
      set_error("power operands must be FLOAT64");
      return CUDF_ERROR_TYPE;
    }
    if (!scalar.is_valid(exec->stream)) {
      auto nulls = cudf::make_numeric_column(
        bases.type(), bases.size(), cudf::mask_state::ALL_NULL, exec->stream, exec_mrs(*exec));
      return finish(std::move(nulls), out_zero_to_negative, out, *exec);
    }
    auto const value = static_cast<cudf::numeric_scalar<double> const&>(scalar).value(exec->stream);
    return finish(checked_power(bases, exponent_value{value}, cudf::table_view{{bases}}, *exec),
                  out_zero_to_negative,
                  out,
                  *exec);
  }
  CUDF_RUST_CATCH
}
