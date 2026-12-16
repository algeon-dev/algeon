#include "cudf_rust/binary.h"
#include "cudf_rust/unary.h"

#include "execution_context_internal.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <thrust/count.h>
#include <thrust/transform.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace {
using uint128 = __uint128_t;

// The largest power of ten an __int128_t holds is 10^38.
constexpr int32_t max_int128_digits = 38;

constexpr uint128 integer_power(uint128 base, int32_t exponent)
{
  uint128 power = 1;
  for (int32_t i = 0; i < exponent; ++i) { power *= base; }
  return power;
}

__device__ uint128 magnitude(__int128_t value)
{
  return value < 0 ? uint128{0} - static_cast<uint128>(value) : static_cast<uint128>(value);
}

__device__ int32_t leading_zeros(uint128 value)
{
  auto const high = static_cast<uint64_t>(value >> 64);
  return high != 0 ? cuda::std::countl_zero(high)
                   : 64 + cuda::std::countl_zero(static_cast<uint64_t>(value));
}

// `bits * 2^exponent`, with the lowest bit set when nonzero digits below it were dropped. `bits`
// holds at least 63 significant bits, so a later rounding to a float or a double sees on which side
// of a midpoint the exact value lies.
struct sticky_binary {
  uint64_t bits;
  int32_t exponent;
};

// `value / divisor` for nonzero operands.
__device__ sticky_binary divide_to_binary(uint128 value, uint128 divisor)
{
  auto const value_shift   = leading_zeros(value);
  auto const divisor_shift = leading_zeros(divisor);
  uint128 remainder        = value << value_shift;
  divisor <<= divisor_shift;

  uint64_t bits = remainder >= divisor ? 1 : 0;
  if (bits != 0) { remainder -= divisor; }
  for (int32_t i = 0; i < 63; ++i) {
    // The bit shifted out stands for 2^128, which exceeds the divisor.
    bool const carry = (remainder >> 127) != 0;
    remainder <<= 1;
    bits <<= 1;
    if (carry || remainder >= divisor) {
      remainder -= divisor;
      bits |= 1;
    }
  }
  return {remainder != 0 ? bits | 1 : bits, divisor_shift - value_shift - 63};
}

// `value * factor` for nonzero operands.
__device__ sticky_binary multiply_to_binary(uint128 value, uint128 factor)
{
  constexpr uint128 low_half = ~uint64_t{0};
  uint128 const low_low      = (value & low_half) * (factor & low_half);
  uint128 const low_high     = (value & low_half) * (factor >> 64);
  uint128 const high_low     = (value >> 64) * (factor & low_half);
  uint128 const middle       = (low_low >> 64) + (low_high & low_half) + (high_low & low_half);
  uint128 low                = (middle << 64) | (low_low & low_half);
  uint128 high = (value >> 64) * (factor >> 64) + (low_high >> 64) + (high_low >> 64) + (middle >> 64);

  int32_t exponent = 128;
  if (high == 0) {
    high     = low;
    low      = 0;
    exponent = 0;
  }
  auto const shift = leading_zeros(high);
  if (shift != 0) {
    high = (high << shift) | (low >> (128 - shift));
    low <<= shift;
  }
  auto const bits    = static_cast<uint64_t>(high >> 64);
  bool const dropped = static_cast<uint64_t>(high) != 0 || low != 0;
  return {dropped ? bits | 1 : bits, exponent - shift + 64};
}

template <typename Float>
__device__ Float round_once(sticky_binary value)
{
  if constexpr (std::is_same_v<Float, double>) {
    // A nonzero decimal is at least 10^-38, so the result is a normal double and scaling is exact.
    return std::ldexp(static_cast<double>(value.bits), value.exponent);
  } else {
    // 10^-38 is a subnormal float. Keeping 53 bits with the sticky bit makes the double exact, so
    // the narrowing below is the only rounding at any exponent.
    constexpr uint64_t dropped_mask = (uint64_t{1} << 11) - 1;
    uint64_t const kept = (value.bits >> 11) | ((value.bits & dropped_mask) != 0 ? 1 : 0);
    return static_cast<float>(std::ldexp(static_cast<double>(kept), value.exponent + 11));
  }
}

// Rounds `value / 10^digits` once, to nearest with ties to even.
template <typename Rep, typename Float>
struct decimal_to_floating {
  static constexpr int32_t max_exact_digits = std::is_same_v<Float, double> ? 22 : 10;
  static constexpr uint128 exact_integers   = uint128{1}
                                            << cuda::std::numeric_limits<Float>::digits;

  cudf::column_device_view input;
  bool divide;
  // Whether `Float` holds the power of ten exactly.
  bool exact_power;
  Float power;
  // 10^digits to divide by, or 5^-digits to multiply by before `binary_exponent` is added.
  uint128 factor;
  int32_t binary_exponent;

  decimal_to_floating(cudf::column_device_view input, int32_t digits)
    : input{input},
      divide{digits >= 0},
      exact_power{std::abs(digits) <= max_exact_digits},
      power{exact_power ? static_cast<Float>(integer_power(10, std::abs(digits))) : Float{0}},
      factor{integer_power(digits >= 0 ? 10 : 5, std::abs(digits))},
      binary_exponent{digits >= 0 ? 0 : -digits}
  {
  }

  __device__ Float operator()(cudf::size_type row) const
  {
    if (input.is_null(row)) { return Float{0}; }
    auto const value    = static_cast<__int128_t>(input.element<Rep>(row));
    auto const absolute = magnitude(value);
    if (absolute == 0) { return Float{0}; }
    Float result;
    if (exact_power && absolute < exact_integers) {
      // Both operands are exact, so the one IEEE operation is the one rounding.
      auto const integer = static_cast<Float>(static_cast<uint64_t>(absolute));
      result             = divide ? integer / power : integer * power;
    } else {
      auto binary = divide ? divide_to_binary(absolute, factor) : multiply_to_binary(absolute, factor);
      binary.exponent += binary_exponent;
      result = round_once<Float>(binary);
    }
    return value < 0 ? -result : result;
  }
};

__device__ __int128_t raw_decimal(cudf::column_device_view const& column, cudf::size_type row)
{
  switch (column.type().id()) {
    case cudf::type_id::DECIMAL32: return column.element<int32_t>(row);
    case cudf::type_id::DECIMAL64: return column.element<int64_t>(row);
    default: return column.element<__int128_t>(row);
  }
}

// `dividend * 10^digits / divisor`, truncated toward zero. The scaled dividend may exceed 128 bits;
// only the quotient has to fit `quotient_limit`.
struct scaled_decimal_division {
  struct result {
    __int128_t quotient;
    bool overflow;
  };

  cudf::column_device_view dividends;
  cudf::column_device_view divisors;
  int32_t digits;
  uint128 factor;
  uint128 quotient_limit;

  __device__ result operator()(cudf::size_type row) const
  {
    if (dividends.is_null(row) || divisors.is_null(row)) { return {0, false}; }
    constexpr auto operand_limit = static_cast<uint128>(cuda::std::numeric_limits<__int128_t>::max());
    auto const left              = raw_decimal(dividends, row);
    auto const right             = raw_decimal(divisors, row);
    auto const dividend          = magnitude(left);
    auto const divisor           = magnitude(right);
    if (divisor == 0) { return {0, true}; }

    uint128 quotient;
    if (dividend <= operand_limit / factor) {
      quotient = dividend * factor / divisor;
    } else {
      if (dividend > operand_limit || divisor > operand_limit) { return {0, true}; }
      quotient          = dividend / divisor;
      uint128 remainder = dividend % divisor;
      for (int32_t i = 0; i < digits; ++i) {
        // Both terms stay below the divisor, which is below 2^127, so a sum fits in 128 bits where
        // `remainder * 10` may not.
        uint128 carried = 0;
        uint128 digit   = 0;
        for (int32_t j = 0; j < 10; ++j) {
          carried += remainder;
          if (carried >= divisor) {
            carried -= divisor;
            ++digit;
          }
        }
        if (quotient > (quotient_limit - digit) / 10) { return {0, true}; }
        quotient  = quotient * 10 + digit;
        remainder = carried;
      }
    }
    if (quotient > quotient_limit) { return {0, true}; }
    auto const signed_quotient = static_cast<__int128_t>(quotient);
    return {(left < 0) != (right < 0) ? -signed_quotient : signed_quotient, false};
  }
};

struct division_overflows {
  scaled_decimal_division divide;

  __device__ bool operator()(cudf::size_type row) const { return divide(row).overflow; }
};

template <typename Rep>
struct division_quotient {
  scaled_decimal_division divide;

  __device__ Rep operator()(cudf::size_type row) const
  {
    return static_cast<Rep>(divide(row).quotient);
  }
};

template <typename Output, typename Transform>
void fill(cudf::mutable_column_view output, Transform transform, cudf_exec_context const& exec)
{
  auto const rows = cuda::counting_iterator<cudf::size_type>{0};
  thrust::transform(rmm::exec_policy(exec.stream, *exec.mr),
                    rows,
                    rows + output.size(),
                    output.begin<Output>(),
                    transform);
}

template <typename Rep>
std::unique_ptr<cudf::column> cast_decimal(cudf::column_view const& input,
                                           cudf::data_type output_type,
                                           cudf_exec_context const& exec)
{
  auto result = cudf::make_numeric_column(output_type,
                                          input.size(),
                                          cudf::copy_bitmask(input, exec.stream, exec_mrs(exec)),
                                          input.null_count(),
                                          exec.stream,
                                          exec_mrs(exec));
  auto const device_input = cudf::column_device_view::create(input, exec.stream, exec_mrs(exec));
  auto const digits       = -input.type().scale();
  if (output_type.id() == cudf::type_id::FLOAT64) {
    fill<double>(
      result->mutable_view(), decimal_to_floating<Rep, double>{*device_input, digits}, exec);
  } else {
    fill<float>(
      result->mutable_view(), decimal_to_floating<Rep, float>{*device_input, digits}, exec);
  }
  return result;
}

// Returns null when a valid row overflows.
template <typename Rep>
std::unique_ptr<cudf::column> divide_decimal(cudf::column_view const& lhs,
                                             cudf::column_view const& rhs,
                                             int32_t digits,
                                             cudf::data_type output_type,
                                             cudf_exec_context const& exec)
{
  auto const dividends = cudf::column_device_view::create(lhs, exec.stream, exec_mrs(exec));
  auto const divisors  = cudf::column_device_view::create(rhs, exec.stream, exec_mrs(exec));
  auto const division =
    scaled_decimal_division{*dividends,
                            *divisors,
                            digits,
                            integer_power(10, digits),
                            static_cast<uint128>(cuda::std::numeric_limits<Rep>::max())};
  auto const rows = cuda::counting_iterator<cudf::size_type>{0};
  if (thrust::count_if(rmm::exec_policy(exec.stream, *exec.mr),
                       rows,
                       rows + lhs.size(),
                       division_overflows{division}) != 0) {
    return nullptr;
  }
  auto [null_mask, null_count] =
    cudf::bitmask_and(cudf::table_view{{lhs, rhs}}, exec.stream, exec_mrs(exec));
  auto result = cudf::make_fixed_point_column(
    output_type, lhs.size(), std::move(null_mask), null_count, exec.stream, exec_mrs(exec));
  fill<Rep>(result->mutable_view(), division_quotient<Rep>{division}, exec);
  return result;
}
}  // namespace

extern "C" cudf_status_t cudf_decimal_to_floating_ex(cudf_column_view_handle input,
                                                     cudf_data_type_handle output_type,
                                                     cudf_column_handle* out,
                                                     cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_NULL_CHECK(output_type, "output_type is null");
  CUDF_RUST_TRY
  {
    auto exec         = std::unique_ptr<cudf_exec_context>{};
    auto const status = cudf_resolve_required_exec_options(options, &exec);
    if (status != CUDF_SUCCESS) { return status; }

    auto const& view = *reinterpret_cast<cudf::column_view*>(input);
    auto const type  = *reinterpret_cast<cudf::data_type*>(output_type);
    if (type.id() != cudf::type_id::FLOAT32 && type.id() != cudf::type_id::FLOAT64) {
      set_error("output_type must be FLOAT32 or FLOAT64");
      return CUDF_ERROR_TYPE;
    }
    if (std::abs(view.type().scale()) > max_int128_digits) {
      set_error("decimal scale is outside the range of DECIMAL128");
      return CUDF_ERROR_INVALID_ARGUMENT;
    }
    auto result = std::unique_ptr<cudf::column>{};
    switch (view.type().id()) {
      case cudf::type_id::DECIMAL32: result = cast_decimal<int32_t>(view, type, *exec); break;
      case cudf::type_id::DECIMAL64: result = cast_decimal<int64_t>(view, type, *exec); break;
      case cudf::type_id::DECIMAL128: result = cast_decimal<__int128_t>(view, type, *exec); break;
      default: set_error("input must be a decimal column"); return CUDF_ERROR_TYPE;
    }
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

extern "C" cudf_status_t cudf_decimal_scaled_divide_ex(cudf_column_view_handle lhs,
                                                       cudf_column_view_handle rhs,
                                                       int32_t digits,
                                                       cudf_data_type_handle output_type,
                                                       int32_t* out_overflow,
                                                       cudf_column_handle* out,
                                                       cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(out_overflow, "out_overflow is null");
  *out_overflow = 0;
  CUDF_RUST_NULL_CHECK(lhs, "lhs is null");
  CUDF_RUST_NULL_CHECK(rhs, "rhs is null");
  CUDF_RUST_NULL_CHECK(output_type, "output_type is null");
  CUDF_RUST_TRY
  {
    auto exec         = std::unique_ptr<cudf_exec_context>{};
    auto const status = cudf_resolve_required_exec_options(options, &exec);
    if (status != CUDF_SUCCESS) { return status; }

    auto const& dividends = *reinterpret_cast<cudf::column_view*>(lhs);
    auto const& divisors  = *reinterpret_cast<cudf::column_view*>(rhs);
    auto const type       = *reinterpret_cast<cudf::data_type*>(output_type);
    if (!cudf::is_fixed_point(dividends.type()) || !cudf::is_fixed_point(divisors.type())) {
      set_error("operands must be decimal columns");
      return CUDF_ERROR_TYPE;
    }
    if (dividends.size() != divisors.size()) {
      set_error("decimal operands must have the same number of rows");
      return CUDF_ERROR_INVALID_ARGUMENT;
    }
    if (digits < 0 || digits > max_int128_digits) {
      set_error("digits must be between 0 and 38");
      return CUDF_ERROR_INVALID_ARGUMENT;
    }
    auto result = std::unique_ptr<cudf::column>{};
    switch (type.id()) {
      case cudf::type_id::DECIMAL32:
        result = divide_decimal<int32_t>(dividends, divisors, digits, type, *exec);
        break;
      case cudf::type_id::DECIMAL64:
        result = divide_decimal<int64_t>(dividends, divisors, digits, type, *exec);
        break;
      case cudf::type_id::DECIMAL128:
        result = divide_decimal<__int128_t>(dividends, divisors, digits, type, *exec);
        break;
      default: set_error("output_type must be a decimal type"); return CUDF_ERROR_TYPE;
    }
    if (result == nullptr) {
      *out_overflow = 1;
      return CUDF_SUCCESS;
    }
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
