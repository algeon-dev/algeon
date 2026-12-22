#include "cudf_rust/strings.h"
#include "execution_context_internal.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/limits>
#include <thrust/find.h>
#include <thrust/transform.h>

#include <cstdint>
#include <memory>
#include <utility>

// Text and temporal values convert here with the grammar and the output format of Arrow's string
// casts, which DataFusion uses. libcudf converts through one fixed format string per call and does
// not say which rows failed.

namespace {
constexpr int64_t seconds_per_day        = 86'400;
constexpr int64_t nanoseconds_per_second = 1'000'000'000;
constexpr int64_t days_per_era           = 146'097;

struct civil_date {
  int64_t year;
  int32_t month;
  int32_t day;
};

__device__ constexpr int64_t floor_divide(int64_t value, int64_t divisor)
{
  auto const quotient = value / divisor;
  return value % divisor < 0 ? quotient - 1 : quotient;
}

// Days since 1970-01-01 in the proleptic Gregorian calendar, counted in 400-year eras that start on
// 1 March so that the leap day ends its year.
__device__ constexpr int64_t days_from_civil(civil_date date)
{
  auto const year        = date.month <= 2 ? date.year - 1 : date.year;
  auto const era         = floor_divide(year, 400);
  auto const year_of_era = year - era * 400;
  auto const day_of_year =
    (153 * (date.month > 2 ? date.month - 3 : date.month + 9) + 2) / 5 + date.day - 1;
  return era * days_per_era + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 +
         day_of_year - 719'468;
}

__device__ constexpr civil_date civil_from_days(int64_t days)
{
  days += 719'468;
  auto const era        = floor_divide(days, days_per_era);
  auto const day_of_era = days - era * days_per_era;
  auto const year_of_era =
    (day_of_era - day_of_era / 1'460 + day_of_era / 36'524 - day_of_era / 146'096) / 365;
  auto const day_of_year =
    static_cast<int32_t>(day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100));
  auto const shifted_month = (5 * day_of_year + 2) / 153;
  auto const month         = shifted_month < 10 ? shifted_month + 3 : shifted_month - 9;
  return {year_of_era + era * 400 + (month <= 2 ? 1 : 0),
          month,
          day_of_year - (153 * shifted_month + 2) / 5 + 1};
}

__device__ constexpr bool is_calendar_date(civil_date date)
{
  if (date.month < 1 || date.month > 12 || date.day < 1) { return false; }
  bool const leap = date.year % 4 == 0 && (date.year % 100 != 0 || date.year % 400 == 0);
  int32_t const length =
    date.month == 2
      ? (leap ? 29 : 28)
      : ((date.month == 4 || date.month == 6 || date.month == 9 || date.month == 11) ? 30 : 31);
  return date.day <= length;
}

// The bytes of one string. A read past the end gives a NUL byte, which no rule below accepts.
struct text {
  char const* data;
  cudf::size_type size;

  __device__ char at(cudf::size_type index) const { return index < size ? data[index] : '\0'; }
  __device__ bool digit(cudf::size_type index) const
  {
    return at(index) >= '0' && at(index) <= '9';
  }
  __device__ bool digits(cudf::size_type first, cudf::size_type count) const
  {
    for (cudf::size_type i = 0; i < count; ++i) {
      if (!digit(first + i)) { return false; }
    }
    return true;
  }
  __device__ int32_t number(cudf::size_type first, cudf::size_type count) const
  {
    int32_t value = 0;
    for (cudf::size_type i = 0; i < count; ++i) {
      value = value * 10 + (at(first + i) - '0');
    }
    return value;
  }
  // An unsigned integer over [first, last) with an optional leading plus sign, or -1.
  __device__ int64_t unsigned_integer(cudf::size_type first, cudf::size_type last) const
  {
    if (first < last && at(first) == '+') { ++first; }
    if (first >= last) { return -1; }
    int64_t value = 0;
    for (; first < last; ++first) {
      if (!digit(first)) { return -1; }
      value = value * 10 + (at(first) - '0');
      if (value > cuda::std::numeric_limits<int32_t>::max()) { return -1; }
    }
    return value;
  }
};

// Seconds and nanoseconds since the epoch. A leap second keeps the preceding second and adds a full
// second of nanoseconds, so a cast to whole seconds reads 23:59:60 as 23:59:59.
struct instant {
  int64_t seconds;
  int64_t nanoseconds;
};

// `+HH:MM`, `+HHMM` or `+HH` from `first` to the end, or the names UTC and GMT.
__device__ bool parse_offset(text value, cudf::size_type first, int64_t* seconds)
{
  auto const length = value.size - first;
  if (length == 3) {
    auto const named = [&](char a, char b, char c) {
      return value.at(first) == a && value.at(first + 1) == b && value.at(first + 2) == c;
    };
    if (named('U', 'T', 'C') || named('G', 'M', 'T')) {
      *seconds = 0;
      return true;
    }
  }
  auto const sign = value.at(first);
  if ((sign != '+' && sign != '-') || !value.digits(first + 1, 2)) { return false; }
  int64_t minutes = 0;
  if (length == 6) {
    if (value.at(first + 3) != ':' || !value.digits(first + 4, 2)) { return false; }
    minutes = value.number(first + 4, 2);
  } else if (length == 5) {
    if (!value.digits(first + 3, 2)) { return false; }
    minutes = value.number(first + 3, 2);
  } else if (length != 3) {
    return false;
  }
  auto const magnitude = int64_t{value.number(first + 1, 2)} * 3'600 + minutes * 60;
  if (magnitude >= seconds_per_day) { return false; }
  *seconds = sign == '-' ? -magnitude : magnitude;
  return true;
}

__device__ bool parse_timestamp(text value, instant* out)
{
  if (!value.digits(0, 4) || value.at(4) != '-' || !value.digits(5, 2) || value.at(7) != '-' ||
      !value.digits(8, 2)) {
    return false;
  }
  auto const date = civil_date{value.number(0, 4), value.number(5, 2), value.number(8, 2)};
  if (!is_calendar_date(date)) { return false; }
  *out = {days_from_civil(date) * seconds_per_day, 0};
  if (value.size == 10) { return true; }

  auto const separator = value.at(10);
  if (separator != 'T' && separator != 't' && separator != ' ') { return false; }
  int32_t hour, minute, second;
  cudf::size_type next;
  if (value.digits(11, 2) && value.at(13) == ':' && value.digits(14, 2) && value.at(16) == ':' &&
      value.digits(17, 2)) {
    hour   = value.number(11, 2);
    minute = value.number(14, 2);
    second = value.number(17, 2);
    next   = 19;
    if (value.at(19) == '.') {
      if (!value.digit(20)) { return false; }
      int64_t scale = nanoseconds_per_second;
      for (next = 20; value.digit(next); ++next) {
        scale /= 10;
        out->nanoseconds += (value.at(next) - '0') * scale;
      }
    }
  } else if (value.digits(11, 6) && !value.digit(17) && !value.digit(18)) {
    hour   = value.number(11, 2);
    minute = value.number(13, 2);
    second = value.number(15, 2);
    next   = 17;
  } else if (value.digits(11, 2) && value.at(13) == ':' && value.digits(14, 2) &&
             !value.digit(16) && value.at(16) != ':' && value.at(16) != '.') {
    hour   = value.number(11, 2);
    minute = value.number(14, 2);
    second = 0;
    next   = 16;
  } else {
    return false;
  }
  if (hour > 23 || minute > 59 || second > 60) { return false; }
  if (second == 60) {
    second = 59;
    out->nanoseconds += nanoseconds_per_second;
  }
  out->seconds += hour * 3'600 + minute * 60 + second;
  if (next >= value.size) { return true; }
  if (next == value.size - 1 && (value.at(next) == 'z' || value.at(next) == 'Z')) { return true; }

  while (value.at(next) == ' ' || (value.at(next) >= '\t' && value.at(next) <= '\r')) {
    ++next;
  }
  int64_t offset = 0;
  if (!parse_offset(value, next, &offset)) { return false; }
  out->seconds -= offset;
  return true;
}

__device__ bool parse_signed_year_date(text value, int64_t* days)
{
  cudf::size_type hyphen = 1;
  while (hyphen < value.size && value.at(hyphen) != '-') {
    ++hyphen;
  }
  // The year has at least four digits after its sign.
  if (hyphen < 5 || hyphen >= value.size || !value.digits(1, hyphen - 1)) { return false; }
  auto year = value.unsigned_integer(1, hyphen);
  if (year < 0) { return false; }
  if (value.at(0) == '-') { year = -year; }
  auto separator = hyphen + 1;
  while (separator < value.size && value.at(separator) != '-') {
    ++separator;
  }
  auto const month = value.unsigned_integer(hyphen + 1, separator);
  auto const day   = value.unsigned_integer(separator + 1, value.size);
  if (month < 0 || day < 0) { return false; }
  auto const date = civil_date{year, static_cast<int32_t>(month), static_cast<int32_t>(day)};
  if (!is_calendar_date(date)) { return false; }
  *days = days_from_civil(date);
  return *days >= cuda::std::numeric_limits<int32_t>::min() &&
         *days <= cuda::std::numeric_limits<int32_t>::max();
}

__device__ bool parse_date(text value, int64_t* days)
{
  if (value.at(0) == '+' || value.at(0) == '-') { return parse_signed_year_date(value, days); }
  if (value.size > 10) {
    instant parsed;
    if (!parse_timestamp(value, &parsed)) { return false; }
    *days = floor_divide(parsed.seconds, seconds_per_day);
    return true;
  }
  if (!value.digits(0, 4)) { return false; }
  civil_date date{value.number(0, 4), 0, 0};
  if (value.at(4) != '-') {
    if (value.size != 8 || !value.digits(4, 4)) { return false; }
    date.month = value.number(4, 2);
    date.day   = value.number(6, 2);
  } else {
    // One or two digits each for the month and the day.
    cudf::size_type const month_digits = value.digits(5, 2) ? 2 : 1;
    auto const day_start               = 5 + month_digits + 1;
    auto const day_digits              = value.size - day_start;
    if (day_digits < 1 || day_digits > 2 || !value.digits(5, month_digits) ||
        value.at(day_start - 1) != '-' || !value.digits(day_start, day_digits)) {
      return false;
    }
    date.month = value.number(5, month_digits);
    date.day   = value.number(day_start, day_digits);
  }
  if (!is_calendar_date(date)) { return false; }
  *days = days_from_civil(date);
  return true;
}

// Reads one row as a count of the output type's ticks. Returns false when the text is not a date or
// a timestamp, or when its count does not fit.
struct parse_row {
  cudf::column_device_view input;
  // Zero for a day count.
  int64_t ticks_per_second;

  __device__ bool operator()(cudf::size_type row, int64_t* ticks) const
  {
    auto const string = input.element<cudf::string_view>(row);
    auto const value  = text{string.data(), string.size_bytes()};
    if (ticks_per_second == 0) { return parse_date(value, ticks); }
    instant parsed;
    if (!parse_timestamp(value, &parsed)) { return false; }
    auto const count = static_cast<__int128_t>(parsed.seconds) * ticks_per_second +
                       parsed.nanoseconds * ticks_per_second / nanoseconds_per_second;
    // Whole seconds drop the extra second that a leap second carries.
    *ticks = ticks_per_second == 1 ? parsed.seconds : static_cast<int64_t>(count);
    return count >= cuda::std::numeric_limits<int64_t>::min() &&
           count <= cuda::std::numeric_limits<int64_t>::max();
  }
};

struct row_fails {
  parse_row parse;

  __device__ bool operator()(cudf::size_type row) const
  {
    int64_t ticks = 0;
    return !parse.input.is_null(row) && !parse(row, &ticks);
  }
};

template <typename Rep>
struct parsed_ticks {
  parse_row parse;

  __device__ Rep operator()(cudf::size_type row) const
  {
    int64_t ticks = 0;
    if (parse.input.is_null(row) || !parse(row, &ticks)) { return Rep{0}; }
    return static_cast<Rep>(ticks);
  }
};

template <typename Rep>
void fill(cudf::mutable_column_view output, parse_row parse, cudf_exec_context const& exec)
{
  auto const rows = cuda::counting_iterator<cudf::size_type>{0};
  thrust::transform(rmm::exec_policy(exec.stream, *exec.mr),
                    rows,
                    rows + output.size(),
                    output.head<Rep>(),
                    parsed_ticks<Rep>{parse});
}

// Days convert within the calendar range of the `chrono` crate, whose first and last years are
// -262143 and 262142.
constexpr int64_t first_formatted_day = -96'465'292;
constexpr int64_t last_formatted_day  = 95'026'236;

struct split_ticks {
  int64_t days;
  int32_t second_of_day;
  int32_t nanoseconds;
};

struct temporal_ticks {
  cudf::column_device_view input;
  int64_t ticks_per_second;

  __device__ split_ticks operator()(cudf::size_type row) const
  {
    if (ticks_per_second == 0) { return {input.data<int32_t>()[row], 0, 0}; }
    auto const ticks   = input.data<int64_t>()[row];
    auto const seconds = floor_divide(ticks, ticks_per_second);
    auto const days    = floor_divide(seconds, seconds_per_day);
    return {days,
            static_cast<int32_t>(seconds - days * seconds_per_day),
            static_cast<int32_t>((ticks - seconds * ticks_per_second) *
                                 (nanoseconds_per_second / ticks_per_second))};
  }
};

struct day_is_not_formatted {
  temporal_ticks ticks;

  __device__ bool operator()(cudf::size_type row) const
  {
    if (ticks.input.is_null(row)) { return false; }
    auto const days = ticks(row).days;
    return days < first_formatted_day || days > last_formatted_day;
  }
};

// `YYYY-MM-DD`, followed for a timestamp by `THH:MM:SS` and three, six or nine fraction digits when
// the fraction is not zero. A year outside 0 to 9999 carries its sign.
struct format_row {
  temporal_ticks ticks;

  cudf::size_type* d_sizes{};
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  __device__ static char* write(char* out, int64_t value, int32_t digits)
  {
    for (int32_t i = digits - 1; i >= 0; --i) {
      out[i] = static_cast<char>('0' + value % 10);
      value /= 10;
    }
    return out + digits;
  }

  __device__ void operator()(cudf::size_type row)
  {
    if (ticks.input.is_null(row)) {
      if (d_chars == nullptr) { d_sizes[row] = 0; }
      return;
    }
    auto const value          = ticks(row);
    auto const date           = civil_from_days(value.days);
    bool const signed_        = date.year < 0 || date.year > 9999;
    auto const magnitude      = date.year < 0 ? -date.year : date.year;
    int32_t const year_digits = magnitude > 99'999 ? 6 : magnitude > 9'999 ? 5 : 4;
    bool const has_time       = ticks.ticks_per_second != 0;
    int32_t const fraction    = value.nanoseconds == 0               ? 0
                                : value.nanoseconds % 1'000'000 == 0 ? 3
                                : value.nanoseconds % 1'000 == 0     ? 6
                                                                     : 9;
    if (d_chars == nullptr) {
      d_sizes[row] = (signed_ ? 1 : 0) + year_digits + 6 + (has_time ? 9 : 0) +
                     (fraction != 0 ? fraction + 1 : 0);
      return;
    }
    auto* out = d_chars + d_offsets[row];
    if (signed_) { *out++ = date.year < 0 ? '-' : '+'; }
    out    = write(out, magnitude, year_digits);
    *out++ = '-';
    out    = write(out, date.month, 2);
    *out++ = '-';
    out    = write(out, date.day, 2);
    if (!has_time) { return; }
    *out++ = 'T';
    out    = write(out, value.second_of_day / 3'600, 2);
    *out++ = ':';
    out    = write(out, value.second_of_day / 60 % 60, 2);
    *out++ = ':';
    out    = write(out, value.second_of_day % 60, 2);
    if (fraction == 0) { return; }
    *out++ = '.';
    write(out,
          fraction == 3   ? value.nanoseconds / 1'000'000
          : fraction == 6 ? value.nanoseconds / 1'000
                          : value.nanoseconds,
          fraction);
  }
};

// Ticks per second of a timestamp type, zero for a day count, and -1 for any other type.
int64_t ticks_per_second(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_DAYS: return 0;
    case cudf::type_id::TIMESTAMP_SECONDS: return 1;
    case cudf::type_id::TIMESTAMP_MILLISECONDS: return 1'000;
    case cudf::type_id::TIMESTAMP_MICROSECONDS: return 1'000'000;
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return nanoseconds_per_second;
    default: return -1;
  }
}

// The first row for which `fails` holds, or -1.
template <typename Predicate>
int32_t first_row(cudf::size_type size, Predicate fails, cudf_exec_context const& exec)
{
  auto const rows = cuda::counting_iterator<cudf::size_type>{0};
  auto const found =
    thrust::find_if(rmm::exec_policy(exec.stream, *exec.mr), rows, rows + size, fails);
  return found == rows + size ? -1 : *found;
}
}  // namespace

extern "C" {
cudf_status_t cudf_strings_to_temporal_ex(cudf_column_view_handle input,
                                          cudf_data_type_handle output_type,
                                          cudf_column_handle* out,
                                          int32_t* out_invalid_row,
                                          cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(out_invalid_row, "out_invalid_row is null");
  *out_invalid_row = -1;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_NULL_CHECK(output_type, "output_type is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto const& strings = *reinterpret_cast<cudf::column_view*>(input);
    auto const type     = *reinterpret_cast<cudf::data_type*>(output_type);
    auto const ticks    = ticks_per_second(type);
    if (strings.type().id() != cudf::type_id::STRING || ticks < 0) {
      set_error("expected a string input and a timestamp output_type");
      return CUDF_ERROR_TYPE;
    }
    auto const device_strings =
      cudf::column_device_view::create(strings, exec->stream, exec_mrs(*exec));
    auto const parse = parse_row{*device_strings, ticks};
    *out_invalid_row = first_row(strings.size(), row_fails{parse}, *exec);
    if (*out_invalid_row >= 0) { return CUDF_SUCCESS; }

    auto result =
      cudf::make_timestamp_column(type,
                                  strings.size(),
                                  cudf::copy_bitmask(strings, exec->stream, exec_mrs(*exec)),
                                  strings.null_count(),
                                  exec->stream,
                                  exec_mrs(*exec));
    if (ticks == 0) {
      fill<int32_t>(result->mutable_view(), parse, *exec);
    } else {
      fill<int64_t>(result->mutable_view(), parse, *exec);
    }
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_strings_from_temporal_ex(cudf_column_view_handle input,
                                            cudf_column_handle* out,
                                            int32_t* out_invalid_row,
                                            cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(out_invalid_row, "out_invalid_row is null");
  *out_invalid_row = -1;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto const& values = *reinterpret_cast<cudf::column_view*>(input);
    auto const units   = ticks_per_second(values.type());
    if (units < 0) {
      set_error("expected a timestamp input");
      return CUDF_ERROR_TYPE;
    }
    std::unique_ptr<cudf::column> result;
    if (values.is_empty()) {
      result = cudf::make_empty_column(cudf::type_id::STRING);
    } else {
      auto const device_values =
        cudf::column_device_view::create(values, exec->stream, exec_mrs(*exec));
      auto const ticks = temporal_ticks{*device_values, units};
      *out_invalid_row = first_row(values.size(), day_is_not_formatted{ticks}, *exec);
      if (*out_invalid_row >= 0) { return CUDF_SUCCESS; }
      auto [offsets, chars] = cudf::strings::detail::make_strings_children(
        format_row{ticks}, values.size(), exec->stream, exec_mrs(*exec));
      result = cudf::make_strings_column(values.size(),
                                         std::move(offsets),
                                         chars.release(),
                                         values.null_count(),
                                         cudf::copy_bitmask(values, exec->stream, exec_mrs(*exec)));
    }
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // extern "C"
