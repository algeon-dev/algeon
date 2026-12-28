use std::fmt::Display;

use cudf::{SeriesOps, TypeId};
use query_planning::plan::{GraphAlgorithmSpec, GraphWeightDomain};

use super::{DataFrame, ExecutionContext, QueryError, QueryErrorCode, Result, cudf_query_error};

const EDGE_WEIGHTS_OPERATION: &str = "query_engine.graph_algorithm.edge_weights";
const WEIGHT_OUT_OF_RANGE: &str = "weight_out_of_range";
const CAST_WEIGHT_TO_DOUBLE: &str = "cast the weight column to DOUBLE";

#[derive(Debug, Clone, Copy)]
pub(super) enum EdgeColumnRole {
    Vertex,
    Weight,
    EdgeId,
}

pub(super) fn validate_edge_column(frame: &DataFrame, column: &str, role: EdgeColumnRole) -> Result<cudf::DataType> {
    let series = frame.series(column).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.validate_edge_column",
            "failed to access cuGraph edge-list column",
            error,
        )
        .with_fact("column", column)
    })?;
    if series.null_count() != 0 {
        return Err(QueryError::new(
            QueryErrorCode::GraphInputInvalid,
            "query_engine.graph_algorithm.validate_edge_column",
            "cuGraph materialized input columns must be non-null",
        )
        .with_fact("column", column)
        .with_fact("null_count", series.null_count()));
    }
    let dtype = series.dtype().map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.validate_edge_column",
            "failed to inspect cuGraph edge-list column type",
            error,
        )
        .with_fact("column", column)
    })?;
    let supported = match role {
        EdgeColumnRole::Vertex | EdgeColumnRole::EdgeId => {
            matches!(dtype.id(), TypeId::Int32 | TypeId::Int64)
        },
        EdgeColumnRole::Weight => matches!(dtype.id(), TypeId::Float32 | TypeId::Float64),
    };
    if supported {
        return Ok(dtype);
    }
    Err(QueryError::new(
        QueryErrorCode::UnsupportedType,
        "query_engine.graph_algorithm.validate_edge_column",
        "cuGraph edge-list column has unsupported dtype",
    )
    .with_fact("column", column)
    .with_fact(
        "role",
        match role {
            EdgeColumnRole::Vertex => "vertex",
            EdgeColumnRole::Weight => "weight",
            EdgeColumnRole::EdgeId => "edge_id",
        },
    )
    .with_fact("cudf_dtype", format!("{dtype:?}")))
}

/// Floating-point type of a validated weight column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightType {
    Float,
    Double,
}

impl WeightType {
    fn of(edges: &DataFrame, weight: &str) -> Result<Self> {
        let dtype = validate_edge_column(edges, weight, EdgeColumnRole::Weight)?;
        Ok(if dtype.id() == TypeId::Float32 { Self::Float } else { Self::Double })
    }

    const fn sql_name(self) -> &'static str {
        match self {
            Self::Float => "FLOAT",
            Self::Double => "DOUBLE",
        }
    }

    const fn mantissa_digits(self) -> u32 {
        match self {
            Self::Float => f32::MANTISSA_DIGITS,
            Self::Double => f64::MANTISSA_DIGITS,
        }
    }

    /// The value of this type nearest to `value`. `f64` has more than twice the
    /// digits of `f32`, so rounding the `f64` result of one operation on `f32`
    /// values gives the `f32` result.
    fn round(self, value: f64) -> f64 {
        match self {
            Self::Float => f64::from(value as f32),
            Self::Double => value,
        }
    }
}

/// Runs `reduce` over the weight column of `edges`.
fn reduce_weights<T>(
    context: &ExecutionContext,
    edges: &DataFrame,
    weight: &str,
    reduce: impl FnOnce(&SeriesOps<'_>) -> cudf::Result<T>,
) -> Result<T> {
    let runtime = context.runtime()?;
    edges.series(weight).and_then(|series| reduce(&series.on(runtime.exec()))).map_err(|error| {
        cudf_query_error(EDGE_WEIGHTS_OPERATION, "failed to check the graph edge weights", error)
            .with_fact("column", weight)
    })
}

fn max_weight(context: &ExecutionContext, edges: &DataFrame, weight: &str, weight_type: WeightType) -> Result<f64> {
    let max = reduce_weights(context, edges, weight, |weights| {
        Ok(match weight_type {
            WeightType::Float => weights.max_value::<f32>()?.map(f64::from),
            WeightType::Double => weights.max_value::<f64>()?,
        })
    })?;
    Ok(max.unwrap_or(0.0))
}

fn sum_weights(context: &ExecutionContext, edges: &DataFrame, weight: &str, weight_type: WeightType) -> Result<f64> {
    reduce_weights(context, edges, weight, |weights| {
        Ok(match weight_type {
            WeightType::Float => f64::from(weights.sum_value::<f32>()?),
            WeightType::Double => weights.sum_value::<f64>()?,
        })
    })
}

/// The sum of the squared weights, or a value that is not finite when it
/// overflows `weight_type`.
///
/// The variance and the mean, which cudf reduces in `f64`, give it without a
/// column of squares.
fn sum_squared_weights(
    context: &ExecutionContext,
    edges: &DataFrame,
    weight: &str,
    weight_type: WeightType,
) -> Result<f64> {
    let (variance, mean) =
        reduce_weights(context, edges, weight, |weights| Ok((weights.var_value(0)?, weights.mean_value()?)))?;
    let (variance, mean) = (variance.unwrap_or(0.0), mean.unwrap_or(0.0));
    Ok(weight_type.round((variance + mean * mean) * edges.num_rows() as f64))
}

fn rejected_weights(
    spec: &GraphAlgorithmSpec,
    weight: &str,
    reason: &'static str,
    problem: impl Display,
    remedy: &'static str,
) -> QueryError {
    let function_name = format!("cugraph_{}", spec.algorithm.definition().name);
    QueryError::new(
        QueryErrorCode::GraphInputInvalid,
        EDGE_WEIGHTS_OPERATION,
        format!("{function_name}: the edges relation has {problem}"),
    )
    .with_fact("function_name", function_name)
    .with_fact("relation_role", "edges")
    .with_fact("field", weight)
    .with_fact("reason", reason)
    .with_fact("remedy", remedy)
}

/// Checks the weights of `edges` against the values the call accepts.
///
/// Reductions decide it without an allocation per edge. The sum is NaN when a
/// weight is NaN, which the minimum alone can miss. The sum, like the sum of
/// squares, is not finite when a weight is infinite or the finite weights
/// overflow their type.
pub(super) fn validate_edge_weights(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    edges: &DataFrame,
) -> Result<()> {
    let Some(weight) = spec.edge_columns.weight.as_deref() else {
        return Ok(());
    };
    let domain = spec.algorithm.definition().weight_domain(&spec.params);
    if domain == GraphWeightDomain::Any || edges.num_rows() == 0 {
        return Ok(());
    }
    let weight_type = WeightType::of(edges, weight)?;
    let min = reduce_weights(context, edges, weight, |weights| {
        Ok(match weight_type {
            WeightType::Float => weights.min_value::<f32>()?.map(f64::from),
            WeightType::Double => weights.min_value::<f64>()?,
        })
    })?;
    let sum = sum_weights(context, edges, weight, weight_type)?;
    if sum.is_nan() || min.is_some_and(|min| min < 0.0) {
        return Err(rejected_weights(
            spec,
            weight,
            WEIGHT_OUT_OF_RANGE,
            "a negative or NaN weight, and the function accepts only weights of zero or greater",
            "filter out or transform the edges whose weight is negative or NaN",
        ));
    }
    let (total_name, total) = match domain {
        GraphWeightDomain::Any | GraphWeightDomain::NonNegative => return Ok(()),
        GraphWeightDomain::NonNegativeFiniteSum => ("sum", sum),
        GraphWeightDomain::NonNegativeFiniteSumOfSquares => {
            ("sum of squares", sum_squared_weights(context, edges, weight, weight_type)?)
        },
    };
    if total.is_finite() {
        return Ok(());
    }
    if max_weight(context, edges, weight, weight_type)?.is_infinite() {
        return Err(rejected_weights(
            spec,
            weight,
            WEIGHT_OUT_OF_RANGE,
            "an infinite weight, and the function accepts only finite weights",
            "filter out or transform the edges whose weight is infinite",
        ));
    }
    Err(rejected_weights(
        spec,
        weight,
        "weight_sum_overflow",
        format_args!("weights whose {total_name} is too large for {}", weight_type.sql_name()),
        match weight_type {
            WeightType::Float => CAST_WEIGHT_TO_DOUBLE,
            WeightType::Double => "divide every weight by the same number",
        },
    ))
}

/// Weights of one SSSP call, read before graph construction takes the edges.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsspWeights {
    weight_type: WeightType,
    edges: usize,
    sum: f64,
    max: f64,
}

impl SsspWeights {
    /// Reads the weights of `edges`. `None` for a call without weights, whose
    /// unit costs always let the search end.
    pub(super) fn read(
        context: &ExecutionContext,
        spec: &GraphAlgorithmSpec,
        edges: &DataFrame,
    ) -> Result<Option<Self>> {
        let Some(weight) = spec.edge_columns.weight.as_deref() else {
            return Ok(None);
        };
        let weight_type = WeightType::of(edges, weight)?;
        Ok(Some(Self {
            weight_type,
            edges: edges.num_rows(),
            sum: sum_weights(context, edges, weight, weight_type)?,
            max: max_weight(context, edges, weight, weight_type)?,
        }))
    }

    /// Rejects weights with which cuGraph's search cannot end.
    ///
    /// cuGraph processes the vertices in order of distance, up to a threshold
    /// that it raises by a fixed step until it passes every distance found. The
    /// loop has no other exit, so it runs forever once the rounded sum of
    /// threshold and step equals the threshold.
    ///
    /// The distances are known only after the search. This check compares the
    /// last threshold with the largest weight, which is the distance of a vertex
    /// that a source reaches only over that edge. It therefore also rejects a
    /// graph whose heaviest edge the search does not need, and it accepts one
    /// where only a path of several edges is longer than the last threshold.
    pub(super) fn ensure_search_ends(
        self,
        spec: &GraphAlgorithmSpec,
        vertices: usize,
        cutoff: Option<f64>,
    ) -> Result<()> {
        let step = self.distance_step(self.weight_type, vertices);
        let last = last_threshold(step, self.weight_type);
        if !self.can_stall(last, cutoff) {
            return Ok(());
        }
        let type_name = self.weight_type.sql_name();
        let problem = if step == 0.0 {
            format!("a mean weight of zero in {type_name}, and the search advances by a multiple of the mean weight")
        } else {
            format!(
                "weights too far apart for {type_name}: the search advances by {step:e}, which no longer changes a \
                 {type_name} distance of {last:e}"
            )
        };
        let double = last_threshold(self.distance_step(WeightType::Double, vertices), WeightType::Double);
        let remedy = if self.sum == 0.0 {
            "use cugraph_bfs, which ignores weights, to find the reachable vertices"
        } else if self.weight_type == WeightType::Float && !self.can_stall(double, cutoff) {
            CAST_WEIGHT_TO_DOUBLE
        } else {
            "multiply every weight by the same number, so that their mean is not rounded to zero"
        };
        let weight = spec.edge_columns.weight.as_deref().unwrap_or("weight");
        Err(rejected_weights(spec, weight, "distance_step_too_small", problem, remedy))
    }

    /// Whether the search can find a distance that `last` does not pass. It
    /// drops every distance that is not below `cutoff`.
    fn can_stall(self, last: f64, cutoff: Option<f64>) -> bool {
        last.is_finite() && last <= self.max && cutoff.is_none_or(|cutoff| last < self.weight_type.round(cutoff))
    }

    /// The amount by which cuGraph raises the threshold, with the operations
    /// and rounding of `detail::sssp` in its `sssp_impl.cuh`: 32 times the mean
    /// weight, divided by the mean degree.
    ///
    /// cuGraph adds the `FLOAT` weights with an atomic operation that replaces
    /// a subnormal number by zero.
    fn distance_step(self, weight_type: WeightType, vertices: usize) -> f64 {
        let round = |value| weight_type.round(value);
        let flushed = weight_type == WeightType::Float && self.sum < f64::from(f32::MIN_POSITIVE);
        let sum = if flushed { 0.0 } else { self.sum };
        let edges = round(self.edges as f64);
        let mean_degree = round(edges / round(vertices as f64));
        let mean_weight = round(sum / edges);
        round(round(32.0 * mean_weight) / mean_degree)
    }
}

/// The threshold that adding `step` no longer changes, starting from zero.
///
/// The threshold stops at the first power of two whose gap to the next value is
/// at least twice the step, because a tie rounds to the power of two. Infinite
/// when the threshold grows past every value of the type.
fn last_threshold(step: f64, weight_type: WeightType) -> f64 {
    const EXPONENT_BITS: u64 = f64::INFINITY.to_bits();
    let bound = step * f64::from(weight_type.mantissa_digits()).exp2();
    let power_of_two = f64::from_bits(bound.to_bits() & EXPONENT_BITS);
    let last = if power_of_two == bound { bound } else { 2.0 * power_of_two };
    weight_type.round(last)
}

#[cfg(test)]
mod tests {
    use super::{SsspWeights, WeightType, last_threshold};

    /// The closed form gives the threshold at which the loop of
    /// `sssp_impl.cuh` stops, for steps at and beside a power of two and for
    /// steps in the subnormal range.
    #[test]
    fn last_threshold_is_where_repeated_addition_stops() {
        let subnormal = f32::from_bits(1);
        for step in [1.0_f32, 1.0_f32.next_up(), 1.5, 2.0_f32.next_down(), 3.2e-8, subnormal, 3.0 * subnormal] {
            let mut threshold = step;
            while threshold + step != threshold {
                threshold += step;
            }
            assert_eq!(last_threshold(f64::from(step), WeightType::Float), f64::from(threshold), "{step:e}");
        }
        assert_eq!(last_threshold(0.0, WeightType::Float), 0.0);
        assert_eq!(last_threshold(f64::from(f32::MAX), WeightType::Float), f64::INFINITY);
        // The threshold of a DOUBLE search takes too many additions to run.
        for (step, expected) in [(1.0, 53), (1.0_f64.next_up(), 54), (f64::from_bits(1), 53 - 1074)] {
            let last = last_threshold(step, WeightType::Double);
            assert_eq!(last, f64::from(expected).exp2(), "{step:e}");
            assert_eq!(last + step, last, "{step:e}");
            assert_ne!(last.next_down() + step, last.next_down(), "{step:e}");
        }
        assert_eq!(last_threshold(f64::MAX, WeightType::Double), f64::INFINITY);
    }

    #[test]
    fn sssp_search_ends_when_the_threshold_passes_the_largest_weight_or_the_cutoff() {
        // 1,000,000 zero weights among 1,000 vertices and one weight of 1.
        let weights = SsspWeights { weight_type: WeightType::Float, edges: 1_000_001, sum: 1.0, max: 1.0 };
        let last = last_threshold(weights.distance_step(WeightType::Float, 1_001), WeightType::Float);
        assert_eq!(last, 1.0);
        for (cutoff, stalls) in [(None, true), (Some(2.0), true), (Some(1.0), false), (Some(0.0), false)] {
            assert_eq!(weights.can_stall(last, cutoff), stalls, "{cutoff:?}");
        }
        let double = last_threshold(weights.distance_step(WeightType::Double, 1_001), WeightType::Double);
        assert!(!weights.can_stall(double, None));
        // The sum is the smallest normal FLOAT or the value below it.
        for (sum, stalls) in [(f32::MIN_POSITIVE, false), (f32::MIN_POSITIVE.next_down(), true)] {
            let sum = f64::from(sum);
            let weights = SsspWeights { edges: 4, sum, max: sum, ..weights };
            let last = last_threshold(weights.distance_step(WeightType::Float, 4), WeightType::Float);
            assert_eq!(weights.can_stall(last, None), stalls, "{sum:e}");
        }
        // Every step is infinite, so the first threshold passes every distance.
        let infinite = SsspWeights { sum: f64::INFINITY, max: f64::INFINITY, ..weights };
        let last = last_threshold(infinite.distance_step(WeightType::Float, 1_001), WeightType::Float);
        assert!(!infinite.can_stall(last, None));
    }
}
