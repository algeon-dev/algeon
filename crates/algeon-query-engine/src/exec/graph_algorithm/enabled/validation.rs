use std::fmt::Display;

use cudf::{DataType as CudfDataType, Runtime, Series, SeriesOps, TypeId};
use query_planning::plan::{GraphAlgorithm, GraphAlgorithmSpec, GraphWeightDomain};

use super::{DataFrame, ExecutionContext, QueryError, QueryErrorCode, Result, cudf_query_error};

const EDGE_WEIGHTS_OPERATION: &str = "query_engine.graph_algorithm.edge_weights";
const PERSONALIZATION_OPERATION: &str = "query_engine.graph_algorithm.personalization_values";
const PERSONALIZATION: &str = "personalization";
const WEIGHT_OUT_OF_RANGE: &str = "weight_out_of_range";

#[derive(Debug, Clone, Copy)]
pub(super) enum EdgeColumnRole {
    Vertex,
    Weight,
    EdgeId,
}

pub(super) fn validate_edge_column(frame: &DataFrame, column: &str, role: EdgeColumnRole) -> Result<CudfDataType> {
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

/// Floating-point type of a column that an algorithm sums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightType {
    Float,
    Double,
}

impl WeightType {
    fn of(edges: &DataFrame, weight: &str) -> Result<Self> {
        validate_edge_column(edges, weight, EdgeColumnRole::Weight).map(Self::from_dtype)
    }

    fn from_dtype(dtype: CudfDataType) -> Self {
        if dtype.id() == TypeId::Float32 { Self::Float } else { Self::Double }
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

/// The change that lets a rejected call run.
#[derive(Debug, Clone, Copy)]
pub(super) struct Remedy {
    /// Code of the same change in the remedy catalog of the `algeon` crate.
    code: Option<&'static str>,
    text: &'static str,
}

impl Remedy {
    const CAST_WEIGHT_TO_DOUBLE: Self = Self { code: Some("cast_to_double"), text: "cast the weight column to DOUBLE" };

    pub(super) const fn sentence(text: &'static str) -> Self {
        Self { code: None, text }
    }
}

/// Rejection of a call for the values it was given, with the fact names that a
/// planning rejection has.
pub(super) fn rejected_call(
    spec: &GraphAlgorithmSpec,
    operation: &'static str,
    reason: &'static str,
    problem: impl Display,
    remedy: Remedy,
) -> QueryError {
    let function_name = format!("cugraph_{}", spec.algorithm.definition().name);
    let error = QueryError::new(QueryErrorCode::GraphInputInvalid, operation, format!("{function_name}: {problem}"))
        .with_fact("cugraph_operation", &function_name)
        .with_fact("function_name", function_name)
        .with_fact("reason", reason)
        .with_fact("remedy", remedy.text);
    match remedy.code {
        Some(code) => error.with_fact("remedy_code", code),
        None => error,
    }
}

/// A floating-point column that an algorithm sums, and the relation field that
/// a rejection of its values names.
struct SummedColumn<'a> {
    spec: &'a GraphAlgorithmSpec,
    runtime: &'a Runtime,
    operation: &'static str,
    relation_role: &'static str,
    field: &'a str,
    /// What one value is called in a message.
    noun: &'static str,
    values: Series,
    value_type: WeightType,
}

impl<'a> SummedColumn<'a> {
    fn weights(runtime: &'a Runtime, spec: &'a GraphAlgorithmSpec, edges: &DataFrame, weight: &'a str) -> Result<Self> {
        let value_type = WeightType::of(edges, weight)?;
        let values = edges.series(weight).map_err(|error| {
            cudf_query_error(EDGE_WEIGHTS_OPERATION, "failed to access the graph edge weights", error)
                .with_fact("column", weight)
        })?;
        Ok(Self {
            spec,
            runtime,
            operation: EDGE_WEIGHTS_OPERATION,
            relation_role: "edges",
            field: weight,
            noun: "weight",
            values,
            value_type,
        })
    }

    fn reduce<T>(&self, reduce: impl FnOnce(&SeriesOps<'_>) -> cudf::Result<T>) -> Result<T> {
        reduce(&self.values.on(self.runtime.exec())).map_err(|error| {
            cudf_query_error(self.operation, "failed to check the values of a graph relation", error)
                .with_fact("column", self.field)
        })
    }

    fn min(&self) -> Result<Option<f64>> {
        self.reduce(|values| {
            Ok(match self.value_type {
                WeightType::Float => values.min_value::<f32>()?.map(f64::from),
                WeightType::Double => values.min_value::<f64>()?,
            })
        })
    }

    fn max(&self) -> Result<Option<f64>> {
        self.reduce(|values| max_value(values, self.value_type))
    }

    /// The largest value below `bound`. Copies the values below it.
    fn max_below(&self, bound: f64) -> Result<Option<f64>> {
        let exec = self.runtime.exec();
        self.reduce(|values| {
            let below = match self.value_type {
                WeightType::Float => values.lt_scalar(bound as f32)?,
                WeightType::Double => values.lt_scalar(bound)?,
            };
            max_value(&values.filter(&below)?.on(exec), self.value_type)
        })
    }

    fn sum(&self) -> Result<f64> {
        self.reduce(|values| {
            Ok(match self.value_type {
                WeightType::Float => f64::from(values.sum_value::<f32>()?),
                WeightType::Double => values.sum_value::<f64>()?,
            })
        })
    }

    /// The sum of the squares, or a value that is not finite when it overflows
    /// the type of the values.
    ///
    /// The variance and the mean, which cudf reduces in `f64`, give it without
    /// a column of squares.
    fn sum_of_squares(&self) -> Result<f64> {
        let (variance, mean) = self.reduce(|values| Ok((values.var_value(0)?, values.mean_value()?)))?;
        let (variance, mean) = (variance.unwrap_or(0.0), mean.unwrap_or(0.0));
        Ok(self.value_type.round((variance + mean * mean) * self.values.len() as f64))
    }

    fn rejected(&self, reason: &'static str, problem: impl Display, remedy: Remedy) -> QueryError {
        let problem = format_args!("the {} relation has {problem}", self.relation_role);
        rejected_call(self.spec, self.operation, reason, problem, remedy)
            .with_fact("relation_role", self.relation_role)
            .with_fact("field", self.field)
    }

    /// Rejects NaN and negative values, given the sum of the values, which is
    /// NaN when a value is NaN. The minimum alone can miss that.
    fn ensure_not_negative(&self, sum: f64) -> Result<()> {
        if !sum.is_nan() && self.min()?.is_none_or(|min| min >= 0.0) {
            return Ok(());
        }
        let Self { relation_role, noun, .. } = self;
        Err(self.rejected(
            WEIGHT_OUT_OF_RANGE,
            format_args!("a negative or NaN {noun}, and the function accepts only {noun}s of zero or greater"),
            match *relation_role {
                PERSONALIZATION => Remedy::sentence("filter out or transform the rows whose value is negative or NaN"),
                _ => Remedy::sentence("filter out or transform the edges whose weight is negative or NaN"),
            },
        ))
    }

    /// The change after which a sum of these weights fits their type.
    fn overflow_remedy(&self) -> Remedy {
        match self.value_type {
            // ForceAtlas2 computes in FLOAT for weights of either type.
            WeightType::Float if self.spec.algorithm != GraphAlgorithm::ForceAtlas2 => Remedy::CAST_WEIGHT_TO_DOUBLE,
            WeightType::Float | WeightType::Double => Remedy::sentence("divide every weight by the same number"),
        }
    }

    /// The rejection of values whose `total_name` is not finite in `sum_type`,
    /// the type in which the algorithm adds them.
    fn sum_overflow(&self, total_name: &str, sum_type: WeightType, remedy: Remedy) -> Result<QueryError> {
        let Self { relation_role, noun, .. } = self;
        if self.max()?.is_some_and(f64::is_infinite) {
            return Ok(self.rejected(
                WEIGHT_OUT_OF_RANGE,
                format_args!("an infinite {noun}, and the function accepts only finite {noun}s"),
                match *relation_role {
                    PERSONALIZATION => Remedy::sentence("filter out or transform the rows whose value is infinite"),
                    _ => Remedy::sentence("filter out or transform the edges whose weight is infinite"),
                },
            ));
        }
        let problem = format_args!("{noun}s whose {total_name} is too large for {}", sum_type.sql_name());
        Ok(self.rejected("weight_sum_overflow", problem, remedy))
    }
}

/// Rejects weights of `summed` that became infinite when duplicate rows of
/// `edges` were added, for the function of `spec`, which reads them.
///
/// The check of the graph input sees only the sums, and would report an
/// infinite weight that the caller did not supply. One reduction passes weights
/// whose mean is finite. A minimum spanning tree also accepts negative weights,
/// whose sum can overflow in the other direction.
pub(in crate::exec) fn validate_summed_duplicate_weights(
    runtime: &Runtime,
    spec: &GraphAlgorithmSpec,
    edges: &DataFrame,
    summed: &DataFrame,
) -> Result<()> {
    let Some(weight) = spec.edge_columns.weight.as_deref() else {
        return Ok(());
    };
    if summed.num_rows() == edges.num_rows() {
        return Ok(());
    }
    let sums = SummedColumn::weights(runtime, spec, summed, weight)?;
    if sums.reduce(|values| values.mean_value())?.is_none_or(f64::is_finite) {
        return Ok(());
    }
    let weights = SummedColumn::weights(runtime, spec, edges, weight)?;
    let too_large = sums.max()? == Some(f64::INFINITY) && weights.max()? != Some(f64::INFINITY);
    let too_small = || -> Result<bool> {
        Ok(spec.algorithm == GraphAlgorithm::MinimumSpanningTree
            && sums.min()? == Some(f64::NEG_INFINITY)
            && weights.min()? != Some(f64::NEG_INFINITY))
    };
    if too_large || too_small()? {
        let problem =
            format_args!("weights whose sum over duplicate edges is too large for {}", sums.value_type.sql_name());
        return Err(sums.rejected("weight_sum_overflow", problem, sums.overflow_remedy()));
    }
    Ok(())
}

fn max_value(values: &SeriesOps<'_>, value_type: WeightType) -> cudf::Result<Option<f64>> {
    Ok(match value_type {
        WeightType::Float => values.max_value::<f32>()?.map(f64::from),
        WeightType::Double => values.max_value::<f64>()?,
    })
}

/// Checks the weights of `edges` against the values the call accepts.
///
/// Reductions decide it without an allocation per edge. The sum, like the sum
/// of squares, is not finite when a weight is infinite or the finite weights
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
    let runtime = context.runtime()?;
    let weights = SummedColumn::weights(&runtime, spec, edges, weight)?;
    let sum = weights.sum()?;
    weights.ensure_not_negative(sum)?;
    let (total_name, total) = match domain {
        GraphWeightDomain::Any | GraphWeightDomain::NonNegative => return Ok(()),
        GraphWeightDomain::NonNegativeFiniteSum => ("sum", sum),
        GraphWeightDomain::NonNegativeFiniteSumOfSquares => ("sum of squares", weights.sum_of_squares()?),
    };
    if total.is_finite() {
        return Ok(());
    }
    Err(weights.sum_overflow(total_name, weights.value_type, weights.overflow_remedy())?)
}

/// Checks the personalization `values`, which the caller supplied under the
/// name `field`, against the rule for weights.
///
/// `computed` holds them in the type of the graph weights, in which cuGraph
/// divides them by their sum. A `DOUBLE` value can be infinite in it. The
/// scores do not depend on a common factor of the values.
pub(super) fn validate_personalization_values(
    runtime: &Runtime,
    spec: &GraphAlgorithmSpec,
    field: &str,
    values: Series,
    computed: &Series,
) -> Result<()> {
    let column = |values: Series| {
        let dtype = values.dtype().map_err(|error| {
            cudf_query_error(PERSONALIZATION_OPERATION, "failed to inspect the personalization value type", error)
                .with_fact("column", field)
        })?;
        Ok(SummedColumn {
            spec,
            runtime,
            operation: PERSONALIZATION_OPERATION,
            relation_role: PERSONALIZATION,
            field,
            noun: "value",
            values,
            value_type: WeightType::from_dtype(dtype),
        })
    };
    let computed = column(computed.clone())?;
    let sum = computed.sum()?;
    computed.ensure_not_negative(sum)?;
    if sum.is_finite() {
        return Ok(());
    }
    let remedy = Remedy::sentence("divide every value by the same number");
    Err(column(values)?.sum_overflow("sum", computed.value_type, remedy)?)
}

/// Weights of one SSSP call, read before graph construction takes the edges.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsspWeights {
    weight_type: WeightType,
    edges: usize,
    sum: f64,
    /// Largest weight below the cutoff. cuGraph drops every distance that is
    /// not below it, so the search never uses a heavier edge. `None` when it
    /// uses no edge.
    heaviest: Option<f64>,
    /// Whether a `FLOAT` weight is above zero and below the smallest normal
    /// number.
    has_subnormal: bool,
}

impl SsspWeights {
    /// Reads the weights of `edges`. `None` for a call without weights, whose
    /// unit costs always let the search end.
    pub(super) fn read(
        context: &ExecutionContext,
        spec: &GraphAlgorithmSpec,
        edges: &DataFrame,
        cutoff: Option<f64>,
    ) -> Result<Option<Self>> {
        let Some(weight) = spec.edge_columns.weight.as_deref() else {
            return Ok(None);
        };
        let runtime = context.runtime()?;
        let weights = SummedColumn::weights(&runtime, spec, edges, weight)?;
        let weight_type = weights.value_type;
        let max = weights.max()?;
        let heaviest = match cutoff.map(|cutoff| weight_type.round(cutoff)) {
            Some(cutoff) if max.is_some_and(|max| max >= cutoff) => weights.max_below(cutoff)?,
            _ => max,
        };
        let smallest_normal = f64::from(f32::MIN_POSITIVE);
        let has_subnormal = weight_type == WeightType::Float
            && weights.min()?.is_some_and(|min| min < smallest_normal)
            && weights.max_below(smallest_normal)?.is_some_and(|max| max > 0.0);
        Ok(Some(Self { weight_type, edges: edges.num_rows(), sum: weights.sum()?, heaviest, has_subnormal }))
    }

    /// Rejects weights with which cuGraph's search may not end.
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
    pub(super) fn ensure_search_can_end(self, spec: &GraphAlgorithmSpec, vertices: usize) -> Result<()> {
        let Some((problem, remedy)) = self.obstacle(vertices) else {
            return Ok(());
        };
        let field = spec.edge_columns.weight.as_deref().unwrap_or("weight");
        let problem = format_args!("the edges relation has {problem}");
        Err(rejected_call(spec, EDGE_WEIGHTS_OPERATION, "distance_step_too_small", problem, remedy)
            .with_fact("relation_role", "edges")
            .with_fact("field", field))
    }

    /// What may keep the search from ending, and the change that prevents it.
    fn obstacle(self, vertices: usize) -> Option<(String, Remedy)> {
        let heaviest = self.heaviest?;
        let type_name = self.weight_type.sql_name();
        let step = self.distance_step(vertices);
        let last = last_threshold(step, self.weight_type);
        let problem = if step == 0.0 {
            format!(
                "a mean weight of zero in {type_name}, so the search, which advances by a multiple of the mean \
                 weight, may not end"
            )
        } else if self.has_subnormal {
            format!(
                "a weight between zero and {:e}, the smallest normal FLOAT, which cuGraph can add as zero, so the \
                 search may not end",
                f32::MIN_POSITIVE
            )
        } else if last.is_finite() && last <= heaviest {
            format!(
                "weights too far apart for {type_name}, so the search may not end: it advances by {step:e}, which \
                 does not change a {type_name} distance of {last:e}"
            )
        } else {
            return None;
        };
        Some((problem, self.remedy(heaviest, vertices)))
    }

    /// The change after which the search ends in a usable time.
    ///
    /// Neither a cast nor a common factor changes the number of steps from zero
    /// to the heaviest edge. A `FLOAT` threshold stops after 2^23 to 2^24 steps,
    /// which already take many minutes, so with that many steps only other
    /// weights or a cutoff help.
    fn remedy(self, heaviest: f64, vertices: usize) -> Remedy {
        const TOO_MANY_STEPS: f64 = (1_u32 << 23) as f64;
        if self.sum == 0.0 {
            return Remedy::sentence("use cugraph_bfs, which ignores weights, to find the reachable vertices");
        }
        let edges = self.edges as f64;
        let steps = heaviest / self.sum * edges * (edges / vertices as f64) / 32.0;
        if steps >= TOO_MANY_STEPS {
            Remedy::sentence(
                "leave out the edges with the largest weights, lower those weights, or set a cutoff below them",
            )
        } else if self.weight_type == WeightType::Float {
            Remedy::CAST_WEIGHT_TO_DOUBLE
        } else {
            Remedy::sentence("multiply every weight by the same number, so that their mean is not rounded to zero")
        }
    }

    /// The amount by which cuGraph raises the threshold, with the operations
    /// and rounding of `detail::sssp` in its `sssp_impl.cuh`: 32 times the mean
    /// weight, divided by the mean degree.
    ///
    /// cuGraph adds one partial sum for each block of vertices with a `FLOAT`
    /// atomic that replaces a subnormal number by zero. The partial sums are not
    /// known here, but each is normal or zero unless a weight is subnormal.
    fn distance_step(self, vertices: usize) -> f64 {
        let round = |value| self.weight_type.round(value);
        let edges = round(self.edges as f64);
        let mean_degree = round(edges / round(vertices as f64));
        let mean_weight = round(self.sum / edges);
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
    fn sssp_rejects_a_heaviest_edge_that_the_threshold_cannot_pass() {
        const NO_ROAD: &str =
            "leave out the edges with the largest weights, lower those weights, or set a cutoff below them";
        const CAST: &str = "cast the weight column to DOUBLE";
        const BFS: &str = "use cugraph_bfs, which ignores weights, to find the reachable vertices";
        const MULTIPLY: &str = "multiply every weight by the same number, so that their mean is not rounded to zero";
        // 1,000,000 zero weights among 1,000 vertices and one weight of 1.
        let dense = SsspWeights {
            weight_type: WeightType::Float,
            edges: 1_000_001,
            sum: 1.0,
            heaviest: Some(1.0),
            has_subnormal: false,
        };
        let double = WeightType::Double;
        let tiny = f64::from(f32::from_bits(1));
        let cycle = |sum: f64| SsspWeights { edges: 4, sum, heaviest: Some(sum), ..dense };
        for (weights, vertices, expected) in [
            (dense, 1_001, Some(("too far apart for FLOAT", NO_ROAD))),
            (SsspWeights { weight_type: double, ..dense }, 1_001, None),
            // A cutoff leaves a weight below the last threshold, or no edge.
            (SsspWeights { heaviest: Some(0.5), ..dense }, 1_001, None),
            (SsspWeights { heaviest: None, ..dense }, 1_001, None),
            // Every step is infinite, so the first threshold passes every distance.
            (SsspWeights { sum: f64::INFINITY, heaviest: Some(f64::INFINITY), ..dense }, 1_001, None),
            (cycle(f64::from(f32::MIN_POSITIVE)), 4, None),
            (SsspWeights { has_subnormal: true, ..cycle(1e-30) }, 4, Some(("the smallest normal FLOAT", CAST))),
            (cycle(tiny), 4, Some(("a mean weight of zero in FLOAT", CAST))),
            (cycle(0.0), 4, Some(("a mean weight of zero in FLOAT", BFS))),
            // The cast would need the steps that a FLOAT search cannot take.
            (SsspWeights { sum: tiny, heaviest: Some(tiny), ..dense }, 1_001, Some(("a mean weight of zero", NO_ROAD))),
            (SsspWeights { weight_type: double, ..cycle(f64::from_bits(1)) }, 4, Some(("in DOUBLE", MULTIPLY))),
        ] {
            let obstacle = weights.obstacle(vertices);
            let Some((problem, remedy)) = expected else {
                assert!(obstacle.is_none(), "{weights:?}: {obstacle:?}");
                continue;
            };
            let (found, change) = obstacle.expect(problem);
            assert!(found.contains(problem) && found.contains("may not end"), "{weights:?}: {found}");
            assert_eq!(change.text, remedy, "{weights:?}");
        }
    }
}
