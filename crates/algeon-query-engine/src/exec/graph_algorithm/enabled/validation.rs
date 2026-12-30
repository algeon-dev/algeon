use std::{borrow::Cow, fmt::Display};

use cudf::{
    DataType as CudfDataType, DuplicateKeepOption, Expr, Runtime, Series, SeriesOps, TypeId,
    frame::dataframe::DropDuplicatesOptions, ops::lit,
};
use query_planning::plan::{GraphAlgorithm, GraphAlgorithmSpec, GraphWeightDomain};

use super::{DataFrame, ExecutionContext, QueryError, QueryErrorCode, Result, col, cudf_query_error};

const EDGE_WEIGHTS_OPERATION: &str = "query_engine.graph_algorithm.edge_weights";
const PERSONALIZATION_OPERATION: &str = "query_engine.graph_algorithm.personalization_values";
const PERSONALIZATION: &str = "personalization";
const WEIGHT_OUT_OF_RANGE: &str = "weight_out_of_range";
const WEIGHT_SUM_OVERFLOW: &str = "weight_sum_overflow";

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

    /// The largest finite value, which cuGraph also returns as the distance of
    /// a vertex that SSSP does not reach.
    const fn max(self) -> f64 {
        match self {
            Self::Float => f32::MAX as f64,
            Self::Double => f64::MAX,
        }
    }

    const fn smallest_normal(self) -> f64 {
        match self {
            Self::Float => f32::MIN_POSITIVE as f64,
            Self::Double => f64::MIN_POSITIVE,
        }
    }

    /// The shortest text that reads back as `value`, a value of this type.
    fn shortest(self, value: f64) -> String {
        match self {
            _ if value == 0.0 => "0".to_owned(),
            Self::Float => format!("{:e}", value as f32),
            Self::Double => format!("{value:e}"),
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
///
/// A change with a code is sufficient on its own.
#[derive(Debug, Clone)]
pub(super) struct Remedy {
    /// Code of the same change in the remedy catalog of the `algeon` crate.
    code: Option<&'static str>,
    text: Cow<'static, str>,
}

impl Remedy {
    const CAST_WEIGHT_TO_DOUBLE: Self = Self::coded("cast_to_double", "cast the weight column to DOUBLE");
    const SCALE_WEIGHTS_DOWN: Self = Self::coded("scale_down_values", "divide every weight by the same number");
    const SCALE_WEIGHTS_UP: Self = Self::coded("scale_up_values", "multiply every weight by the same large number");

    const fn coded(code: &'static str, text: &'static str) -> Self {
        Self { code: Some(code), text: Cow::Borrowed(text) }
    }

    pub(super) const fn sentence(text: &'static str) -> Self {
        Self { code: None, text: Cow::Borrowed(text) }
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

    /// The smallest value above zero. Copies the values above zero.
    fn min_above_zero(&self) -> Result<Option<f64>> {
        let exec = self.runtime.exec();
        self.reduce(|values| {
            Ok(match self.value_type {
                WeightType::Float => {
                    values.filter(&values.gt_scalar(0_f32)?)?.on(exec).min_value::<f32>()?.map(f64::from)
                },
                WeightType::Double => values.filter(&values.gt_scalar(0_f64)?)?.on(exec).min_value::<f64>()?,
            })
        })
    }

    fn max(&self) -> Result<Option<f64>> {
        self.reduce(|values| max_value(values, self.value_type))
    }

    fn max_below(&self, bound: f64) -> Result<Option<f64>> {
        self.reduce(|values| max_value_below(values, self.runtime, self.value_type, bound))
    }

    fn sum(&self) -> Result<f64> {
        self.reduce(|values| {
            Ok(match self.value_type {
                WeightType::Float => f64::from(values.sum_value::<f32>()?),
                WeightType::Double => values.sum_value::<f64>()?,
            })
        })
    }

    /// The sum of the values, added in `f64`. cudf reduces the mean of either
    /// type in `f64`, but the mean of `f64` values can round to zero.
    fn sum_in_double(&self) -> Result<f64> {
        match self.value_type {
            WeightType::Float => {
                let mean = self.reduce(|values| values.mean_value())?;
                Ok(mean.unwrap_or(0.0) * self.values.len() as f64)
            },
            WeightType::Double => self.sum(),
        }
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
    /// NaN when a value is NaN. The minimum alone can miss that. Returns the
    /// minimum.
    fn ensure_not_negative(&self, sum: f64) -> Result<Option<f64>> {
        if !sum.is_nan() {
            let min = self.min()?;
            if min.is_none_or(|min| min >= 0.0) {
                return Ok(min);
            }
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
            WeightType::Float | WeightType::Double => Remedy::SCALE_WEIGHTS_DOWN,
        }
    }

    fn infinite(&self) -> QueryError {
        let Self { relation_role, noun, .. } = self;
        self.rejected(
            WEIGHT_OUT_OF_RANGE,
            format_args!("an infinite {noun}, and the function accepts only finite {noun}s"),
            match *relation_role {
                PERSONALIZATION => Remedy::sentence("filter out or transform the rows whose value is infinite"),
                _ => Remedy::sentence("filter out or transform the edges whose weight is infinite"),
            },
        )
    }

    /// Rejects a weight above zero with which cuGraph computes a wrong score.
    ///
    /// `min` is the smallest weight. A subnormal weight loses digits or becomes
    /// zero, and dividing by a subnormal sum can overflow. Cosine has the same
    /// limit for the product of two weights. The Jaccard and overlap functors
    /// of cuGraph return zero if a sum is at most the smallest normal number,
    /// so a weight of that size is too small for them. The Sorensen functor
    /// compares the sum of both vertices, which is twice as large.
    fn ensure_not_too_small(&self, min: Option<f64>) -> Result<()> {
        let smallest = if min == Some(0.0) { self.min_above_zero()? } else { min };
        let Some(smallest) = smallest else {
            return Ok(());
        };
        let smallest_normal = self.value_type.smallest_normal();
        let (limit, too_small, cause) = match self.spec.algorithm {
            GraphAlgorithm::Cosine => {
                let limit = smallest_normal.sqrt();
                (limit, smallest < limit, "whose square is too small for full precision")
            },
            GraphAlgorithm::Jaccard | GraphAlgorithm::Overlap => {
                (smallest_normal, smallest <= smallest_normal, "too small for the function")
            },
            _ => (smallest_normal, smallest < smallest_normal, "too small for full precision"),
        };
        if !too_small {
            return Ok(());
        }
        let type_name = self.value_type.sql_name();
        let problem = format!(
            "a weight above zero and {} {}, {cause} in {type_name}, with which the function can compute wrong scores",
            if smallest == limit { "equal to" } else { "below" },
            self.value_type.shortest(limit),
        );
        // The square of the smallest FLOAT is a normal DOUBLE.
        let remedy = match self.value_type {
            WeightType::Float => Remedy::CAST_WEIGHT_TO_DOUBLE,
            WeightType::Double => Remedy::SCALE_WEIGHTS_UP,
        };
        Err(self.rejected(WEIGHT_OUT_OF_RANGE, problem, remedy))
    }

    /// Rejects a `FLOAT` weight with which PageRank computes a wrong score.
    ///
    /// cuGraph divides the score of a vertex by the sum of its weights and
    /// multiplies the quotient by the weight of each edge. The quotient is
    /// subnormal if the sum is large, and is then wrong by up to 2^-150. The
    /// product is wrong by that error times the weight, which is at most 2^-86
    /// for a weight of [`Self::LARGEST_PAGERANK_FLOAT`]. In `DOUBLE`, the
    /// largest weight gives an error of at most 2^-51.
    ///
    /// No weight is larger than `sum`.
    fn ensure_not_too_large(&self, sum: f64) -> Result<()> {
        let limit = Self::LARGEST_PAGERANK_FLOAT;
        if self.value_type == WeightType::Double || sum <= limit || self.max()?.is_none_or(|max| max <= limit) {
            return Ok(());
        }
        let problem = format!(
            "a weight above {}, too large for full precision in FLOAT, with which the function can compute wrong scores",
            self.value_type.shortest(limit),
        );
        Err(self.rejected(WEIGHT_OUT_OF_RANGE, problem, Remedy::CAST_WEIGHT_TO_DOUBLE))
    }

    /// 2^64.
    const LARGEST_PAGERANK_FLOAT: f64 = 18_446_744_073_709_551_616.0;
}

/// Rejects duplicate edges whose weights are finite and have an infinite sum,
/// for the function of `spec`, which reads the weights. `summed` holds one row
/// with the sum for each distinct `keys` value of `edges`.
///
/// The check of the graph input sees only the sums, and would report an
/// infinite weight that the caller did not supply. One reduction passes weights
/// whose mean is finite. Otherwise the pairs are counted, because a weight that
/// is not finite also gives such a sum: more of these sums than of the pairs
/// that explain them means that finite weights overflowed.
///
/// Every function except the minimum spanning tree rejects a negative or NaN
/// weight in the check of the graph input, so only the sums of `Infinity` count
/// here. A minimum spanning tree accepts every weight, but not both infinities
/// for one pair, whose sum is NaN.
pub(in crate::exec) fn validate_summed_duplicate_weights(
    runtime: &Runtime,
    spec: &GraphAlgorithmSpec,
    keys: &[&str],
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
    let pairs = |frame: &DataFrame, predicate: Expr| {
        let any = DropDuplicatesOptions::builder().keep(DuplicateKeepOption::KeepAny).build();
        frame
            .on(runtime.exec())
            .filter_expr(predicate)
            .and_then(|rows| rows.select(keys)?.on(runtime.exec()).drop_duplicates(any))
            .map(|pairs| pairs.num_rows())
            .map_err(|error| {
                cudf_query_error(EDGE_WEIGHTS_OPERATION, "failed to check the sums of duplicate edges", error)
                    .with_fact("column", weight)
            })
    };
    let equals = |value: f64| match sums.value_type {
        WeightType::Float => col(weight).eq(lit(value as f32)),
        WeightType::Double => col(weight).eq(lit(value)),
    };
    let positive = || equals(f64::INFINITY);
    let negative = || equals(f64::NEG_INFINITY);
    let nan = || col(weight).ne(col(weight));
    let overflowed = if spec.algorithm == GraphAlgorithm::MinimumSpanningTree {
        let with_positive = pairs(edges, positive())?;
        let with_negative = pairs(edges, negative())?;
        if with_positive + with_negative > pairs(edges, positive() | negative())? {
            return Err(sums.rejected(
                WEIGHT_OUT_OF_RANGE,
                "duplicate edges with the weights Infinity and -Infinity, which have no sum",
                Remedy::sentence("filter out or transform the edges whose weight is infinite"),
            ));
        }
        // A pair with a NaN weight has the sum NaN. Every other pair with an
        // infinite weight has that infinity as its sum, or NaN if its finite
        // weights overflowed in the other direction.
        let with_nan = pairs(edges, nan())?;
        pairs(summed, nan())? > with_nan
            || pairs(summed, positive())? > pairs(edges, positive() | nan())? - with_nan
            || pairs(summed, negative())? > pairs(edges, negative() | nan())? - with_nan
    } else {
        pairs(summed, positive())? > pairs(edges, positive())?
    };
    if !overflowed {
        return Ok(());
    }
    let problem =
        format_args!("weights whose sum over duplicate edges is too large for {}", sums.value_type.sql_name());
    Err(sums.rejected(WEIGHT_SUM_OVERFLOW, problem, sums.overflow_remedy()))
}

fn max_value(values: &SeriesOps<'_>, value_type: WeightType) -> cudf::Result<Option<f64>> {
    Ok(match value_type {
        WeightType::Float => values.max_value::<f32>()?.map(f64::from),
        WeightType::Double => values.max_value::<f64>()?,
    })
}

/// The largest of `values` below `bound`. Copies the values below it.
fn max_value_below(
    values: &SeriesOps<'_>,
    runtime: &Runtime,
    value_type: WeightType,
    bound: f64,
) -> cudf::Result<Option<f64>> {
    max_value(&values.filter(&below(values, value_type, bound)?)?.on(runtime.exec()), value_type)
}

fn below(values: &SeriesOps<'_>, value_type: WeightType, bound: f64) -> cudf::Result<Series> {
    match value_type {
        WeightType::Float => values.lt_scalar(bound as f32),
        WeightType::Double => values.lt_scalar(bound),
    }
}

/// Checks the weights of `edges` against the values the call accepts.
///
/// Reductions decide it without an allocation per edge, except that the weights
/// above zero are copied if the smallest one is zero. The sum, like the sum of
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
    let runtime = context.runtime()?;
    let weights = SummedColumn::weights(&runtime, spec, edges, weight)?;
    let sum = weights.sum()?;
    let min = weights.ensure_not_negative(sum)?;
    let (total_name, total) = match domain {
        GraphWeightDomain::Any | GraphWeightDomain::NonNegative => return Ok(()),
        GraphWeightDomain::NonNegativeFiniteSum => ("sum", sum),
        GraphWeightDomain::NonNegativeFiniteSumOfSquares => ("sum of squares", weights.sum_of_squares()?),
    };
    if !total.is_finite() {
        if weights.max()?.is_some_and(f64::is_infinite) {
            return Err(weights.infinite());
        }
        let problem = format_args!("weights whose {total_name} is too large for {}", weights.value_type.sql_name());
        return Err(weights.rejected(WEIGHT_SUM_OVERFLOW, problem, weights.overflow_remedy()));
    }
    // A ForceAtlas2 weight that is almost zero attracts as little as zero does.
    if spec.algorithm == GraphAlgorithm::ForceAtlas2 {
        return Ok(());
    }
    if matches!(spec.algorithm, GraphAlgorithm::PageRank | GraphAlgorithm::PersonalizedPageRank) {
        weights.ensure_not_too_large(sum)?;
    }
    weights.ensure_not_too_small(min)
}

/// Checks the personalization `values`, which the caller supplied under the
/// name `field`, and scales them so that their maximum is in `[1, 2)`.
///
/// cuGraph divides the values by their sum in the type of the graph weights.
/// The scores do not depend on a common factor, and a power of two changes no
/// digit of a value. After the scaling, the cast to the type of the weights
/// keeps the ratios, and the sum is finite in either type. Only a value far
/// below the maximum, which has no effect on a score, can round to zero.
pub(super) fn scaled_personalization_values(
    runtime: &Runtime,
    spec: &GraphAlgorithmSpec,
    field: &str,
    values: Series,
) -> Result<Series> {
    let dtype = values.dtype().map_err(|error| {
        cudf_query_error(PERSONALIZATION_OPERATION, "failed to inspect the personalization value type", error)
            .with_fact("column", field)
    })?;
    let column = SummedColumn {
        spec,
        runtime,
        operation: PERSONALIZATION_OPERATION,
        relation_role: PERSONALIZATION,
        field,
        noun: "value",
        values,
        value_type: WeightType::from_dtype(dtype),
    };
    column.ensure_not_negative(column.sum()?)?;
    let Some(max) = column.max()? else {
        return Ok(column.values);
    };
    if max.is_infinite() {
        return Err(column.infinite());
    }
    if max == 0.0 {
        return Err(column.rejected(
            WEIGHT_OUT_OF_RANGE,
            "no value above zero, so no vertex has a share of the restarts",
            Remedy::coded("provide_positive_value", "give at least one row a value above zero"),
        ));
    }
    let [first, second] = factors_to_unit_range(max);
    column.reduce(|values| match column.value_type {
        WeightType::Float => values.mul_scalar(first as f32)?.on(runtime.exec()).mul_scalar(second as f32),
        WeightType::Double => values.mul_scalar(first)?.on(runtime.exec()).mul_scalar(second),
    })
}

/// Two powers of two whose product brings `max`, a finite number above zero,
/// into `[1, 2)`. The product itself can be too large for the type of `max`.
fn factors_to_unit_range(max: f64) -> [f64; 2] {
    const EXPONENT_BIAS: i32 = f64::MAX_EXP - 1;
    // A subnormal number has no exponent bits of its own.
    const TO_NORMAL: i32 = f64::MANTISSA_DIGITS as i32;
    let (normal, shift) =
        if max < f64::MIN_POSITIVE { (max * f64::from(TO_NORMAL).exp2(), TO_NORMAL) } else { (max, 0) };
    let exponent = (normal.to_bits() >> (f64::MANTISSA_DIGITS - 1)) as i32 - EXPONENT_BIAS - shift;
    let first = -exponent / 2;
    [first, -exponent - first].map(|exponent| f64::from(exponent).exp2())
}

/// Largest number of times that an SSSP search raises its distance threshold.
///
/// A step that finds no vertex takes about 60 microseconds on an RTX PRO 6000.
/// Among 1,002 vertices with 1,000,002 edges, the search for a vertex near the
/// last step takes 31 to 35 s, and twice the steps take about 65 s, for `FLOAT`
/// and `DOUBLE` weights alike. Each edge of a path takes time besides, so a
/// search along a path of 200,000 edges took 99 s with fewer steps.
///
/// cuGraph can take [`SsspWeights::sum_error_factor`] times as many steps to
/// the same distance, which [`SsspWeights::max_steps`] keeps below the 2^23
/// steps after which a `FLOAT` threshold stops changing.
const MAX_STEPS: u32 = 1 << 19;

/// Weights of one SSSP call, read before graph construction takes the edges.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsspWeights {
    /// Whether the call has no weights, so that every edge has the weight 1.
    unit: bool,
    /// Whether cuGraph renumbers the vertices of the graph.
    renumbered: bool,
    weight_type: WeightType,
    edges: usize,
    /// The sum of the weights, added in `f64` for either type.
    sum: f64,
    /// The cutoff of the call in the type of the weights.
    cutoff: Option<f64>,
    /// Largest finite weight below the cutoff. cuGraph drops every distance
    /// that is not below it, so the search never uses a heavier edge. `None`
    /// when it uses no edge.
    heaviest: Option<f64>,
    has_infinite: bool,
    /// Whether a `FLOAT` weight is above zero and below the smallest normal
    /// number.
    has_subnormal: bool,
}

impl SsspWeights {
    /// Reads the weights of `edges`.
    pub(super) fn read(
        context: &ExecutionContext,
        spec: &GraphAlgorithmSpec,
        edges: &DataFrame,
        cutoff: Option<f64>,
    ) -> Result<Self> {
        let Some(weight) = spec.edge_columns.weight.as_deref() else {
            return Ok(Self::unit(spec.graph_options.renumber, edges.num_rows(), cutoff));
        };
        let runtime = context.runtime()?;
        let weights = SummedColumn::weights(&runtime, spec, edges, weight)?;
        let weight_type = weights.value_type;
        let cutoff = cutoff.map(|cutoff| weight_type.round(cutoff));
        let bound = cutoff.unwrap_or(f64::INFINITY);
        let max = weights.max()?;
        let heaviest = if max.is_some_and(|max| max >= bound) { weights.max_below(bound)? } else { max };
        let smallest_normal = weight_type.smallest_normal();
        let has_subnormal = weight_type == WeightType::Float
            && weights.min()?.is_some_and(|min| min < smallest_normal)
            && weights.max_below(smallest_normal)?.is_some_and(|max| max > 0.0);
        Ok(Self {
            unit: false,
            renumbered: spec.graph_options.renumber,
            weight_type,
            edges: edges.num_rows(),
            sum: weights.sum_in_double()?,
            cutoff,
            heaviest,
            has_infinite: max == Some(f64::INFINITY),
            has_subnormal,
        })
    }

    /// The weights of a graph without weights. `cugraph_sssp` gives each edge
    /// the weight 1, in the `FLOAT` type that `cugraph_graph_create_sg` selects
    /// for such a graph.
    ///
    /// The step is 32 divided by the mean degree, so it is never zero. The
    /// farthest vertex is nearer than the number of vertices, so only a graph
    /// with more than 32 times [`MAX_STEPS`] edges can need more steps.
    fn unit(renumbered: bool, edges: usize, cutoff: Option<f64>) -> Self {
        let weight_type = WeightType::Float;
        let cutoff = cutoff.map(|cutoff| weight_type.round(cutoff));
        Self {
            unit: true,
            renumbered,
            weight_type,
            edges,
            sum: edges as f64,
            cutoff,
            heaviest: (edges > 0 && cutoff.is_none_or(|cutoff| cutoff > 1.0)).then_some(1.0),
            has_infinite: false,
            has_subnormal: false,
        }
    }

    /// The search of a graph with these edges and `vertices`, or a rejection of
    /// weights with which it could not advance.
    pub(super) fn search(self, spec: &GraphAlgorithmSpec, vertices: usize) -> Result<SsspSearch> {
        if let Some((problem, remedy)) = self.obstacle(vertices) {
            return Err(rejected_edge_weights(spec, "distance_step_too_small", problem, remedy));
        }
        let step = self.distance_step(vertices);
        Ok(SsspSearch { weights: self, vertices, step, reach: self.reach(step) })
    }

    fn reach(self, step: f64) -> f64 {
        (step * self.max_steps()).min(self.weight_type.max())
    }

    /// The exact sum of the weights is at most this many times the sum that
    /// cuGraph computes.
    ///
    /// cuGraph adds the weights in an order of its own. No weight is negative,
    /// so each addition of two `FLOAT` numbers loses at most 2^-24 of the final
    /// sum, and `n` additions in a row lose at most `n * 2^-24` of it. In a
    /// renumbered graph, the edges of a large vertex are shared by 128 threads,
    /// and one number takes the sums of all blocks of 128 vertices. An edge list
    /// of at most 2^31 rows then goes through at most about 2^24 additions in a
    /// row. Without renumbering, one thread adds all edges of a vertex, which
    /// can be every edge. `DOUBLE` additions lose too little to matter. A sum
    /// that is too large ends the search sooner and does no harm.
    fn sum_error_factor(self) -> f64 {
        const FLOAT_ADDITIONS: f64 = 16_777_216.0;
        if self.renumbered || self.weight_type == WeightType::Double {
            2.0
        } else {
            (1.0 + self.edges as f64 / FLOAT_ADDITIONS).max(2.0)
        }
    }

    /// [`MAX_STEPS`], or fewer for a graph that is not renumbered and has more
    /// than 117 million edges. cuGraph needs at most 2^22 steps for them.
    fn max_steps(self) -> f64 {
        const CUGRAPH_STEPS: f64 = 4_194_304.0;
        f64::from(MAX_STEPS).min((CUGRAPH_STEPS / self.sum_error_factor()).floor())
    }

    /// What can keep the search from advancing, and the change that prevents it.
    ///
    /// cuGraph raises a distance threshold by a fixed step until it passes
    /// every distance found, and the loop has no other exit. With a step of
    /// zero it runs forever.
    ///
    /// The mean weight and the step of cuGraph can be smaller than the ones here
    /// by [`Self::sum_error_factor`]. Twice that above the smallest normal
    /// number, they stay normal after the rounding of the divisions, so no
    /// rounding can make the step zero.
    fn obstacle(self, vertices: usize) -> Option<(String, Remedy)> {
        self.heaviest?;
        let least = 2.0 * self.sum_error_factor() * self.weight_type.smallest_normal();
        let type_name = self.weight_type.sql_name();
        let [mean, step] = [self.mean_weight(), self.distance_step(vertices)];
        let problem = if self.sum == 0.0 {
            "a mean weight of zero, so the search, which advances by a multiple of the mean weight, does not end"
                .to_owned()
        } else if self.has_subnormal {
            format!(
                "a weight between zero and {:e}, the smallest normal FLOAT, which cuGraph can add as zero, so the \
                 search may not end",
                f32::MIN_POSITIVE
            )
        } else if mean.min(step) < least {
            let [mean, step] = [mean, step].map(|value| self.weight_type.shortest(value));
            format!(
                "a mean weight of {mean}, which makes the search advance by {step}, too close to zero in {type_name}, \
                 so the search may not end"
            )
        } else {
            return None;
        };
        Some((problem, self.obstacle_remedy(vertices)))
    }

    /// The change after which the search advances and reaches every distance,
    /// or every distance below the cutoff that the change names.
    fn obstacle_remedy(self, vertices: usize) -> Remedy {
        // Large enough for the smallest DOUBLE, and small enough for the
        // largest sum that has a step close to zero.
        const FACTOR: f64 = 1e100;

        if self.sum == 0.0 {
            return Remedy::sentence("use cugraph_bfs, which ignores weights, to find the reachable vertices");
        }
        let cutoff_is_within_reach = || self.cutoff.is_some_and(|cutoff| cutoff <= self.reach_in_double(vertices));
        match self.weight_type {
            WeightType::Float if self.sum_is_within_reach(vertices) || cutoff_is_within_reach() => {
                Remedy::CAST_WEIGHT_TO_DOUBLE
            },
            WeightType::Double if self.sum_is_within_reach(vertices) => Remedy::SCALE_WEIGHTS_UP,
            WeightType::Float => Remedy {
                code: None,
                text: Cow::Owned(format!(
                    "cast the weight column to DOUBLE, and set a cutoff of at most {}",
                    self.cutoff_in_double(vertices)
                )),
            },
            WeightType::Double => {
                let scaled = Self { sum: self.sum * FACTOR, ..self };
                Remedy {
                    code: None,
                    text: Cow::Owned(format!(
                        "multiply every weight by {FACTOR:e}, and set a cutoff of at most {}",
                        scaled.cutoff_in_double(vertices)
                    )),
                }
            },
        }
    }

    /// Whether the largest number of steps goes past the sum of the weights, and so past
    /// every distance.
    ///
    /// A step is `32 * sum * vertices / edges^2`, so the size of the weights
    /// does not matter, and neither a cast nor a common factor changes the
    /// answer. An infinite weight makes the step infinite.
    fn sum_is_within_reach(self, vertices: usize) -> bool {
        let edges = self.edges as f64;
        self.has_infinite || edges * edges / (32.0 * vertices as f64) < self.max_steps()
    }

    fn reach_in_double(self, vertices: usize) -> f64 {
        let double = Self { weight_type: WeightType::Double, ..self };
        double.reach(double.distance_step(vertices))
    }

    /// A cutoff that a call with these weights in `DOUBLE` can reach. It is
    /// slightly below the reach, because the sum of that call can differ in its
    /// last digits.
    fn cutoff_in_double(self, vertices: usize) -> String {
        format!("{:.3e}", self.reach_in_double(vertices) * 0.99)
    }

    fn mean_weight(self) -> f64 {
        let max = self.weight_type.max();
        let sum = if self.has_infinite || self.sum > self.sum_error_factor() * max {
            f64::INFINITY
        } else {
            self.sum.min(max)
        };
        self.weight_type.round(self.weight_type.round(sum) / self.weight_type.round(self.edges as f64))
    }

    /// The amount by which cuGraph raises the threshold, with the operations of
    /// `detail::sssp` in its `sssp_impl.cuh`: 32 times the mean weight, divided
    /// by the mean degree.
    ///
    /// cuGraph's own step is infinite, or at least this one divided by
    /// [`Self::sum_error_factor`]. Its sum can overflow or stay finite if the sum of
    /// finite weights is near the largest value of the type. Such a sum counts
    /// as the largest value here, and as infinite only if it is so large that
    /// cuGraph's sum is infinite too. The `FLOAT` atomic with which cuGraph adds
    /// partial sums replaces a subnormal number by zero, and [`Self::obstacle`]
    /// rejects the weights that can give one.
    fn distance_step(self, vertices: usize) -> f64 {
        let round = |value| self.weight_type.round(value);
        let mean_degree = round(round(self.edges as f64) / round(vertices as f64));
        round(round(32.0 * self.mean_weight()) / mean_degree)
    }
}

fn rejected_edge_weights(
    spec: &GraphAlgorithmSpec,
    reason: &'static str,
    problem: impl Display,
    remedy: Remedy,
) -> QueryError {
    let problem = format_args!("the edges relation has {problem}");
    let error =
        rejected_call(spec, EDGE_WEIGHTS_OPERATION, reason, problem, remedy).with_fact("relation_role", "edges");
    match spec.edge_columns.weight.as_deref() {
        Some(field) => error.with_fact("field", field),
        None => error,
    }
}

/// An SSSP search that ends after at most [`MAX_STEPS`] steps.
///
/// cuGraph drops a distance that is not below its cutoff, and the distances
/// below it are exact. The search therefore gets the smaller of the cutoff of
/// the call and `reach`, and [`Self::ensure_complete`] decides afterwards
/// whether `reach` dropped a distance that the call asked for.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsspSearch {
    weights: SsspWeights,
    vertices: usize,
    /// The amount by which each step raises the distance threshold.
    step: f64,
    /// The distance after [`MAX_STEPS`] steps, or the largest value of the
    /// weight type, which cuGraph returns for a vertex that is not reached.
    reach: f64,
}

impl SsspSearch {
    /// The cutoff for cuGraph.
    pub(super) fn cutoff(self) -> f64 {
        self.weights.cutoff.map_or(self.reach, |cutoff| cutoff.min(self.reach))
    }

    fn drops_only_what_the_call_drops(self) -> bool {
        self.weights.heaviest.is_none() || self.weights.cutoff.is_some_and(|cutoff| cutoff <= self.reach)
    }

    /// Rejects the call if the search may have missed a distance.
    ///
    /// `distances` holds the distance of every vertex. `vertices_with_a_path`
    /// counts the vertices that a search without weights reaches, and runs only
    /// if the distances leave the question open. A vertex whose distance is
    /// below `reach` always gets it, so the search missed none if it reached
    /// every vertex that has a path.
    pub(super) fn ensure_complete(
        self,
        runtime: &Runtime,
        spec: &GraphAlgorithmSpec,
        distances: &Series,
        vertices_with_a_path: impl FnOnce() -> Result<usize>,
    ) -> Result<()> {
        if self.drops_only_what_the_call_drops() {
            return Ok(());
        }
        let weight_type = self.weights.weight_type;
        let read_error =
            |error| cudf_query_error(EDGE_WEIGHTS_OPERATION, "failed to read the distances of an SSSP result", error);
        let distances = distances.on(runtime.exec());
        let farthest =
            max_value_below(&distances, runtime, weight_type, weight_type.max()).map_err(read_error)?.unwrap_or(0.0);
        if self.finds_every_distance(farthest) {
            return Ok(());
        }
        let reached = below(&distances, weight_type, weight_type.max())
            .and_then(|reached| reached.on(runtime.exec()).sum_value::<i64>())
            .map_err(read_error)?;
        let with_a_path = vertices_with_a_path()?;
        if usize::try_from(reached).is_ok_and(|reached| reached == with_a_path) {
            return Ok(());
        }
        let (reason, problem, remedy) = self.shortfall();
        Err(rejected_edge_weights(spec, reason, problem, remedy))
    }

    /// Whether `farthest`, the largest distance found, shows that `reach`
    /// dropped nothing. Every distance that cuGraph computes is at most
    /// `farthest` plus the heaviest edge.
    fn finds_every_distance(self, farthest: f64) -> bool {
        let SsspWeights { weight_type, heaviest, .. } = self.weights;
        self.drops_only_what_the_call_drops() || weight_type.round(farthest + heaviest.unwrap_or(0.0)) < self.reach
    }

    /// The reason, the problem and the remedy of a call whose search reached
    /// fewer vertices than have a path from the source.
    ///
    /// A cutoff and an infinite weight also leave out vertices that have one,
    /// so with either the search may have missed nothing. A cutoff within the
    /// reach is sufficient in every case.
    fn shortfall(self) -> (&'static str, String, Remedy) {
        let Self { weights, vertices, step, reach } = self;
        let SsspWeights { unit, weight_type, cutoff, has_infinite, .. } = weights;
        let is = if cutoff.is_none() && !has_infinite { "is" } else { "may be" };
        let [step, reach_text] = [step, reach].map(|value| weight_type.shortest(value));
        if reach == weight_type.max() {
            let remedy = match weight_type {
                WeightType::Float if weights.sum_is_within_reach(vertices) => Remedy::CAST_WEIGHT_TO_DOUBLE,
                // The reach of finite weights is this large only if their sum
                // is within it.
                WeightType::Double => Remedy::SCALE_WEIGHTS_DOWN,
                WeightType::Float => {
                    Remedy { code: None, text: Cow::Owned(format!("set a cutoff of at most {reach_text}")) }
                },
            };
            let problem = format!("weights whose sum over a path {is} too large for {}", weight_type.sql_name());
            return (WEIGHT_SUM_OVERFLOW, problem, remedy);
        }
        let (cause, remedy) = if unit {
            let remedy =
                "use cugraph_bfs, which counts the edges of the same paths, or set a cutoff of at most that distance";
            ("paths that are too long for its mean number of edges per vertex", remedy)
        } else {
            ("weights too far apart", "set a cutoff of at most that distance")
        };
        let problem = format!(
            "{cause}: the search ends after {} steps of {step}, and a reachable vertex {is} at a distance of \
             {reach_text} or more",
            weights.max_steps()
        );
        ("distance_step_too_small", problem, Remedy::sentence(remedy))
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_STEPS, SsspSearch, SsspWeights, WeightType, factors_to_unit_range};

    const DENSE_VERTICES: usize = 1_002;

    /// 1,000,000 zero weights among 1,000 vertices and a path of two edges with
    /// the weight 0.75.
    const DENSE: SsspWeights = SsspWeights {
        unit: false,
        renumbered: true,
        weight_type: WeightType::Float,
        edges: 1_000_002,
        sum: 1.5,
        cutoff: None,
        heaviest: Some(0.75),
        has_infinite: false,
        has_subnormal: false,
    };

    fn search(weights: SsspWeights, vertices: usize) -> SsspSearch {
        assert!(weights.obstacle(vertices).is_none(), "{weights:?}");
        let step = weights.distance_step(vertices);
        SsspSearch { weights, vertices, step, reach: weights.reach(step) }
    }

    /// Raising the threshold must change it in every step that a search can
    /// take, or the search does not end.
    #[test]
    fn every_step_within_reach_raises_a_float_threshold() {
        for step in [1.0_f32, 1.0_f32.next_up(), 1.5, 2.0_f32.next_down(), 4.8e-8, f32::from_bits(1)] {
            let mut threshold = step;
            for _ in 0..MAX_STEPS {
                let next = threshold + step;
                assert!(next > threshold, "{step:e} {threshold:e}");
                threshold = next;
            }
            // The rounding of the additions leaves the end near the reach.
            let reach = step * MAX_STEPS as f32;
            assert!((threshold / reach - 1.0).abs() < 0.1, "{step:e}: {threshold:e} {reach:e}");
        }
    }

    #[test]
    fn sssp_rejects_weights_with_which_the_threshold_does_not_move() {
        const CAST: &str = "cast the weight column to DOUBLE";
        const CAST_AND_CUT: &str = "cast the weight column to DOUBLE, and set a cutoff of at most 2.332e-47";
        const MULTIPLY_AND_CUT: &str = "multiply every weight by 1e100, and set a cutoff of at most 8.223e-226";
        const BFS: &str = "use cugraph_bfs, which ignores weights, to find the reachable vertices";
        const MULTIPLY: &str = "multiply every weight by the same large number";
        const ZERO: &str = "a mean weight of zero";
        let double = WeightType::Double;
        let tiny = f64::from(f32::from_bits(1));
        let cycle = |sum: f64| SsspWeights { edges: 4, sum, heaviest: Some(sum), ..DENSE };
        for (weights, vertices, expected) in [
            (DENSE, DENSE_VERTICES, None),
            // No edge is below the cutoff.
            (SsspWeights { heaviest: None, ..cycle(0.0) }, 4, None),
            (cycle(1e-36), 4, None),
            (SsspWeights { has_subnormal: true, ..cycle(1e-30) }, 4, Some(("the smallest normal FLOAT", CAST))),
            (cycle(f64::from(f32::MIN_POSITIVE)), 4, Some(("a mean weight of 2.938736e-39, ", CAST))),
            (cycle(0.0), 4, Some((ZERO, BFS))),
            // The cast leaves the heaviest edge out of reach.
            (
                SsspWeights { sum: tiny, heaviest: Some(tiny), ..DENSE },
                DENSE_VERTICES,
                Some(("advance by 0, too close to zero in FLOAT", CAST_AND_CUT)),
            ),
            // The cutoff of the call is within reach after the cast.
            (
                SsspWeights { sum: tiny, heaviest: Some(tiny), cutoff: Some(0.0), ..DENSE },
                DENSE_VERTICES,
                Some(("too close to zero in FLOAT", CAST)),
            ),
            (SsspWeights { weight_type: double, ..cycle(f64::from_bits(1)) }, 4, Some(("in DOUBLE", MULTIPLY))),
            (
                SsspWeights { weight_type: double, sum: f64::from_bits(1), ..DENSE },
                DENSE_VERTICES,
                Some(("too close to zero in DOUBLE", MULTIPLY_AND_CUT)),
            ),
        ] {
            let obstacle = weights.obstacle(vertices);
            let Some((problem, remedy)) = expected else {
                assert!(obstacle.is_none(), "{weights:?}: {obstacle:?}");
                continue;
            };
            let (found, change) = obstacle.expect(problem);
            let does_not_end = ["may not end", "does not end"].iter().any(|text| found.contains(text));
            assert!(found.contains(problem) && does_not_end, "{weights:?}: {found}");
            assert_eq!(change.text, remedy, "{weights:?}");
        }
    }

    /// A sum of cuGraph that is half as large, or that overflows although the
    /// sum here does not, must not decide whether a search ends.
    #[test]
    fn sssp_does_not_depend_on_the_rounding_of_the_sum() {
        // The step of cuGraph is zero for one of the first two edge counts and
        // not for the others.
        for (edges, vertices, sum) in [
            (17_895_704, 37_283, 16.0_f64 * 1.175_494_911_341_673_2e-38),
            (17_895_696, 37_283, 16.0 * 1.175_494_911_341_673_2e-38),
            (35_791_428, 74_566, 32.0 * 1.175_495_471_861_059e-38),
            (35_791_400, 74_566, 32.0 * 1.175_495_471_861_059e-38),
        ] {
            for sum in [sum / 2.0, sum.next_down(), sum, sum.next_up(), sum * 2.0] {
                let weights = SsspWeights { edges, sum, heaviest: Some(1.2e-38), ..DENSE };
                assert!(weights.obstacle(vertices).is_some(), "{edges} {sum:e}");
            }
        }
        // A step that is accepted stays normal if the sum is half as large.
        for weight_type in [WeightType::Float, WeightType::Double] {
            let accepted = |sum: f64| SsspWeights { weight_type, edges: 4, sum, ..DENSE }.obstacle(4).is_none();
            let least = 16.0 * weight_type.smallest_normal();
            assert!(accepted(least) && !accepted(least * 0.999), "{weight_type:?}");
        }

        // One thread can add all edges of a graph that is not renumbered. The
        // steps of cuGraph stay below the 2^23 that a threshold can take.
        for edges in [1_000, 1 << 24, 1 << 28, i32::MAX as usize] {
            let weights = |weight_type| SsspWeights { renumbered: false, weight_type, edges, sum: 1.0, ..DENSE };
            let float = weights(WeightType::Float);
            let longest_sum = edges as f64 / 24.0_f64.exp2();
            assert!(float.sum_error_factor() > longest_sum, "{edges}");
            assert!(float.max_steps() * float.sum_error_factor() <= 22.0_f64.exp2(), "{edges}");
            assert_eq!(weights(WeightType::Double).max_steps(), f64::from(MAX_STEPS));
        }
        assert_eq!(SsspWeights { edges: i32::MAX as usize, ..DENSE }.max_steps(), f64::from(MAX_STEPS));

        // The sum of cuGraph can be the largest FLOAT or infinite.
        let two_to_128 = 128.0_f64.exp2();
        let large = |sum| SsspWeights { edges: 4_000_065, sum, heaviest: Some(127.0_f64.exp2()), ..DENSE };
        let at_the_limit = search(large(f64::from(f32::MAX)), 2_065);
        assert!(at_the_limit.reach < 127.0_f64.exp2(), "{at_the_limit:?}");
        for sum in [two_to_128 * (1.0 - 25.0_f64.exp2().recip()), two_to_128, two_to_128 * 1.001, two_to_128 * 1.9] {
            let search = search(large(sum), 2_065);
            assert_eq!((search.step, search.reach), (at_the_limit.step, at_the_limit.reach), "{sum:e}");
        }
        // It is infinite for certain.
        assert_eq!(search(large(two_to_128 * 2.0), 2_065).reach, f64::from(f32::MAX));
        let double = SsspWeights { weight_type: WeightType::Double, ..large(f64::INFINITY) };
        assert!(search(double, 2_065).step.is_finite());
    }

    /// The largest distance found, the heaviest edge and the cutoff decide
    /// whether a search that stopped at its reach needs a second one.
    #[test]
    fn sssp_finds_every_distance_when_none_was_out_of_reach() {
        let float_max = f64::from(f32::MAX);
        // A step of 4.8e-8, and a reach of about 0.0252.
        let reach = search(DENSE, DENSE_VERTICES).reach;
        assert!((0.025..0.026).contains(&reach), "{reach}");
        let edge =
            |weight_type, weight| SsspWeights { weight_type, edges: 2, sum: weight, heaviest: Some(weight), ..DENSE };
        let dense = |cutoff, heaviest| SsspWeights { cutoff, heaviest, ..DENSE };
        for (weights, vertices, farthest, expected) in [
            (DENSE, DENSE_VERTICES, 0.0, false),
            (SsspWeights { weight_type: WeightType::Double, ..DENSE }, DENSE_VERTICES, 0.0, false),
            (dense(None, Some(0.02)), DENSE_VERTICES, 0.005, true),
            (dense(None, Some(0.02)), DENSE_VERTICES, 0.006, false),
            (dense(Some(reach), Some(0.02)), DENSE_VERTICES, 0.02, true),
            (dense(Some(1.0), Some(0.75)), DENSE_VERTICES, 0.0, false),
            (dense(Some(0.5), Some(0.0)), DENSE_VERTICES, 0.0, true),
            (dense(Some(0.5), None), DENSE_VERTICES, 0.0, true),
            // The largest value marks a vertex that is not reached.
            (edge(WeightType::Float, float_max), 3, 0.0, false),
            (edge(WeightType::Float, 3e38), 3, 3e38, false),
            (edge(WeightType::Double, f64::MAX), 3, 0.0, false),
            (edge(WeightType::Double, 3e38), 3, 3e38, true),
            // An infinite weight makes every step infinite and is no edge.
            (SsspWeights { sum: f64::INFINITY, has_infinite: true, ..edge(WeightType::Float, 1.0) }, 3, 1.0, true),
            (SsspWeights { sum: f64::INFINITY, has_infinite: true, ..edge(WeightType::Float, 3e38) }, 3, 3e38, false),
            // A clique of 6,000 vertices and a path of 6,200 edges. Its end is
            // at 6,201, and the reach is about 5,685.
            (SsspWeights::unit(true, 36_006_200, None), 12_200, 5_683.0, true),
            (SsspWeights::unit(true, 36_006_200, None), 12_200, 5_685.0, false),
            (SsspWeights::unit(true, 36_006_200, Some(5_000.0)), 12_200, 4_999.0, true),
            (SsspWeights::unit(true, 36_006_200, Some(6_000.0)), 12_200, 5_685.0, false),
            // Every edge is dropped.
            (SsspWeights::unit(true, 36_006_200, Some(1.0)), 12_200, 0.0, true),
            // The longest path of the largest graph within `MAX_STEPS`.
            (SsspWeights::unit(true, 1 << 24, None), 5_000, 4_998.0, true),
        ] {
            let search = search(weights, vertices);
            assert_eq!(search.finds_every_distance(farthest), expected, "{search:?} {farthest}");
            assert!(search.cutoff() <= search.reach && search.cutoff().is_finite(), "{search:?}");
        }
    }

    #[test]
    fn sssp_names_the_limit_that_ended_the_search() {
        let large = |weight_type: WeightType| SsspWeights {
            weight_type,
            edges: 2,
            sum: weight_type.max(),
            heaviest: Some(weight_type.max()),
            ..DENSE
        };
        let too_far = "set a cutoff of at most that distance";
        let cast = "cast the weight column to DOUBLE";
        let divide = "divide every weight by the same number";
        let dense = |weight_type, sum| SsspWeights { weight_type, sum, heaviest: Some(3e38), ..DENSE };
        let over_path = ["over a path is too large", "FLOAT"];
        let unit =
            "use cugraph_bfs, which counts the edges of the same paths, or set a cutoff of at most that distance";
        let reason = "distance_step_too_small";
        let steps = "the search ends after 524288 steps of ";
        let is = "a reachable vertex is at a distance of ";
        let may_be = "a reachable vertex may be at a distance of ";
        for (weights, vertices, reason, problem, remedy) in [
            (DENSE, DENSE_VERTICES, reason, [steps, is], too_far),
            (SsspWeights { cutoff: Some(1.0), ..DENSE }, DENSE_VERTICES, reason, [steps, may_be], too_far),
            (SsspWeights::unit(true, 36_006_200, None), 12_200, reason, [steps, is], unit),
            (SsspWeights::unit(true, 36_006_200, Some(6e3)), 12_200, reason, [steps, may_be], unit),
            (large(WeightType::Float), 3, "weight_sum_overflow", over_path, cast),
            // A cast does not bring the sum of the weights within reach.
            (
                dense(WeightType::Float, 9e38),
                DENSE_VERTICES,
                "weight_sum_overflow",
                over_path,
                "set a cutoff of at most 3.4028235e38",
            ),
            (dense(WeightType::Float, 6e38), DENSE_VERTICES, reason, [steps, is], too_far),
            (dense(WeightType::Double, f64::INFINITY), DENSE_VERTICES, reason, [steps, is], too_far),
            (
                SsspWeights { has_infinite: true, ..large(WeightType::Double) },
                3,
                "weight_sum_overflow",
                ["over a path may be too large", "DOUBLE"],
                divide,
            ),
        ] {
            let shortfall = search(weights, vertices).shortfall();
            assert_eq!((shortfall.0, &*shortfall.2.text), (reason, remedy));
            assert!(problem.iter().all(|part| shortfall.1.contains(part)), "{}", shortfall.1);
        }
    }

    #[test]
    fn personalization_factors_bring_the_maximum_into_the_unit_range() {
        for max in [1.0, 2.0_f64.next_down(), 2.0, 3e38, f64::MAX, 1e-50, f64::MIN_POSITIVE, f64::from_bits(1), 1e-310]
        {
            let [first, second] = factors_to_unit_range(max);
            assert!((1.0..2.0).contains(&(max * first * second)), "{max:e}");
        }
        // The factors of a FLOAT maximum are normal FLOAT values.
        for max in [f32::MAX, f32::from_bits(1)] {
            for factor in factors_to_unit_range(f64::from(max)) {
                assert!((factor as f32).is_normal() && f64::from(factor as f32) == factor, "{max:e}: {factor:e}");
            }
        }
    }
}
