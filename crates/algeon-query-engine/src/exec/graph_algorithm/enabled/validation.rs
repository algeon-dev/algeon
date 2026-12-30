use std::fmt::Display;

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
#[derive(Debug, Clone, Copy)]
pub(super) struct Remedy {
    /// Code of the same change in the remedy catalog of the `algeon` crate.
    code: Option<&'static str>,
    text: &'static str,
}

impl Remedy {
    const CAST_WEIGHT_TO_DOUBLE: Self = Self { code: Some("cast_to_double"), text: "cast the weight column to DOUBLE" };
    const SCALE_WEIGHTS_DOWN: Self = Self::sentence("divide every weight by the same number");
    const SCALE_WEIGHTS_UP: Self =
        Self { code: Some("scale_up_values"), text: "multiply every weight by the same large number" };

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
    /// `min` is the smallest weight. `squares` is set for cosine, which adds
    /// products of two weights. A subnormal weight or product loses digits or
    /// becomes zero, and dividing by a subnormal sum can overflow.
    fn ensure_not_too_small(&self, min: Option<f64>, squares: bool) -> Result<()> {
        let smallest = if min == Some(0.0) { self.min_above_zero()? } else { min };
        let smallest_normal = self.value_type.smallest_normal();
        let bound = if squares { smallest_normal.sqrt() } else { smallest_normal };
        if smallest.is_none_or(|smallest| smallest >= bound) {
            return Ok(());
        }
        let type_name = self.value_type.sql_name();
        let problem = format!(
            "a weight between zero and {}, {} in {type_name}, with which the function can compute wrong scores",
            self.value_type.shortest(bound),
            if squares { "whose square is too small for full precision" } else { "too small for full precision" },
        );
        // The square of the smallest FLOAT is a normal DOUBLE.
        let remedy = match self.value_type {
            WeightType::Float => Remedy::CAST_WEIGHT_TO_DOUBLE,
            WeightType::Double => Remedy::SCALE_WEIGHTS_UP,
        };
        Err(self.rejected(WEIGHT_OUT_OF_RANGE, problem, remedy))
    }
}

/// Rejects duplicate edges whose weights are finite and have an infinite sum,
/// for the function of `spec`, which reads the weights. `summed` holds one row
/// with the sum for each distinct `keys` value of `edges`.
///
/// The check of the graph input sees only the sums, and would report an
/// infinite weight that the caller did not supply. One reduction passes weights
/// whose mean is finite. Otherwise the pairs are counted: a pair with a weight
/// that is not finite has such a sum too, so more of these sums than of these
/// pairs means that finite weights overflowed.
///
/// A minimum spanning tree also accepts negative weights, whose sum can
/// overflow in the other direction, and both infinities, whose sum is NaN. The
/// other functions reject a negative weight in the check of the graph input.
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
    let accepts_negative = spec.algorithm == GraphAlgorithm::MinimumSpanningTree;
    let not_finite = || !col(weight).abs().lt(lit(f64::INFINITY));
    if pairs(summed, not_finite())? > pairs(edges, not_finite())?
        && (accepts_negative || sums.max()? == Some(f64::INFINITY))
    {
        let problem =
            format_args!("weights whose sum over duplicate edges is too large for {}", sums.value_type.sql_name());
        return Err(sums.rejected(WEIGHT_SUM_OVERFLOW, problem, sums.overflow_remedy()));
    }
    let is_nan = || col(weight).ne(col(weight));
    if accepts_negative && pairs(summed, is_nan())? > pairs(edges, is_nan())? {
        return Err(sums.rejected(
            WEIGHT_OUT_OF_RANGE,
            "duplicate edges whose weights have no sum, such as Infinity and -Infinity",
            Remedy::sentence("filter out or transform the edges whose weight is infinite"),
        ));
    }
    Ok(())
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
    weights.ensure_not_too_small(min, domain == GraphWeightDomain::NonNegativeFiniteSumOfSquares)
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
            Remedy { code: Some("provide_positive_value"), text: "give at least one row a value above zero" },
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
/// and `DOUBLE` weights alike. A `FLOAT` threshold stops changing only after
/// 2^23 steps, so every step of this range raises it.
const MAX_STEPS: u32 = 1 << 19;

/// Weights of one SSSP call, read before graph construction takes the edges.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsspWeights {
    /// Whether the call has no weights, so that every edge has the weight 1.
    unit: bool,
    weight_type: WeightType,
    edges: usize,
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
            return Ok(Self::unit(edges.num_rows(), cutoff));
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
            weight_type,
            edges: edges.num_rows(),
            sum: weights.sum()?,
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
    fn unit(edges: usize, cutoff: Option<f64>) -> Self {
        let weight_type = WeightType::Float;
        let cutoff = cutoff.map(|cutoff| weight_type.round(cutoff));
        Self {
            unit: true,
            weight_type,
            edges,
            sum: weight_type.round(edges as f64),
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
        Ok(SsspSearch { weights: self, step, reach: self.reach(step) })
    }

    fn reach(self, step: f64) -> f64 {
        (step * f64::from(MAX_STEPS)).min(self.weight_type.max())
    }

    /// What keeps the search from advancing, and the change that prevents it.
    ///
    /// cuGraph raises a distance threshold by a fixed step until it passes
    /// every distance found, and the loop has no other exit. With a step of
    /// zero it runs forever.
    fn obstacle(self, vertices: usize) -> Option<(String, Remedy)> {
        let heaviest = self.heaviest?;
        let type_name = self.weight_type.sql_name();
        let problem = if self.distance_step(vertices) == 0.0 {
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
        } else {
            return None;
        };
        Some((problem, self.obstacle_remedy(heaviest, vertices)))
    }

    /// The change after which the search can advance.
    ///
    /// Neither a cast nor a common factor changes the number of steps from zero
    /// to the heaviest edge. With too many of them, the call needs a second
    /// change if the search uses that edge.
    fn obstacle_remedy(self, heaviest: f64, vertices: usize) -> Remedy {
        if self.sum == 0.0 {
            return Remedy::sentence("use cugraph_bfs, which ignores weights, to find the reachable vertices");
        }
        if self.weight_type == WeightType::Double {
            return Remedy::sentence(
                "multiply every weight by the same number, so that their mean is not rounded to zero",
            );
        }
        let edges = self.edges as f64;
        let steps = heaviest / self.sum * edges * (edges / vertices as f64) / 32.0;
        if steps < f64::from(MAX_STEPS) {
            return Remedy::CAST_WEIGHT_TO_DOUBLE;
        }
        Remedy::sentence(
            "cast the weight column to DOUBLE, and leave out the edges with the largest weights, lower those weights, \
             or set a cutoff below them",
        )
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
    /// so with either the search may have missed nothing.
    fn shortfall(self) -> (&'static str, String, Remedy) {
        let Self { weights: SsspWeights { unit, weight_type, cutoff, has_infinite, .. }, step, reach } = self;
        let is = if cutoff.is_none() && !has_infinite { "is" } else { "may be" };
        if reach == weight_type.max() {
            let remedy = match weight_type {
                WeightType::Float => Remedy::CAST_WEIGHT_TO_DOUBLE,
                WeightType::Double => Remedy::SCALE_WEIGHTS_DOWN,
            };
            let problem = format!("weights whose sum over a path {is} too large for {}", weight_type.sql_name());
            return (WEIGHT_SUM_OVERFLOW, problem, remedy);
        }
        let [step, reach] = [step, reach].map(|value| weight_type.shortest(value));
        let (cause, remedy) = if unit {
            let remedy =
                "use cugraph_bfs, which counts the edges of the same paths, or set a cutoff of at most that distance";
            ("paths that are too long for its mean number of edges per vertex", remedy)
        } else {
            let remedy = "leave out the edges with the largest weights, lower those weights, or set a cutoff of at \
                          most that distance";
            ("weights too far apart", remedy)
        };
        let problem = format!(
            "{cause}: the search ends after {MAX_STEPS} steps of {step}, and a reachable vertex {is} at a distance of \
             {reach} or more"
        );
        let remedy = Remedy::sentence(remedy);
        ("distance_step_too_small", problem, remedy)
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
        SsspSearch { weights, step, reach: weights.reach(step) }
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
        const CAST_AND_LOWER: &str = "cast the weight column to DOUBLE, and leave out the edges with the largest \
                                      weights, lower those weights, or set a cutoff below them";
        const BFS: &str = "use cugraph_bfs, which ignores weights, to find the reachable vertices";
        const MULTIPLY: &str = "multiply every weight by the same number, so that their mean is not rounded to zero";
        let double = WeightType::Double;
        let tiny = f64::from(f32::from_bits(1));
        let cycle = |sum: f64| SsspWeights { edges: 4, sum, heaviest: Some(sum), ..DENSE };
        for (weights, vertices, expected) in [
            (DENSE, DENSE_VERTICES, None),
            // No edge is below the cutoff.
            (SsspWeights { heaviest: None, ..cycle(0.0) }, 4, None),
            (cycle(f64::from(f32::MIN_POSITIVE)), 4, None),
            (SsspWeights { has_subnormal: true, ..cycle(1e-30) }, 4, Some(("the smallest normal FLOAT", CAST))),
            (cycle(tiny), 4, Some(("a mean weight of zero in FLOAT", CAST))),
            (cycle(0.0), 4, Some(("a mean weight of zero in FLOAT", BFS))),
            // The cast leaves the heaviest edge out of reach.
            (
                SsspWeights { sum: tiny, heaviest: Some(tiny), ..DENSE },
                DENSE_VERTICES,
                Some(("a mean weight of zero", CAST_AND_LOWER)),
            ),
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
            (SsspWeights::unit(36_006_200, None), 12_200, 5_683.0, true),
            (SsspWeights::unit(36_006_200, None), 12_200, 5_685.0, false),
            (SsspWeights::unit(36_006_200, Some(5_000.0)), 12_200, 4_999.0, true),
            (SsspWeights::unit(36_006_200, Some(6_000.0)), 12_200, 5_685.0, false),
            // Every edge is dropped.
            (SsspWeights::unit(36_006_200, Some(1.0)), 12_200, 0.0, true),
            // The longest path of the largest graph within `MAX_STEPS`.
            (SsspWeights::unit(1 << 24, None), 5_000, 4_998.0, true),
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
        let too_far = "leave out the edges with the largest weights, lower those weights, or set a cutoff of at most \
                       that distance";
        let unit =
            "use cugraph_bfs, which counts the edges of the same paths, or set a cutoff of at most that distance";
        let reason = "distance_step_too_small";
        let steps = "the search ends after 524288 steps of ";
        let is = "a reachable vertex is at a distance of ";
        let may_be = "a reachable vertex may be at a distance of ";
        for (weights, vertices, reason, problem, remedy) in [
            (DENSE, DENSE_VERTICES, reason, [steps, is], too_far),
            (SsspWeights { cutoff: Some(1.0), ..DENSE }, DENSE_VERTICES, reason, [steps, may_be], too_far),
            (SsspWeights::unit(36_006_200, None), 12_200, reason, [steps, is], unit),
            (SsspWeights::unit(36_006_200, Some(6e3)), 12_200, reason, [steps, may_be], unit),
            (
                large(WeightType::Float),
                3,
                "weight_sum_overflow",
                ["over a path is too large", "FLOAT"],
                "cast the weight column to DOUBLE",
            ),
            (
                SsspWeights { has_infinite: true, ..large(WeightType::Double) },
                3,
                "weight_sum_overflow",
                ["over a path may be too large", "DOUBLE"],
                "divide every weight by the same number",
            ),
        ] {
            let shortfall = search(weights, vertices).shortfall();
            assert_eq!((shortfall.0, shortfall.2.text), (reason, remedy));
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
