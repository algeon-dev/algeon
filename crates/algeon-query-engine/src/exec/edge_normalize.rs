use std::time::Instant;

use cudf::{DataType, Expr, Runtime, Series, TypeId, ops::binary::BinaryOperator};
use query_planning::plan::{EdgeNormalizeNode, EdgeNormalizeSpec, GraphAlgorithmSpec, GraphDuplicateEdges};

#[cfg(feature = "cugraph")]
use super::graph_algorithm::validate_summed_duplicate_weights;
use super::{
    CudfAggSpec, CudfSortOptions, DataFrame, DropDuplicatesOptions, DuplicateKeepOption, Exec, ExecutionContext,
    ExecutionMetrics, GpuDataFrame, GroupByAgg, NodeId, QueryError, QueryErrorCode, Result, col, cudf_query_error, lit,
};

/// Applies `node.spec` to the edge rows that pass the null filter.
///
/// The output holds one edge per vertex pair and, for an undirected graph, the
/// reverse of every edge that is not a self loop, with the same weight and
/// edge id. The spec's [`GraphDuplicateEdges`] rule resolves edges that share a
/// pair. The output row order is unspecified.
///
/// The rule is skipped where no row can meet it: when the spec declares
/// distinct pairs and either the graph is directed or the source and
/// destination value ranges are disjoint. Disjoint ranges rule out self loops
/// and an input that holds both directions of an edge, so the input rows are
/// resolved as they are and every reverse is appended. Undirected rows with
/// overlapping ranges are first rewritten to hold the smaller endpoint as the
/// source. Both directions of an edge then have equal endpoints, and the rule
/// sees them in input order.
///
/// When both endpoint columns are Int32 or Int64, the rows to resolve are
/// packed into one `UInt64` key per edge if the key fits in 64 bits
/// ([`EdgeKeyPacking`]), and a key-only sort takes libcudf's radix path. Rows
/// with disjoint or directed endpoints pack each column over its own value
/// range. Rewritten rows pack both columns over the union of the two ranges,
/// because either column can supply the smaller endpoint. If two Int64
/// endpoints do not pack, the stable sort for `Last` orders the four 32-bit
/// words from least to most significant, starting with the destination.
/// Its two word buffers and two row-index buffers take 16 bytes per row
/// alongside the 16 bytes of endpoints, plus CUB workspace. The other rules
/// hash the endpoint columns.
///
/// Device memory for `n` input rows, before payload columns: packing holds the
/// endpoint columns and two 8-byte intermediates (32 bytes per row), or three
/// for rewritten rows (40). [`GraphDuplicateEdges::Last`] then sorts. With
/// payload columns, the radix sort holds the 8-byte key and libcudf's 28-byte
/// temporaries for an 8-byte key (index map, key copy, identity map and CUB's
/// alternate key and index buffers), and selecting the kept rows holds the key,
/// the 4-byte sorted order and a 4-byte kept-row map, plus CUB tile states of
/// under one byte per row. Without payload columns, the key is sorted by
/// value: the key, its sorted copy and CUB's alternate key buffer take 24
/// bytes per row. The other rules hold the key and a hash set of row indices.
/// Unpacking peaks at 32 bytes per row. The append that follows holds the at
/// most `n` kept rows, their reversed copies and the concatenated output, 64
/// bytes per kept row. An undirected graph outputs up to `2n` rows, so these
/// counts are at most 32 bytes per output row.
///
/// `weight_reader` is the graph algorithm that reads the weights of the output,
/// if one does. A sum of its weights that overflows their type fails the call.
pub(super) fn execute_edge_normalize(
    context: &ExecutionContext,
    node_id: NodeId,
    node: &EdgeNormalizeNode,
    weight_reader: Option<&GraphAlgorithmSpec>,
    mut input: GpuDataFrame,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let retained_normalization_source = input.take_resident_owner();
    let graph_residency = input.graph_residency().cloned();
    // The algorithm reads a bound weight and a bound edge id, and drops an edge
    // without one. Dropping it before the duplicate rule keeps it from replacing
    // or repeating an edge that has both.
    let null_filter_scope = super::edge_null_filter::EdgeNullFilterScope { weight: true, edge_id: true };
    let frame = super::edge_null_filter::filter_null_edge_rows(
        context,
        node_id,
        "graph_edge_null_filter",
        input.frame().clone(),
        &node.spec.edge_columns,
        null_filter_scope,
        metrics,
    )?;
    let timer = Instant::now();
    let exec_runtime = context.runtime()?;
    let overrides = exec_runtime.exec();
    let spec = &node.spec;
    input = GpuDataFrame::try_new_with_source_residency(project_edge_columns(frame, spec, node_id)?, &input)?;

    // Each stage replaces `input`, so the previous stage's columns are freed
    // when no other owner holds them.
    match EdgeNormalization::choose(spec, || endpoint_ranges(input.frame(), spec, node_id, overrides))? {
        EdgeNormalization::AppendReverse => append_reverse_edges(&mut input, spec, false, node_id, overrides)?,
        EdgeNormalization::ResolvePairs(packing) => {
            resolve_duplicate_edges(&mut input, spec, packing.as_ref(), false, weight_reader, node_id, &exec_runtime)?;
            append_reverse_edges(&mut input, spec, false, node_id, overrides)?;
        },
        EdgeNormalization::ResolveUnorderedPairs(packing) => {
            resolve_duplicate_edges(&mut input, spec, packing.as_ref(), true, weight_reader, node_id, &exec_runtime)?;
            append_reverse_edges(&mut input, spec, true, node_id, overrides)?;
        },
    }

    metrics.add_operator_time(timer.elapsed());
    let output = input.with_retained_normalization_source(retained_normalization_source);
    Ok(match graph_residency {
        Some(graph_residency) => output.with_graph_residency(graph_residency),
        None => output,
    })
}

fn advance(input: &mut GpuDataFrame, next: DataFrame) -> Result<()> {
    *input = GpuDataFrame::try_new_with_source_residency(next, input)?;
    Ok(())
}

/// The steps that normalize the edge rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EdgeNormalization {
    /// No row repeats a pair and none is a self loop. The reversed rows are
    /// appended when the spec adds them.
    AppendReverse,
    /// The duplicate rule resolves rows with equal `(source, destination)`,
    /// then the reversed rows are appended when the spec adds them.
    ResolvePairs(Option<EdgeKeyPacking>),
    /// The duplicate rule resolves rows with the same endpoints in either
    /// order, then the reversed rows are appended except for self loops.
    ResolveUnorderedPairs(Option<EdgeKeyPacking>),
}

impl EdgeNormalization {
    /// Chooses the steps for `spec`. `read_ranges` runs only when the choice
    /// depends on the endpoint ranges.
    fn choose(spec: &EdgeNormalizeSpec, read_ranges: impl FnOnce() -> Result<Option<EndpointRanges>>) -> Result<Self> {
        if spec.distinct_edge_pairs && !spec.add_reverse {
            return Ok(Self::AppendReverse);
        }
        Ok(match read_ranges()? {
            None if spec.add_reverse => Self::ResolveUnorderedPairs(None),
            None => Self::ResolvePairs(None),
            Some(ranges) if !spec.add_reverse => Self::ResolvePairs(ranges.packing()),
            Some(ranges) if !ranges.are_disjoint() => Self::ResolveUnorderedPairs(ranges.union_packing()),
            Some(_) if spec.distinct_edge_pairs => Self::AppendReverse,
            Some(ranges) => Self::ResolvePairs(ranges.packing()),
        })
    }
}

/// Appends the reverse of each edge when the spec adds them. A self loop is its
/// own reverse, so `skip_self_loops` leaves it out.
fn append_reverse_edges(
    input: &mut GpuDataFrame,
    spec: &EdgeNormalizeSpec,
    skip_self_loops: bool,
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<()> {
    if !spec.add_reverse {
        return Ok(());
    }
    let mut reverse = reverse_edges(input.frame(), spec, node_id)?;
    if skip_self_loops {
        let differs = col(&spec.edge_columns.source).ne(col(&spec.edge_columns.destination));
        reverse = reverse.on(overrides).filter_expr(differs).map_err(|error| {
            cudf_query_error(
                "query_engine.edge_normalize.reverse_self_loops",
                "failed to leave self loops out of the reversed edges for native edge normalization",
                error,
            )
            .with_fact("node_id", node_id)
        })?;
    }
    let expanded = input.frame().on(overrides).concat_many(&[&reverse]).map_err(|error| {
        cudf_query_error(
            "query_engine.edge_normalize.reverse_concat",
            "failed to append reverse edges for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    })?;
    advance(input, expanded)
}

/// Applies the duplicate rule to rows with equal endpoints. `unordered` counts
/// endpoints in either order as equal, and the kept rows hold the smaller one
/// as the source. A `packing` works on the packed keys instead of the endpoint
/// columns.
fn resolve_duplicate_edges(
    input: &mut GpuDataFrame,
    spec: &EdgeNormalizeSpec,
    packing: Option<&EdgeKeyPacking>,
    unordered: bool,
    weight_reader: Option<&GraphAlgorithmSpec>,
    node_id: NodeId,
    runtime: &Runtime,
) -> Result<()> {
    let overrides = runtime.exec();
    let Some(packing) = packing else {
        if unordered {
            let ordered = ordered_endpoints(input.frame(), spec, node_id, overrides)?;
            advance(input, ordered)?;
        }
        let endpoints = [spec.edge_columns.source.as_str(), spec.edge_columns.destination.as_str()];
        let resolved = apply_duplicate_rule(input.frame(), spec, &endpoints, weight_reader, node_id, runtime)?;
        return advance(input, resolved);
    };
    let keyed = packed_edge_rows(input.frame(), spec, packing, unordered, node_id, overrides)?;
    advance(input, keyed)?;
    let resolved = apply_duplicate_rule(
        input.frame(),
        spec,
        &[spec.edge_columns.source.as_str()],
        weight_reader,
        node_id,
        runtime,
    )?;
    advance(input, resolved)?;
    let unpacked = unpacked_edge_rows(input.frame(), spec, packing, node_id, overrides)?;
    advance(input, unpacked)
}

/// The edge rows with the smaller endpoint of each row as the source.
fn ordered_endpoints(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<DataFrame> {
    let order_error = |error| {
        cudf_query_error(
            "query_engine.edge_normalize.order_endpoints",
            "failed to order edge endpoints for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    };
    let source = spec.edge_columns.source.as_str();
    let destination = spec.edge_columns.destination.as_str();
    let vertex_type = frame.series(source).and_then(|series| series.dtype()).map_err(order_error)?;
    let mut columns = Vec::new();
    for (name, bound) in [(source, BinaryOperator::NullMin), (destination, BinaryOperator::NullMax)] {
        let endpoint = col(source)
            .binary_op_with_type(col(destination), bound, vertex_type)
            .eval_in(frame, overrides)
            .map_err(order_error)?;
        columns.push((name.to_owned(), endpoint));
    }
    for payload in payload_columns(spec) {
        columns.push((payload.to_owned(), col(payload).eval_in(frame, overrides).map_err(order_error)?));
    }
    DataFrame::from_series(columns).map_err(order_error)
}

/// Inclusive value ranges of the source and destination columns.
struct EndpointRanges {
    vertex_type: DataType,
    source: (i64, i64),
    destination: (i64, i64),
}

impl EndpointRanges {
    /// With disjoint ranges the input does not hold both directions of an edge
    /// and no edge is a self loop.
    fn are_disjoint(&self) -> bool {
        self.source.1 < self.destination.0 || self.destination.1 < self.source.0
    }

    /// The key of rows whose source and destination columns hold values of
    /// their own ranges.
    fn packing(&self) -> Option<EdgeKeyPacking> {
        EdgeKeyPacking::new(self.vertex_type, self.source, self.destination)
    }

    /// The key of rows whose endpoints can be in either order, so each field
    /// holds values of both ranges.
    fn union_packing(&self) -> Option<EdgeKeyPacking> {
        let union = (self.source.0.min(self.destination.0), self.source.1.max(self.destination.1));
        EdgeKeyPacking::new(self.vertex_type, union, union)
    }
}

/// Reads the endpoint ranges of Int32 or Int64 vertex columns. Other vertex
/// types and an empty input have none.
fn endpoint_ranges(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<Option<EndpointRanges>> {
    let range_error = |error| {
        cudf_query_error(
            "query_engine.edge_normalize.endpoint_range",
            "failed to read endpoint value ranges for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    };
    let source = frame.series(&spec.edge_columns.source).map_err(range_error)?;
    let destination = frame.series(&spec.edge_columns.destination).map_err(range_error)?;
    let vertex_type = source.dtype().map_err(range_error)?;
    if destination.dtype().map_err(range_error)? != vertex_type {
        return Ok(None);
    }
    let range = |series: &Series| -> cudf::Result<Option<(i64, i64)>> {
        let ops = series.on(overrides);
        let (min, max) = match vertex_type.id() {
            TypeId::Int32 => {
                let (min, max) = ops.minmax_values::<i32>()?;
                (min.map(i64::from), max.map(i64::from))
            },
            TypeId::Int64 => ops.minmax_values::<i64>()?,
            _ => return Ok(None),
        };
        Ok(min.zip(max))
    };
    let (Some(source), Some(destination)) =
        (range(&source).map_err(range_error)?, range(&destination).map_err(range_error)?)
    else {
        return Ok(None);
    };
    Ok(Some(EndpointRanges { vertex_type, source, destination }))
}

/// Packs an edge into one `UInt64` key,
/// `(source - source_low) << destination_bits | (destination - destination_low)`.
/// Each low is the minimum of the values its field holds, and the two field
/// widths sum to at most 64 bits. Both offsets fit their fields, so key order
/// is `(source, destination)` order and equal keys are equal pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EdgeKeyPacking {
    vertex_type: DataType,
    source_low: i64,
    destination_low: i64,
    destination_bits: u32,
}

impl EdgeKeyPacking {
    /// A field of `w` bits holds a range whose maximum minus minimum is below
    /// `2^w`, and a single value takes 0 bits. The destination field stays
    /// below 64 bits: a 64-bit field would shift by 64, which C++ leaves
    /// undefined and which overflows the Rust mask. A 64-bit source field
    /// leaves a 0-bit destination field and a shift of 0.
    fn new(vertex_type: DataType, source: (i64, i64), destination: (i64, i64)) -> Option<Self> {
        let width = |(low, high): (i64, i64)| u64::BITS - high.abs_diff(low).leading_zeros();
        let (source_bits, destination_bits) = (width(source), width(destination));
        (source_bits + destination_bits <= u64::BITS && destination_bits < u64::BITS).then_some(Self {
            vertex_type,
            source_low: source.0,
            destination_low: destination.0,
            destination_bits,
        })
    }

    /// libcudf evaluates each step in the common type of its operands and its
    /// `UInt64` output (`get_common_type` in the compiled binary operations).
    /// That type is `UInt64` for Int32 or Int64 columns and `UInt64` literals,
    /// and each step is exact modulo `2^64`; the key itself is below `2^64`.
    /// Adding the destination before subtracting `destination_low` gives each
    /// step one computed operand, and a step holds two 8-byte columns.
    fn key(&self, source: &str, destination: &str) -> Expr {
        col(source)
            .binary_op_with_type(lit(self.source_low.cast_unsigned()), BinaryOperator::Sub, TypeId::UInt64)
            .binary_op_with_type(lit(u64::from(self.destination_bits)), BinaryOperator::ShiftLeft, TypeId::UInt64)
            .binary_op_with_type(col(destination), BinaryOperator::Add, TypeId::UInt64)
            .binary_op_with_type(lit(self.destination_low.cast_unsigned()), BinaryOperator::Sub, TypeId::UInt64)
    }

    fn source(&self, key: &str) -> Expr {
        let offset = col(key).binary_op_with_type(
            lit(u64::from(self.destination_bits)),
            BinaryOperator::ShiftRightUnsigned,
            TypeId::UInt64,
        );
        self.vertex(offset, self.source_low)
    }

    fn destination(&self, key: &str) -> Expr {
        let mask = (1_u64 << self.destination_bits) - 1;
        let offset = col(key).binary_op_with_type(lit(mask), BinaryOperator::BitwiseAnd, TypeId::UInt64);
        self.vertex(offset, self.destination_low)
    }

    /// The `UInt64` offset of a value from `low` plus `low`, modulo `2^64`, is
    /// the value modulo `2^64`. libcudf writes it to the Int32 or Int64 output
    /// with a C++20 conversion, which is modulo the output width and restores
    /// the value.
    fn vertex(&self, offset: Expr, low: i64) -> Expr {
        offset.binary_op_with_type(lit(low.cast_unsigned()), BinaryOperator::Add, self.vertex_type)
    }
}

/// The edge rows with the packed key in place of both endpoint columns. The key
/// keeps the source column's name; payload columns follow it unchanged. With
/// `unordered`, the key is the one of the direction whose source is the smaller
/// endpoint: both fields then have the same low and width, so that direction
/// has the smaller key.
fn packed_edge_rows(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    packing: &EdgeKeyPacking,
    unordered: bool,
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<DataFrame> {
    let source = spec.edge_columns.source.as_str();
    let destination = spec.edge_columns.destination.as_str();
    let pack_error = |error| {
        cudf_query_error(
            "query_engine.edge_normalize.pack",
            "failed to pack edge keys for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    };
    // Every column is produced through `overrides`: a frame holds columns of
    // one provenance, and the input frame can have another.
    let mut key = packing.key(source, destination);
    if unordered {
        key = key.binary_op_with_type(packing.key(destination, source), BinaryOperator::NullMin, TypeId::UInt64);
    }
    let mut columns = vec![(source.to_owned(), key.eval_in(frame, overrides).map_err(pack_error)?)];
    for payload in payload_columns(spec) {
        columns.push((payload.to_owned(), col(payload).eval_in(frame, overrides).map_err(pack_error)?));
    }
    DataFrame::from_series(columns).map_err(pack_error)
}

/// The inverse of [`packed_edge_rows`]: endpoint columns of the original
/// vertex type, then the payload columns.
fn unpacked_edge_rows(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    packing: &EdgeKeyPacking,
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<DataFrame> {
    let key = spec.edge_columns.source.as_str();
    let unpack_error = |error| {
        cudf_query_error(
            "query_engine.edge_normalize.unpack",
            "failed to unpack edge keys for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    };
    let source = packing.source(key).eval_in(frame, overrides).map_err(unpack_error)?;
    let destination = packing.destination(key).eval_in(frame, overrides).map_err(unpack_error)?;
    let mut columns =
        vec![(spec.edge_columns.source.clone(), source), (spec.edge_columns.destination.clone(), destination)];
    for payload in payload_columns(spec) {
        columns.push((payload.to_owned(), frame.series(payload).map_err(unpack_error)?));
    }
    DataFrame::from_series(columns).map_err(unpack_error)
}

/// Applies the spec's duplicate rule to rows with equal `keys`.
fn apply_duplicate_rule(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    keys: &[&str],
    weight_reader: Option<&GraphAlgorithmSpec>,
    node_id: NodeId,
    runtime: &Runtime,
) -> Result<DataFrame> {
    let overrides = runtime.exec();
    match spec.duplicate_edges {
        GraphDuplicateEdges::Error => {
            reject_duplicate_edges(frame, spec, keys, node_id, overrides)?;
            Ok(frame.clone())
        },
        GraphDuplicateEdges::Sum => {
            let summed = sum_duplicate_edges(frame, spec, keys, node_id, overrides)?;
            #[cfg(feature = "cugraph")]
            if let Some(reader) = weight_reader {
                validate_summed_duplicate_weights(runtime, reader, keys, frame, &summed)?;
            }
            // Without cuGraph, the graph task after this one fails.
            #[cfg(not(feature = "cugraph"))]
            let _ = weight_reader;
            Ok(summed)
        },
        GraphDuplicateEdges::Last => keep_last_duplicate_edges(frame, keys, node_id, overrides),
    }
}

fn duplicate_rule_error(error: cudf::Error, node_id: NodeId) -> QueryError {
    cudf_query_error(
        "query_engine.edge_normalize.duplicates",
        "failed to resolve duplicate edges for native edge normalization",
        error,
    )
    .with_fact("node_id", node_id)
}

fn reject_duplicate_edges(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    keys: &[&str],
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<()> {
    let distinct = frame
        .select(keys)
        .and_then(|keyed| {
            keyed
                .on(overrides)
                .drop_duplicates(DropDuplicatesOptions::builder().keep(DuplicateKeepOption::KeepAny).build())
        })
        .map_err(|error| duplicate_rule_error(error, node_id))?;
    let edges = frame.num_rows();
    let duplicates = edges - distinct.num_rows();
    if duplicates == 0 {
        return Ok(());
    }
    let pair = if spec.add_reverse {
        "vertex pair of another edge; in an undirected graph (a, b) and (b, a) are the same pair"
    } else {
        "source and destination of another edge"
    };
    let remedy = if spec.edge_columns.weight.is_some() {
        "aggregate the edges to one row per pair, or set duplicate_edges to 'sum' to add their weights or 'last' to \
         keep the last input row"
    } else {
        "select one row per pair, or set duplicate_edges to 'last'"
    };
    Err(QueryError::new(
        QueryErrorCode::GraphInputInvalid,
        "query_engine.edge_normalize.duplicates",
        format!("{duplicates} of {edges} graph edges repeat the {pair}"),
    )
    .with_fact("node_id", node_id)
    .with_fact("reason", "duplicate_edges")
    .with_fact("relation_role", "edges")
    .with_fact("duplicate_edge_rows", duplicates)
    .with_fact("edge_rows", edges)
    .with_fact("remedy", remedy))
}

/// One row per distinct `keys` value with the sum of the weights. The spec
/// binds a weight and no edge id; the planner rejects other `Sum` nodes.
fn sum_duplicate_edges(
    frame: &DataFrame,
    spec: &EdgeNormalizeSpec,
    keys: &[&str],
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<DataFrame> {
    let weight = spec.edge_columns.weight.as_deref().ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.edge_normalize.duplicates",
            "summing duplicate edges requires a bound weight column",
        )
        .with_fact("node_id", node_id)
    })?;
    frame
        .groupby(keys)
        .on(overrides)
        .agg(&[CudfAggSpec::new(weight, GroupByAgg::Sum).with_alias(weight)])
        .map_err(|error| duplicate_rule_error(error, node_id))
}

/// Keeps the last input row of each distinct `keys` value.
///
/// A frame that holds only one key column has identical duplicate rows, so
/// it is sorted by value and collapsed with no row-index map or gather.
/// Other frames sort an index map by `keys` and gather the kept rows.
fn keep_last_duplicate_edges(
    frame: &DataFrame,
    keys: &[&str],
    node_id: NodeId,
    overrides: Exec<'_>,
) -> Result<DataFrame> {
    let options = DropDuplicatesOptions::builder().subset(keys).keep(DuplicateKeepOption::KeepLast).build();
    let stable = CudfSortOptions::new().with_stable(true);
    if keys.len() == 1 && frame.column_names() == keys {
        return frame
            .on(overrides)
            .sort_values(keys, stable)
            .and_then(|sorted| sorted.on(overrides).drop_consecutive_duplicates(options))
            .map_err(|error| duplicate_rule_error(error, node_id));
    }
    frame
        .on(overrides)
        .prepare_sort_values(keys, stable)
        .and_then(|prepared| prepared.materialize_drop_consecutive_duplicates(options, overrides))
        .map_err(|error| duplicate_rule_error(error, node_id))
}

fn payload_columns(spec: &EdgeNormalizeSpec) -> impl Iterator<Item = &str> {
    spec.edge_columns.weight.as_deref().into_iter().chain(spec.edge_columns.edge_id.as_deref())
}

fn project_edge_columns(frame: DataFrame, spec: &EdgeNormalizeSpec, node_id: NodeId) -> Result<DataFrame> {
    let columns = [spec.edge_columns.source.as_str(), spec.edge_columns.destination.as_str()]
        .into_iter()
        .chain(payload_columns(spec))
        .collect::<Vec<_>>();
    frame.select(columns).map_err(|error| {
        cudf_query_error(
            "query_engine.edge_normalize.project",
            "failed to project edge-list columns for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("src_col", &spec.edge_columns.source)
        .with_fact("dst_col", &spec.edge_columns.destination)
        .with_fact("weight_col", spec.edge_columns.weight.as_deref().unwrap_or("<none>"))
        .with_fact("edge_id_col", spec.edge_columns.edge_id.as_deref().unwrap_or("<none>"))
    })
}

fn reverse_edges(frame: &DataFrame, spec: &EdgeNormalizeSpec, node_id: NodeId) -> Result<DataFrame> {
    let source = frame.series(&spec.edge_columns.source).map_err(|error| {
        cudf_query_error(
            "query_engine.edge_normalize.reverse_source",
            "failed to access source column for native reverse-edge expansion",
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("column", &spec.edge_columns.source)
    })?;
    let destination = frame.series(&spec.edge_columns.destination).map_err(|error| {
        cudf_query_error(
            "query_engine.edge_normalize.reverse_destination",
            "failed to access destination column for native reverse-edge expansion",
            error,
        )
        .with_fact("node_id", node_id)
        .with_fact("column", &spec.edge_columns.destination)
    })?;
    let mut pairs =
        vec![(spec.edge_columns.source.clone(), destination), (spec.edge_columns.destination.clone(), source)];
    if let Some(weight) = &spec.edge_columns.weight {
        let series = frame.series(weight).map_err(|error| {
            cudf_query_error(
                "query_engine.edge_normalize.reverse_weight",
                "failed to access weight column for native reverse-edge expansion",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("column", weight)
        })?;
        pairs.push((weight.clone(), series));
    }
    if let Some(edge_id) = &spec.edge_columns.edge_id {
        let series = frame.series(edge_id).map_err(|error| {
            cudf_query_error(
                "query_engine.edge_normalize.reverse_edge_id",
                "failed to access edge-id column for native reverse-edge expansion",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("column", edge_id)
        })?;
        pairs.push((edge_id.clone(), series));
    }
    DataFrame::from_series(pairs).map_err(|error| {
        cudf_query_error(
            "query_engine.edge_normalize.reverse_frame",
            "failed to assemble reverse edges for native edge normalization",
            error,
        )
        .with_fact("node_id", node_id)
    })
}

#[cfg(test)]
mod tests;
