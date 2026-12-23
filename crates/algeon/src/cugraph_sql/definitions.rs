//! Named SQL argument contracts for the cuGraph function family.
//!
//! The table in this module is the adapter-owned name and shape contract. It
//! deliberately keeps native parameter defaults behind typed resolvers so the
//! metadata and binder surfaces do not copy numbers from the native defaults.

use query_planning::plan::{GraphWeightPolicy, quoted_alternatives};
use serde_json::{Number, Value, json};

use super::{
    CUGRAPH_BETWEENNESS_CENTRALITY_FUNCTION, CUGRAPH_BFS_FUNCTION, CUGRAPH_CORE_NUMBER_FUNCTION,
    CUGRAPH_COSINE_FUNCTION, CUGRAPH_DEGREES_ALL_FUNCTION, CUGRAPH_ECG_FUNCTION,
    CUGRAPH_EDGE_BETWEENNESS_CENTRALITY_FUNCTION, CUGRAPH_EIGENVECTOR_CENTRALITY_FUNCTION,
    CUGRAPH_FORCE_ATLAS2_FUNCTION, CUGRAPH_HITS_FUNCTION, CUGRAPH_IN_DEGREES_ALL_FUNCTION, CUGRAPH_JACCARD_FUNCTION,
    CUGRAPH_K_CORE_FUNCTION, CUGRAPH_KATZ_CENTRALITY_FUNCTION, CUGRAPH_LEIDEN_FUNCTION, CUGRAPH_LOUVAIN_FUNCTION,
    CUGRAPH_MINIMUM_SPANNING_TREE_FUNCTION, CUGRAPH_OUT_DEGREES_ALL_FUNCTION, CUGRAPH_OVERLAP_FUNCTION,
    CUGRAPH_PAGERANK_FUNCTION, CUGRAPH_PERSONALIZED_PAGERANK_FUNCTION, CUGRAPH_SORENSEN_FUNCTION,
    CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION, CUGRAPH_SSSP_FUNCTION,
    CUGRAPH_STRONGLY_CONNECTED_COMPONENTS_FUNCTION, CUGRAPH_TRIANGLE_COUNT_ALL_FUNCTION,
    CUGRAPH_WEAKLY_CONNECTED_COMPONENTS_FUNCTION, CugraphAlgorithm,
    types::{CugraphAlgorithmParams, CugraphDuplicateEdges, CugraphGraphOptions},
};
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphArgumentType {
    Boolean,
    Int64,
    UInt32,
    UInt64,
    Float64,
    Utf8,
    VertexId,
    VertexIdArray,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CugraphValueRange {
    MinInclusiveF64(f64),
    MinExclusiveF64(f64),
    ClosedF64 { min: f64, max: f64 },
    OpenClosedF64 { min: f64, max: f64 },
    ClosedOpenF64 { min: f64, max: f64 },
    MinInclusiveI64(i64),
    MinInclusiveU64(u64),
    ClosedU64 { min: u64, max: u64 },
}

impl CugraphValueRange {
    /// Whether `value` satisfies the declared bounds, compared in the kind the
    /// range bounds: `f64` for float ranges, exact integers for integer ranges.
    /// A value of another kind (a fractional number for an integer range) is
    /// outside the range.
    fn contains(self, value: &Number) -> bool {
        let integer = || value.as_i64().map(i128::from).or_else(|| value.as_u64().map(i128::from));
        let within = || {
            Some(match self {
                Self::MinInclusiveF64(min) => value.as_f64()? >= min,
                Self::MinExclusiveF64(min) => value.as_f64()? > min,
                Self::ClosedF64 { min, max } => (min..=max).contains(&value.as_f64()?),
                Self::OpenClosedF64 { min, max } => {
                    let value = value.as_f64()?;
                    value > min && value <= max
                },
                Self::ClosedOpenF64 { min, max } => (min..max).contains(&value.as_f64()?),
                Self::MinInclusiveI64(min) => integer()? >= i128::from(min),
                Self::MinInclusiveU64(min) => integer()? >= i128::from(min),
                Self::ClosedU64 { min, max } => (i128::from(min)..=i128::from(max)).contains(&integer()?),
            })
        };
        within() == Some(true)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphAllowedValue {
    Boolean(bool),
    Text(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphRelationColumnType {
    VertexId,
    EdgeId,
    Numeric,
    Float32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CugraphRelationColumnDefinition {
    pub name: &'static str,
    pub column_type: CugraphRelationColumnType,
    pub required: bool,
    pub description: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CugraphArgumentGroup {
    pub name: &'static str,
    pub min_count: u8,
    pub max_count: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphArgumentApplicability {
    Always,
    WhenIn { argument: &'static str, values: &'static [&'static str] },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphNativeDefault {
    Alpha,
    Tolerance,
    MaxIterations,
    FailOnNonconvergence,
    MaxLevel,
    DepthLimit,
    OutputMode,
    Resolution,
    Beta,
    Normalize,
    Normalized,
    Seeds,
    K,
    IncludeEndpoints,
    ExactVertexThreshold,
    Cutoff,
    DegreeType,
    Seed,
    MinWeight,
    EnsembleSize,
    NClusters,
    NEigenvectors,
    OutboundAttractionDistribution,
    LinLogMode,
    PreventOverlapping,
    OverlapScalingRatio,
    EdgeWeightInfluence,
    JitterTolerance,
    BarnesHutOptimize,
    BarnesHutTheta,
    ScalingRatio,
    StrongGravityMode,
    Gravity,
    Verbose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CugraphDefaultValue {
    None,
    GraphDirected,
    GraphRenumber,
    GraphConstructionPolicy,
    GraphDuplicateEdges,
    Native(CugraphNativeDefault),
}

impl CugraphDefaultValue {
    pub fn resolve(self, algorithm: CugraphAlgorithm, defaults: &CugraphGraphOptions) -> Option<Value> {
        match self {
            Self::None => None,
            Self::GraphDirected => Some(json!(algorithm.effective_default_graph_options(defaults).directed)),
            Self::GraphRenumber => Some(json!(defaults.renumber)),
            Self::GraphConstructionPolicy => Some(json!(defaults.construction_policy.as_str())),
            Self::GraphDuplicateEdges => default_duplicate_edges(algorithm, defaults).map(|rule| json!(rule.as_str())),
            Self::Native(field) => native_default(field, algorithm).ok(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CugraphValueDefinition {
    pub value_type: CugraphArgumentType,
    pub nullable: bool,
    pub default: CugraphDefaultValue,
    pub range: Option<CugraphValueRange>,
    pub allowed_values: &'static [CugraphAllowedValue],
}

impl CugraphValueDefinition {
    /// Whether `value` has the declared kind and lies in the declared range, so
    /// the bounds advertised through `gpu_describe_function` are enforced before
    /// any graph is staged. The option parser checks `allowed_values`, because
    /// some allowed values depend on the algorithm and have their own message.
    pub(super) fn contains(&self, value: &Value) -> bool {
        let kind = match self.value_type {
            _ if value.is_null() => return self.nullable,
            CugraphArgumentType::Boolean => value.is_boolean(),
            CugraphArgumentType::Int64 => value.as_i64().is_some(),
            CugraphArgumentType::UInt32 => value.as_u64().is_some_and(|value| u32::try_from(value).is_ok()),
            CugraphArgumentType::UInt64 => value.as_u64().is_some(),
            CugraphArgumentType::Float64 => value.is_number(),
            CugraphArgumentType::Utf8 => value.is_string(),
            CugraphArgumentType::VertexId => value.as_i64().is_some() || value.is_string(),
            CugraphArgumentType::VertexIdArray => value.is_array(),
        };
        kind && match (self.range, value) {
            (Some(range), Value::Number(number)) => range.contains(number),
            _ => true,
        }
    }

    /// The values this option accepts, worded to follow "must be".
    pub(super) fn accepted_values(&self) -> String {
        let mut accepted = match (self.value_type, self.range) {
            (CugraphArgumentType::Boolean, _) => match self.allowed_values {
                [CugraphAllowedValue::Boolean(only)] => only.to_string(),
                _ => "true or false".to_string(),
            },
            (CugraphArgumentType::Utf8, _) => quoted_alternatives(
                &self
                    .allowed_values
                    .iter()
                    .filter_map(|value| match value {
                        CugraphAllowedValue::Text(text) => Some(*text),
                        CugraphAllowedValue::Boolean(_) => None,
                    })
                    .collect::<Vec<_>>(),
            ),
            (CugraphArgumentType::VertexId, _) => "an integer or string vertex id".to_string(),
            (CugraphArgumentType::VertexIdArray, _) => {
                "a non-empty array of either integer or string vertex ids".to_string()
            },
            (_, Some(CugraphValueRange::MinInclusiveF64(min))) => format!("a finite number of at least {min}"),
            (_, Some(CugraphValueRange::MinExclusiveF64(min))) => format!("a finite number above {min}"),
            (_, Some(CugraphValueRange::ClosedF64 { min, max })) => format!("a number from {min} to {max}"),
            (_, Some(CugraphValueRange::OpenClosedF64 { min, max })) => {
                format!("a number above {min} and at most {max}")
            },
            (_, Some(CugraphValueRange::ClosedOpenF64 { min, max })) => {
                format!("a number of at least {min} and below {max}")
            },
            (CugraphArgumentType::Float64, _) => "a finite number".to_string(),
            (CugraphArgumentType::Int64, range) => {
                let min = if let Some(CugraphValueRange::MinInclusiveI64(min)) = range { min } else { i64::MIN };
                format!("an integer from {min} to {}", i64::MAX)
            },
            (CugraphArgumentType::UInt32 | CugraphArgumentType::UInt64, range) => {
                let widest =
                    if self.value_type == CugraphArgumentType::UInt32 { u64::from(u32::MAX) } else { u64::MAX };
                let (min, max) = match range {
                    Some(CugraphValueRange::MinInclusiveU64(min)) => (min, widest),
                    Some(CugraphValueRange::ClosedU64 { min, max }) => (min, max),
                    _ => (0, widest),
                };
                format!("an integer from {min} to {max}")
            },
        };
        if self.nullable {
            accepted.push_str(", or NULL");
        }
        accepted
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CugraphArgumentKind {
    Relation { columns: &'static [CugraphRelationColumnDefinition] },
    Value(CugraphValueDefinition),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CugraphArgumentDefinition {
    pub name: &'static str,
    pub kind: CugraphArgumentKind,
    pub required: bool,
    pub group: Option<CugraphArgumentGroup>,
    pub applies_when: CugraphArgumentApplicability,
    pub description: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CugraphFunctionDefinition {
    pub algorithm: CugraphAlgorithm,
    pub sql_function_name: &'static str,
    pub arguments: &'static [CugraphArgumentDefinition],
}

const EMPTY_ALLOWED: &[CugraphAllowedValue] = &[];
const ALLOWED_FALSE: &[CugraphAllowedValue] = &[CugraphAllowedValue::Boolean(false)];
const ALLOWED_TRUE: &[CugraphAllowedValue] = &[CugraphAllowedValue::Boolean(true)];
const CONSTRUCTION_POLICIES: &[CugraphAllowedValue] =
    &[CugraphAllowedValue::Text("python_cugraph"), CugraphAllowedValue::Text("raw_libcugraph")];
const WEIGHTED_DUPLICATE_EDGE_RULES: &[CugraphAllowedValue] =
    &[CugraphAllowedValue::Text("error"), CugraphAllowedValue::Text("sum"), CugraphAllowedValue::Text("last")];
const UNWEIGHTED_DUPLICATE_EDGE_RULES: &[CugraphAllowedValue] =
    &[CugraphAllowedValue::Text("error"), CugraphAllowedValue::Text("last")];
const OUTPUT_MODES: &[CugraphAllowedValue] =
    &[CugraphAllowedValue::Text("vertices"), CugraphAllowedValue::Text("path")];
const DEGREE_TYPES: &[CugraphAllowedValue] =
    &[CugraphAllowedValue::Text("in"), CugraphAllowedValue::Text("out"), CugraphAllowedValue::Text("in_out")];
const WHEN_PATH: &[&str] = &["path"];

const EDGE_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "src",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "source vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "dst",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "destination vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "weight",
        column_type: CugraphRelationColumnType::Numeric,
        required: false,
        description: "optional edge weight",
    },
    CugraphRelationColumnDefinition {
        name: "edge_id",
        column_type: CugraphRelationColumnType::EdgeId,
        required: false,
        description: "optional edge identifier",
    },
];
const MST_EDGE_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "src",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "source vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "dst",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "destination vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "weight",
        column_type: CugraphRelationColumnType::Numeric,
        required: true,
        description: "edge weight used by the spanning tree",
    },
    CugraphRelationColumnDefinition {
        name: "edge_id",
        column_type: CugraphRelationColumnType::EdgeId,
        required: false,
        description: "optional edge identifier",
    },
];
const PERSONALIZATION_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "vertex",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "personalization vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "value",
        column_type: CugraphRelationColumnType::Numeric,
        required: true,
        description: "personalization value",
    },
];
const VERTEX_COLUMNS: &[CugraphRelationColumnDefinition] = &[CugraphRelationColumnDefinition {
    name: "vertex",
    column_type: CugraphRelationColumnType::VertexId,
    required: true,
    description: "vertex identifier",
}];
const EDGE_ID_COLUMNS: &[CugraphRelationColumnDefinition] = &[CugraphRelationColumnDefinition {
    name: "edge_id",
    column_type: CugraphRelationColumnType::EdgeId,
    required: true,
    description: "edge identifier",
}];
const INCLUDE_EDGES_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "src",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "source vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "dst",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "destination vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "edge_id",
        column_type: CugraphRelationColumnType::EdgeId,
        required: false,
        description: "optional edge identifier",
    },
];
const VERTEX_PAIRS_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "first",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "first vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "second",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "second vertex identifier",
    },
];
const VERTEX_ATTRIBUTES_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "vertex",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "radius",
        column_type: CugraphRelationColumnType::Float32,
        required: false,
        description: "optional node radius",
    },
    CugraphRelationColumnDefinition {
        name: "mobility",
        column_type: CugraphRelationColumnType::Float32,
        required: false,
        description: "optional node mobility",
    },
    CugraphRelationColumnDefinition {
        name: "mass",
        column_type: CugraphRelationColumnType::Float32,
        required: false,
        description: "optional node mass",
    },
];
const INITIAL_POSITIONS_COLUMNS: &[CugraphRelationColumnDefinition] = &[
    CugraphRelationColumnDefinition {
        name: "vertex",
        column_type: CugraphRelationColumnType::VertexId,
        required: true,
        description: "vertex identifier",
    },
    CugraphRelationColumnDefinition {
        name: "x",
        column_type: CugraphRelationColumnType::Float32,
        required: true,
        description: "initial x coordinate",
    },
    CugraphRelationColumnDefinition {
        name: "y",
        column_type: CugraphRelationColumnType::Float32,
        required: true,
        description: "initial y coordinate",
    },
];

const SOURCE_GROUP: CugraphArgumentGroup =
    CugraphArgumentGroup { name: "source_vertex_selector", min_count: 1, max_count: 1 };
const SSSP_SOURCE_GROUP: CugraphArgumentGroup =
    CugraphArgumentGroup { name: "sssp_source_vertex", min_count: 1, max_count: 1 };
const VERTEX_FILTER_GROUP: CugraphArgumentGroup =
    CugraphArgumentGroup { name: "bfs_vertex_filter", min_count: 0, max_count: 1 };
const BETWEENNESS_SELECTOR_GROUP: CugraphArgumentGroup =
    CugraphArgumentGroup { name: "betweenness_selector", min_count: 0, max_count: 1 };

const ARG_EDGES: CugraphArgumentDefinition = CugraphArgumentDefinition {
    name: "edges",
    kind: CugraphArgumentKind::Relation { columns: EDGE_COLUMNS },
    required: true,
    group: None,
    applies_when: CugraphArgumentApplicability::Always,
    description: "edge relation with canonical src and dst columns, plus optional weight and edge_id columns",
};
const ARG_EDGES_WEIGHTED: CugraphArgumentDefinition = CugraphArgumentDefinition {
    kind: CugraphArgumentKind::Relation { columns: MST_EDGE_COLUMNS },
    description: "weighted edge relation with canonical src, dst, and required weight columns",
    ..ARG_EDGES
};
const ARG_DIRECTED: CugraphArgumentDefinition = CugraphArgumentDefinition {
    name: "directed",
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        value_type: CugraphArgumentType::Boolean,
        nullable: false,
        default: CugraphDefaultValue::GraphDirected,
        range: None,
        allowed_values: EMPTY_ALLOWED,
    }),
    required: false,
    group: None,
    applies_when: CugraphArgumentApplicability::Always,
    description: "whether the edge relation is directed; some algorithms require false or true",
};
const ARG_DIRECTED_FALSE: CugraphArgumentDefinition = CugraphArgumentDefinition {
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        allowed_values: ALLOWED_FALSE,
        ..match_value(ARG_DIRECTED)
    }),
    ..ARG_DIRECTED
};
const ARG_DIRECTED_TRUE: CugraphArgumentDefinition = CugraphArgumentDefinition {
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        allowed_values: ALLOWED_TRUE,
        ..match_value(ARG_DIRECTED)
    }),
    ..ARG_DIRECTED
};

const ARG_RENUMBER: CugraphArgumentDefinition = value_arg(
    "renumber",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::GraphRenumber,
    None,
    EMPTY_ALLOWED,
    "whether to renumber vertex identifiers during graph construction",
);
const ARG_CONSTRUCTION_POLICY: CugraphArgumentDefinition = value_arg(
    "construction_policy",
    CugraphArgumentType::Utf8,
    false,
    CugraphDefaultValue::GraphConstructionPolicy,
    None,
    CONSTRUCTION_POLICIES,
    "graph construction policy",
);
const ARG_DUPLICATE_EDGES: CugraphArgumentDefinition = value_arg(
    "duplicate_edges",
    CugraphArgumentType::Utf8,
    false,
    CugraphDefaultValue::GraphDuplicateEdges,
    None,
    WEIGHTED_DUPLICATE_EDGE_RULES,
    "rule for edges that share a vertex pair: 'error' fails the query, 'sum' adds their weights, 'last' keeps the last input row; when absent, 'error' if edges has a weight column, otherwise 'last'",
);
/// For algorithms that ignore weights, which leaves nothing to sum.
const ARG_DUPLICATE_EDGES_UNWEIGHTED: CugraphArgumentDefinition = CugraphArgumentDefinition {
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        allowed_values: UNWEIGHTED_DUPLICATE_EDGE_RULES,
        ..match_value(ARG_DUPLICATE_EDGES)
    }),
    description: "rule for edges that share a vertex pair: 'error' fails the query, 'last' keeps the last input row",
    ..ARG_DUPLICATE_EDGES
};

const ARG_PERSONALIZATION: CugraphArgumentDefinition = relation_arg(
    "personalization",
    PERSONALIZATION_COLUMNS,
    true,
    None,
    CugraphArgumentApplicability::Always,
    "personalization relation with vertex and numeric value columns",
);
const ARG_SOURCES: CugraphArgumentDefinition = relation_arg(
    "sources",
    VERTEX_COLUMNS,
    false,
    Some(SOURCE_GROUP),
    CugraphArgumentApplicability::Always,
    "optional BFS source relation; exactly one of sources, source_vertex, and source_vertices is required",
);
const ARG_INCLUDE_VERTICES: CugraphArgumentDefinition = CugraphArgumentDefinition {
    group: Some(VERTEX_FILTER_GROUP),
    ..relation_arg(
        "include_vertices",
        VERTEX_COLUMNS,
        false,
        None,
        CugraphArgumentApplicability::Always,
        "vertices retained by BFS predicate filtering",
    )
};
const ARG_EXCLUDE_VERTICES: CugraphArgumentDefinition = CugraphArgumentDefinition {
    group: Some(VERTEX_FILTER_GROUP),
    ..relation_arg(
        "exclude_vertices",
        VERTEX_COLUMNS,
        false,
        None,
        CugraphArgumentApplicability::Always,
        "vertices removed by BFS predicate filtering",
    )
};
const ARG_TARGET_VERTICES: CugraphArgumentDefinition = relation_arg(
    "target_vertices",
    VERTEX_COLUMNS,
    false,
    None,
    CugraphArgumentApplicability::WhenIn { argument: "output_mode", values: WHEN_PATH },
    "BFS target relation required only for path output; it must contain exactly one row at execution",
);
const ARG_INCLUDE_EDGE_IDS: CugraphArgumentDefinition = relation_arg(
    "include_edge_ids",
    EDGE_ID_COLUMNS,
    false,
    None,
    CugraphArgumentApplicability::Always,
    "edge identifiers retained by BFS predicate filtering",
);
const ARG_INCLUDE_EDGES: CugraphArgumentDefinition = relation_arg(
    "include_edges",
    INCLUDE_EDGES_COLUMNS,
    false,
    None,
    CugraphArgumentApplicability::Always,
    "edge predicate relation with src, dst, and optional edge_id columns",
);
const ARG_VERTEX_PAIRS: CugraphArgumentDefinition = relation_arg(
    "vertex_pairs",
    VERTEX_PAIRS_COLUMNS,
    true,
    None,
    CugraphArgumentApplicability::Always,
    "explicit vertex pairs used by similarity scoring",
);
const ARG_VERTEX_ATTRIBUTES: CugraphArgumentDefinition = relation_arg(
    "vertex_attributes",
    VERTEX_ATTRIBUTES_COLUMNS,
    false,
    None,
    CugraphArgumentApplicability::Always,
    "optional per-vertex ForceAtlas2 attributes; at least one attribute column is required",
);
const ARG_INITIAL_POSITIONS: CugraphArgumentDefinition = relation_arg(
    "initial_positions",
    INITIAL_POSITIONS_COLUMNS,
    false,
    None,
    CugraphArgumentApplicability::Always,
    "optional complete ForceAtlas2 initial positions",
);

const ARG_ALPHA: CugraphArgumentDefinition = value_arg(
    "alpha",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Alpha),
    Some(CugraphValueRange::ClosedF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "PageRank damping factor in [0, 1]",
);
// libcugraph accepts alpha in [0, 1]. Zero is excluded because it degenerates
// Katz centrality to the constant `beta` vector.
const ARG_KATZ_ALPHA: CugraphArgumentDefinition = value_arg(
    "alpha",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Alpha),
    Some(CugraphValueRange::OpenClosedF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "Katz alpha in (0, 1]",
);
// libcugraph accepts tolerance = 0, but eigenvector, Katz and HITS test a sum of
// absolute differences against a bound proportional to tolerance. At zero that
// test never passes, so the call burns `max_iterations` of GPU work and then
// fails.
const ARG_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Tolerance),
    Some(CugraphValueRange::MinExclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "positive convergence tolerance",
);
// PageRank stops when the summed absolute score change is below tolerance. No
// change is below zero, so zero runs exactly `max_iterations` iterations and
// never converges. It is a fixed iteration count, which `validate_pagerank_options`
// accepts only together with `fail_on_nonconvergence => false`.
const ARG_PAGERANK_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Tolerance),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "convergence tolerance; 0 runs all max_iterations iterations and requires fail_on_nonconvergence => false",
);
const ARG_MAX_ITERATIONS: CugraphArgumentDefinition = value_arg(
    "max_iterations",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::MaxIterations),
    Some(CugraphValueRange::MinInclusiveU64(1)),
    EMPTY_ALLOWED,
    "maximum iteration count, at least 1",
);
const ARG_FAIL_ON_NONCONVERGENCE: CugraphArgumentDefinition = value_arg(
    "fail_on_nonconvergence",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::FailOnNonconvergence),
    None,
    EMPTY_ALLOWED,
    "whether a run that reaches max_iterations without converging is an error; false returns the last iterate",
);
const ARG_DEPTH_LIMIT: CugraphArgumentDefinition = value_arg(
    "depth_limit",
    CugraphArgumentType::Int64,
    true,
    CugraphDefaultValue::Native(CugraphNativeDefault::DepthLimit),
    Some(CugraphValueRange::MinInclusiveI64(0)),
    EMPTY_ALLOWED,
    "number of hops to expand; 0 reaches only the sources, and null or absent is unlimited; limits above the vertex type's maximum are unlimited",
);
const ARG_OUTPUT_MODE: CugraphArgumentDefinition = value_arg(
    "output_mode",
    CugraphArgumentType::Utf8,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::OutputMode),
    None,
    OUTPUT_MODES,
    "BFS output shape; it decides the result columns, so it must be a literal",
);
const ARG_MAX_LEVEL: CugraphArgumentDefinition = value_arg(
    "max_level",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::MaxLevel),
    Some(CugraphValueRange::MinInclusiveU64(1)),
    EMPTY_ALLOWED,
    "maximum hierarchy level, at least 1",
);
const ARG_LOUVAIN_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Tolerance),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "non-negative convergence tolerance",
);
const ARG_RESOLUTION: CugraphArgumentDefinition = value_arg(
    "resolution",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Resolution),
    Some(CugraphValueRange::MinExclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "positive community resolution",
);
// libcugraph's ECG requires tolerance and resolution in (0, 1]
// (`ecg_impl.cuh`), unlike Louvain and Leiden, so it cannot share
// `ARG_LOUVAIN_TOLERANCE` or `ARG_RESOLUTION`.
const ARG_ECG_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Tolerance),
    Some(CugraphValueRange::OpenClosedF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "convergence tolerance in (0, 1]",
);
const ARG_ECG_RESOLUTION: CugraphArgumentDefinition = value_arg(
    "resolution",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Resolution),
    Some(CugraphValueRange::OpenClosedF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "community resolution in (0, 1]",
);
// With beta = 0 and no initial guess every Katz score stays 0, and libcugraph
// then fails its positive L2 norm check.
const ARG_BETA: CugraphArgumentDefinition = value_arg(
    "beta",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Beta),
    Some(CugraphValueRange::MinExclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "positive Katz beta",
);
const ARG_NORMALIZE: CugraphArgumentDefinition = value_arg(
    "normalize",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Normalize),
    None,
    EMPTY_ALLOWED,
    "whether HITS scores are normalized",
);
const ARG_SEEDS: CugraphArgumentDefinition = CugraphArgumentDefinition {
    group: Some(BETWEENNESS_SELECTOR_GROUP),
    ..value_arg(
        "seeds",
        CugraphArgumentType::VertexIdArray,
        true,
        CugraphDefaultValue::Native(CugraphNativeDefault::Seeds),
        None,
        EMPTY_ALLOWED,
        "optional non-empty homogeneous seed vertex array",
    )
};
const ARG_K: CugraphArgumentDefinition = CugraphArgumentDefinition {
    group: Some(BETWEENNESS_SELECTOR_GROUP),
    ..value_arg(
        "k",
        CugraphArgumentType::UInt64,
        true,
        CugraphDefaultValue::Native(CugraphNativeDefault::K),
        Some(CugraphValueRange::MinInclusiveU64(1)),
        EMPTY_ALLOWED,
        "optional sample count, at least 1",
    )
};
const ARG_K_CORE: CugraphArgumentDefinition = value_arg(
    "k",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::K),
    Some(CugraphValueRange::MinInclusiveU64(1)),
    EMPTY_ALLOWED,
    "k-core degree threshold, at least 1",
);
const ARG_NORMALIZED: CugraphArgumentDefinition = value_arg(
    "normalized",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Normalized),
    None,
    EMPTY_ALLOWED,
    "whether centrality scores are normalized",
);
const ARG_INCLUDE_ENDPOINTS: CugraphArgumentDefinition = value_arg(
    "include_endpoints",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::IncludeEndpoints),
    None,
    EMPTY_ALLOWED,
    "whether betweenness includes endpoints",
);
const ARG_EXACT_VERTEX_THRESHOLD: CugraphArgumentDefinition = value_arg(
    "exact_vertex_threshold",
    CugraphArgumentType::UInt64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::ExactVertexThreshold),
    None,
    EMPTY_ALLOWED,
    "vertex count threshold for exact betweenness",
);
const ARG_SOURCE_VERTEX: CugraphArgumentDefinition = CugraphArgumentDefinition {
    name: "source_vertex",
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        value_type: CugraphArgumentType::VertexId,
        nullable: false,
        default: CugraphDefaultValue::None,
        range: None,
        allowed_values: EMPTY_ALLOWED,
    }),
    required: false,
    group: Some(SOURCE_GROUP),
    applies_when: CugraphArgumentApplicability::Always,
    description: "scalar source vertex; BFS source selectors are mutually exclusive",
};
const ARG_SOURCE_VERTICES: CugraphArgumentDefinition = CugraphArgumentDefinition {
    name: "source_vertices",
    kind: CugraphArgumentKind::Value(CugraphValueDefinition {
        value_type: CugraphArgumentType::VertexIdArray,
        nullable: false,
        default: CugraphDefaultValue::None,
        range: None,
        allowed_values: EMPTY_ALLOWED,
    }),
    required: false,
    group: Some(SOURCE_GROUP),
    applies_when: CugraphArgumentApplicability::Always,
    description: "non-empty homogeneous BFS source vertex array; mutually exclusive with source_vertex and sources",
};
const ARG_SSSP_SOURCE_VERTEX: CugraphArgumentDefinition = CugraphArgumentDefinition {
    required: true,
    group: Some(SSSP_SOURCE_GROUP),
    description: "required scalar SSSP source vertex",
    ..ARG_SOURCE_VERTEX
};
const ARG_CUTOFF: CugraphArgumentDefinition = value_arg(
    "cutoff",
    CugraphArgumentType::Float64,
    true,
    CugraphDefaultValue::Native(CugraphNativeDefault::Cutoff),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "optional non-negative SSSP distance cutoff",
);
const ARG_DEGREE_TYPE: CugraphArgumentDefinition = value_arg(
    "degree_type",
    CugraphArgumentType::Utf8,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::DegreeType),
    None,
    DEGREE_TYPES,
    "degree direction",
);
const ARG_SEED: CugraphArgumentDefinition = value_arg(
    "seed",
    CugraphArgumentType::UInt64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Seed),
    None,
    EMPTY_ALLOWED,
    "random initialization seed",
);
const ARG_MIN_WEIGHT: CugraphArgumentDefinition = value_arg(
    "min_weight",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::MinWeight),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "minimum ECG edge weight",
);
const ARG_ENSEMBLE_SIZE: CugraphArgumentDefinition = value_arg(
    "ensemble_size",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::EnsembleSize),
    Some(CugraphValueRange::MinInclusiveU64(1)),
    EMPTY_ALLOWED,
    "number of ECG ensemble iterations",
);
const ARG_N_CLUSTERS: CugraphArgumentDefinition = value_arg(
    "n_clusters",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::NClusters),
    Some(CugraphValueRange::ClosedU64 { min: 2, max: i32::MAX as u64 }),
    EMPTY_ALLOWED,
    "number of spectral clusters, at least 2",
);
// cuVS spectral clustering keeps the trivial eigenvector (`drop_first = false`), so
// a single eigenvector gives k-means a constant embedding and one community.
const ARG_N_EIGENVECTORS: CugraphArgumentDefinition = value_arg(
    "n_eigenvectors",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::NEigenvectors),
    Some(CugraphValueRange::ClosedU64 { min: 2, max: i32::MAX as u64 }),
    EMPTY_ALLOWED,
    "number of smallest-eigenvalue Laplacian eigenvectors in the embedding, from 2 to n_clusters; the first is constant on a connected graph",
);
const ARG_EIGENSOLVER_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Tolerance),
    Some(CugraphValueRange::ClosedOpenF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "eigenvalue solver tolerance in [0, 1)",
);
const ARG_LAYOUT_MAX_ITERATIONS: CugraphArgumentDefinition = value_arg(
    "max_iterations",
    CugraphArgumentType::UInt32,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::MaxIterations),
    Some(CugraphValueRange::ClosedU64 { min: 1, max: i32::MAX as u64 }),
    EMPTY_ALLOWED,
    "ForceAtlas2 iteration count; the layout runs every iteration",
);
const ARG_OUTBOUND_ATTRACTION_DISTRIBUTION: CugraphArgumentDefinition = value_arg(
    "outbound_attraction_distribution",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::OutboundAttractionDistribution),
    None,
    EMPTY_ALLOWED,
    "distribute ForceAtlas2 attraction along outbound edges",
);
const ARG_LIN_LOG_MODE: CugraphArgumentDefinition = value_arg(
    "lin_log_mode",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::LinLogMode),
    None,
    EMPTY_ALLOWED,
    "use the ForceAtlas2 lin-log attraction model",
);
const ARG_PREVENT_OVERLAPPING: CugraphArgumentDefinition = value_arg(
    "prevent_overlapping",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::PreventOverlapping),
    None,
    EMPTY_ALLOWED,
    "prevent node overlap; requires a radius attribute",
);
const ARG_OVERLAP_SCALING_RATIO: CugraphArgumentDefinition = value_arg(
    "overlap_scaling_ratio",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::OverlapScalingRatio),
    Some(CugraphValueRange::MinExclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "positive overlap repulsion scaling ratio",
);
const ARG_EDGE_WEIGHT_INFLUENCE: CugraphArgumentDefinition = value_arg(
    "edge_weight_influence",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::EdgeWeightInfluence),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "non-negative edge weight influence",
);
const ARG_JITTER_TOLERANCE: CugraphArgumentDefinition = value_arg(
    "jitter_tolerance",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::JitterTolerance),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "non-negative ForceAtlas2 jitter tolerance",
);
const ARG_BARNES_HUT_OPTIMIZE: CugraphArgumentDefinition = value_arg(
    "barnes_hut_optimize",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::BarnesHutOptimize),
    None,
    EMPTY_ALLOWED,
    "use the Barnes-Hut ForceAtlas2 approximation",
);
const ARG_BARNES_HUT_THETA: CugraphArgumentDefinition = value_arg(
    "barnes_hut_theta",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::BarnesHutTheta),
    Some(CugraphValueRange::ClosedF64 { min: 0.0, max: 1.0 }),
    EMPTY_ALLOWED,
    "Barnes-Hut speed and accuracy trade-off",
);
const ARG_SCALING_RATIO: CugraphArgumentDefinition = value_arg(
    "scaling_ratio",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::ScalingRatio),
    Some(CugraphValueRange::MinExclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "positive ForceAtlas2 repulsion scaling ratio",
);
const ARG_STRONG_GRAVITY_MODE: CugraphArgumentDefinition = value_arg(
    "strong_gravity_mode",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::StrongGravityMode),
    None,
    EMPTY_ALLOWED,
    "use stronger gravity for distant nodes",
);
const ARG_GRAVITY: CugraphArgumentDefinition = value_arg(
    "gravity",
    CugraphArgumentType::Float64,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Gravity),
    Some(CugraphValueRange::MinInclusiveF64(0.0)),
    EMPTY_ALLOWED,
    "non-negative ForceAtlas2 gravity strength",
);
const ARG_VERBOSE: CugraphArgumentDefinition = value_arg(
    "verbose",
    CugraphArgumentType::Boolean,
    false,
    CugraphDefaultValue::Native(CugraphNativeDefault::Verbose),
    None,
    EMPTY_ALLOWED,
    "whether ForceAtlas2 emits convergence information",
);

const fn value_arg(
    name: &'static str,
    value_type: CugraphArgumentType,
    nullable: bool,
    default: CugraphDefaultValue,
    range: Option<CugraphValueRange>,
    allowed_values: &'static [CugraphAllowedValue],
    description: &'static str,
) -> CugraphArgumentDefinition {
    CugraphArgumentDefinition {
        name,
        kind: CugraphArgumentKind::Value(CugraphValueDefinition {
            value_type,
            nullable,
            default,
            range,
            allowed_values,
        }),
        required: false,
        group: None,
        applies_when: CugraphArgumentApplicability::Always,
        description,
    }
}

const fn relation_arg(
    name: &'static str,
    columns: &'static [CugraphRelationColumnDefinition],
    required: bool,
    group: Option<CugraphArgumentGroup>,
    applies_when: CugraphArgumentApplicability,
    description: &'static str,
) -> CugraphArgumentDefinition {
    CugraphArgumentDefinition {
        name,
        kind: CugraphArgumentKind::Relation { columns },
        required,
        group,
        applies_when,
        description,
    }
}

const fn match_value(definition: CugraphArgumentDefinition) -> CugraphValueDefinition {
    match definition.kind {
        CugraphArgumentKind::Value(value) => value,
        CugraphArgumentKind::Relation { .. } => panic!("expected a value argument"),
    }
}

const PAGERANK_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES,
    ARG_ALPHA,
    ARG_PAGERANK_TOLERANCE,
    ARG_MAX_ITERATIONS,
    ARG_FAIL_ON_NONCONVERGENCE,
];
const PERSONALIZED_PAGERANK_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES,
    ARG_PERSONALIZATION,
    ARG_ALPHA,
    ARG_PAGERANK_TOLERANCE,
    ARG_MAX_ITERATIONS,
    ARG_FAIL_ON_NONCONVERGENCE,
];
const BFS_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_SOURCES,
    ARG_INCLUDE_VERTICES,
    ARG_EXCLUDE_VERTICES,
    ARG_TARGET_VERTICES,
    ARG_INCLUDE_EDGE_IDS,
    ARG_INCLUDE_EDGES,
    ARG_SOURCE_VERTEX,
    ARG_SOURCE_VERTICES,
    ARG_DEPTH_LIMIT,
    ARG_OUTPUT_MODE,
];
const LOUVAIN_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_MAX_LEVEL,
    ARG_LOUVAIN_TOLERANCE,
    ARG_RESOLUTION,
];
const EIGENVECTOR_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_TOLERANCE,
    ARG_MAX_ITERATIONS,
    ARG_FAIL_ON_NONCONVERGENCE,
];
const KATZ_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_KATZ_ALPHA,
    ARG_BETA,
    ARG_TOLERANCE,
    ARG_MAX_ITERATIONS,
    ARG_FAIL_ON_NONCONVERGENCE,
];
const HITS_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_TOLERANCE,
    ARG_MAX_ITERATIONS,
    ARG_FAIL_ON_NONCONVERGENCE,
    ARG_NORMALIZE,
];
const BETWEENNESS_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_SEEDS,
    ARG_K,
    ARG_NORMALIZED,
    ARG_INCLUDE_ENDPOINTS,
    ARG_EXACT_VERTEX_THRESHOLD,
];
const EDGE_BETWEENNESS_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_SEEDS,
    ARG_K,
    ARG_NORMALIZED,
    ARG_EXACT_VERTEX_THRESHOLD,
];
const SSSP_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES,
    ARG_SSSP_SOURCE_VERTEX,
    ARG_CUTOFF,
];
const DEGREES_ARGUMENTS: &[CugraphArgumentDefinition] =
    &[ARG_EDGES, ARG_DIRECTED, ARG_RENUMBER, ARG_CONSTRUCTION_POLICY, ARG_DUPLICATE_EDGES_UNWEIGHTED];
const IN_DEGREES_ARGUMENTS: &[CugraphArgumentDefinition] = DEGREES_ARGUMENTS;
const OUT_DEGREES_ARGUMENTS: &[CugraphArgumentDefinition] = DEGREES_ARGUMENTS;
const WCC_ARGUMENTS: &[CugraphArgumentDefinition] =
    &[ARG_EDGES, ARG_DIRECTED_FALSE, ARG_RENUMBER, ARG_CONSTRUCTION_POLICY, ARG_DUPLICATE_EDGES_UNWEIGHTED];
const SCC_ARGUMENTS: &[CugraphArgumentDefinition] =
    &[ARG_EDGES, ARG_DIRECTED_TRUE, ARG_RENUMBER, ARG_CONSTRUCTION_POLICY, ARG_DUPLICATE_EDGES_UNWEIGHTED];
const TRIANGLE_ARGUMENTS: &[CugraphArgumentDefinition] = WCC_ARGUMENTS;
const CORE_NUMBER_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_DEGREE_TYPE,
];
const K_CORE_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_K_CORE,
    ARG_DEGREE_TYPE,
];
const MST_ARGUMENTS: &[CugraphArgumentDefinition] =
    &[ARG_EDGES_WEIGHTED, ARG_DIRECTED_FALSE, ARG_RENUMBER, ARG_CONSTRUCTION_POLICY, ARG_DUPLICATE_EDGES];
const LEIDEN_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_MAX_LEVEL,
    ARG_RESOLUTION,
    ARG_SEED,
];
const ECG_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_MIN_WEIGHT,
    ARG_ENSEMBLE_SIZE,
    ARG_MAX_LEVEL,
    ARG_ECG_TOLERANCE,
    ARG_ECG_RESOLUTION,
    ARG_SEED,
];
const SPECTRAL_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES_UNWEIGHTED,
    ARG_N_CLUSTERS,
    ARG_N_EIGENVECTORS,
    ARG_EIGENSOLVER_TOLERANCE,
    ARG_SEED,
];
const FORCE_ATLAS2_ARGUMENTS: &[CugraphArgumentDefinition] = &[
    ARG_EDGES,
    ARG_DIRECTED_FALSE,
    ARG_RENUMBER,
    ARG_CONSTRUCTION_POLICY,
    ARG_DUPLICATE_EDGES,
    ARG_VERTEX_ATTRIBUTES,
    ARG_INITIAL_POSITIONS,
    ARG_LAYOUT_MAX_ITERATIONS,
    ARG_OUTBOUND_ATTRACTION_DISTRIBUTION,
    ARG_LIN_LOG_MODE,
    ARG_PREVENT_OVERLAPPING,
    ARG_OVERLAP_SCALING_RATIO,
    ARG_EDGE_WEIGHT_INFLUENCE,
    ARG_JITTER_TOLERANCE,
    ARG_BARNES_HUT_OPTIMIZE,
    ARG_BARNES_HUT_THETA,
    ARG_SCALING_RATIO,
    ARG_STRONG_GRAVITY_MODE,
    ARG_GRAVITY,
    ARG_VERBOSE,
    ARG_SEED,
];
const SIMILARITY_ARGUMENTS: &[CugraphArgumentDefinition] =
    &[ARG_EDGES, ARG_DIRECTED_FALSE, ARG_RENUMBER, ARG_CONSTRUCTION_POLICY, ARG_DUPLICATE_EDGES, ARG_VERTEX_PAIRS];

pub const CUGRAPH_ARGUMENT_DEFINITIONS: &[CugraphFunctionDefinition] = &[
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::PageRank,
        sql_function_name: CUGRAPH_PAGERANK_FUNCTION,
        arguments: PAGERANK_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Bfs,
        sql_function_name: CUGRAPH_BFS_FUNCTION,
        arguments: BFS_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Louvain,
        sql_function_name: CUGRAPH_LOUVAIN_FUNCTION,
        arguments: LOUVAIN_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::EigenvectorCentrality,
        sql_function_name: CUGRAPH_EIGENVECTOR_CENTRALITY_FUNCTION,
        arguments: EIGENVECTOR_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::KatzCentrality,
        sql_function_name: CUGRAPH_KATZ_CENTRALITY_FUNCTION,
        arguments: KATZ_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Hits,
        sql_function_name: CUGRAPH_HITS_FUNCTION,
        arguments: HITS_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::BetweennessCentrality,
        sql_function_name: CUGRAPH_BETWEENNESS_CENTRALITY_FUNCTION,
        arguments: BETWEENNESS_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::EdgeBetweennessCentrality,
        sql_function_name: CUGRAPH_EDGE_BETWEENNESS_CENTRALITY_FUNCTION,
        arguments: EDGE_BETWEENNESS_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Sssp,
        sql_function_name: CUGRAPH_SSSP_FUNCTION,
        arguments: SSSP_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::DegreesAll,
        sql_function_name: CUGRAPH_DEGREES_ALL_FUNCTION,
        arguments: DEGREES_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::InDegreesAll,
        sql_function_name: CUGRAPH_IN_DEGREES_ALL_FUNCTION,
        arguments: IN_DEGREES_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::OutDegreesAll,
        sql_function_name: CUGRAPH_OUT_DEGREES_ALL_FUNCTION,
        arguments: OUT_DEGREES_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::WeaklyConnectedComponents,
        sql_function_name: CUGRAPH_WEAKLY_CONNECTED_COMPONENTS_FUNCTION,
        arguments: WCC_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::StronglyConnectedComponents,
        sql_function_name: CUGRAPH_STRONGLY_CONNECTED_COMPONENTS_FUNCTION,
        arguments: SCC_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::TriangleCountAll,
        sql_function_name: CUGRAPH_TRIANGLE_COUNT_ALL_FUNCTION,
        arguments: TRIANGLE_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::CoreNumber,
        sql_function_name: CUGRAPH_CORE_NUMBER_FUNCTION,
        arguments: CORE_NUMBER_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::KCore,
        sql_function_name: CUGRAPH_K_CORE_FUNCTION,
        arguments: K_CORE_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::MinimumSpanningTree,
        sql_function_name: CUGRAPH_MINIMUM_SPANNING_TREE_FUNCTION,
        arguments: MST_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::PersonalizedPageRank,
        sql_function_name: CUGRAPH_PERSONALIZED_PAGERANK_FUNCTION,
        arguments: PERSONALIZED_PAGERANK_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Leiden,
        sql_function_name: CUGRAPH_LEIDEN_FUNCTION,
        arguments: LEIDEN_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Ecg,
        sql_function_name: CUGRAPH_ECG_FUNCTION,
        arguments: ECG_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::SpectralModularityMaximization,
        sql_function_name: CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION,
        arguments: SPECTRAL_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::ForceAtlas2,
        sql_function_name: CUGRAPH_FORCE_ATLAS2_FUNCTION,
        arguments: FORCE_ATLAS2_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Jaccard,
        sql_function_name: CUGRAPH_JACCARD_FUNCTION,
        arguments: SIMILARITY_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Sorensen,
        sql_function_name: CUGRAPH_SORENSEN_FUNCTION,
        arguments: SIMILARITY_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Overlap,
        sql_function_name: CUGRAPH_OVERLAP_FUNCTION,
        arguments: SIMILARITY_ARGUMENTS,
    },
    CugraphFunctionDefinition {
        algorithm: CugraphAlgorithm::Cosine,
        sql_function_name: CUGRAPH_COSINE_FUNCTION,
        arguments: SIMILARITY_ARGUMENTS,
    },
];

pub fn definition_for_algorithm(algorithm: CugraphAlgorithm) -> &'static CugraphFunctionDefinition {
    CUGRAPH_ARGUMENT_DEFINITIONS
        .iter()
        .find(|definition| definition.algorithm == algorithm)
        .expect("cuGraph argument definitions are missing an algorithm")
}

pub fn arguments_for_algorithm(algorithm: CugraphAlgorithm) -> &'static [CugraphArgumentDefinition] {
    definition_for_algorithm(algorithm).arguments
}

/// The rule a call without `duplicate_edges` gets, or `None` when it depends on
/// whether the call supplies the optional weight column.
fn default_duplicate_edges(
    algorithm: CugraphAlgorithm,
    defaults: &CugraphGraphOptions,
) -> Option<CugraphDuplicateEdges> {
    defaults.duplicate_edges.or(match algorithm.native_algorithm().weight_policy() {
        GraphWeightPolicy::Ignored => Some(CugraphDuplicateEdges::Last),
        GraphWeightPolicy::Optional => None,
        GraphWeightPolicy::Required => Some(CugraphDuplicateEdges::Error),
    })
}

fn native_default(field: CugraphNativeDefault, algorithm: CugraphAlgorithm) -> Result<Value> {
    let params = CugraphAlgorithmParams::from_native_defaults(algorithm, None)?;
    Ok(match (field, params) {
        (CugraphNativeDefault::Alpha, CugraphAlgorithmParams::PageRank(params)) => json!(params.alpha),
        (CugraphNativeDefault::Alpha, CugraphAlgorithmParams::PersonalizedPageRank(params)) => {
            json!(params.pagerank.alpha)
        },
        (CugraphNativeDefault::Alpha, CugraphAlgorithmParams::KatzCentrality(params)) => json!(params.alpha),
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::PageRank(params)) => json!(params.tolerance),
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::PersonalizedPageRank(params)) => {
            json!(params.pagerank.tolerance)
        },
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::EigenvectorCentrality(params)) => {
            json!(params.tolerance)
        },
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::KatzCentrality(params)) => json!(params.tolerance),
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::Hits(params)) => json!(params.tolerance),
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::PageRank(params)) => json!(params.max_iterations),
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::PersonalizedPageRank(params)) => {
            json!(params.pagerank.max_iterations)
        },
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::EigenvectorCentrality(params)) => {
            json!(params.max_iterations)
        },
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::KatzCentrality(params)) => {
            json!(params.max_iterations)
        },
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::Hits(params)) => json!(params.max_iterations),
        (CugraphNativeDefault::FailOnNonconvergence, CugraphAlgorithmParams::PageRank(params)) => {
            json!(params.fail_on_nonconvergence)
        },
        (CugraphNativeDefault::FailOnNonconvergence, CugraphAlgorithmParams::PersonalizedPageRank(params)) => {
            json!(params.pagerank.fail_on_nonconvergence)
        },
        (CugraphNativeDefault::FailOnNonconvergence, CugraphAlgorithmParams::EigenvectorCentrality(params)) => {
            json!(params.fail_on_nonconvergence)
        },
        (CugraphNativeDefault::FailOnNonconvergence, CugraphAlgorithmParams::KatzCentrality(params)) => {
            json!(params.fail_on_nonconvergence)
        },
        (CugraphNativeDefault::FailOnNonconvergence, CugraphAlgorithmParams::Hits(params)) => {
            json!(params.fail_on_nonconvergence)
        },
        (CugraphNativeDefault::MaxLevel, CugraphAlgorithmParams::Louvain(params)) => json!(params.max_level),
        (CugraphNativeDefault::MaxLevel, CugraphAlgorithmParams::Leiden(params)) => json!(params.max_level),
        (CugraphNativeDefault::MaxLevel, CugraphAlgorithmParams::Ecg(params)) => json!(params.max_level),
        (CugraphNativeDefault::DepthLimit, CugraphAlgorithmParams::Bfs(params)) => json!(params.depth_limit),
        (CugraphNativeDefault::OutputMode, CugraphAlgorithmParams::Bfs(params)) => json!(params.output.mode.as_str()),
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::Louvain(params)) => json!(params.tolerance),
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::Ecg(params)) => json!(params.tolerance),
        (CugraphNativeDefault::Resolution, CugraphAlgorithmParams::Louvain(params)) => json!(params.resolution),
        (CugraphNativeDefault::Resolution, CugraphAlgorithmParams::Leiden(params)) => json!(params.resolution),
        (CugraphNativeDefault::Resolution, CugraphAlgorithmParams::Ecg(params)) => json!(params.resolution),
        (CugraphNativeDefault::Beta, CugraphAlgorithmParams::KatzCentrality(params)) => json!(params.beta),
        (CugraphNativeDefault::Normalize, CugraphAlgorithmParams::Hits(params)) => json!(params.normalize),
        (CugraphNativeDefault::Normalized, CugraphAlgorithmParams::BetweennessCentrality(params)) => {
            json!(params.normalized)
        },
        (CugraphNativeDefault::Normalized, CugraphAlgorithmParams::EdgeBetweennessCentrality(params)) => {
            json!(params.normalized)
        },
        (CugraphNativeDefault::Seeds, CugraphAlgorithmParams::BetweennessCentrality(_)) => Value::Null,
        (CugraphNativeDefault::Seeds, CugraphAlgorithmParams::EdgeBetweennessCentrality(_)) => Value::Null,
        (CugraphNativeDefault::K, CugraphAlgorithmParams::BetweennessCentrality(params)) => json!(params.k),
        (CugraphNativeDefault::K, CugraphAlgorithmParams::EdgeBetweennessCentrality(params)) => json!(params.k),
        (CugraphNativeDefault::K, CugraphAlgorithmParams::KCore(params)) => json!(params.k),
        (CugraphNativeDefault::IncludeEndpoints, CugraphAlgorithmParams::BetweennessCentrality(params)) => {
            json!(params.include_endpoints)
        },
        (CugraphNativeDefault::ExactVertexThreshold, CugraphAlgorithmParams::BetweennessCentrality(params)) => {
            json!(params.exact_vertex_threshold)
        },
        (CugraphNativeDefault::ExactVertexThreshold, CugraphAlgorithmParams::EdgeBetweennessCentrality(params)) => {
            json!(params.exact_vertex_threshold)
        },
        (CugraphNativeDefault::Cutoff, CugraphAlgorithmParams::Sssp(params)) => json!(params.cutoff),
        (CugraphNativeDefault::DegreeType, CugraphAlgorithmParams::CoreNumber(params)) => {
            json!(params.degree_type.as_str())
        },
        (CugraphNativeDefault::DegreeType, CugraphAlgorithmParams::KCore(params)) => json!(params.degree_type.as_str()),
        (CugraphNativeDefault::Seed, CugraphAlgorithmParams::Leiden(params)) => json!(params.seed),
        (CugraphNativeDefault::Seed, CugraphAlgorithmParams::Ecg(params)) => json!(params.seed),
        (CugraphNativeDefault::Seed, CugraphAlgorithmParams::SpectralModularityMaximization(params)) => {
            json!(params.seed)
        },
        (CugraphNativeDefault::Seed, CugraphAlgorithmParams::ForceAtlas2(params)) => json!(params.seed),
        (CugraphNativeDefault::MinWeight, CugraphAlgorithmParams::Ecg(params)) => json!(params.min_weight),
        (CugraphNativeDefault::EnsembleSize, CugraphAlgorithmParams::Ecg(params)) => json!(params.ensemble_size),
        (CugraphNativeDefault::NClusters, CugraphAlgorithmParams::SpectralModularityMaximization(params)) => {
            json!(params.n_clusters)
        },
        (CugraphNativeDefault::NEigenvectors, CugraphAlgorithmParams::SpectralModularityMaximization(params)) => {
            json!(params.n_eigenvectors)
        },
        (CugraphNativeDefault::Tolerance, CugraphAlgorithmParams::SpectralModularityMaximization(params)) => {
            json!(params.tolerance)
        },
        (CugraphNativeDefault::MaxIterations, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.max_iterations)
        },
        (CugraphNativeDefault::OutboundAttractionDistribution, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.outbound_attraction_distribution)
        },
        (CugraphNativeDefault::LinLogMode, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.lin_log_mode)
        },
        (CugraphNativeDefault::PreventOverlapping, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.prevent_overlapping)
        },
        (CugraphNativeDefault::OverlapScalingRatio, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.overlap_scaling_ratio)
        },
        (CugraphNativeDefault::EdgeWeightInfluence, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.edge_weight_influence)
        },
        (CugraphNativeDefault::JitterTolerance, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.jitter_tolerance)
        },
        (CugraphNativeDefault::BarnesHutOptimize, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.barnes_hut_optimize)
        },
        (CugraphNativeDefault::BarnesHutTheta, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.barnes_hut_theta)
        },
        (CugraphNativeDefault::ScalingRatio, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.scaling_ratio)
        },
        (CugraphNativeDefault::StrongGravityMode, CugraphAlgorithmParams::ForceAtlas2(params)) => {
            json!(params.strong_gravity_mode)
        },
        (CugraphNativeDefault::Gravity, CugraphAlgorithmParams::ForceAtlas2(params)) => json!(params.gravity),
        (CugraphNativeDefault::Verbose, CugraphAlgorithmParams::ForceAtlas2(params)) => json!(params.verbose),
        (field, params) => panic!("cuGraph argument default {field:?} is not defined for {params:?}"),
    })
}
