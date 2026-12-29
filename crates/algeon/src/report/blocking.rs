//! Plan element blocking a native candidate, and the shared description
//! rendered across report projections.

use arrow::datatypes::DataType;
use datafusion::logical_expr::WindowFrame;
use query_planning::{capability::Reason, datatypes::diagnostic_arrow_type};
use serde_json::{Map, Value};

use super::{NotSupportedDetail, UnsupportedColumnDetail};
use crate::{
    error::breaks_line,
    native::{
        ExpressionCapability, ExpressionRejection, ExpressionRejectionSubject, LiteralText, MAX_CASE_REWRITE_NODES,
        RenderedSql, truncate_sql,
    },
};

/// DataFusion's name of the file format that native lowering reads.
const PARQUET: &str = "parquet";

/// Plan element, outside the expression contract, that blocked a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlanBlocker {
    /// A physical operator with no native counterpart.
    Operator(String),
    /// A DataFusion operator that keeps a contract the native fragment below
    /// it would break.
    ParentOperator(String),
    /// A table function over metadata, whose rows DataFusion holds.
    MetadataFunction(&'static str),
    /// A join without conditions whose output columns the query does not read.
    /// The native join has no column to count its rows by.
    JoinWithoutColumns,
    Aggregate {
        function: String,
        defect: AggregateDefect,
    },
    /// Partial and final aggregate stages that native lowering cannot lower as
    /// one aggregate; the clause says what differs between them.
    DistributedAggregate(String),
    Window {
        function: String,
        defect: WindowDefect,
    },
    Unnest(UnnestDefect),
    /// A `NOT IN` subquery, whose join tells a NULL from an unmatched value.
    NotIn(NotInDefect),
    /// An `EXISTS` or `IN` subquery that gives a value instead of filtering
    /// rows. DataFusion plans it as a mark join.
    SubqueryValue(SubqueryValueDefect),
    /// An ordering the native plan cannot reproduce: the declared output
    /// ordering of the replaced subtree, or the input ordering of a window.
    Ordering {
        required_by: &'static str,
        ordering: Option<RenderedSql>,
    },
    /// A file scan that the native source contract cannot read. The format is
    /// the cause if it is not Parquet, and otherwise the candidate's
    /// `NativeSource*` reason names the feature.
    Source {
        file_format: String,
        object_store_url: String,
        object_count: usize,
    },
}

/// What planning the query for one partition (`SET
/// datafusion.execution.target_partitions = 1`) does to a candidate that
/// DataFusion shaped for several partitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SinglePartitionOutcome {
    /// DataFusion plans a shape that native lowering handles.
    #[default]
    Lowers,
    /// The blocker remains at one partition: the plan fixes its partitions
    /// itself, or the rejected expression has no native form in a single
    /// stage either.
    StillRejected,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AggregateDefect {
    UnsupportedFunction,
    Distinct,
    /// `DISTINCT` in a call with a `FILTER` clause. Without the clause,
    /// DataFusion can plan the distinct values as a grouping below the
    /// aggregate, which has a native form.
    DistinctWithFilter,
    /// As [`Self::DistinctWithFilter`], for an `ORDER BY` clause.
    DistinctWithOrderBy,
    OrderBy,
    /// A collected list or string without an `ORDER BY` clause beside a call
    /// whose clause needs the rows in another order.
    MissingOrderBy,
    /// The filters of the final and partial stages differ.
    Filter,
    ArgumentCount(usize),
    /// A percentile, delimiter or centroid count that is not a valid constant.
    Arguments,
    IgnoreNulls {
        /// Whether the argument is a group key of the aggregation below, as
        /// DataFusion plans a `DISTINCT` call. A `FILTER` clause in place of
        /// `IGNORE NULLS` then prevents that plan.
        over_group_key: bool,
    },
    /// The function has no partial-stage native kernel.
    PartialStage,
    /// An aggregate that reads whole groups, such as `MEDIAN`, next to a
    /// floating-point statistical aggregate.
    WholeGroupWithStatistical,
    /// The function has no native kernel for grouping sets.
    GroupingSets,
    /// DataFusion reads the aggregate input through more than one partition,
    /// so its floating-point result depends on partition arrival order.
    PartitionedInput,
    /// The function returns this type for its argument, and the type has no
    /// native form. `AVG` of a wide decimal returns a `Decimal256`.
    ResultType(DataType),
}

impl AggregateDefect {
    const fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedFunction => "unsupported_function",
            Self::Distinct => "distinct",
            Self::DistinctWithFilter => "distinct_with_filter",
            Self::DistinctWithOrderBy => "distinct_with_order_by",
            Self::OrderBy => "order_by",
            Self::MissingOrderBy => "missing_order_by",
            Self::Filter => "filter",
            Self::ArgumentCount(_) => "argument_count",
            Self::Arguments => "arguments",
            Self::IgnoreNulls { .. } => "ignore_nulls",
            Self::PartialStage => "partial_stage",
            Self::WholeGroupWithStatistical => "whole_group_with_statistical",
            Self::GroupingSets => "grouping_sets",
            Self::PartitionedInput => "partitioned_input",
            Self::ResultType(_) => "result_type",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WindowDefect {
    UnsupportedFunction,
    MissingOrderBy,
    UnsupportedFrame(Box<WindowFrame>),
    /// An `IGNORE NULLS` clause.
    IgnoreNulls,
    /// An offset or default argument that is not a constant.
    Arguments,
}

impl WindowDefect {
    const fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedFunction => "unsupported_function",
            Self::MissingOrderBy => "missing_order_by",
            Self::UnsupportedFrame(_) => "unsupported_frame",
            Self::IgnoreNulls => "ignore_nulls",
            Self::Arguments => "arguments",
        }
    }
}

/// Why the join of a `NOT IN` subquery has no native form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NotInDefect {
    /// The join compares this many columns: several values, or one value and
    /// the columns the subquery equates with the outer query.
    SeveralKeys(usize),
    /// The subquery reads the outer query in this condition.
    Condition(RenderedSql),
}

impl NotInDefect {
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::SeveralKeys(_) => "several_keys",
            Self::Condition(_) => "condition",
        }
    }
}

/// Why a mark join has no native form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SubqueryValueDefect {
    /// The value of the `IN` or `NOT IN` can be NULL. The plan does not tell the
    /// two apart, because the negation is an expression above the join.
    NullableIn,
    /// The join has this condition beside its equality keys, or no key.
    Condition(RenderedSql),
    /// The subquery reads nothing of the outer query.
    Uncorrelated,
}

impl SubqueryValueDefect {
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::NullableIn => "nullable_in",
            Self::Condition(_) => "condition",
            Self::Uncorrelated => "uncorrelated",
        }
    }
}

/// Why an `unnest` has no native form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnnestDefect {
    /// The operator expands this many list columns side by side.
    SeveralLists(usize),
    /// A list of lists that one operator expands more than one level.
    NestedList,
    StructColumn,
    /// The type of a list that native execution does not carry.
    ListType(String),
    /// A null list gives a row and an empty list gives none.
    NullListsOnly,
}

impl UnnestDefect {
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::SeveralLists(_) => "several_lists",
            Self::NestedList => "nested_list",
            Self::StructColumn => "struct_column",
            Self::ListType(_) => "list_type",
            Self::NullListsOnly => "null_lists_only",
        }
    }
}

/// What blocked one native candidate, or what planning rejected in a query
/// before it had one: a stable machine kind and a one-line human text, in the
/// form every report projection carries.
///
/// The text and type names can quote caller identifiers and SQL; error
/// boundaries treat this text as client detail and exclude it from operational
/// logs. The kind uses a fixed vocabulary and is log-safe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blocking {
    kind: &'static str,
    text: String,
    fields: Vec<(&'static str, Value)>,
}

impl Blocking {
    fn new(kind: &'static str, text: String, fields: Vec<(&'static str, String)>) -> Self {
        Self::with_values(kind, text, fields.into_iter().map(|(key, value)| (key, Value::String(value))).collect())
    }

    /// A subject with fields that are not all strings.
    ///
    /// `text` is one line of every report, so a control character of a quoted
    /// identifier or literal is escaped in it. The fields keep the name as it is.
    pub(crate) fn with_values(kind: &'static str, text: String, fields: Vec<(&'static str, Value)>) -> Self {
        let text = if text.contains(breaks_line) {
            text.chars().fold(String::with_capacity(text.len()), |mut line, ch| {
                if breaks_line(ch) {
                    line.extend(ch.escape_default())
                } else {
                    line.push(ch)
                }
                line
            })
        } else {
            text
        };
        Self { kind, text, fields }
    }

    /// Stable machine kind: `operator`, `parent_operator`, `metadata_function`, `aggregate_function`,
    /// `distributed_aggregate`, `window_function`, `unnest`, `scalar_function`, `cast`,
    /// `binary_operator`, `unary_operator`, `literal`, `expression`,
    /// `column_type`, `ordering`, `source`, or `compiled_contract` for a
    /// candidate; `relation_field`, `column_reference`, or
    /// `repeated_function_call` for a query rejected before it had one.
    pub const fn kind(&self) -> &'static str {
        self.kind
    }

    /// One-line description of the subject. That of a candidate reads after
    /// "does not support", such as ``cast from Int64 to Int32 in `CAST(buys AS INT)` ``.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The kind, the text, and the structured fields of the subject.
    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("kind".to_string(), Value::String(self.kind.to_string()));
        object.insert("text".to_string(), Value::String(self.text.clone()));
        for (key, value) in &self.fields {
            object.insert((*key).to_string(), value.clone());
        }
        Value::Object(object)
    }
}

impl NotSupportedDetail {
    /// Element that blocked this candidate, when reported by the planning site.
    /// Report projections read this description directly.
    ///
    /// A subject named by the expression contract (a cast, function, or operator)
    /// is the most specific cause. An unsupported column type follows, then
    /// the plan element, then an unsegmented expression rejection, then
    /// admission rejection.
    pub fn blocking(&self) -> Option<Blocking> {
        self.blocking_with(LiteralText::Shown)
    }

    /// [`Self::blocking`] with the literals of its expressions shown or masked.
    pub(crate) fn blocking_with(&self, literals: LiteralText) -> Option<Blocking> {
        if let Some(rejection) = self.named_expression() {
            return Some(expression_blocking(rejection, literals));
        }
        if let Some(column) = &self.column {
            return Some(column_blocking(column));
        }
        if let Some(blocker) = &self.blocker {
            return Some(plan_blocking(blocker, literals));
        }
        if let Some(rejection) = &self.expression
            && rejection.sql().is_some()
        {
            return Some(expression_blocking(rejection, literals));
        }
        self.admission.as_ref().map(|admission| {
            let reason = admission.reason.as_str();
            let boundary = admission.boundary();
            // The candidate has a `reason_code` of its own.
            let mut fields = vec![("contract_reason", reason.to_string()), ("boundary", boundary.to_string())];
            // One reason covers many local rules, and only the rule tells the
            // caller what to change.
            let rule = admission.facts.get("rule").map_or(reason, String::as_str);
            fields.extend(admission.facts.get("rule").map(|rule| ("rule", rule.clone())));
            if let Some(family) = admission.facts.get("expression_family") {
                // The plan's text for the expression quotes its literals, so
                // masked text names the family alone.
                let expression = admission
                    .facts
                    .get("expression")
                    .filter(|_| literals == LiteralText::Shown)
                    .map(|expression| truncate_sql(expression.clone()));
                let location = expression.as_ref().map(|text| format!(" `{text}`")).unwrap_or_default();
                fields.push(("expression_family", family.clone()));
                fields.extend(expression.map(|text| ("expression", text)));
                return Blocking::new(
                    "expression",
                    format!("`{family}` expression{location}, by rule `{rule}` at the {boundary} boundary"),
                    fields,
                );
            }
            Blocking::new(
                "compiled_contract",
                format!("compiled contract rule `{rule}` at the {boundary} boundary"),
                fields,
            )
        })
    }
}

impl NotSupportedDetail {
    /// Whether the blocker is an expression of a condition that a join
    /// evaluates while it matches rows. The expression contract refuses such an
    /// expression, or query planning refuses the lowered one.
    pub(crate) fn blocks_join_condition(&self) -> bool {
        self.expression.as_ref().is_some_and(|rejection| rejection.is_in_join_condition())
            || self
                .admission
                .as_ref()
                .is_some_and(|admission| admission.reason == Reason::UnsupportedJoinResidualExpressionCapability)
    }

    /// Whether a cast can remove the blocking type: the plan has no column of
    /// an unsupported type, for which native lowering has no cast, and it can
    /// cast the operands of the blocking expression.
    pub(crate) fn a_cast_can_help(&self) -> bool {
        self.column.is_none() && self.expression.as_ref().is_some_and(|rejection| rejection.a_cast_can_help())
    }

    /// Whether the blocker is the `IGNORE NULLS` clause of an aggregate that a
    /// `FILTER` clause can replace.
    pub(crate) fn blocks_ignore_nulls(&self) -> bool {
        self.named_expression().is_none()
            && matches!(
                self.blocker.as_deref(),
                Some(PlanBlocker::Aggregate { defect: AggregateDefect::IgnoreNulls { over_group_key: false }, .. })
            )
    }

    /// Whether the blocker is a scan of files that are not Parquet.
    pub(crate) fn blocks_file_format(&self) -> bool {
        self.named_expression().is_none()
            && self.column.is_none()
            && matches!(self.blocker.as_deref(), Some(PlanBlocker::Source { file_format, .. }) if file_format != PARQUET)
    }

    /// Whether the report names a column or an expression whose type is the
    /// cause.
    pub(crate) fn names_a_type(&self) -> bool {
        self.column.is_some() || self.expression.is_some()
    }

    /// Whether the blocker is an aggregate over decimals whose result is wider
    /// than native lowering supports. Over `DOUBLE`, it returns a `DOUBLE`.
    pub(crate) fn blocks_decimal_result(&self) -> bool {
        matches!(
            self.blocker.as_deref(),
            Some(PlanBlocker::Aggregate { defect: AggregateDefect::ResultType(data_type), .. }) if data_type.is_decimal()
        )
    }

    fn named_expression(&self) -> Option<&ExpressionRejection> {
        self.expression
            .as_deref()
            .filter(|rejection| !matches!(rejection.subject(), ExpressionRejectionSubject::Unnamed))
    }

    /// The unsupported column, when it is the subject [`Self::blocking`] reports.
    pub(crate) fn blocking_column(&self) -> Option<&UnsupportedColumnDetail> {
        self.column.as_ref().filter(|_| self.named_expression().is_none())
    }
}

fn column_blocking(column: &UnsupportedColumnDetail) -> Blocking {
    Blocking::new(
        "column_type",
        format!("{} column `{}` with Arrow type `{}`", column.role, column.name, column.data_type),
        vec![
            ("column", column.name.clone()),
            ("data_type", column.data_type.clone()),
            ("role", column.role.to_string()),
        ],
    )
}

fn expression_blocking(rejection: &ExpressionRejection, literals: LiteralText) -> Blocking {
    let sql = rejection.sql().map(|sql| sql.text(literals));
    let location = sql.map(|sql| format!(" in `{sql}`")).unwrap_or_default();
    let mut fields = Vec::new();
    let (kind, text) = match rejection.subject() {
        ExpressionRejectionSubject::Cast { source, target } => {
            let (source, target) = (diagnostic_arrow_type(source), diagnostic_arrow_type(target));
            let word = if rejection.capability() == ExpressionCapability::TryCastPair { "try cast" } else { "cast" };
            fields.push(("source_type", source.clone()));
            fields.push(("target_type", target.clone()));
            ("cast", format!("{word} from {source} to {target}{location}"))
        },
        ExpressionRejectionSubject::ScalarFunction(name) => {
            fields.push(("function", name.clone()));
            ("scalar_function", format!("scalar function {name}{location}"))
        },
        ExpressionRejectionSubject::BinaryOperator { operator, left, right } => {
            let (left, right) = (diagnostic_arrow_type(left), diagnostic_arrow_type(right));
            fields.push(("operator", operator.to_string()));
            fields.push(("left_type", left.clone()));
            fields.push(("right_type", right.clone()));
            ("binary_operator", format!("binary operator `{operator}` over {left} and {right}{location}"))
        },
        ExpressionRejectionSubject::UnaryOperator { operator, operand } => {
            let operand = diagnostic_arrow_type(operand);
            fields.push(("operator", (*operator).to_string()));
            fields.push(("operand_type", operand.clone()));
            ("unary_operator", format!("unary operator `{operator}` over {operand}{location}"))
        },
        ExpressionRejectionSubject::ValueType(data_type) => {
            let data_type = diagnostic_arrow_type(data_type);
            fields.push(("data_type", data_type.clone()));
            let text = match sql {
                Some(sql) => format!("expression `{sql}` of type {data_type}"),
                None => format!("expression of type {data_type}"),
            };
            ("expression", text)
        },
        ExpressionRejectionSubject::LiteralType(data_type) => {
            let data_type = diagnostic_arrow_type(data_type);
            fields.push(("data_type", data_type.clone()));
            ("literal", format!("literal of type {data_type}{location}"))
        },
        ExpressionRejectionSubject::Unnamed | ExpressionRejectionSubject::DynamicFilterError(_) => {
            let size = if rejection.capability() == ExpressionCapability::JoinResidualCaseSize {
                format!(", a join condition that takes more than {MAX_CASE_REWRITE_NODES} operations without `CASE`")
            } else {
                String::new()
            };
            ("expression", format!("expression{location}{size}"))
        },
    };
    if let Some(sql) = sql {
        fields.push(("expression", sql.to_string()));
    }
    Blocking::new(kind, text, fields)
}

fn plan_blocking(blocker: &PlanBlocker, literals: LiteralText) -> Blocking {
    match blocker {
        PlanBlocker::Operator(name) => {
            Blocking::new("operator", format!("operator {name}"), vec![("operator", name.clone())])
        },
        PlanBlocker::ParentOperator(name) => Blocking::new(
            "parent_operator",
            format!("a native fragment below operator {name}"),
            vec![("operator", name.clone())],
        ),
        PlanBlocker::MetadataFunction(name) => Blocking::new(
            "metadata_function",
            format!("metadata function {name}"),
            vec![("function", (*name).to_string())],
        ),
        PlanBlocker::JoinWithoutColumns => Blocking::new(
            "operator",
            "a cross join of which the query reads no column".to_string(),
            vec![("operator", "CrossJoinExec".to_string())],
        ),
        PlanBlocker::Aggregate { function, defect } => {
            let mut fields = vec![("function", function.clone()), ("defect", defect.code().to_string())];
            let text = match defect {
                AggregateDefect::UnsupportedFunction => format!("aggregate function {function}"),
                AggregateDefect::Distinct => format!("aggregate function {function} with DISTINCT"),
                AggregateDefect::DistinctWithFilter => {
                    format!("aggregate function {function} with DISTINCT and FILTER")
                },
                AggregateDefect::DistinctWithOrderBy => {
                    format!("aggregate function {function} with DISTINCT and ORDER BY")
                },
                AggregateDefect::OrderBy => format!("aggregate function {function} with ORDER BY"),
                AggregateDefect::MissingOrderBy => {
                    format!("aggregate function {function} without ORDER BY beside a call with ORDER BY")
                },
                AggregateDefect::Filter => {
                    format!("aggregate function {function} with FILTER clauses that differ between aggregation stages")
                },
                AggregateDefect::ArgumentCount(count) => {
                    format!("aggregate function {function} with {count} arguments")
                },
                AggregateDefect::Arguments => {
                    format!(
                        "aggregate function {function} with a second or third argument that is not a valid constant"
                    )
                },
                AggregateDefect::IgnoreNulls { .. } => format!("aggregate function {function} with IGNORE NULLS"),
                AggregateDefect::PartialStage => {
                    format!("aggregate function {function} in a partial aggregation stage")
                },
                AggregateDefect::WholeGroupWithStatistical => {
                    format!("aggregate function {function} next to a standard deviation or variance aggregate")
                },
                AggregateDefect::GroupingSets => {
                    format!("aggregate function {function} in a grouping set aggregate")
                },
                AggregateDefect::PartitionedInput => {
                    format!("aggregate function {function} over input that DataFusion reads in several partitions")
                },
                AggregateDefect::ResultType(data_type) => {
                    let data_type = diagnostic_arrow_type(data_type);
                    fields.push(("data_type", data_type.clone()));
                    format!("aggregate function {function} with the result type {data_type}")
                },
            };
            Blocking::new("aggregate_function", text, fields)
        },
        PlanBlocker::DistributedAggregate(difference) => Blocking::new(
            "distributed_aggregate",
            format!("distributed aggregate where {difference}"),
            vec![("difference", difference.clone())],
        ),
        PlanBlocker::Window { function, defect } => {
            let mut fields = vec![("function", function.clone()), ("defect", defect.code().to_string())];
            let text = match defect {
                WindowDefect::UnsupportedFunction => format!("window function {function}"),
                WindowDefect::MissingOrderBy => format!("window function {function} without ORDER BY"),
                WindowDefect::UnsupportedFrame(frame) => {
                    fields.push(("frame", frame.to_string()));
                    format!("window function {function} over frame {frame}")
                },
                WindowDefect::IgnoreNulls => format!("window function {function} with IGNORE NULLS"),
                WindowDefect::Arguments => {
                    format!("window function {function} with an offset or default that is not a constant")
                },
            };
            Blocking::new("window_function", text, fields)
        },
        PlanBlocker::Unnest(defect) => {
            let text = match defect {
                UnnestDefect::SeveralLists(count) => format!("unnest of {count} list columns in one SELECT"),
                UnnestDefect::NestedList => "unnest of a nested list".to_string(),
                UnnestDefect::StructColumn => "unnest of a struct column".to_string(),
                UnnestDefect::ListType(data_type) => format!("unnest of a list with type {data_type}"),
                UnnestDefect::NullListsOnly => {
                    "unnest that keeps a row for a null list and drops an empty list".to_string()
                },
            };
            Blocking::new("unnest", text, vec![("defect", defect.code().to_string())])
        },
        PlanBlocker::NotIn(defect) => {
            let mut fields = vec![("defect", defect.code().to_string())];
            let text = match defect {
                NotInDefect::SeveralKeys(count) => format!("NOT IN subquery joined on {count} columns"),
                NotInDefect::Condition(condition) => {
                    let condition = condition.text(literals);
                    fields.push(("condition", condition.to_string()));
                    format!("NOT IN subquery with the further join condition `{condition}`")
                },
            };
            Blocking::new("not_in", text, fields)
        },
        PlanBlocker::SubqueryValue(defect) => {
            let mut fields = vec![("defect", defect.code().to_string())];
            let text = match defect {
                SubqueryValueDefect::NullableIn => "IN or NOT IN subquery used as a value".to_string(),
                SubqueryValueDefect::Condition(condition) => {
                    let condition = condition.text(literals);
                    fields.push(("condition", condition.to_string()));
                    format!("EXISTS or IN subquery used as a value, with the join condition `{condition}`")
                },
                SubqueryValueDefect::Uncorrelated => {
                    "EXISTS subquery used as a value that reads no column of the outer query".to_string()
                },
            };
            Blocking::new("subquery_value", text, fields)
        },
        PlanBlocker::Ordering { required_by, ordering } => {
            let mut fields = vec![("required_by", (*required_by).to_string())];
            let text = match ordering {
                Some(ordering) => {
                    let ordering = ordering.text(literals);
                    fields.push(("ordering", ordering.to_string()));
                    format!("{required_by} `{ordering}`")
                },
                None => (*required_by).to_string(),
            };
            Blocking::new("ordering", text, fields)
        },
        PlanBlocker::Source { file_format, object_store_url, object_count } => {
            let objects = if *object_count == 1 { "object" } else { "objects" };
            // Parquet is a name, and the other formats are acronyms.
            let format = if file_format == PARQUET { "Parquet".to_string() } else { file_format.to_uppercase() };
            Blocking::new(
                "source",
                format!("{format} scan of {object_count} {objects} in `{object_store_url}`"),
                vec![
                    ("file_format", file_format.clone()),
                    ("object_store_url", object_store_url.clone()),
                    ("object_count", object_count.to_string()),
                ],
            )
        },
    }
}
