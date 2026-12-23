//! Input columns that the result of a GPU function repeats.
//!
//! A GPU function can name columns of a relation argument that it does not
//! compute with. Its result has an ordinal column that numbers, for every
//! result row, the row of that relation which the result row belongs to. The
//! named columns are gathered by that ordinal and follow the function's own
//! columns with their names, types and nullability.

use super::SchemaRef;
use crate::datatypes::arrow_data_types_match_except_list_child_names;

/// Result column that numbers the dataset row of each neighbor.
///
/// A search of part of a dataset adds to these ordinals the rows before that
/// part, and a filtered search counts only the rows that pass. The dataset
/// columns are therefore gathered by the row that the search itself returned,
/// before it is numbered for the result.
pub const NEIGHBOR_ORDINAL_COLUMN: &str = "neighbor_ordinal";

/// Columns of one relation that a function result repeats.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PassthroughColumns {
    /// Position among the node's inputs of the relation that holds the columns.
    ///
    /// For [`NEIGHBOR_ORDINAL_COLUMN`] this can be another relation than the
    /// searched dataset: a search of a retained index does not read its
    /// dataset. Row `i` of the relation is then row `i` of the index.
    pub input: usize,
    /// Result column that numbers the row of the relation.
    pub ordinal: &'static str,
    /// Column names, in result order.
    pub columns: Vec<String>,
}

/// Whether `actual` has the columns of `function`, followed by the columns that
/// `passthrough` names with the types they have in their relations.
pub(crate) fn is_schema_with_passthrough<'a>(
    actual: &SchemaRef,
    function: &SchemaRef,
    passthrough: &[PassthroughColumns],
    input_schema: impl Fn(usize) -> Option<&'a SchemaRef>,
) -> bool {
    if passthrough.is_empty() {
        return actual == function;
    }
    let (own, repeated) = actual.fields().split_at(function.fields().len().min(actual.fields().len()));
    let named = passthrough.iter().flat_map(|part| part.columns.iter().map(|column| (part.input, column)));
    own == &function.fields()[..]
        && repeated.len() == named.clone().count()
        && repeated.iter().zip(named).all(|(field, (input, column))| {
            field.name() == column
                && input_schema(input).and_then(|schema| schema.field_with_name(column).ok()).is_some_and(|source| {
                    arrow_data_types_match_except_list_child_names(source.data_type(), field.data_type())
                })
        })
}
