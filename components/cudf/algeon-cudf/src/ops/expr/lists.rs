use super::*;

/// List operations that can be applied within an [`Expr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListOperator {
    /// The element at a position that counts from 0, or from the end of the
    /// list when it is negative.
    Element(i32),
    /// The number of elements.
    Len,
}

/// List expression methods on `LIST` columns.
///
/// Construct via [`Expr::list`]. Methods on this type produce row-aligned
/// expressions that preserve the input column name.
pub struct ExprListNamespace(pub(super) Expr);

impl ExprListNamespace {
    /// The element of each list at `index`, which counts from 0, or from the
    /// end of the list when it is negative. A null list, and a list without an
    /// element at `index`, give null.
    pub fn element(self, index: i32) -> Expr {
        Expr::ListOp { input: Box::new(self.0), op: ListOperator::Element(index) }
    }

    /// Element count per list as `Int32`, null elements included. An empty
    /// list gives 0 and a null list gives null.
    pub fn len(self) -> Expr {
        Expr::ListOp { input: Box::new(self.0), op: ListOperator::Len }
    }
}
