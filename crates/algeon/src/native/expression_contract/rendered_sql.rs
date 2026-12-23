use std::sync::Arc;

use datafusion::{
    common::tree_node::{Transformed, TreeNode},
    physical_expr::{
        PhysicalExpr,
        expressions::{Column, Literal},
    },
    physical_expr_common::physical_expr::fmt_sql,
};

/// Stands for a literal in [`LiteralText::Masked`] text.
const MASKED_LITERAL: &str = "?";

/// Whether expression text shows its literals.
///
/// Planning sees a bound statement parameter as an ordinary literal, and
/// constant folding can combine it with literals of the SQL text. The masked
/// text therefore replaces every literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiteralText {
    Shown,
    Masked,
}

/// Physical expressions in SQL form without column indexes, with and without
/// their literals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RenderedSql {
    shown: String,
    masked: String,
}

impl RenderedSql {
    pub(crate) fn of(expr: &Arc<dyn PhysicalExpr>) -> Self {
        // The rewrite only swaps leaves. Text that it cannot rewrite is one mask.
        let masked = Arc::clone(expr)
            .transform_up(|expr| {
                Ok(if expr.is::<Literal>() {
                    Transformed::yes(Arc::new(Column::new(MASKED_LITERAL, 0)) as Arc<dyn PhysicalExpr>)
                } else {
                    Transformed::no(expr)
                })
            })
            .map_or_else(|_| MASKED_LITERAL.to_string(), |masked| fmt_sql(masked.data.as_ref()).to_string());
        Self { shown: fmt_sql(expr.as_ref()).to_string(), masked }
    }

    /// Applies `edit` to both texts.
    pub(crate) fn map(self, edit: impl Fn(String) -> String) -> Self {
        Self { shown: edit(self.shown), masked: edit(self.masked) }
    }

    pub(crate) fn join(parts: &[Self], separator: &str) -> Self {
        let join = |literals| parts.iter().map(|part| part.text(literals)).collect::<Vec<_>>().join(separator);
        Self { shown: join(LiteralText::Shown), masked: join(LiteralText::Masked) }
    }

    pub(crate) fn text(&self, literals: LiteralText) -> &str {
        match literals {
            LiteralText::Shown => &self.shown,
            LiteralText::Masked => &self.masked,
        }
    }
}
