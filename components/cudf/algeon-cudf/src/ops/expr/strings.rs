use super::*;

/// String operations that can be applied within an [`Expr`].
#[derive(Debug, Clone)]
pub enum StringOperator {
    Lower,
    Upper,
    Strip(String),
    LStrip(String),
    RStrip(String),
    Len,
    ByteCount,
    Contains(String),
    StartsWith(String),
    EndsWith(String),
    Like { pattern: String, escape: Option<String> },
    ContainsRe(String),
    ReplaceWithBackrefs { pattern: String, replacement: String },
    Replace { target: String, replacement: String },
    SplitPart { delimiter: String, index: i32 },
    Find(String),
    Slice(StringSliceOptions),
}

/// String expression methods on string columns.
///
/// Construct via [`Expr::str`]. Methods on this type produce row-aligned
/// expressions that preserve the input column name.
pub struct ExprStringNamespace(pub(super) Expr);

impl ExprStringNamespace {
    /// Convert each string element to lowercase.
    pub fn lower(self) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Lower }
    }

    /// Convert each string element to uppercase.
    pub fn upper(self) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Upper }
    }

    /// Strip whitespace from both sides.
    pub fn strip(self) -> Expr {
        self.strip_chars("")
    }

    /// Strip the provided set of characters from both sides.
    pub fn strip_chars(self, to_strip: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Strip(to_strip.into()) }
    }

    /// Strip leading whitespace.
    pub fn lstrip(self) -> Expr {
        self.lstrip_chars("")
    }

    /// Strip the provided set of characters from the left side.
    pub fn lstrip_chars(self, to_strip: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::LStrip(to_strip.into()) }
    }

    /// Strip trailing whitespace.
    pub fn rstrip(self) -> Expr {
        self.rstrip_chars("")
    }

    /// Strip the provided set of characters from the right side.
    pub fn rstrip_chars(self, to_strip: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::RStrip(to_strip.into()) }
    }

    /// Character count per string element.
    pub fn len(self) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Len }
    }

    /// Byte count per string element.
    pub fn byte_count(self) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::ByteCount }
    }

    /// Literal substring containment test. Returns BOOL8.
    pub fn contains(self, pat: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Contains(pat.into()) }
    }

    /// Starts-with test. Returns BOOL8.
    pub fn starts_with(self, pat: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::StartsWith(pat.into()) }
    }

    /// Ends-with test. Returns BOOL8.
    pub fn ends_with(self, pat: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::EndsWith(pat.into()) }
    }

    /// SQL `LIKE` pattern match. Returns BOOL8.
    ///
    /// `%` matches zero or more characters and `_` matches one character.
    /// This is not a regex API.
    pub fn like(self, pattern: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Like { pattern: pattern.into(), escape: None } }
    }

    /// SQL `LIKE` pattern match with an explicit escape character.
    pub fn like_escape(self, pattern: impl Into<String>, escape: impl Into<String>) -> Expr {
        Expr::StringOp {
            input: Box::new(self.0),
            op: StringOperator::Like { pattern: pattern.into(), escape: Some(escape.into()) },
        }
    }

    /// Regex search in libcudf's syntax. Returns BOOL8, true where the pattern
    /// matches anywhere in the string.
    pub fn contains_re(self, pattern: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::ContainsRe(pattern.into()) }
    }

    /// Replace every occurrence of a literal substring, which must not be empty.
    pub fn replace(self, target: impl Into<String>, replacement: impl Into<String>) -> Expr {
        Expr::StringOp {
            input: Box::new(self.0),
            op: StringOperator::Replace { target: target.into(), replacement: replacement.into() },
        }
    }

    /// Split on a literal delimiter, which must not be empty, and return the
    /// field at the zero-based `index`. A string with fewer fields gives an
    /// empty string.
    pub fn split_part(self, delimiter: impl Into<String>, index: i32) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::SplitPart { delimiter: delimiter.into(), index } }
    }

    /// Zero-based character position of the first occurrence of a literal
    /// substring, or -1. Returns INT32.
    pub fn find(self, target: impl Into<String>) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Find(target.into()) }
    }

    /// Regex replacement using a back-reference replacement template.
    pub fn replace_with_backrefs(self, pattern: impl Into<String>, replacement: impl Into<String>) -> Expr {
        Expr::StringOp {
            input: Box::new(self.0),
            op: StringOperator::ReplaceWithBackrefs { pattern: pattern.into(), replacement: replacement.into() },
        }
    }

    /// Slice strings using zero-based character positions. A negative position
    /// counts from the end of the string.
    pub fn slice(self, options: StringSliceOptions) -> Expr {
        Expr::StringOp { input: Box::new(self.0), op: StringOperator::Slice(options) }
    }
}
