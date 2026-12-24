//! Source rowset identity shared by the resident graph and vector-index keys.

use std::fmt;

use super::{Expr, ProjectionNode};
use crate::{
    source::{
        ExcludedRows, LocalParquetFile, LocalParquetSource, ParquetSourceLocation, SourceColumnRef,
        is_local_content_identity,
    },
    util::{StableFnv1a64, escape_kv_delimited},
};

/// Diagnostic-safe fingerprint of a source rowset.
///
/// The private fingerprint contains source identities and rowset-affecting scan
/// contracts. [`Self::as_str`] returns a redacted stable hash for reports and
/// tests.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SourceRowsetFingerprint {
    fingerprint: String,
    diagnostic_fingerprint: String,
}

impl fmt::Debug for SourceRowsetFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceRowsetFingerprint").field("fingerprint", &self.diagnostic_fingerprint).finish()
    }
}

impl SourceRowsetFingerprint {
    pub(super) fn new(diagnostic_prefix: &str, fingerprint: String) -> Self {
        let mut hasher = StableFnv1a64::new();
        hasher.update_field(&fingerprint);
        let diagnostic_fingerprint = format!("{diagnostic_prefix}-fnv64-{:016x}", hasher.finish());
        Self { fingerprint, diagnostic_fingerprint }
    }

    /// The private identity text, for an identity that contains this one.
    pub(super) fn text(&self) -> &str {
        &self.fingerprint
    }

    /// Redacted textual fingerprint for diagnostics and tests.
    pub fn as_str(&self) -> &str {
        &self.diagnostic_fingerprint
    }
}

/// Whether every file carries an identity that changes with its content, which
/// a process-lifetime cache key requires.
pub(super) fn has_stable_file_identities(source: &LocalParquetSource) -> bool {
    source.files.iter().all(file_identity_is_stable)
}

fn file_identity_is_stable(file: &LocalParquetFile) -> bool {
    match &file.location {
        ParquetSourceLocation::LocalPath(_) => {
            file.file_size_bytes.is_some() && is_local_content_identity(&file.stable_id)
        },
        ParquetSourceLocation::ObjectStoreUri { .. } => {
            file.resolved_source.content_identity.as_deref().is_some_and(content_identity_is_strong)
        },
    }
}

fn content_identity_is_strong(identity: &str) -> bool {
    let identity = identity.trim();
    !identity.is_empty()
        && !identity.starts_with("weak_")
        && !identity.get(..2).is_some_and(|prefix| prefix.eq_ignore_ascii_case("w/"))
}

/// Appends every scan contract that selects the rows of `source`, in file order.
///
/// A file without a selected row group is not part of the identity. The parts of
/// a scan that is split by row groups therefore do not name the files of each
/// other.
pub(super) fn push_rowset(output: &mut String, source: &LocalParquetSource) {
    push_token(
        output,
        "reader_predicate",
        source
            .reader_predicate
            .as_ref()
            .map_or_else(|| "none".to_string(), |predicate| format!("display={predicate};debug={predicate:?}")),
    );
    push_token(output, "scan_limit", source.scan_limit.map_or_else(|| "none".to_string(), |limit| limit.to_string()));
    let files = files_with_rows(source).collect::<Vec<_>>();
    push_token(output, "file_count", files.len().to_string());
    for (index, file) in files.into_iter().enumerate() {
        push_token(output, format!("file.{index}.stable_id"), &file.stable_id);
        push_token(
            output,
            format!("file.{index}.content_identity"),
            file.resolved_source.content_identity.as_deref().unwrap_or("none"),
        );
        push_token(
            output,
            format!("file.{index}.size"),
            file.file_size_bytes.map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string()),
        );
        push_optional_usize_vec(output, format!("file.{index}.row_groups"), file.row_groups.as_deref());
        // A table format's deletes change the rows a file contributes.
        push_token(
            output,
            format!("file.{index}.excluded_rows"),
            file.excluded_rows.as_ref().map_or_else(|| "none".to_string(), ExcludedRows::digest_hex),
        );
    }
}

/// Appends the physical identity of one source column. Returns `None` when
/// `source` does not produce `column`.
///
/// The files do not hold a partition column, so its identity contains the value
/// of every file. A relation that only filters by the column or repeats it has
/// the rowset of a relation without it.
pub(super) fn push_source_column(
    output: &mut String,
    role: &str,
    source: &LocalParquetSource,
    column: &str,
) -> Option<()> {
    let field = source.output_schema().field_with_name(column).ok()?;
    let source_ref = source.source_column_ref(column)?;
    push_token(output, format!("{role}.column"), column);
    push_token(output, format!("{role}.source_ref"), source_ref_label(source_ref));
    push_token(output, format!("{role}.data_type"), format!("{:?}", field.data_type()));
    push_token(output, format!("{role}.nullable"), field.is_nullable().to_string());
    if let SourceColumnRef::Partition(partition) = source_ref {
        for (index, file) in files_with_rows(source).enumerate() {
            push_token(
                output,
                format!("{role}.file.{index}.value"),
                format!("{:?}", file.partition_values.get(partition)?),
            );
        }
    }
    Some(())
}

/// A file without a selected row group adds no row.
fn files_with_rows(source: &LocalParquetSource) -> impl Iterator<Item = &LocalParquetFile> {
    source.files.iter().filter(|file| !file.selects_no_rows())
}

/// Input column that `output_column` passes through `projection` unchanged.
pub(super) fn projection_source_column(projection: &ProjectionNode, output_column: &str) -> Option<String> {
    let output = projection.outputs.iter().find(|output| output.field.name() == output_column)?;
    match &output.expr {
        Expr::Column(column) => Some(column.name().to_string()),
        Expr::Alias { expr, alias } if alias == output_column => {
            let Expr::Column(column) = expr.as_ref() else {
                return None;
            };
            Some(column.name().to_string())
        },
        _ => None,
    }
}

pub(super) fn push_token(output: &mut String, key: impl AsRef<str>, value: impl ToString) {
    output.push_str(&escape_kv_delimited(key.as_ref()));
    output.push('=');
    output.push_str(&escape_kv_delimited(value.to_string().as_str()));
    output.push(';');
}

fn source_ref_label(source_ref: SourceColumnRef) -> String {
    match source_ref {
        SourceColumnRef::File(index) => format!("file:{index}"),
        // The position depends on which other columns the relation reads.
        SourceColumnRef::Partition(_) => "partition".to_string(),
        SourceColumnRef::MissingNull(_) => "missing_null".to_string(),
    }
}

fn push_optional_usize_vec(output: &mut String, key: impl AsRef<str>, values: Option<&[usize]>) {
    match values {
        Some(values) => {
            push_token(output, format!("{}.len", key.as_ref()), values.len().to_string());
            for (index, value) in values.iter().enumerate() {
                push_token(output, format!("{}.{}", key.as_ref(), index), value.to_string());
            }
        },
        None => push_token(output, key, "all"),
    }
}
