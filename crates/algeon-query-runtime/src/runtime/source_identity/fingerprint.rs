//! Byte-stable local-Parquet cache fingerprint construction.

use std::{borrow::Cow, fmt::Write};

use arrow::datatypes::SchemaRef;
use query_planning::{
    source::{LocalParquetSource, ParquetReaderDecimalType, ResolvedParquetSource, SourceColumnRef},
    util::{escape_kv_delimited, fnv1a64},
};

pub(super) fn push_schema(output: &mut String, schema: &SchemaRef) {
    push_token(output, "schema_field_count", schema.fields().len().to_string());
    for (index, field) in schema.fields().iter().enumerate() {
        push_token(output, format!("schema.{index}.name"), field.name());
        push_token(output, format!("schema.{index}.data_type"), format!("{:?}", field.data_type()));
        push_token(output, format!("schema.{index}.nullable"), field.is_nullable().to_string());
        for (key, value) in field.metadata() {
            push_token(output, format!("schema.{index}.metadata.{}", escape_token(key)), value);
        }
    }
}

pub(super) fn push_source_scan_contract(output: &mut String, source: &LocalParquetSource) {
    push_schema(output, &source.schema);
    push_token(output, "count_star_probe", source.is_count_star_probe_source().to_string());
    match &source.output_schema_override {
        Some(schema) => {
            push_token(output, "output_schema_override", "some");
            push_schema(output, schema);
        },
        None => push_token(output, "output_schema_override", "none"),
    }
    push_string_vec(output, "read_columns", &source.read_columns);
    push_usize_vec(output, "read_column_file_indices", &source.read_column_file_indices);
    push_string_vec(output, "projected_output_columns", &source.projected_output_columns);
    push_source_refs(output, "projected_output_column_source_refs", &source.projected_output_column_source_refs);
    push_string_vec(output, "pure_filter_columns", &source.pure_filter_columns);
    push_source_refs(output, "pure_filter_column_source_refs", &source.pure_filter_column_source_refs);
    push_token(
        output,
        "reader_predicate",
        source.reader_predicate.as_ref().map_or_else(|| "none".to_string(), ToString::to_string),
    );
}

/// Which copy of a fingerprint a push writes.
///
/// The exact copy is the cache identity. The diagnostic copy is the same token
/// stream with private locations and content identities replaced by stable
/// hashes, so `Debug` output never carries them. Both copies are written in
/// one pass each: rewriting the exact copy afterwards cost one whole-string
/// search per file and token, quadratic in the file count.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FingerprintView {
    Exact,
    Diagnostic,
}

impl FingerprintView {
    /// The value this view writes for a private string, if there is one.
    pub(super) fn private(self, value: Option<&str>) -> Option<Cow<'_, str>> {
        value.map(|value| match self {
            Self::Exact => Cow::Borrowed(value),
            Self::Diagnostic => Cow::Owned(stable_hashed_string(value)),
        })
    }
}

pub(super) fn push_resolved_source_contract(
    output: &mut String,
    label: impl AsRef<str>,
    resolved_source: &ResolvedParquetSource,
    view: FingerprintView,
) {
    let label = label.as_ref();
    push_optional_string(
        output,
        format!("{label}.original_location"),
        view.private(Some(resolved_source.original_location.as_str())).as_deref(),
    );
    push_optional_string(
        output,
        format!("{label}.reader_location"),
        view.private(Some(resolved_source.reader_location())).as_deref(),
    );
    push_optional_string(
        output,
        format!("{label}.storage_domain"),
        view.private(resolved_source.storage_domain.as_deref()).as_deref(),
    );
    push_optional_string(
        output,
        format!("{label}.content_identity"),
        view.private(resolved_source.content_identity.as_deref()).as_deref(),
    );
    push_optional_string(output, format!("{label}.storage_profile_id"), resolved_source.storage_profile_id());
    push_token(output, format!("{label}.read_strategy"), resolved_source.read_strategy().as_str());
    push_token(output, format!("{label}.credential_mode"), resolved_source.credential_mode().as_str());
    push_token(output, format!("{label}.lakehouse_cache_status"), resolved_source.cache_status.as_str());
    push_token(
        output,
        format!("{label}.lakehouse_cache_read_mode"),
        resolved_source.lakehouse_cache_read_mode.as_str(),
    );
    push_optional_string(
        output,
        format!("{label}.lakehouse_cache_root"),
        view.private(resolved_source.lakehouse_cache_root.as_deref()).as_deref(),
    );
    push_optional_string(
        output,
        format!("{label}.lakehouse_cache_path"),
        view.private(resolved_source.lakehouse_cache_path.as_deref()).as_deref(),
    );
    push_optional_u64(output, format!("{label}.lakehouse_cache_max_bytes"), resolved_source.lakehouse_cache_max_bytes);
    push_token(
        output,
        format!("{label}.lakehouse_cache_fill_mode"),
        resolved_source.lakehouse_cache_fill_mode.as_str(),
    );
}

pub(super) fn push_source_refs(output: &mut String, label: impl AsRef<str>, refs: &[SourceColumnRef]) {
    let values = refs.iter().map(format_source_ref).collect::<Vec<_>>();
    push_string_vec(output, label, &values);
}

pub(super) fn format_source_ref(source_ref: &SourceColumnRef) -> String {
    match source_ref {
        SourceColumnRef::File(index) => format!("file:{index}"),
        SourceColumnRef::Partition(index) => format!("partition:{index}"),
        SourceColumnRef::MissingNull(index) => format!("missing_null:{index}"),
    }
}

pub(super) fn push_string_vec(output: &mut String, label: impl AsRef<str>, values: &[String]) {
    push_token(output, format!("{}.len", label.as_ref()), values.len().to_string());
    for (index, value) in values.iter().enumerate() {
        push_token(output, format!("{}.{}", label.as_ref(), index), value);
    }
}

pub(super) fn push_usize_vec(output: &mut String, label: impl AsRef<str>, values: &[usize]) {
    push_token(output, format!("{}.len", label.as_ref()), values.len().to_string());
    for (index, value) in values.iter().enumerate() {
        push_token(output, format!("{}.{}", label.as_ref(), index), value.to_string());
    }
}

pub(super) fn push_reader_decimal_types(
    output: &mut String,
    label: impl AsRef<str>,
    values: &[ParquetReaderDecimalType],
) {
    let label = label.as_ref();
    push_token(output, format!("{label}.len"), values.len().to_string());
    for (index, value) in values.iter().enumerate() {
        push_token(output, format!("{label}.{index}.column_name"), &value.column_name);
        push_token(output, format!("{label}.{index}.type_id"), value.type_id.as_str());
        push_token(output, format!("{label}.{index}.cudf_scale"), value.cudf_scale.to_string());
    }
}

pub(super) fn push_optional_usize_vec(output: &mut String, label: impl AsRef<str>, values: Option<&[usize]>) {
    match values {
        Some(values) => push_usize_vec(output, label, values),
        None => push_token(output, label, "none"),
    }
}

pub(super) fn push_optional_u64(output: &mut String, label: impl AsRef<str>, value: Option<u64>) {
    match value {
        Some(value) => push_token(output, label, value.to_string()),
        None => push_token(output, label, "none"),
    }
}

pub(super) fn push_optional_u64_vec(output: &mut String, label: impl AsRef<str>, values: Option<&[u64]>) {
    match values {
        Some(values) => {
            push_token(output, format!("{}.len", label.as_ref()), values.len().to_string());
            for (index, value) in values.iter().enumerate() {
                push_token(output, format!("{}.{}", label.as_ref(), index), value.to_string());
            }
        },
        None => push_token(output, label, "none"),
    }
}

pub(super) fn push_optional_string(output: &mut String, label: impl AsRef<str>, value: Option<&str>) {
    match value {
        Some(value) => push_token(output, label, value),
        None => push_token(output, label, "none"),
    }
}

pub(super) fn stable_hashed_string(value: &str) -> String {
    format!("fnv64:{:016x}:len:{}", fnv1a64(value.as_bytes()), value.len())
}

pub(super) fn push_token(output: &mut String, key: impl AsRef<str>, value: impl ToString) {
    let _ = write!(output, "{}={};", escape_token(key.as_ref()), escape_token(&value.to_string()));
}

pub(super) fn escape_token(value: &str) -> String {
    escape_kv_delimited(value)
}
