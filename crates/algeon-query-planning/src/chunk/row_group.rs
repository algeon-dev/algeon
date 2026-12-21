use std::collections::BTreeSet;

use parquet::{
    basic::Repetition,
    file::metadata::ParquetMetaData,
    schema::types::{Type, TypePtr},
};

use super::{
    decoded::source_row_group_decoded_bytes_from_footer,
    elements::{ColumnElements, row_group_column_elements_from_footer},
};
use crate::{
    parquet_stats::{ColumnByteKind, row_group_column_bytes},
    source::{LocalParquetFile, LocalParquetSource, SourceColumnRef},
};

// Per-row-group sizing evidence merged from source facts and optional footer reads.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct RowGroupMetadata {
    row_group_bytes: Option<Vec<u64>>,
    projected_compressed_bytes: Option<Vec<u64>>,
    projected_uncompressed_bytes: Option<Vec<u64>>,
    pure_filter_compressed_bytes: Option<Vec<u64>>,
    pure_filter_uncompressed_bytes: Option<Vec<u64>>,
    decoded_bytes: Option<Vec<u64>>,
    row_group_rows: Option<Vec<u64>>,
    /// Footer-only: source-supplied facts carry no leaf value counts.
    column_elements: Option<Vec<ColumnElements>>,
    /// From the source file, else from the footer.
    parquet_schema_digest: Option<[u8; 32]>,
}

impl RowGroupMetadata {
    pub(crate) fn row_group_count(&self) -> usize {
        self.row_group_bytes
            .as_ref()
            .or(self.projected_uncompressed_bytes.as_ref())
            .or(self.projected_compressed_bytes.as_ref())
            .or(self.pure_filter_uncompressed_bytes.as_ref())
            .or(self.pure_filter_compressed_bytes.as_ref())
            .or(self.decoded_bytes.as_ref())
            .or(self.row_group_rows.as_ref())
            .map_or(0, Vec::len)
    }

    pub(crate) fn projected_uncompressed_bytes_len(&self) -> Option<usize> {
        self.projected_uncompressed_bytes.as_ref().map(Vec::len)
    }

    pub(crate) fn pure_filter_uncompressed_bytes_len(&self) -> Option<usize> {
        self.pure_filter_uncompressed_bytes.as_ref().map(Vec::len)
    }

    pub(crate) fn row_group_bytes(&self, row_group: usize) -> Option<u64> {
        self.row_group_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn projected_compressed_bytes(&self, row_group: usize) -> Option<u64> {
        self.projected_compressed_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn projected_uncompressed_bytes(&self, row_group: usize) -> Option<u64> {
        self.projected_uncompressed_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn pure_filter_compressed_bytes(&self, row_group: usize) -> Option<u64> {
        self.pure_filter_compressed_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn pure_filter_uncompressed_bytes(&self, row_group: usize) -> Option<u64> {
        self.pure_filter_uncompressed_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn decoded_bytes(&self, row_group: usize) -> Option<u64> {
        self.decoded_bytes.as_ref().and_then(|bytes| bytes.get(row_group).copied())
    }

    pub(crate) fn row_group_rows(&self, row_group: usize) -> Option<u64> {
        self.row_group_rows.as_ref().and_then(|rows| rows.get(row_group).copied())
    }

    pub(crate) fn column_elements(&self, row_group: usize) -> Option<ColumnElements> {
        self.column_elements.as_ref().and_then(|elements| elements.get(row_group).copied())
    }

    pub(crate) fn row_group_bytes_vec(&self) -> Option<Vec<u64>> {
        self.row_group_bytes.clone()
    }

    pub(crate) fn projected_compressed_bytes_vec(&self) -> Option<Vec<u64>> {
        self.projected_compressed_bytes.clone()
    }

    pub(crate) fn projected_uncompressed_bytes_vec(&self) -> Option<Vec<u64>> {
        self.projected_uncompressed_bytes.clone()
    }

    pub(crate) fn pure_filter_compressed_bytes_vec(&self) -> Option<Vec<u64>> {
        self.pure_filter_compressed_bytes.clone()
    }

    pub(crate) fn pure_filter_uncompressed_bytes_vec(&self) -> Option<Vec<u64>> {
        self.pure_filter_uncompressed_bytes.clone()
    }

    pub(crate) fn decoded_bytes_vec(&self) -> Option<Vec<u64>> {
        self.decoded_bytes.clone()
    }

    pub(crate) fn row_group_rows_vec(&self) -> Option<Vec<u64>> {
        self.row_group_rows.clone()
    }

    pub(crate) fn parquet_schema_digest(&self) -> Option<[u8; 32]> {
        self.parquet_schema_digest
    }
}

/// Digest of a file's Parquet schema tree, equal for two files whose chunks
/// may share one multi-source read.
///
/// libcudf's multi-source reader rejects sources whose schema elements differ
/// in name, physical type, converted type, type length, child count, decimal
/// scale or precision, or field id, the root group included. Writers name the
/// root differently (Spark `table`, PyArrow `schema`, arrow-rs
/// `arrow_schema`), and Iceberg tables mix files without field ids or from
/// before a type promotion, so one table's files can fail that check. The
/// digest covers those fields and the logical type: arrow-rs fills a missing
/// converted type from the logical type on read, and the logical type keeps
/// such a file apart from one that wrote only a converted type. `REQUIRED` and
/// `OPTIONAL` share a digest because the reader accepts a column that is
/// required in one source and optional in another; `REPEATED` stays distinct.
#[doc(hidden)]
pub fn parquet_schema_digest(metadata: &ParquetMetaData) -> [u8; 32] {
    fn visit(hasher: &mut blake3::Hasher, node: &TypePtr) {
        let info = node.get_basic_info();
        let name = info.name();
        let id = info.has_id().then(|| info.id());
        let repeated = info.has_repetition() && info.repetition() == Repetition::REPEATED;
        hasher.update(
            format!(
                "{}:{name}|{:?}|{:?}|{id:?}|{repeated}|",
                name.len(),
                info.converted_type(),
                info.logical_type_ref()
            )
            .as_bytes(),
        );
        match node.as_ref() {
            Type::PrimitiveType { physical_type, type_length, scale, precision, .. } => {
                hasher.update(format!("p|{physical_type:?}|{type_length}|{scale}|{precision}|").as_bytes());
            },
            Type::GroupType { fields, .. } => {
                hasher.update(format!("g|{}|", fields.len()).as_bytes());
                for field in fields {
                    visit(hasher, field);
                }
            },
        }
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"algeon.parquet_schema");
    visit(&mut hasher, &metadata.file_metadata().schema_descr().root_schema_ptr());
    *hasher.finalize().as_bytes()
}

#[doc(hidden)]
pub fn row_group_metadata_from_footer(metadata: &ParquetMetaData, source: &LocalParquetSource) -> RowGroupMetadata {
    let read_column_indexes = source.read_column_file_indices.iter().copied().collect::<BTreeSet<_>>();
    let projected_column_indexes = source
        .projected_output_column_source_refs
        .iter()
        .filter_map(|source_ref| match source_ref {
            SourceColumnRef::File(index) => Some(*index),
            SourceColumnRef::Partition(_) | SourceColumnRef::MissingNull(_) => None,
        })
        .collect::<BTreeSet<_>>();
    let pure_filter_column_indexes = source
        .pure_filter_column_source_refs
        .iter()
        .filter_map(|source_ref| match source_ref {
            SourceColumnRef::File(index) if !projected_column_indexes.contains(index) => Some(*index),
            SourceColumnRef::File(_) | SourceColumnRef::Partition(_) | SourceColumnRef::MissingNull(_) => None,
        })
        .collect::<BTreeSet<_>>();

    RowGroupMetadata {
        row_group_bytes: metadata
            .row_groups()
            .iter()
            .map(|row_group| row_group_column_bytes(row_group, &read_column_indexes, ColumnByteKind::Compressed))
            .collect::<Option<Vec<_>>>(),
        projected_compressed_bytes: metadata
            .row_groups()
            .iter()
            .map(|row_group| row_group_column_bytes(row_group, &projected_column_indexes, ColumnByteKind::Compressed))
            .collect::<Option<Vec<_>>>(),
        projected_uncompressed_bytes: metadata
            .row_groups()
            .iter()
            .map(|row_group| row_group_column_bytes(row_group, &projected_column_indexes, ColumnByteKind::Uncompressed))
            .collect::<Option<Vec<_>>>(),
        pure_filter_compressed_bytes: metadata
            .row_groups()
            .iter()
            .map(|row_group| row_group_column_bytes(row_group, &pure_filter_column_indexes, ColumnByteKind::Compressed))
            .collect::<Option<Vec<_>>>(),
        pure_filter_uncompressed_bytes: metadata
            .row_groups()
            .iter()
            .map(|row_group| {
                row_group_column_bytes(row_group, &pure_filter_column_indexes, ColumnByteKind::Uncompressed)
            })
            .collect::<Option<Vec<_>>>(),
        decoded_bytes: source_row_group_decoded_bytes_from_footer(metadata, source),
        row_group_rows: metadata
            .row_groups()
            .iter()
            .map(|row_group| u64::try_from(row_group.num_rows()).ok())
            .collect::<Option<Vec<_>>>(),
        column_elements: row_group_column_elements_from_footer(metadata, source),
        parquet_schema_digest: Some(parquet_schema_digest(metadata)),
    }
}

#[doc(hidden)]
pub fn source_row_group_metadata(
    file: &LocalParquetFile,
    footer_metadata: Option<RowGroupMetadata>,
) -> Option<RowGroupMetadata> {
    let footer_row_group_count =
        footer_metadata.as_ref().map(RowGroupMetadata::row_group_count).filter(|count| *count > 0);
    let row_group_bytes = merge_row_group_values(
        file.row_group_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::row_group_bytes_vec),
        footer_row_group_count,
    );
    let projected_compressed_bytes = merge_row_group_values(
        file.projected_row_group_compressed_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::projected_compressed_bytes_vec),
        footer_row_group_count,
    );
    let projected_uncompressed_bytes = merge_row_group_values(
        file.projected_row_group_uncompressed_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::projected_uncompressed_bytes_vec),
        footer_row_group_count,
    );
    let pure_filter_compressed_bytes = merge_row_group_values(
        file.pure_filter_row_group_compressed_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::pure_filter_compressed_bytes_vec),
        footer_row_group_count,
    );
    let pure_filter_uncompressed_bytes = merge_row_group_values(
        file.pure_filter_row_group_uncompressed_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::pure_filter_uncompressed_bytes_vec),
        footer_row_group_count,
    );
    let decoded_bytes = merge_row_group_values(
        file.row_group_decoded_bytes.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::decoded_bytes_vec),
        footer_row_group_count,
    );
    let row_group_rows = merge_row_group_values(
        file.row_group_rows.clone(),
        footer_metadata.as_ref().and_then(RowGroupMetadata::row_group_rows_vec),
        footer_row_group_count,
    );
    let parquet_schema_digest = file
        .parquet_schema_digest
        .or_else(|| footer_metadata.as_ref().and_then(RowGroupMetadata::parquet_schema_digest));
    let column_elements = footer_metadata.and_then(|footer| footer.column_elements);

    if row_group_bytes.is_some()
        || projected_compressed_bytes.is_some()
        || projected_uncompressed_bytes.is_some()
        || pure_filter_compressed_bytes.is_some()
        || pure_filter_uncompressed_bytes.is_some()
        || decoded_bytes.is_some()
        || row_group_rows.is_some()
        || column_elements.is_some()
        || parquet_schema_digest.is_some()
    {
        Some(RowGroupMetadata {
            row_group_bytes,
            projected_compressed_bytes,
            projected_uncompressed_bytes,
            pure_filter_compressed_bytes,
            pure_filter_uncompressed_bytes,
            decoded_bytes,
            row_group_rows,
            column_elements,
            parquet_schema_digest,
        })
    } else {
        None
    }
}

fn merge_row_group_values(
    file_values: Option<Vec<u64>>,
    footer_values: Option<Vec<u64>>,
    footer_row_group_count: Option<usize>,
) -> Option<Vec<u64>> {
    match footer_row_group_count {
        Some(count) => match file_values {
            Some(values) if values.len() == count => Some(values),
            Some(_) => footer_values,
            None => footer_values,
        },
        None => file_values.or(footer_values),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::LocalParquetFile;

    fn footer_metadata_with_row_groups(rows: Vec<u64>) -> RowGroupMetadata {
        let bytes = vec![0; rows.len()];
        RowGroupMetadata {
            row_group_bytes: Some(bytes.clone()),
            projected_compressed_bytes: Some(bytes.clone()),
            projected_uncompressed_bytes: Some(bytes.clone()),
            pure_filter_compressed_bytes: Some(bytes.clone()),
            pure_filter_uncompressed_bytes: Some(bytes.clone()),
            decoded_bytes: Some(bytes),
            row_group_rows: Some(rows),
            column_elements: None,
            parquet_schema_digest: None,
        }
    }

    #[test]
    fn source_row_group_metadata_prefers_footer_rows_when_file_count_is_whole_file() {
        let file = LocalParquetFile::object_store_uri("s3://bucket/table/part.parquet")
            .expect("valid object-store URI")
            .with_row_group_rows(vec![35]);
        let footer = footer_metadata_with_row_groups(vec![10, 20, 5]);

        let metadata = source_row_group_metadata(&file, Some(footer)).expect("merged metadata");

        assert_eq!(metadata.row_group_count(), 3);
        assert_eq!(metadata.row_group_rows_vec().as_deref(), Some(&[10, 20, 5][..]));
    }

    #[test]
    fn source_row_group_metadata_keeps_file_rows_without_footer_layout() {
        let file = LocalParquetFile::object_store_uri("s3://bucket/table/part.parquet")
            .expect("valid object-store URI")
            .with_row_group_rows(vec![35]);

        let metadata = source_row_group_metadata(&file, None).expect("synthetic metadata");

        assert_eq!(metadata.row_group_count(), 1);
        assert_eq!(metadata.row_group_rows_vec().as_deref(), Some(&[35][..]));
    }
}
