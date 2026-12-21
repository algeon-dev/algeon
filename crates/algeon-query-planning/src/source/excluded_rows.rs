//! Rows of a Parquet file that a scan must not emit.

use std::{
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use roaring::RoaringTreemap;

/// Physical row positions in one Parquet file, counted from 0 at the first
/// row of the first row group, held as a 64-bit Roaring bitmap.
///
/// A frontend states these rows when the table format removes them from the
/// file without rewriting it, such as Iceberg position deletes and deletion
/// vectors. The positions are independent of the row groups a scan selects:
/// execution maps each decoded chunk's rows to file positions and removes the
/// excluded ones before any row predicate, limit or count observes the chunk.
/// Footer statistics of the file still describe the removed rows, so only
/// row-group selection may use them.
///
/// The bitmap stays compressed from planning to execution: dense deletes cost
/// bytes per run or container, not per row. Hashing, ordering and
/// [`Self::digest_hex`] use a blake3 digest computed once, so plan identities
/// do not walk the rows. Equality compares the bitmaps.
#[derive(Clone)]
pub struct ExcludedRows {
    rows: Arc<RoaringTreemap>,
    digest: [u8; 32],
}

impl ExcludedRows {
    /// Wraps a bitmap of excluded positions, choosing its smallest container
    /// forms. Returns `None` when it is empty.
    pub fn from_bitmap(mut rows: RoaringTreemap) -> Option<Self> {
        if rows.is_empty() {
            return None;
        }
        rows.optimize();
        // The digest covers the set, not how it was built: `insert_range`
        // makes run containers where single inserts make arrays, and
        // `optimize` keeps either form when their sizes tie. Without runs,
        // the cardinality alone picks each container's form.
        let mut hasher = blake3::Hasher::new();
        let mut bytes = Vec::new();
        for (bucket, bitmap) in rows.bitmaps() {
            let mut plain = bitmap.clone();
            plain.remove_run_compression();
            bytes.clear();
            plain.serialize_into(&mut bytes).expect("serializing into a Vec cannot fail");
            hasher.update(&bucket.to_le_bytes());
            hasher.update(&bytes);
        }
        Some(Self { rows: Arc::new(rows), digest: *hasher.finalize().as_bytes() })
    }

    /// Builds the set from ranges, such as the skipped runs of a row
    /// selection. Returns `None` for an empty set, an empty range, or ranges
    /// that are unsorted or overlap.
    pub fn from_ranges(ranges: impl IntoIterator<Item = Range<u64>>) -> Option<Self> {
        let mut rows = RoaringTreemap::new();
        let mut previous_end = 0;
        for range in ranges {
            if range.start >= range.end || range.start < previous_end {
                return None;
            }
            previous_end = range.end;
            rows.insert_range(range);
        }
        Self::from_bitmap(rows)
    }

    /// Lowercase hexadecimal digest of the bitmap, for string identities.
    pub fn digest_hex(&self) -> String {
        self.digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The excluded positions.
    pub fn bitmap(&self) -> &RoaringTreemap {
        &self.rows
    }

    /// Number of excluded rows.
    pub fn row_count(&self) -> u64 {
        self.rows.len()
    }

    /// One past the last excluded row position, saturating at `u64::MAX`.
    pub fn end(&self) -> u64 {
        self.rows.max().map_or(0, |max| max.saturating_add(1))
    }

    /// Number of excluded rows within `rows`.
    pub fn count_within(&self, rows: Range<u64>) -> u64 {
        if rows.is_empty() { 0 } else { self.rows.range_cardinality(rows) }
    }

    /// Whether every row of `rows` is excluded.
    pub fn covers(&self, rows: Range<u64>) -> bool {
        self.count_within(rows.clone()) == rows.end.saturating_sub(rows.start)
    }
}

impl PartialEq for ExcludedRows {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest && (Arc::ptr_eq(&self.rows, &other.rows) || self.rows == other.rows)
    }
}

impl Eq for ExcludedRows {}

impl Hash for ExcludedRows {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
    }
}

impl PartialOrd for ExcludedRows {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExcludedRows {
    fn cmp(&self, other: &Self) -> Ordering {
        // Equal digests almost always mean equal sets, which the bitmaps
        // confirm container by container. Only a digest collision between
        // different sets walks their positions, to keep `Ord` consistent
        // with `Eq`.
        self.digest
            .cmp(&other.digest)
            .then_with(|| if self == other { Ordering::Equal } else { self.rows.iter().cmp(other.rows.iter()) })
    }
}

impl fmt::Debug for ExcludedRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExcludedRows")
            .field("rows", &self.row_count())
            .field("end", &self.end())
            .field("serialized_bytes", &self.rows.serialized_size())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use roaring::RoaringTreemap;

    use super::ExcludedRows;

    #[test]
    fn counts_and_covers_ranges_across_bitmap_buckets() {
        let rows =
            ExcludedRows::from_ranges([0..3, 10..12, 4095..4097, (1 << 32) - 1..(1 << 32) + 1]).expect("valid ranges");
        assert_eq!(rows.row_count(), 9);
        assert_eq!(rows.end(), (1 << 32) + 1);
        assert_eq!(rows.count_within(2..4096), 4);
        assert_eq!(rows.count_within(3..10), 0);
        assert!(rows.covers(10..12) && !rows.covers(9..12) && rows.covers(5..5));
        assert!(rows.covers((1 << 32) - 1..(1 << 32) + 1));
    }

    #[test]
    fn rejects_empty_unsorted_and_overlapping_ranges() {
        assert!(ExcludedRows::from_ranges(std::iter::empty()).is_none());
        assert!(ExcludedRows::from_ranges(std::iter::once(3..3)).is_none());
        assert!(ExcludedRows::from_ranges([5..6, 1..2]).is_none());
        assert!(ExcludedRows::from_ranges([1..5, 4..6]).is_none());
        assert!(ExcludedRows::from_bitmap(RoaringTreemap::new()).is_none());
    }

    /// Equal bitmaps built differently share a digest; a different bitmap
    /// does not.
    #[test]
    fn digest_follows_the_positions() {
        let ranges = ExcludedRows::from_ranges(std::iter::once(2..5)).expect("valid ranges");
        let bitmap = ExcludedRows::from_bitmap([4, 2, 3].into_iter().collect()).expect("non-empty");
        let other = ExcludedRows::from_bitmap([2, 3].into_iter().collect()).expect("non-empty");
        assert_eq!(ranges, bitmap);
        assert_eq!(ranges.digest_hex(), bitmap.digest_hex());
        assert_ne!(ranges.digest_hex(), other.digest_hex());
    }

    #[test]
    fn end_saturates_at_u64_max() {
        let mut bitmap = RoaringTreemap::new();
        bitmap.insert(u64::MAX);
        let rows = ExcludedRows::from_bitmap(bitmap).expect("non-empty");
        assert_eq!(rows.end(), u64::MAX);
    }
}
