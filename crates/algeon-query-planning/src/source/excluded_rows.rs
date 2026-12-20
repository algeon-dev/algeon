//! Rows of a Parquet file that a scan must not emit.

use std::{
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    ops::Range,
    sync::Arc,
};

/// Sorted, disjoint, non-empty ranges of physical row positions in one
/// Parquet file, counted from 0 at the first row of the first row group.
///
/// A frontend states these rows when the table format removes them from the
/// file without rewriting it, such as Iceberg position deletes. The positions
/// are independent of the row groups a scan selects: execution maps them to
/// the rows of each decoded chunk and removes them before any row predicate,
/// limit or count observes the chunk. Footer statistics of the file still
/// describe the removed rows, so only row-group selection may use them.
///
/// Hashing, ordering and [`Self::digest_hex`] use a blake3 digest of the
/// ranges computed once, so plan identities and grouping keys do not walk
/// every range. Equality compares the ranges.
#[derive(Clone)]
pub struct ExcludedRows {
    ranges: Arc<[Range<u64>]>,
    row_count: u64,
    digest: [u8; 32],
}

impl ExcludedRows {
    /// Builds the set from ranges sorted by start, merging adjacent ranges.
    ///
    /// Returns `None` for an empty set, an empty range, or ranges that are
    /// unsorted or overlap.
    pub fn new(ranges: impl IntoIterator<Item = Range<u64>>) -> Option<Self> {
        let ranges = ranges.into_iter();
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.size_hint().0);
        let mut row_count = 0u64;
        for range in ranges {
            if range.start >= range.end {
                return None;
            }
            row_count = row_count.checked_add(range.end - range.start)?;
            match merged.last_mut() {
                Some(last) if range.start < last.end => return None,
                Some(last) if range.start == last.end => last.end = range.end,
                _ => merged.push(range),
            }
        }
        if merged.is_empty() {
            return None;
        }
        // Millions of ranges are common, so hash them in blocks: one
        // `update` per range costs more than hashing the bytes.
        let mut hasher = blake3::Hasher::new();
        let mut block = Vec::with_capacity(16 * 4096);
        for chunk in merged.chunks(4096) {
            block.clear();
            for range in chunk {
                block.extend_from_slice(&range.start.to_le_bytes());
                block.extend_from_slice(&range.end.to_le_bytes());
            }
            hasher.update(&block);
        }
        Some(Self { ranges: merged.into(), row_count, digest: *hasher.finalize().as_bytes() })
    }

    /// Lowercase hexadecimal digest of the ranges, for string identities.
    pub fn digest_hex(&self) -> String {
        self.digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The merged ranges in ascending order.
    pub fn ranges(&self) -> &[Range<u64>] {
        &self.ranges
    }

    /// Number of excluded rows.
    pub fn row_count(&self) -> u64 {
        self.row_count
    }

    /// One past the last excluded row position.
    pub fn end(&self) -> u64 {
        self.ranges.last().map_or(0, |range| range.end)
    }

    /// The ranges that intersect `rows`, clipped to it.
    pub fn within(&self, rows: Range<u64>) -> impl Iterator<Item = Range<u64>> + '_ {
        let first = self.ranges.partition_point(|range| range.end <= rows.start);
        self.ranges[first..]
            .iter()
            .take_while(move |range| range.start < rows.end)
            .map(move |range| range.start.max(rows.start)..range.end.min(rows.end))
    }

    /// Number of excluded rows within `rows`.
    pub fn count_within(&self, rows: Range<u64>) -> u64 {
        self.within(rows).map(|range| range.end - range.start).sum()
    }
}

impl PartialEq for ExcludedRows {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest && self.ranges == other.ranges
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
        self.digest.cmp(&other.digest).then_with(|| {
            let key = |range: &Range<u64>| (range.start, range.end);
            self.ranges.iter().map(key).cmp(other.ranges.iter().map(key))
        })
    }
}

impl fmt::Debug for ExcludedRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExcludedRows")
            .field("ranges", &self.ranges.len())
            .field("rows", &self.row_count)
            .field("end", &self.end())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::ExcludedRows;

    #[test]
    fn merges_adjacent_ranges_and_clips_queries() {
        let rows = ExcludedRows::new([0..1, 1..3, 10..12, 4095..4097]).expect("valid ranges");
        assert_eq!(rows.ranges(), &[0..3, 10..12, 4095..4097]);
        assert_eq!(rows.row_count(), 7);
        assert_eq!(rows.within(2..4096).collect::<Vec<_>>(), vec![2..3, 10..12, 4095..4096]);
        assert_eq!(rows.count_within(4096..8192), 1);
        assert_eq!(rows.within(3..10).count(), 0);
    }

    #[test]
    fn rejects_empty_unsorted_and_overlapping_ranges() {
        assert!(ExcludedRows::new(std::iter::empty()).is_none());
        assert!(ExcludedRows::new(std::iter::once(3..3)).is_none());
        assert!(ExcludedRows::new([5..6, 1..2]).is_none());
        assert!(ExcludedRows::new([1..5, 4..6]).is_none());
    }
}
