//! Removes a file's excluded rows from each decoded frame.
//!
//! The frame holds the physical rows of its row groups in read order, one
//! segment per chunk or file. For each segment the host cuts the file's
//! bitmap down to the decoded row groups, container by container, and
//! uploads that part. The device looks up every decoded row position in it
//! to build the keep mask and filters the frame, so neither side expands the
//! excluded rows one by one, and the chunks of a file upload its bitmap once
//! between them. The device bitmap lives for one call: it is an allocation
//! of the chunk's query domain, and a retry child or a batch cuts its own part
//! from the row groups it decoded.

use std::{borrow::Cow, ops::Range, time::Instant};

use cudf::RowMaskSegment;
use roaring::{RoaringBitmap, RoaringTreemap};

use super::{
    ExecutionContext, ExecutionMetrics, GpuDataFrame, LocalParquetFile, LocalParquetSource, QueryError, QueryErrorCode,
    Result, SourceChunk, cudf_query_error, parquet_file_path_fact,
};

const OPERATION: &str = "query_engine.local_parquet_source.excluded_rows";

/// Removes excluded rows from a frame decoded from `chunks`, in order.
pub(super) fn remove_excluded_chunk_rows(
    context: &ExecutionContext,
    source: &LocalParquetSource,
    chunks: &[SourceChunk],
    frame: GpuDataFrame,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    if !chunks.iter().any(|chunk| chunk_file(source, chunk).is_some_and(|file| file.excluded_rows.is_some())) {
        return Ok(frame);
    }
    let segments = chunks
        .iter()
        .map(|chunk| {
            let file = chunk_file(source, chunk).ok_or_else(|| {
                invalid("a source chunk does not name a file of its source").with_fact("file_index", chunk.file_index)
            })?;
            let row_group_rows = chunk.source_file.row_group_rows.as_deref().or(file.row_group_rows.as_deref());
            if file.excluded_rows.is_none()
                && row_group_rows.is_none()
                && let Some(rows) = chunk.known_row_count
            {
                let runs = (rows > 0).then_some(0..rows).into_iter().collect();
                return Ok(DecodedFileRows { runs, excluded: None });
            }
            let groups = if chunk.reads_all_row_groups { None } else { Some(chunk.row_group_indexes.as_slice()) };
            decoded_file_rows(file, row_group_rows, groups)
        })
        .collect::<Result<Vec<_>>>()?;
    remove_rows(context, segments, frame, metrics)
}

/// Removes excluded rows from a whole-source frame: every file with a
/// non-empty row-group selection, in source order.
pub(super) fn remove_excluded_source_rows(
    context: &ExecutionContext,
    source: &LocalParquetSource,
    frame: GpuDataFrame,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let selected =
        source.files.iter().filter(|file| !file.row_groups.as_ref().is_some_and(Vec::is_empty)).collect::<Vec<_>>();
    if selected.iter().all(|file| file.excluded_rows.is_none()) {
        return Ok(frame);
    }
    let segments = selected
        .into_iter()
        .map(|file| decoded_file_rows(file, file.row_group_rows.as_deref(), file.row_groups.as_deref()))
        .collect::<Result<Vec<_>>>()?;
    remove_rows(context, segments, frame, metrics)
}

fn chunk_file<'a>(source: &'a LocalParquetSource, chunk: &SourceChunk) -> Option<&'a LocalParquetFile> {
    source.files.get(chunk.file_index).filter(|file| file.stable_id == chunk.stable_id)
}

/// The decoded rows of one file in a frame: runs of consecutive file
/// positions in read order, and the excluded positions among them.
struct DecodedFileRows<'a> {
    runs: Vec<Range<u64>>,
    excluded: Option<Cow<'a, RoaringTreemap>>,
}

fn remove_rows(
    context: &ExecutionContext,
    segments: Vec<DecodedFileRows<'_>>,
    frame: GpuDataFrame,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let decoded_rows = segments.iter().flat_map(|segment| &segment.runs).map(|run| run.end - run.start).sum::<u64>();
    if decoded_rows != frame.num_rows() as u64 {
        return Err(invalid("decoded rows differ from the footer row counts of the decoded row groups")
            .with_fact("decoded_rows", frame.num_rows())
            .with_fact("footer_rows", decoded_rows));
    }
    let excluded_rows =
        segments.iter().filter_map(|segment| segment.excluded.as_deref()).map(RoaringTreemap::len).sum::<u64>();
    if excluded_rows == 0 {
        return Ok(frame);
    }
    let timer = Instant::now();
    let failed = |error| {
        cudf_query_error(OPERATION, "failed to remove excluded rows from a decoded source frame", error)
            .with_fact("decoded_rows", frame.num_rows())
            .with_fact("excluded_rows", excluded_rows)
    };
    let runtime = context.runtime()?;
    // Charges the device bitmaps to the query domain of this context's stream.
    let runtime = runtime.on(runtime.exec()).map_err(failed)?;
    // Each bitmap is one copy, counted once it has reached the device, so a
    // retry that copies again counts again.
    let bitmaps = segments
        .iter()
        .map(|segment| {
            let Some(bitmap) = segment.excluded.as_deref() else {
                return Ok(None);
            };
            let uploaded = runtime.roaring_bitmap64(bitmap)?;
            metrics.record_host_to_device_upload(bitmap.len(), bitmap.serialized_size() as u64);
            Ok(Some(uploaded))
        })
        .collect::<cudf::Result<Vec<_>>>()
        .map_err(failed)?;
    let mask_segments = segments
        .iter()
        .zip(&bitmaps)
        .flat_map(|(segment, bitmap)| {
            segment.runs.iter().map(move |run| RowMaskSegment {
                bitmap: bitmap.as_ref(),
                first_row: run.start,
                row_count: run.end - run.start,
            })
        })
        .collect::<Vec<_>>();
    let output = runtime
        .roaring_keep_mask(&mask_segments)
        .and_then(|kept| frame.frame().on(runtime.exec()).filter(&kept))
        .map_err(failed)?;
    metrics.add_operator_time(timer.elapsed());
    GpuDataFrame::try_new_with_source_residency(output, &frame)
}

/// Maps `file`'s decoded `groups` to file positions and cuts its bitmap to
/// them. Consecutive groups form one run.
fn decoded_file_rows<'a>(
    file: &'a LocalParquetFile,
    row_group_rows: Option<&[u64]>,
    groups: Option<&[usize]>,
) -> Result<DecodedFileRows<'a>> {
    let file_invalid = |message: &'static str| invalid(message).with_fact("path", parquet_file_path_fact(file));
    let rows = row_group_rows
        .ok_or_else(|| file_invalid("a source with excluded rows requires footer row counts for every file"))?;
    let mut file_starts = Vec::with_capacity(rows.len());
    let mut file_rows = 0u64;
    for count in rows {
        file_starts.push(file_rows);
        file_rows = file_rows.checked_add(*count).ok_or_else(|| file_invalid("footer row counts overflow"))?;
    }
    let mut runs: Vec<Range<u64>> = Vec::new();
    let mut push_group = |group: usize| {
        let (Some(&start), Some(&count)) = (file_starts.get(group), rows.get(group)) else {
            return Err(file_invalid("a decoded row group has no footer row count").with_fact("row_group", group));
        };
        match runs.last_mut() {
            Some(run) if run.end == start => run.end += count,
            _ if count > 0 => runs.push(start..start + count),
            _ => {},
        }
        Ok(())
    };
    match groups {
        Some(groups) => groups.iter().try_for_each(|&group| push_group(group))?,
        None => (0..rows.len()).try_for_each(push_group)?,
    }
    let excluded = file.excluded_rows.as_ref().and_then(|excluded| {
        let bitmap = excluded.bitmap();
        if runs.iter().all(|run| bitmap.range_cardinality(run.clone()) == 0) {
            return None;
        }
        if runs.len() == 1 && runs[0] == (0..file_rows) {
            return Some(Cow::Borrowed(bitmap));
        }
        Some(Cow::Owned(cut_bitmap_to_runs(bitmap, &runs)))
    });
    Ok(DecodedFileRows { runs, excluded })
}

/// Restricts `bitmap` to positions covered by `runs` without allocating
/// containers for un-deleted ranges.
fn cut_bitmap_to_runs(bitmap: &RoaringTreemap, runs: &[Range<u64>]) -> RoaringTreemap {
    let mut kept_buckets: Vec<(u32, RoaringBitmap)> = Vec::new();
    for (high, low_bitmap) in bitmap.bitmaps() {
        let bucket_start = u64::from(high) << 32;
        let bucket_end = bucket_start | u64::from(u32::MAX);
        let mut intervals: Vec<(u32, u32)> = Vec::new();
        for run in runs {
            if run.start >= run.end || run.end <= bucket_start || run.start > bucket_end {
                continue;
            }
            let lo_start = run.start.saturating_sub(bucket_start) as u32;
            let lo_end = (run.end - 1).min(bucket_end).saturating_sub(bucket_start) as u32;
            intervals.push((lo_start, lo_end));
        }
        if intervals.is_empty() {
            continue;
        }
        intervals.sort_unstable_by_key(|&(start, _)| start);
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
        for (start, end) in intervals {
            match merged.last_mut() {
                Some((_, prev_end)) if start <= prev_end.saturating_add(1) => {
                    *prev_end = (*prev_end).max(end);
                },
                _ => merged.push((start, end)),
            }
        }
        if merged.iter().all(|&(start, end)| low_bitmap.range_cardinality(start..=end) == 0) {
            continue;
        }
        let mut clipped = low_bitmap.clone();
        if merged[0].0 > 0 {
            clipped.remove_range(0..merged[0].0);
        }
        for pair in merged.windows(2) {
            clipped.remove_range(pair[0].1 + 1..pair[1].0);
        }
        let last_end = merged.last().expect("merged intervals are non-empty").1;
        if last_end < u32::MAX {
            clipped.remove_range(last_end + 1..=u32::MAX);
        }
        if !clipped.is_empty() {
            kept_buckets.push((high, clipped));
        }
    }
    RoaringTreemap::from_bitmaps(kept_buckets)
}

fn invalid(message: &'static str) -> QueryError {
    QueryError::new(QueryErrorCode::InvalidPlan, OPERATION, message)
}

#[cfg(test)]
mod tests {
    use query_planning::source::{ExcludedRows, LocalParquetFile};
    use roaring::RoaringTreemap;

    use super::{cut_bitmap_to_runs, decoded_file_rows};

    /// The example from the plan: groups of 4,096 rows, rows 8,192 and
    /// 12,287 excluded. Reading groups 0 and 2 keeps both in the cut and
    /// names two runs; a retry child reading only group 1 uploads nothing.
    #[test]
    fn cut_follows_the_decoded_row_groups() {
        let file = LocalParquetFile::new("/tmp/excluded.parquet")
            .with_row_group_rows(vec![4096; 4])
            .with_row_groups(vec![0, 2])
            .with_excluded_rows(ExcludedRows::from_ranges([8192..8193, 12287..12288]).expect("valid ranges"));

        let rows = decoded_file_rows(&file, file.row_group_rows.as_deref(), Some(&[0, 2])).expect("rows");
        assert_eq!(rows.runs, [0..4096, 8192..12288]);
        assert_eq!(rows.excluded.expect("excluded").iter().collect::<Vec<_>>(), [8192, 12287]);

        let rows = decoded_file_rows(&file, file.row_group_rows.as_deref(), Some(&[2, 3])).expect("rows");
        assert_eq!(rows.runs, vec![8192..16384_u64]);
        assert_eq!(rows.excluded.expect("excluded").len(), 2);

        let rows = decoded_file_rows(&file, file.row_group_rows.as_deref(), Some(&[1])).expect("rows");
        assert_eq!(rows.runs, vec![4096..8192_u64]);
        assert!(rows.excluded.is_none());

        // Non-deleted companion files in a mixed batch can supply footer row
        // counts from chunk planning even when `source.files[i].row_group_rows`
        // is `None`.
        let uncached_companion = LocalParquetFile::new("/tmp/companion.parquet");
        let rows = decoded_file_rows(&uncached_companion, Some(&[100, 200]), Some(&[1])).expect("rows");
        assert_eq!(rows.runs, vec![100..300_u64]);
        assert!(rows.excluded.is_none());
    }

    #[test]
    fn cut_bitmap_to_runs_handles_multi_bucket_and_non_contiguous_runs() {
        let bucket = 1_u64 << 32;
        let bitmap: RoaringTreemap =
            [0, 5, 10, 15, bucket - 1, bucket, bucket + 5, bucket + 50, 2 * bucket + 7].into_iter().collect();
        let runs = [bucket - 2..bucket + 6, 4..11, 2 * bucket..2 * bucket + 5];
        let cut = cut_bitmap_to_runs(&bitmap, &runs);
        assert_eq!(cut.iter().collect::<Vec<_>>(), [5, 10, bucket - 1, bucket, bucket + 5]);
    }
}
