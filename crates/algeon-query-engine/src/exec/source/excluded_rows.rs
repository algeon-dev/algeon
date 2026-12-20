//! Removes a file's excluded rows from each decoded frame.
//!
//! The frame holds the physical rows of its row groups in read order, one
//! segment per chunk or file. For each segment the host maps the file's
//! excluded ranges to positions in the frame and uploads only those
//! positions. The device builds the keep mask from a row sequence and
//! filters the frame, so the host never builds a per-row mask and the upload
//! grows with the number of excluded rows in the read, not with the frame.
//! Positions are recomputed from the row groups actually decoded, so a retry
//! child or a batch maps them from its own segments.

use std::{borrow::Cow, time::Instant};

use query_planning::source::ExcludedRows;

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
            let groups = if chunk.reads_all_row_groups && chunk.row_group_indexes.is_empty() {
                None
            } else {
                Some(Cow::Borrowed(chunk.row_group_indexes.as_slice()))
            };
            Ok((file, groups))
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
    if source.files.iter().all(|file| file.excluded_rows.is_none()) {
        return Ok(frame);
    }
    let segments = source
        .files
        .iter()
        .filter(|file| !file.row_groups.as_ref().is_some_and(Vec::is_empty))
        .map(|file| (file, file.row_groups.as_deref().map(Cow::Borrowed)))
        .collect();
    remove_rows(context, segments, frame, metrics)
}

fn chunk_file<'a>(source: &'a LocalParquetSource, chunk: &SourceChunk) -> Option<&'a LocalParquetFile> {
    source.files.get(chunk.file_index).filter(|file| file.stable_id == chunk.stable_id)
}

/// `groups` of `None` reads every row group of the file.
fn remove_rows(
    context: &ExecutionContext,
    segments: Vec<(&LocalParquetFile, Option<Cow<'_, [usize]>>)>,
    frame: GpuDataFrame,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let mut positions = Vec::new();
    let mut output_start = 0u64;
    for (file, groups) in segments {
        output_start = segment_positions(file, groups.as_deref(), output_start, &mut positions)?;
    }
    if output_start != frame.num_rows() as u64 {
        return Err(invalid("decoded rows differ from the footer row counts of the decoded row groups")
            .with_fact("decoded_rows", frame.num_rows())
            .with_fact("footer_rows", output_start));
    }
    if positions.is_empty() {
        return Ok(frame);
    }
    let timer = Instant::now();
    let runtime = context.runtime()?;
    let exec = runtime.exec();
    let output = runtime
        .series(&positions)
        .and_then(|positions| {
            let excluded = runtime.sequence(0_i32, 1, frame.num_rows())?.on(exec).isin(&positions)?;
            let kept = excluded.on(exec).eq_scalar(false)?;
            frame.frame().on(exec).filter(&kept)
        })
        .map_err(|error| {
            cudf_query_error(OPERATION, "failed to remove excluded rows from a decoded source frame", error)
                .with_fact("decoded_rows", frame.num_rows())
                .with_fact("excluded_rows", positions.len())
        })?;
    metrics.add_operator_time(timer.elapsed());
    metrics.record_host_to_device_upload(positions.len() as u64, size_of_val(positions.as_slice()) as u64);
    GpuDataFrame::try_new_with_source_residency(output, &frame)
}

/// Appends the frame positions of the excluded rows of `file`'s `groups`,
/// decoded starting at `output_start`, and returns the next segment's start.
fn segment_positions(
    file: &LocalParquetFile,
    groups: Option<&[usize]>,
    mut output_start: u64,
    positions: &mut Vec<i32>,
) -> Result<u64> {
    let file_invalid = |message: &'static str| invalid(message).with_fact("path", parquet_file_path_fact(file));
    let rows = file
        .row_group_rows
        .as_deref()
        .ok_or_else(|| file_invalid("a source with excluded rows requires footer row counts for every file"))?;
    let mut file_starts = Vec::with_capacity(rows.len());
    let mut file_rows = 0u64;
    for count in rows {
        file_starts.push(file_rows);
        file_rows = file_rows.checked_add(*count).ok_or_else(|| file_invalid("footer row counts overflow"))?;
    }
    let all_groups;
    let groups = match groups {
        Some(groups) => groups,
        None => {
            all_groups = (0..rows.len()).collect::<Vec<_>>();
            &all_groups
        },
    };
    for &group in groups {
        let (Some(&start), Some(&count)) = (file_starts.get(group), rows.get(group)) else {
            return Err(file_invalid("a decoded row group has no footer row count").with_fact("row_group", group));
        };
        if let Some(excluded) = &file.excluded_rows {
            push_positions(excluded, start..start + count, output_start, positions)?;
        }
        output_start = output_start.checked_add(count).ok_or_else(|| file_invalid("decoded row count overflows"))?;
    }
    Ok(output_start)
}

fn push_positions(
    excluded: &ExcludedRows,
    group: std::ops::Range<u64>,
    output_start: u64,
    positions: &mut Vec<i32>,
) -> Result<()> {
    for range in excluded.within(group.clone()) {
        for position in range {
            let position = output_start + (position - group.start);
            positions.push(i32::try_from(position).map_err(|_error| {
                invalid("a decoded source frame exceeds the cudf row limit").with_fact("position", position)
            })?);
        }
    }
    Ok(())
}

fn invalid(message: &'static str) -> QueryError {
    QueryError::new(QueryErrorCode::InvalidPlan, OPERATION, message)
}

#[cfg(test)]
mod tests {
    use query_planning::source::{ExcludedRows, LocalParquetFile};

    use super::segment_positions;

    /// The example from the plan: groups of 4,096 rows, rows 8,192 and
    /// 12,287 excluded. Reading groups 0 and 2 maps them to 4,096 and 8,191;
    /// a retry child reading only group 2 maps them to 0 and 4,095.
    #[test]
    fn positions_follow_the_decoded_row_groups() {
        let file = LocalParquetFile::new("/tmp/excluded.parquet")
            .with_row_group_rows(vec![4096; 4])
            .with_row_groups(vec![0, 2])
            .with_excluded_rows(ExcludedRows::new([8192..8193, 12287..12288]).expect("valid ranges"));

        let mut positions = Vec::new();
        let next = segment_positions(&file, Some(&[0, 2]), 0, &mut positions).expect("positions");
        assert_eq!((next, positions), (8192, vec![4096, 8191]));

        let mut positions = Vec::new();
        let next = segment_positions(&file, Some(&[2]), 0, &mut positions).expect("positions");
        assert_eq!((next, positions), (4096, vec![0, 4095]));

        // A batch places the second chunk after the first one's rows.
        let mut positions = Vec::new();
        let next = segment_positions(&file, Some(&[0]), 0, &mut positions).expect("positions");
        let next = segment_positions(&file, Some(&[2]), next, &mut positions).expect("positions");
        assert_eq!((next, positions), (8192, vec![4096, 8191]));
    }
}
