//! Device roaring bitmaps and the keep masks built from them, checked against
//! `RoaringTreemap::contains` on the host.
use cudf::{DataFrame, ErrorCode, Exec, RoaringBitmap64, RowMaskSegment, Runtime};
use roaring::RoaringTreemap;

use crate::common::{query_domain_member, sample_runtime};

const BUCKET: u64 = 1 << 32;

/// Deterministic xorshift positions in `start..start + span`.
fn sparse_positions(start: u64, span: u64, count: usize, seed: u64) -> RoaringTreemap {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            start + state % span
        })
        .collect()
}

fn device_bitmap(rt: &Runtime, treemap: &RoaringTreemap) -> RoaringBitmap64 {
    let bitmap = rt.roaring_bitmap64(treemap).unwrap();
    assert_eq!(bitmap.len(), treemap.len());
    assert_eq!(bitmap.device_bytes(), treemap.serialized_size());
    bitmap
}

fn expected_keep(segments: &[(Option<&RoaringTreemap>, u64, u64)]) -> Vec<bool> {
    segments
        .iter()
        .flat_map(|&(treemap, first_row, row_count)| {
            (first_row..first_row + row_count).map(move |position| treemap.is_none_or(|map| !map.contains(position)))
        })
        .collect()
}

fn keep_mask(rt: &Runtime, segments: &[RowMaskSegment<'_>]) -> Vec<bool> {
    let mask = rt.roaring_keep_mask(segments).unwrap();
    assert_eq!(mask.null_count(), 0);
    mask.to_vec_strict::<bool>().unwrap()
}

fn assert_single_segment(treemap: &RoaringTreemap, first_row: u64, row_count: u64) {
    let rt = sample_runtime();
    let bitmap = device_bitmap(&rt, treemap);
    let actual = keep_mask(&rt, &[RowMaskSegment { bitmap: Some(&bitmap), first_row, row_count }]);
    assert_eq!(actual, expected_keep(&[(Some(treemap), first_row, row_count)]));
}

fn has_run_containers(treemap: &RoaringTreemap) -> bool {
    treemap.bitmaps().any(|(_, bitmap)| bitmap.statistics().n_run_containers > 0)
}

fn keep_mask_matches_host_for_sparse_bitmap() {
    let treemap = sparse_positions(0, 300_000, 2_000, 0x9e37_79b9_7f4a_7c15);
    assert_single_segment(&treemap, 0, 300_000);
}

fn keep_mask_matches_host_for_dense_bitmap() {
    // 70% of each 64 Ki block exceeds the 4096-key array limit, so every
    // container is a bitmap container.
    let treemap: RoaringTreemap = (0..200_000u64).filter(|position| position % 10 < 7).collect();
    assert_single_segment(&treemap, 0, 200_000);
}

fn keep_mask_matches_host_for_run_containers() {
    // One container: run-format serialization without the offset table.
    let mut single = RoaringTreemap::new();
    single.insert_range(10..60_000);
    single.optimize();
    assert!(has_run_containers(&single));
    assert_single_segment(&single, 0, 70_000);

    // Five containers mixing runs, an array and a bitmap: run format with the
    // offset table.
    let mut mixed = RoaringTreemap::new();
    mixed.insert_range(1_000..150_000);
    mixed.insert_range(200_000..330_000);
    for position in (140_000..143_000).step_by(3) {
        mixed.remove(position);
    }
    mixed.extend((330_000..340_000).step_by(7));
    mixed.optimize();
    assert!(has_run_containers(&mixed));
    assert!(mixed.bitmaps().map(|(_, bitmap)| bitmap.statistics().n_containers).sum::<u32>() >= 4);
    assert_single_segment(&mixed, 0, 400_000);
}

fn keep_mask_matches_host_across_two_32_bit_buckets() {
    let first_row = BUCKET - 60_000;
    let mut treemap = sparse_positions(first_row, 120_000, 3_000, 0x2545_f491_4f6c_dd1d);
    treemap.insert_range(BUCKET - 10..BUCKET + 10);
    assert_eq!(treemap.bitmaps().count(), 2);
    assert_single_segment(&treemap, first_row, 120_000);
}

fn keep_mask_concatenates_segments_with_and_without_bitmaps() {
    let rt = sample_runtime();
    let low = sparse_positions(0, 2_000, 400, 17);
    let high = sparse_positions(10_000_000, 3_000, 900, 23);
    let low_bitmap = device_bitmap(&rt, &low);
    // A bitmap made on another runtime's stream is ordered into this one.
    let other_rt = sample_runtime();
    let high_bitmap = device_bitmap(&other_rt, &high);

    let segments = [
        RowMaskSegment { bitmap: Some(&low_bitmap), first_row: 0, row_count: 1_000 },
        RowMaskSegment { bitmap: None, first_row: 5_000, row_count: 300 },
        RowMaskSegment { bitmap: Some(&high_bitmap), first_row: 10_000_000, row_count: 3_000 },
        RowMaskSegment { bitmap: None, first_row: 0, row_count: 0 },
        RowMaskSegment { bitmap: Some(&low_bitmap), first_row: 500, row_count: 1_500 },
    ];
    let host_segments = [
        (Some(&low), 0, 1_000),
        (None, 5_000, 300),
        (Some(&high), 10_000_000, 3_000),
        (None, 0, 0),
        (Some(&low), 500, 1_500),
    ];
    let expected = expected_keep(&host_segments);
    let mask = rt.roaring_keep_mask(&segments).unwrap();
    drop(high_bitmap);
    assert_eq!(mask.to_vec_strict::<bool>().unwrap(), expected);

    let positions: Vec<u64> =
        host_segments.iter().flat_map(|&(_, first_row, row_count)| first_row..first_row + row_count).collect();
    let frame = DataFrame::from_series([("position", rt.series(&positions).unwrap())]).unwrap();
    let kept = frame.on(Exec::RETAINED).filter(&mask).unwrap();
    let expected_positions: Vec<u64> =
        positions.iter().zip(&expected).filter_map(|(&position, &keep)| keep.then_some(position)).collect();
    assert_eq!(kept.series("position").unwrap().to_vec_strict::<u64>().unwrap(), expected_positions);
}

fn keep_mask_handles_empty_inputs() {
    let rt = sample_runtime();
    assert!(keep_mask(&rt, &[]).is_empty());
    assert!(keep_mask(&rt, &[RowMaskSegment { bitmap: None, first_row: 0, row_count: 0 }]).is_empty());

    let empty_frame = DataFrame::from_series([("position", rt.series::<u64>(&[]).unwrap())]).unwrap();
    let mask = rt.roaring_keep_mask(&[RowMaskSegment { bitmap: None, first_row: 0, row_count: 0 }]).unwrap();
    assert_eq!(empty_frame.on(Exec::RETAINED).filter(&mask).unwrap().num_rows(), 0);

    let empty = device_bitmap(&rt, &RoaringTreemap::new());
    assert!(empty.is_empty());
    assert_eq!(keep_mask(&rt, &[RowMaskSegment { bitmap: Some(&empty), first_row: 7, row_count: 5 }]), vec![true; 5]);
}

fn keep_mask_rejects_row_counts_past_the_cudf_limit() {
    let rt = sample_runtime();
    let half = u64::from(i32::MAX.unsigned_abs()).div_ceil(2);
    let too_many = [
        RowMaskSegment { bitmap: None, first_row: 0, row_count: half },
        RowMaskSegment { bitmap: None, first_row: half, row_count: half },
    ];
    assert_eq!(rt.roaring_keep_mask(&too_many).unwrap_err().code(), ErrorCode::SizeOverflow);

    let past_u64 = [RowMaskSegment { bitmap: None, first_row: u64::MAX, row_count: 2 }];
    assert_eq!(rt.roaring_keep_mask(&past_u64).unwrap_err().code(), ErrorCode::SizeOverflow);
}

fn bitmap_device_bytes_are_charged_to_the_stream_member() {
    let rt = Runtime::builder().with_device_memory_manager().build().unwrap();
    let lease = query_domain_member(&rt, 41_001, 64 * 1024 * 1024).unwrap();
    let treemap = sparse_positions(0, 2 * BUCKET, 50_000, 0x5851_f42d_4c95_7f2d);
    assert_eq!(treemap.bitmaps().count(), 2);

    let bitmap = device_bitmap(&rt, &treemap);
    let charged = lease.usage().unwrap().current_bytes;
    // The serialized bytes plus libcudf's per-bucket directory.
    let device_bytes = bitmap.device_bytes() as u64;
    assert!(charged >= device_bytes, "charged={charged} device_bytes={device_bytes}");
    assert!(charged <= device_bytes + 2 * 256, "charged={charged} device_bytes={device_bytes}");

    drop(bitmap);
    rt.synchronize().unwrap();
    let released = lease.usage().unwrap();
    assert_eq!(released.current_bytes, 0);
    assert_eq!(released.current_allocations, 0);
}

pub(super) const CASES: &[(&str, fn())] = &[
    ("keep_mask_matches_host_for_sparse_bitmap", keep_mask_matches_host_for_sparse_bitmap),
    ("keep_mask_matches_host_for_dense_bitmap", keep_mask_matches_host_for_dense_bitmap),
    ("keep_mask_matches_host_for_run_containers", keep_mask_matches_host_for_run_containers),
    ("keep_mask_matches_host_across_two_32_bit_buckets", keep_mask_matches_host_across_two_32_bit_buckets),
    (
        "keep_mask_concatenates_segments_with_and_without_bitmaps",
        keep_mask_concatenates_segments_with_and_without_bitmaps,
    ),
    ("keep_mask_handles_empty_inputs", keep_mask_handles_empty_inputs),
    ("keep_mask_rejects_row_counts_past_the_cudf_limit", keep_mask_rejects_row_counts_past_the_cudf_limit),
    ("bitmap_device_bytes_are_charged_to_the_stream_member", bitmap_device_bytes_are_charged_to_the_stream_member),
];
