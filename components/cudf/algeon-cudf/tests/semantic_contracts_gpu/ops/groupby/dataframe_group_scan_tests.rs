//! Tests for sorted per-group cumulative scan workflows on DataFrames.

use cudf::{
    DataFrame, Exec, SortOptions,
    ops::{
        reduction::ScanAgg,
        rolling::{RollingAgg, RollingWindow},
    },
};

use crate::common::sample_runtime;

fn group_scan_sorted_returns_row_aligned_cumulative_sum_per_group() {
    let runtime = sample_runtime();
    let df = DataFrame::from_series([
        ("key", runtime.series(&[2i32, 1, 1, 2, 1, 2]).unwrap()),
        ("ord", runtime.series(&[1i32, 1, 3, 2, 2, 3]).unwrap()),
        ("value", runtime.nullable_series(&[7i64, 10, 5, 0, 0, 3], &[true, true, true, false, false, true]).unwrap()),
    ])
    .unwrap();
    let sorted = df.on(Exec::RETAINED).sort_values(["key", "ord"], SortOptions::new().with_stable(true)).unwrap();

    let scanned = sorted.on(Exec::RETAINED).group_scan_sorted(["key"], "value", ScanAgg::Sum).unwrap();

    assert_eq!(
        sorted.series("value").unwrap().to_optional_vec::<i64>().unwrap(),
        vec![Some(10), None, Some(5), Some(7), None, Some(3)]
    );
    assert_eq!(scanned.to_optional_vec::<i64>().unwrap(), vec![Some(10), None, Some(15), Some(7), None, Some(10)]);
}

fn row_positions_are_aligned_to_current_frame_order() {
    let runtime = sample_runtime();
    let df = DataFrame::from_series([
        ("key", runtime.series(&[3i32, 1, 2]).unwrap()),
        ("value", runtime.series(&[30i64, 10, 20]).unwrap()),
    ])
    .unwrap();
    let sorted = df.on(Exec::RETAINED).sort_values(["key"], SortOptions::new().with_stable(true)).unwrap();

    let positions = sorted.on(Exec::RETAINED).row_positions().unwrap();

    assert_eq!(sorted.series("key").unwrap().to_vec_strict::<i32>().unwrap(), vec![1, 2, 3]);
    assert_eq!(positions.to_vec_strict::<i32>().unwrap(), vec![0, 1, 2]);
}

fn group_rolling_sorted_windows_stay_inside_the_group() {
    let runtime = sample_runtime();
    let df = DataFrame::from_series([
        ("key", runtime.nullable_series(&[1i32, 1, 1, 1, 0, 0], &[true, true, true, true, false, false]).unwrap()),
        ("value", runtime.nullable_series(&[10i32, 0, 5, 7, 3, 4], &[true, false, true, true, true, true]).unwrap()),
    ])
    .unwrap();
    let rolling = |start, end, agg| {
        let window = RollingWindow { start, end };
        df.on(Exec::RETAINED).group_rolling_sorted(["key"], "value", window, agg)
    };

    let sum = rolling(Some(-1), Some(0), RollingAgg::Sum).unwrap();
    assert_eq!(sum.to_optional_vec::<i64>().unwrap(), [Some(10), Some(10), Some(5), Some(12), Some(3), Some(7)]);
    let min = rolling(Some(-3), Some(-1), RollingAgg::Min).unwrap();
    assert_eq!(min.to_optional_vec::<i32>().unwrap(), [None, Some(10), Some(10), Some(5), None, Some(3)]);
    let count = rolling(Some(1), Some(i32::MAX), RollingAgg::Count).unwrap();
    assert_eq!(count.to_optional_vec::<i32>().unwrap(), [Some(2), Some(2), Some(1), None, Some(1), None]);
    let max = rolling(None, None, RollingAgg::Max).unwrap();
    assert_eq!(max.to_optional_vec::<i32>().unwrap(), [Some(10), Some(10), Some(10), Some(10), Some(4), Some(4)]);

    assert!(rolling(Some(1), Some(0), RollingAgg::Sum).is_err());
    assert!(rolling(Some(i32::MIN), Some(0), RollingAgg::Sum).is_err());
}

pub(super) const CASES: &[(&str, fn())] = &[
    (
        "dataframe_group_scan_tests::group_scan_sorted_returns_row_aligned_cumulative_sum_per_group",
        group_scan_sorted_returns_row_aligned_cumulative_sum_per_group,
    ),
    (
        "dataframe_group_scan_tests::row_positions_are_aligned_to_current_frame_order",
        row_positions_are_aligned_to_current_frame_order,
    ),
    (
        "dataframe_group_scan_tests::group_rolling_sorted_windows_stay_inside_the_group",
        group_rolling_sorted_windows_stay_inside_the_group,
    ),
];
