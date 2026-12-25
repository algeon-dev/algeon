use std::sync::Arc;

use arrow::array::{Int32Array, Int64Array};
use cudf::testing;
use datafusion::{
    common::JoinType,
    physical_plan::joins::HashJoinExec,
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::executor::block_on;
use query_planning::{
    optimizer::{
        JoinBuildSideSelectionBasis, JoinBuildSideSelectionCandidateDiagnostics, JoinBuildSideSelectionOptions,
        JoinBuildSideSelectionRejectedReason, NativeOptimizerOptions,
    },
    plan::JoinSide,
};

use super::*;
use crate::tpch_session::tpch_report_session_config;

fn native_optimizer_rule_rewrites_and_executes_bounded_left_semi_join_plan() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-left-semi-join");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_join_left_parquet_file(&left);
    write_join_right_parquet_file(&right);
    let plan = root_left_semi_join_plan(&left, &right);
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());

    let (optimized, diagnostics) = rule.optimize_with_diagnostics(plan, &ConfigOptions::default()).unwrap();

    assert!(below_native_admission(&optimized).downcast_ref::<AlgeonNativeExec>().is_some());
    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    let report = &diagnostics.report;
    assert_eq!(report.selected_count(), 1);
    assert_eq!(report.not_selected_count(), 0);
    assert!(matches!(report.outcomes()[0], CandidateOutcome::Selected { .. }));
    assert_eq!(diagnostics.source_diagnostics.len(), 2);

    let batches = block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 3);
    assert_eq!(batches[0].num_columns(), 3);
    let mut rows = (0..batches[0].num_rows())
        .map(|row| {
            (
                int32_array(&batches[0], 0).value(row),
                int32_array(&batches[0], 1).value(row),
                int64_array(&batches[0], 2).value(row),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, vec![(1, 5, 100), (1, 30, 300), (2, 20, 200)]);

    fs::remove_dir_all(dir).unwrap();
}

fn native_optimizer_rule_rewrites_and_executes_bounded_left_anti_join_plan() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-left-anti-join");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_join_left_parquet_file(&left);
    write_join_right_parquet_file(&right);
    let plan = root_left_anti_join_plan(&left, &right);
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());

    let (optimized, diagnostics) = rule.optimize_with_diagnostics(plan, &ConfigOptions::default()).unwrap();

    assert!(below_native_admission(&optimized).downcast_ref::<AlgeonNativeExec>().is_some());
    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    let report = &diagnostics.report;
    assert_eq!(report.selected_count(), 1);
    assert_eq!(report.not_selected_count(), 0);
    assert!(matches!(report.outcomes()[0], CandidateOutcome::Selected { .. }));
    assert_eq!(diagnostics.source_diagnostics.len(), 2);

    let batches = block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 0);
    assert_eq!(batches[0].num_columns(), 3);

    fs::remove_dir_all(dir).unwrap();
}

/// `LEFT JOIN (SELECT DISTINCT ...) d ... WHERE d.key IS NULL` over an
/// inner-join probe becomes a LeftAnti with a group-only dedup build. The
/// probe repeats key 1 with identical rows, and the anti join keeps both.
fn native_optimizer_rule_executes_left_anti_over_join_probe_keeping_duplicate_rows() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-left-anti-join-probe-duplicates");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_join_left_parquet_file(&left);
    write_join_right_parquet_file(&right);
    let plan = single_partition_sql_plan_with_parquet_tables(
        &[("left_input", &left), ("right_input", &right)],
        "SELECT p.key, p.r_payload \
         FROM (SELECT l.key, r.r_payload FROM left_input l JOIN right_input r ON r.key = l.key) p \
         LEFT JOIN (SELECT DISTINCT r.key FROM right_input r WHERE r.r_m01 > 1) d ON d.key = p.key \
         WHERE d.key IS NULL \
         ORDER BY p.key",
    );
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());

    let (optimized, diagnostics) =
        rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).unwrap();

    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    let report = &diagnostics.report;
    assert!(
        below_native_admission(&optimized).downcast_ref::<AlgeonNativeExec>().is_some(),
        "outcomes={:?}; plan={}",
        report.outcomes(),
        displayable(optimized.as_ref()).indent(false)
    );
    assert_eq!(report.selected_count(), 1, "outcomes={:?}", report.outcomes());
    assert_eq!(report.not_selected_count(), 0, "outcomes={:?}", report.outcomes());
    assert_eq!(
        diagnostics.native_optimizer.outer_join_null_rejection.applied_count, 1,
        "{:?}",
        diagnostics.native_optimizer.outer_join_null_rejection
    );

    let native_rows =
        null_aware_anti_join_rows(&block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap());
    let datafusion_rows =
        null_aware_anti_join_rows(&block_on(collect(plan, Arc::new(TaskContext::default()))).unwrap());
    assert_eq!(datafusion_rows, vec![(Some(1), 10), (Some(1), 10)]);
    assert_eq!(native_rows, datafusion_rows);

    fs::remove_dir_all(dir).unwrap();
}

fn null_aware_anti_join_rows(batches: &[RecordBatch]) -> Vec<(Option<i32>, i32)> {
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let keys = batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let payloads = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            (0..batch.num_rows()).map(|row| (keys.is_valid(row).then(|| keys.value(row)), payloads.value(row)))
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn assert_null_aware_anti_join_native_matches_datafusion(
    plan: Arc<dyn ExecutionPlan>,
    expected_rows: Vec<(Option<i32>, i32)>,
) {
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());
    let (optimized, diagnostics) =
        rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).unwrap();

    assert!(below_native_admission(&optimized).downcast_ref::<AlgeonNativeExec>().is_some());
    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    let report = &diagnostics.report;
    assert_eq!(report.selected_count(), 1, "report={report:?}; diagnostics={diagnostics:?}");

    let native_rows =
        null_aware_anti_join_rows(&block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap());
    let datafusion_rows =
        null_aware_anti_join_rows(&block_on(collect(plan, Arc::new(TaskContext::default()))).unwrap());
    assert_eq!(native_rows, expected_rows);
    assert_eq!(datafusion_rows, expected_rows);
}

#[test]
fn bounded_join_cases_1() {
    testing::run_named_cases(&[
        (
            "native_optimizer_rule_executes_null_aware_left_anti_join_with_null_right_key_as_empty",
            native_optimizer_rule_executes_null_aware_left_anti_join_with_null_right_key_as_empty,
        ),
        (
            "native_optimizer_rule_executes_null_aware_left_anti_join_drops_null_left_key_when_right_is_nonempty",
            native_optimizer_rule_executes_null_aware_left_anti_join_drops_null_left_key_when_right_is_nonempty,
        ),
        (
            "native_optimizer_rule_executes_null_aware_left_anti_join_keeps_null_left_key_when_right_is_empty_at_runtime",
            native_optimizer_rule_executes_null_aware_left_anti_join_keeps_null_left_key_when_right_is_empty_at_runtime,
        ),
        (
            "native_optimizer_rule_leaves_unsupported_not_in_shapes_on_datafusion",
            native_optimizer_rule_leaves_unsupported_not_in_shapes_on_datafusion,
        ),
        (
            "native_optimizer_rule_executes_not_in_that_builds_the_subquery",
            native_optimizer_rule_executes_not_in_that_builds_the_subquery,
        ),
        (
            "native_optimizer_rule_rewrites_and_executes_bounded_left_semi_join_plan",
            native_optimizer_rule_rewrites_and_executes_bounded_left_semi_join_plan,
        ),
        (
            "native_optimizer_rule_rewrites_and_executes_bounded_root_hash_join",
            native_optimizer_rule_rewrites_and_executes_bounded_root_hash_join,
        ),
        (
            "native_optimizer_rule_builds_join_fed_side_from_advisory_statistics_and_matches_cpu_results",
            native_optimizer_rule_builds_join_fed_side_from_advisory_statistics_and_matches_cpu_results,
        ),
        (
            "native_optimizer_rule_builds_unique_side_when_repeated_keys_encode_smaller_and_matches_cpu_results",
            native_optimizer_rule_builds_unique_side_when_repeated_keys_encode_smaller_and_matches_cpu_results,
        ),
        (
            "native_optimizer_rule_keeps_results_correct_when_advisory_build_side_is_misestimated",
            native_optimizer_rule_keeps_results_correct_when_advisory_build_side_is_misestimated,
        ),
        (
            "native_optimizer_rule_rewrites_and_executes_bounded_left_anti_join_plan",
            native_optimizer_rule_rewrites_and_executes_bounded_left_anti_join_plan,
        ),
        (
            "native_optimizer_rule_executes_left_anti_over_join_probe_keeping_duplicate_rows",
            native_optimizer_rule_executes_left_anti_over_join_probe_keeping_duplicate_rows,
        ),
        (
            "native_optimizer_rule_builds_small_left_side_of_exists_and_not_exists_and_matches_cpu_results",
            native_optimizer_rule_builds_small_left_side_of_exists_and_not_exists_and_matches_cpu_results,
        ),
    ]);
}

/// `EXISTS` and `NOT EXISTS` against a much larger correlated table lower to
/// residual-free semi and anti joins. Build-side selection moves the build to
/// the small left input, whose rows each right chunk marks, and the native
/// rows equal DataFusion's, including duplicate and null keys on both sides.
fn native_optimizer_rule_builds_small_left_side_of_exists_and_not_exists_and_matches_cpu_results() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-left-match-exists");
    let orders = dir.join("orders.parquet");
    let lineitem = dir.join("lineitem.parquet");
    let orders_schema = Arc::new(Schema::new(vec![
        Field::new("o_key", DataType::Int32, true),
        Field::new("o_row", DataType::Int32, false),
    ]));
    let order_keys = (0..200).map(|row| (row % 50 != 7).then_some(row % 130 + 50)).collect::<Vec<_>>();
    write_batch(
        &orders,
        Arc::clone(&orders_schema),
        RecordBatch::try_new(
            orders_schema,
            vec![Arc::new(Int32Array::from(order_keys)), Arc::new(Int32Array::from((0..200).collect::<Vec<_>>()))],
        )
        .unwrap(),
    );
    let lineitem_schema = Arc::new(Schema::new(vec![Field::new("l_key", DataType::Int32, true)]));
    let lineitem_keys = (0..20_000).map(|row| (row % 97 != 0).then_some(row % 400 + 100)).collect::<Vec<_>>();
    write_batch(
        &lineitem,
        Arc::clone(&lineitem_schema),
        RecordBatch::try_new(lineitem_schema, vec![Arc::new(Int32Array::from(lineitem_keys))]).unwrap(),
    );

    for (sql, expected_rows) in [
        ("SELECT o_row FROM orders o WHERE EXISTS (SELECT 1 FROM lineitem l WHERE l.l_key = o.o_key)", 98),
        ("SELECT o_row FROM orders o WHERE NOT EXISTS (SELECT 1 FROM lineitem l WHERE l.l_key = o.o_key)", 102),
    ] {
        let plan = single_partition_sql_plan_with_parquet_tables(&[("orders", &orders), ("lineitem", &lineitem)], sql);
        let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());
        let (optimized, diagnostics) =
            rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).unwrap();
        let diagnostics = diagnostics.expect("native optimizer should record a planning report");
        assert_eq!(diagnostics.report.selected_count(), 1, "{sql}: outcomes={:?}", diagnostics.report.outcomes());
        let selection = &diagnostics.native_optimizer.join_build_side_selection;
        let [candidate] = selection.candidates.as_slice() else {
            panic!("{sql}: the semi or anti join should be the only candidate: {selection:?}");
        };
        assert_eq!((candidate.before_build_side, candidate.after_build_side), (JoinSide::Right, Some(JoinSide::Left)));

        let rows = |batches: Vec<RecordBatch>| {
            let mut rows = batches.iter().flat_map(|batch| int32_array(batch, 0).values().to_vec()).collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        };
        let native = rows(block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap());
        let cpu = rows(block_on(collect(plan, Arc::new(TaskContext::default()))).unwrap());
        assert_eq!(native, cpu, "{sql}");
        assert_eq!(native.len(), expected_rows, "{sql}");
    }

    fs::remove_dir_all(dir).unwrap();
}

fn native_optimizer_rule_executes_null_aware_left_anti_join_with_null_right_key_as_empty() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-null-aware-anti-join-null-right-key");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_null_aware_anti_join_left_parquet_file(&left);
    write_null_aware_anti_join_right_parquet_file(&right, vec![Some(1), None]);
    let plan = root_null_aware_left_anti_join_plan(&left, parquet_scan(&right));

    assert_null_aware_anti_join_native_matches_datafusion(plan, vec![]);

    fs::remove_dir_all(dir).unwrap();
}

fn native_optimizer_rule_executes_null_aware_left_anti_join_drops_null_left_key_when_right_is_nonempty() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-null-aware-anti-join-drops-null-left-key");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_null_aware_anti_join_left_parquet_file(&left);
    write_null_aware_anti_join_right_parquet_file(&right, vec![Some(1), Some(2)]);
    let plan = root_null_aware_left_anti_join_plan(&left, parquet_scan(&right));

    assert_null_aware_anti_join_native_matches_datafusion(plan, vec![(Some(4), 40)]);

    fs::remove_dir_all(dir).unwrap();
}

fn native_optimizer_rule_executes_null_aware_left_anti_join_keeps_null_left_key_when_right_is_empty_at_runtime() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-null-aware-anti-join-empty-right");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_null_aware_anti_join_left_parquet_file(&left);
    write_null_aware_anti_join_right_parquet_file(&right, vec![Some(7)]);
    let plan = root_null_aware_left_anti_join_plan(&left, filter_scan_to_empty_at_runtime(parquet_scan(&right)));

    assert_null_aware_anti_join_native_matches_datafusion(
        plan,
        vec![(None, 30), (Some(1), 10), (Some(2), 20), (Some(4), 40)],
    );

    fs::remove_dir_all(dir).unwrap();
}

/// The null-aware hash joins of a plan, each with its key count and whether it
/// evaluates a filter.
fn null_aware_joins(plan: &Arc<dyn ExecutionPlan>) -> Vec<(JoinType, usize, bool)> {
    let mut joins = plan
        .downcast_ref::<HashJoinExec>()
        .filter(|join| join.null_aware)
        .map(|join| (*join.join_type(), join.on().len(), join.filter().is_some()))
        .into_iter()
        .collect::<Vec<_>>();
    for child in plan.children() {
        joins.extend(null_aware_joins(child));
    }
    joins
}

fn sorted_row_ids(plan: Arc<dyn ExecutionPlan>) -> Vec<i32> {
    let batches = block_on(collect(plan, Arc::new(TaskContext::default()))).unwrap();
    let mut rows = batches.iter().flat_map(|batch| int32_array(batch, 0).values().to_vec()).collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

/// DataFusion plans a multi-column or correlated `NOT IN` as a null-aware anti
/// join over every tuple element, with a non-equality correlation as a filter.
/// A NULL element makes a comparison UNKNOWN only when no other element is a
/// definite mismatch, so the join decides each row on its own. Native
/// null-aware execution implements the form with one key and no filter, so
/// under `NativePreferred` these joins stay on DataFusion with its
/// three-valued rows.
fn native_optimizer_rule_leaves_unsupported_not_in_shapes_on_datafusion() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-unsupported-not-in");
    let outer = dir.join("outer.parquet");
    let inner = dir.join("inner.parquet");
    let outer_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("row_id", DataType::Int32, false),
    ]));
    write_batch(
        &outer,
        Arc::clone(&outer_schema),
        RecordBatch::try_new(
            outer_schema,
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(1), Some(2), None, Some(3), Some(4)])),
                Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(5), Some(9), Some(3), Some(4)])),
                Arc::new(Int32Array::from((0..6).collect::<Vec<_>>())),
            ],
        )
        .unwrap(),
    );
    let inner_schema =
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true), Field::new("y", DataType::Int32, true)]));
    write_batch(
        &inner,
        Arc::clone(&inner_schema),
        RecordBatch::try_new(
            inner_schema,
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(1), None])),
                Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])),
            ],
        )
        .unwrap(),
    );

    // `(a, b)` and the correlated equality: row 2 mismatches every inner tuple on a non-NULL element, and row 5
    // shares no value with any of them. The equality leaves an empty subquery where no `y` equals `b`, which keeps
    // rows 1 to 3 as well. `y < b` is never true for row 0, whose subquery is then empty, and leaves only `x = 1` for
    // row 4, whose `a` is 3.
    for (name, condition, key_count, has_filter, expected) in [
        ("multi-column", "(a, b) NOT IN (SELECT x, y FROM inner_rows)", 2, false, vec![2, 5]),
        ("correlated-equality", "a NOT IN (SELECT x FROM inner_rows WHERE y = b)", 2, false, vec![1, 2, 3, 5]),
        ("correlated-inequality", "a NOT IN (SELECT x FROM inner_rows WHERE y < b)", 1, true, vec![0, 4]),
    ] {
        let sql = format!("SELECT row_id FROM outer_rows WHERE {condition}");
        let plan =
            single_partition_sql_plan_with_parquet_tables(&[("outer_rows", &outer), ("inner_rows", &inner)], &sql);
        let shape = |plan: &Arc<dyn ExecutionPlan>| {
            null_aware_joins(plan).into_iter().map(|(_, keys, filter)| (keys, filter)).collect::<Vec<_>>()
        };
        assert_eq!(shape(&plan), [(key_count, has_filter)], "{name}: {}", displayable(plan.as_ref()).indent(false));

        let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());
        let (optimized, _diagnostics) =
            rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).expect(name);
        assert_eq!(shape(&optimized), [(key_count, has_filter)], "{name}");

        let cpu = sorted_row_ids(plan);
        assert_eq!(cpu, expected, "{name}");
        assert_eq!(sorted_row_ids(optimized), cpu, "{name}");
    }

    fs::remove_dir_all(dir).unwrap();
}

/// DataFusion builds the smaller input of a single-key `NOT IN`. When that is
/// the subquery, the plan holds a null-aware `RightAnti` join.
fn native_optimizer_rule_executes_not_in_that_builds_the_subquery() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-not-in-subquery-build");
    let outer = dir.join("outer.parquet");
    let inner = dir.join("inner.parquet");
    let outer_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("row_id", DataType::Int32, false),
    ]));
    write_batch(
        &outer,
        Arc::clone(&outer_schema),
        RecordBatch::try_new(
            outer_schema,
            vec![
                Arc::new(Int32Array::from_iter((0..1_000).map(|row| (row % 97 != 0).then_some(row % 10)))),
                Arc::new(Int32Array::from_iter_values(0..1_000)),
            ],
        )
        .unwrap(),
    );
    let inner_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
    let sql = "SELECT row_id FROM outer_rows WHERE a NOT IN (SELECT x FROM inner_rows)";
    let unmatched = (0..1_000).filter(|row| row % 97 != 0 && row % 10 >= 2).collect::<Vec<_>>();
    for (name, values, expected) in
        [("without-null", vec![Some(0), Some(1)], unmatched), ("with-null", vec![Some(0), Some(1), None], Vec::new())]
    {
        write_batch(
            &inner,
            Arc::clone(&inner_schema),
            RecordBatch::try_new(Arc::clone(&inner_schema), vec![Arc::new(Int32Array::from(values))]).unwrap(),
        );
        let plan =
            single_partition_sql_plan_with_parquet_tables(&[("outer_rows", &outer), ("inner_rows", &inner)], sql);
        assert_eq!(null_aware_joins(&plan), [(JoinType::RightAnti, 1, false)], "{name}");

        let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());
        let (optimized, _diagnostics) =
            rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).expect(name);
        assert!(null_aware_joins(&optimized).is_empty(), "{name}: the join must run natively");

        let cpu = sorted_row_ids(plan);
        assert_eq!(cpu, expected, "{name}");
        assert_eq!(sorted_row_ids(optimized), cpu, "{name}");
    }

    fs::remove_dir_all(dir).unwrap();
}

fn native_optimizer_rule_rewrites_and_executes_bounded_root_hash_join() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-bounded-root-join");
    let left = dir.join("left.parquet");
    let right = dir.join("right.parquet");
    write_join_left_parquet_file(&left);
    write_join_right_parquet_file(&right);
    let plan = root_hash_join_plan(&left, &right);
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());

    let (optimized, diagnostics) = rule.optimize_with_diagnostics(plan, &ConfigOptions::default()).unwrap();

    assert!(below_native_admission(&optimized).downcast_ref::<AlgeonNativeExec>().is_some());
    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    let report = &diagnostics.report;
    assert_eq!(report.selected_count(), 1);
    assert_eq!(report.not_selected_count(), 0);
    assert!(matches!(report.outcomes()[0], CandidateOutcome::Selected { .. }));

    let batches = block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 3);
    assert_eq!(batches[0].num_columns(), 3);
    let mut rows = (0..batches[0].num_rows())
        .map(|row| {
            (
                int32_array(&batches[0], 0).value(row),
                int64_array(&batches[0], 1).value(row),
                int64_array(&batches[0], 2).value(row),
            )
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    assert_eq!(rows, vec![(1, 100, 1), (1, 300, 1), (2, 200, 2)]);

    fs::remove_dir_all(dir).unwrap();
}

/// `dim ⋈ mid ⋈ fact` where DataFusion keeps the join-fed side as its own
/// build side while native lowering defaults to building the parquet leaf.
/// Only DataFusion's advisory output estimate can tell the optimizer that the
/// join-fed side is the smaller build; the leaf side keeps its conservative
/// footer estimate.
fn native_optimizer_rule_builds_join_fed_side_from_advisory_statistics_and_matches_cpu_results() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-advisory-build-side");
    write_advisory_build_side_fixture(&dir, false);

    let (candidate, native_rows, cpu_rows) = run_advisory_build_side_query(&dir, true);

    assert_eq!(candidate.before_build_side, JoinSide::Right);
    assert_eq!(candidate.after_build_side, Some(JoinSide::Left));
    assert!(candidate.applied);
    assert_eq!(candidate.selection_basis, Some(JoinBuildSideSelectionBasis::AdvisoryRows));
    assert_eq!(candidate.left_estimated_rows, None);
    assert_eq!(candidate.right_estimated_rows, Some(2_000));
    let advised_rows = candidate.left_advisory_rows.expect("DataFusion should estimate the join-fed side");
    assert!(advised_rows < 2_000, "advisory rows {advised_rows} should undercut the leaf estimate");
    assert_eq!(native_rows, cpu_rows);
    assert_eq!(native_rows.len(), 100);

    // Without frontend statistics there is no advisory signal: the pass keeps
    // the lowering default, the plan stays selected, and results still match.
    let (candidate, native_rows, cpu_rows) = run_advisory_build_side_query(&dir, false);

    assert_eq!(candidate.before_build_side, JoinSide::Right);
    assert_eq!(candidate.after_build_side, None);
    assert!(!candidate.applied);
    assert_eq!(candidate.selection_basis, None);
    assert_eq!(candidate.left_advisory_rows, None);
    assert_eq!(candidate.rejected_reason, Some(JoinBuildSideSelectionRejectedReason::NoBetterBuildSide));
    assert_eq!(native_rows, cpu_rows);
    assert_eq!(native_rows.len(), 100);

    fs::remove_dir_all(dir).unwrap();
}

/// Same shape with skewed keys: DataFusion's estimate for `dim ⋈ mid` is far
/// below its true size, so the advisory-selected build side is the
/// larger input. The orientation is only a strategy choice; results must
/// still match.
fn native_optimizer_rule_keeps_results_correct_when_advisory_build_side_is_misestimated() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-advisory-build-side-misestimate");
    write_advisory_build_side_fixture(&dir, true);

    let (candidate, native_rows, cpu_rows) = run_advisory_build_side_query(&dir, true);

    assert_eq!(candidate.after_build_side, Some(JoinSide::Left));
    assert_eq!(candidate.selection_basis, Some(JoinBuildSideSelectionBasis::AdvisoryRows));
    let advised_rows = candidate.left_advisory_rows.expect("DataFusion should estimate the join-fed side");
    // dim keeps 50 copies of key 1 and mid keys are all 1, so the true join
    // output is 5,000 rows while the range-based NDV estimate stays near 200.
    assert!(advised_rows < 2_000, "advisory rows {advised_rows} should undercut the leaf estimate");
    assert_eq!(native_rows, cpu_rows);
    assert_eq!(native_rows.len(), 100);
    let total: i64 = native_rows.iter().map(|(_, total)| *total).sum();
    let fact_total: i64 = (0..2_000_i64).sum();
    assert_eq!(total, fact_total * 50);

    fs::remove_dir_all(dir).unwrap();
}

/// One key holds nine tenths of `edges`, so Parquet encodes its four million
/// rows in fewer bytes than the unique `vertices` rows. A hash table over them
/// does not fit the 128 MiB query grant; one over `vertices` does.
fn native_optimizer_rule_builds_unique_side_when_repeated_keys_encode_smaller_and_matches_cpu_results() {
    let dir = unique_temp_dir("algeon-datafusion-native-exec-repeated-key-build-side");
    let vertices = dir.join("vertices.parquet");
    let edges = dir.join("edges.parquet");
    let vertex_rows = 500_000_i64;
    let vertex_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("asset_id", DataType::Int64, false),
    ]));
    write_batch(
        &vertices,
        Arc::clone(&vertex_schema),
        RecordBatch::try_new(
            vertex_schema,
            vec![
                Arc::new(Int64Array::from_iter((0..vertex_rows).map(|id| (id != 5).then_some(id)))),
                Arc::new(Int64Array::from_iter_values((0..vertex_rows).map(|id| id * 7 + 1))),
            ],
        )
        .unwrap(),
    );
    let edge_schema = Arc::new(Schema::new(vec![Field::new("subject_id", DataType::Int64, true)]));
    let subjects = Int64Array::from_iter((0..4_000_000_i64).map(|row| {
        let subject = if row % 10 < 9 { 0 } else { 1 + row / 10 % 63 };
        (row % 97 != 0).then_some(subject)
    }));
    write_batch(&edges, Arc::clone(&edge_schema), RecordBatch::try_new(edge_schema, vec![Arc::new(subjects)]).unwrap());

    let plan = single_partition_sql_plan_with_parquet_tables(
        &[("vertices", &vertices), ("edges", &edges)],
        "SELECT COUNT(DISTINCT v.asset_id) AS subjects, COUNT(*) AS pairs
         FROM vertices v JOIN edges e ON v.id = e.subject_id",
    );
    let rule = AlgeonNativePhysicalOptimizerRule::new(native_optimizer_config());
    let (optimized, diagnostics) =
        rule.optimize_with_diagnostics(Arc::clone(&plan), &ConfigOptions::default()).unwrap();
    let diagnostics = diagnostics.expect("native optimizer should record a planning report");
    assert_eq!(diagnostics.report.selected_count(), 1, "outcomes={:?}", diagnostics.report.outcomes());
    let selection = &diagnostics.native_optimizer.join_build_side_selection;
    let [candidate] = selection.candidates.as_slice() else {
        panic!("the inner join should be the only candidate: {selection:?}");
    };
    let (unique, repeated) = if candidate.left_estimated_rows == Some(vertex_rows as u64) {
        (
            (JoinSide::Left, candidate.left_estimated_bytes),
            (candidate.right_estimated_rows, candidate.right_estimated_bytes),
        )
    } else {
        (
            (JoinSide::Right, candidate.right_estimated_bytes),
            (candidate.left_estimated_rows, candidate.left_estimated_bytes),
        )
    };
    assert_eq!(repeated.0, Some(4_000_000));
    assert!(repeated.1 < unique.1, "the repeated keys must encode smaller: {candidate:?}");
    assert_eq!(candidate.selection_basis, Some(JoinBuildSideSelectionBasis::ConservativeBytes));
    assert_eq!(candidate.after_build_side.unwrap_or(candidate.before_build_side), unique.0);

    let counts = |plan| {
        let batches = block_on(collect(plan, Arc::new(TaskContext::default()))).unwrap();
        (int64_array(&batches[0], 0).value(0), int64_array(&batches[0], 1).value(0))
    };
    assert_eq!(counts(optimized), counts(plan));

    fs::remove_dir_all(dir).unwrap();
}

const ADVISORY_BUILD_SIDE_SQL: &str = "
SELECT m.m_id, SUM(f.f_val) AS total
FROM dim d
JOIN mid m ON d.d_key = m.m_dkey
JOIN fact f ON m.m_id = f.f_mid
GROUP BY m.m_id
ORDER BY m.m_id
LIMIT 1000
";

fn write_advisory_build_side_fixture(dir: &std::path::Path, skewed_dim_keys: bool) {
    let dim_keys = if skewed_dim_keys {
        std::iter::repeat_n(1, 50).chain(2..=51).collect::<Vec<i32>>()
    } else {
        (1..=100).collect::<Vec<i32>>()
    };
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("d_key", DataType::Int32, false),
        Field::new("d_pad", DataType::Int64, false),
    ]));
    let dim = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int32Array::from(dim_keys.clone())),
            Arc::new(Int64Array::from(dim_keys.iter().map(|key| i64::from(*key) * 10).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    write_batch(&dir.join("dim.parquet"), dim_schema, dim);

    let mid_schema = Arc::new(Schema::new(vec![
        Field::new("m_id", DataType::Int32, false),
        Field::new("m_dkey", DataType::Int32, false),
    ]));
    let mid = RecordBatch::try_new(
        Arc::clone(&mid_schema),
        vec![Arc::new(Int32Array::from((1..=100).collect::<Vec<i32>>())), Arc::new(Int32Array::from(vec![1; 100]))],
    )
    .unwrap();
    write_batch(&dir.join("mid.parquet"), mid_schema, mid);

    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("f_mid", DataType::Int32, false),
        Field::new("f_val", DataType::Int64, false),
    ]));
    let fact = RecordBatch::try_new(
        Arc::clone(&fact_schema),
        vec![
            Arc::new(Int32Array::from((0..2_000).map(|row| row % 100 + 1).collect::<Vec<i32>>())),
            Arc::new(Int64Array::from((0..2_000_i64).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    write_batch(&dir.join("fact.parquet"), fact_schema, fact);
}

/// Outer-join build-side candidate plus the native and CPU `(m_id, total)` rows.
type AdvisoryBuildSideRun = (JoinBuildSideSelectionCandidateDiagnostics, Vec<(i32, i64)>, Vec<(i32, i64)>);

fn run_advisory_build_side_query(dir: &std::path::Path, collect_statistics: bool) -> AdvisoryBuildSideRun {
    let mut config = tpch_report_session_config();
    config.options_mut().execution.collect_statistics = collect_statistics;
    let ctx = SessionContext::new_with_config(config);
    for table in ["dim", "mid", "fact"] {
        let path = dir.join(format!("{table}.parquet"));
        block_on(ctx.register_parquet(table, path.to_str().unwrap(), ParquetReadOptions::default())).unwrap();
    }
    let plan = |sql: &str| {
        let df = block_on(ctx.sql(sql)).unwrap();
        block_on(df.create_physical_plan()).unwrap()
    };
    let cpu = block_on(collect(plan(ADVISORY_BUILD_SIDE_SQL), Arc::new(TaskContext::default()))).unwrap();

    // The fixture is tiny, so lower the small-build thresholds below the
    // leaf's footer estimate; otherwise the pass stops at "current side is
    // small" before any advisory evidence is consulted.
    let config = native_optimizer_config();
    let optimizer_options = NativeOptimizerOptions {
        join_build_side_selection: JoinBuildSideSelectionOptions {
            small_build_side_bytes: 1024,
            small_build_side_rows: 100,
            ..config.native_optimizer_options().join_build_side_selection.clone()
        },
        ..config.native_optimizer_options().clone()
    };
    let rule = AlgeonNativePhysicalOptimizerRule::new(config.with_native_optimizer_options(optimizer_options));
    let (optimized, diagnostics) =
        rule.optimize_with_diagnostics(plan(ADVISORY_BUILD_SIDE_SQL), &ConfigOptions::default()).unwrap();
    let diagnostics = diagnostics.expect("native optimizer should retain planning diagnostics");
    let report = &diagnostics.report;
    assert_eq!(report.selected_count(), 1, "outcomes={:?}", report.outcomes());
    let candidate = diagnostics
        .native_optimizer
        .join_build_side_selection
        .candidates
        .iter()
        .find(|candidate| candidate.left_estimated_rows.is_none() && candidate.right_estimated_rows.is_some())
        .cloned()
        .expect("the join-fed outer join should be a build-side candidate");
    let native = block_on(collect(optimized, Arc::new(TaskContext::default()))).unwrap();

    (candidate, grouped_total_rows(&native), grouped_total_rows(&cpu))
}

fn grouped_total_rows(batches: &[RecordBatch]) -> Vec<(i32, i64)> {
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(|row| (int32_array(batch, 0).value(row), int64_array(batch, 1).value(row)))
        })
        .collect()
}
