from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "tpch_bench_review.py"

BASE_COLUMNS = [
    "query_id", "planning_outcome", "reason_code", "unsupported_category",
    "post_native_execution_path", "rejected_before_execution",
    "cpu_runtime_started", "native_runtime_started", "runtime_outcome",
    "cpu_failure_code", "runtime_failure_code", "runtime_failure_kind",
    "runtime_failure_operation", "runtime_failure_facts", "parity_status",
    "cpu_wall_ms", "native_wall_ms", "cpu_planning_ms", "native_planning_ms",
    "cpu_execution_ms", "native_execution_ms", "cpu_wall_ms_samples", "native_wall_ms_samples",
    "speedup_vs_cpu", "resident_dataframe_peak_bytes", "allocator_high_water_bytes",
    "max_task_observed_peak_bytes", "max_task_retained_bytes",
    "runtime_operator_class", "retry_count", "retry_resource_exhausted_count",
    "host_spilled_bytes", "source_read_time_ms", "operator_time_ms", "final_merge_time_ms",
    "final_sort_time_ms", "materialization_time_ms",
]

DEFAULTS = {
    "reason_code": "none", "unsupported_category": "none",
    "rejected_before_execution": "false", "cpu_runtime_started": "true",
    "native_runtime_started": "true", "cpu_failure_code": "none",
    "runtime_failure_code": "none", "runtime_failure_kind": "none",
    "runtime_failure_operation": "none", "runtime_failure_facts": "none",
    "resident_dataframe_peak_bytes": "none", "allocator_high_water_bytes": "none",
    "max_task_observed_peak_bytes": "none", "max_task_retained_bytes": "none",
    "runtime_operator_class": "source", "retry_count": "0",
    "retry_resource_exhausted_count": "0", "host_spilled_bytes": "0",
    "source_read_time_ms": "none",
    "operator_time_ms": "none", "final_merge_time_ms": "none",
    "final_sort_time_ms": "none", "materialization_time_ms": "none",
    "planning_outcome": "selected", "post_native_execution_path": "native",
    "runtime_outcome": "succeeded", "parity_status": "matched",
    "cpu_wall_ms": "not_run", "native_wall_ms": "not_run", "speedup_vs_cpu": "not_run",
    "cpu_planning_ms": "not_run", "native_planning_ms": "not_run",
    "cpu_execution_ms": "not_run", "native_execution_ms": "not_run",
    "cpu_wall_ms_samples": "not_run", "native_wall_ms_samples": "not_run",
}


def load_module():
    spec = importlib.util.spec_from_file_location("tpch_bench_review", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_row(**overrides):
    row = dict(DEFAULTS)
    row.update(overrides)
    return row


def write_tsv(path, rows, boundary="sql_planning_and_collect", columns=BASE_COLUMNS):
    lines = [f"# tpch_benchmark_wall_time_boundary={boundary}"] if boundary else []
    lines.append("\t".join(columns))
    for row in rows:
        lines.append("\t".join(row.get(c, "") for c in columns))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tool(tsv, *extra_args):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tsv), *extra_args],
        text=True,
        capture_output=True,
        check=False,
    )
    return result


class TpchBenchReviewTest(unittest.TestCase):
    def test_reads_final_dispositions_from_frozen_tsv_column(self) -> None:
        module = load_module()
        self.assertEqual(module.FINAL_DISPOSITION_TSV_COLUMN, "post_native_execution_path")

        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "tpch.tsv"
            write_tsv(tsv, [
                make_row(query_id="q01", post_native_execution_path="native",
                         parity_status="matched", cpu_wall_ms="20", native_wall_ms="5",
                         speedup_vs_cpu="4"),
                make_row(query_id="q02", post_native_execution_path="datafusion",
                         parity_status="not_run", cpu_wall_ms="20", native_wall_ms="not_run",
                         speedup_vs_cpu="not_run", runtime_operator_class="not_run",
                         native_runtime_started="false", runtime_outcome="not_started"),
            ])

            result = run_tool(tsv, "--pretty", "never", "--width", "250")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("disposition", result.stdout)
        self.assertIn("q01", result.stdout)
        self.assertIn("native", result.stdout)
        self.assertIn("q02", result.stdout)
        self.assertIn("datafusion", result.stdout)
        self.assertIn("disposition=datafusion", result.stdout)

    def test_first_iteration_and_median_of_rest_come_from_sample_columns(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", cpu_wall_ms="30", native_wall_ms="10", speedup_vs_cpu="3",
                     cpu_wall_ms_samples="60.000,20.000,40.000,30.000",
                     native_wall_ms_samples="25.000,5.000,7.000"),
            make_row(query_id="q02", cpu_wall_ms="20", native_wall_ms="5", speedup_vs_cpu="4",
                     cpu_wall_ms_samples="20.000", native_wall_ms_samples="5.000"),
            make_row(query_id="q03", cpu_wall_ms="20", native_wall_ms="not_run",
                     speedup_vs_cpu="not_run"),
        ]
        records, _ = module.summarize({}, rows, 2.0)
        self.assertEqual((records[0]["cpu_first"], records[0]["cpu_rest"]), (60.0, 30.0))
        self.assertEqual((records[0]["gpu_first"], records[0]["gpu_rest"]), (25.0, 6.0))
        self.assertEqual((records[1]["cpu_first"], records[1]["cpu_rest"]), (20.0, None))
        self.assertEqual((records[2]["gpu_first"], records[2]["gpu_rest"]), (None, None))

        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "tpch.tsv"
            write_tsv(tsv, rows)
            result = run_tool(tsv, "--pretty", "never", "--width", "300")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("gpu_med2+", result.stdout)
        q01 = next(line for line in result.stdout.splitlines() if line.startswith("q01"))
        self.assertEqual(q01.split()[5:9], ["60.0", "30.0", "25.0", "6.0"])

    def test_unknown_memory_is_reported_unknown_not_zero(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", allocator_high_water_bytes="none",
                     max_task_observed_peak_bytes="6193336787",
                     parity_status="matched", cpu_wall_ms="20", native_wall_ms="5",
                     speedup_vs_cpu="4"),
        ]
        meta = {}
        records, summary = module.summarize(meta, rows, 2.0)
        self.assertIsNone(records[0]["alloc_hw"])
        self.assertEqual(records[0]["task_peak"], 6193336787.0)

        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "tpch.tsv"
            write_tsv(tsv, rows)
            result = run_tool(tsv, "--pretty", "never", "--width", "250")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("alloc_hw=n/a", result.stdout)
        self.assertNotIn("peak_rsv", result.stdout)
        self.assertNotIn("0.00GiB", result.stdout)

    def test_totals_use_only_paired_matched_queries(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", parity_status="matched",
                     cpu_wall_ms="20", native_wall_ms="5", speedup_vs_cpu="4"),
            make_row(query_id="q02", parity_status="native_failed",
                     runtime_outcome="failed", cpu_wall_ms="100", native_wall_ms="not_run",
                     speedup_vs_cpu="not_run", runtime_failure_code="query_memory_limit_exceeded",
                     runtime_operator_class="not_run"),
            make_row(query_id="q03", parity_status="mismatched",
                     cpu_wall_ms="10", native_wall_ms="10", speedup_vs_cpu="1"),
        ]
        records, summary = module.summarize({}, rows, 2.0)
        self.assertEqual(summary["cpu"], 20)
        self.assertEqual(summary["gpu"], 5)
        self.assertEqual(summary["overall"], 4.0)
        self.assertEqual(summary["paired"], 1)
        self.assertEqual(summary["total"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "tpch.tsv"
            write_tsv(tsv, rows)
            result = run_tool(tsv, "--pretty", "never", "--width", "250")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("paired matched 1/3", result.stdout)
        self.assertIn("full-suite speedup: n/a", result.stdout)

    def test_failure_classes_are_counted_separately(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q15", planning_outcome="none",
                     rejected_before_execution="true", reason_code="physical_planning_failed",
                     unsupported_category="planning", cpu_runtime_started="false",
                     native_runtime_started="false", runtime_outcome="not_started",
                     runtime_failure_code="final_plan_requirement_unsatisfied",
                     runtime_failure_facts="capability_reason=native_ordered_output_unsupported",
                     post_native_execution_path="none", parity_status="not_run",
                     runtime_operator_class="not_run"),
            make_row(query_id="q04", runtime_outcome="failed", parity_status="native_failed",
                     runtime_failure_code="rapids_dependency_failure",
                     runtime_failure_facts=(
                         "cudf_code=IoFailure;cudf_message=Unable to open file. Linux "
                         "system/library function call error at: /some/very/long/path/"
                         "file_utils.cpp:160: Too many open files"
                     ),
                     cpu_wall_ms="500", native_wall_ms="not_run", speedup_vs_cpu="not_run",
                     runtime_operator_class="not_run"),
            make_row(query_id="q05", runtime_outcome="failed", parity_status="native_failed",
                     runtime_failure_code="query_memory_limit_exceeded",
                     runtime_failure_facts="failure_source=RESERVATION_LIMIT;budget_boundary=source_adjacent_aggregate_hash_partition",
                     cpu_wall_ms="700", native_wall_ms="not_run", speedup_vs_cpu="not_run",
                     runtime_operator_class="not_run"),
            make_row(query_id="q06", runtime_outcome="failed", parity_status="native_failed",
                     runtime_failure_code="device_out_of_memory",
                     cpu_wall_ms="300", native_wall_ms="not_run", speedup_vs_cpu="not_run",
                     runtime_operator_class="not_run"),
            make_row(query_id="q07", parity_status="cpu_failed", cpu_failure_code="datafusion_panic",
                     cpu_wall_ms="not_run", native_wall_ms="not_run", speedup_vs_cpu="not_run",
                     runtime_operator_class="not_run"),
            make_row(query_id="q08", parity_status="matched", cpu_wall_ms="100",
                     native_wall_ms="200", speedup_vs_cpu="0.5"),
        ]
        records, summary = module.summarize({}, rows, 2.0)
        by_q = {rec["q"]: rec for rec in records}

        self.assertEqual(by_q["q15"]["cls"], "planning_rejected")
        self.assertEqual(by_q["q04"]["cls"], "runtime_failed:rapids_dependency_failure")
        self.assertEqual(by_q["q05"]["cls"], "runtime_failed:query_memory_limit_exceeded")
        self.assertEqual(by_q["q06"]["cls"], "runtime_failed:device_out_of_memory")
        self.assertEqual(by_q["q07"]["cls"], "cpu_failed")
        self.assertEqual(by_q["q08"]["cls"], "matched")

        for q in ["q15", "q04", "q05", "q06", "q07"]:
            self.assertTrue(by_q[q]["flags"].startswith("FAIL:"), by_q[q]["flags"])
            self.assertNotIn("SLOW", by_q[q]["flags"])
            self.assertNotIn("PAR", by_q[q]["flags"])
        self.assertIn("SLOW", by_q["q08"]["flags"])

        self.assertIn("Too many open files", by_q["q04"]["detail"])
        self.assertIn("RESERVATION_LIMIT", by_q["q05"]["detail"])

        coverage_text = "\n".join(summary["coverage"])
        self.assertIn("planning_rejected: 1", coverage_text)
        self.assertIn("runtime_failed:rapids_dependency_failure: 1", coverage_text)
        self.assertIn("runtime_failed:query_memory_limit_exceeded: 1", coverage_text)
        self.assertIn("runtime_failed:device_out_of_memory: 1", coverage_text)
        self.assertIn("cpu_failed: 1", coverage_text)
        self.assertIn("parity_matched: 1", coverage_text)

    def test_failed_rows_show_runtime_started_not_operator_class(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", runtime_outcome="failed", parity_status="native_failed",
                     native_runtime_started="true", runtime_failure_code="query_memory_limit_exceeded",
                     runtime_operator_class="not_run",
                     cpu_wall_ms="500", native_wall_ms="not_run", speedup_vs_cpu="not_run"),
        ]
        records, summary = module.summarize({}, rows, 2.0)
        self.assertEqual(records[0]["rt"], "started")

    def test_flagged_detail_splits_gpu_planning_and_execution(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", parity_status="mismatched", cpu_wall_ms="20", native_wall_ms="5",
                     speedup_vs_cpu="4", native_planning_ms="1.5", native_execution_ms="3.5"),
        ]
        records, _ = module.summarize({}, rows, 2.0)
        self.assertEqual((records[0]["plan"], records[0]["exec"]), (1.5, 3.5))
        self.assertIn("plan=1.5ms exec=3.5ms", module.flagged_detail_text(records[0]))

    def test_flagged_detail_reports_host_spilled_bytes(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", parity_status="mismatched", cpu_wall_ms="20", native_wall_ms="5",
                     speedup_vs_cpu="4", host_spilled_bytes=str(3 * 1024 ** 3)),
        ]
        records, _ = module.summarize({}, rows, 2.0)
        self.assertIn("host_spilled=3.00GiB", module.flagged_detail_text(records[0]))

    def test_reference_mismatch_is_its_own_flagged_class(self) -> None:
        module = load_module()
        rows = [
            make_row(query_id="q01", parity_status="reference_mismatched", cpu_wall_ms="20",
                     native_wall_ms="5", speedup_vs_cpu="4"),
            make_row(query_id="q02", parity_status="matched", cpu_wall_ms="20",
                     native_wall_ms="5", speedup_vs_cpu="4"),
        ]
        records, summary = module.summarize({}, rows, 2.0)
        by_q = {rec["q"]: rec for rec in records}
        self.assertEqual(by_q["q01"]["cls"], "reference_mismatched")
        self.assertEqual(by_q["q01"]["flags"], "REF")
        self.assertFalse(by_q["q01"]["paired"])
        self.assertIn("reference_mismatched: 1  q01", summary["coverage"])
        self.assertEqual([rec["q"] for rec in summary["flagged"]], ["q01"])

    def test_iceberg_header_names_catalog_snapshots_and_reference(self) -> None:
        module = load_module()
        meta = {
            "tpch_dataset_scale_factor": "sf1",
            "tpch_dataset_provenance": "iceberg_catalog",
            "tpch_dataset_root": "rest.tpch_sf1",
            "tpch_dataset_table_snapshot_ids": "customer=1,lineitem=2",
            "tpch_benchmark_reference_parquet_root": "/data/tpch/sf1",
        }
        lines = module.header_lines(meta)
        self.assertIn("source=iceberg_catalog:rest.tpch_sf1 snapshots=customer=1,lineitem=2", lines[0])
        self.assertNotIn("fingerprint=", lines[0])
        self.assertEqual(lines[2], "reference: parity also compares each output with DataFusion CPU over /data/tpch/sf1")

    def test_tsv_without_planning_boundary_or_split_columns_is_rejected(self) -> None:
        rows = [make_row(query_id="q01", cpu_wall_ms="20", native_wall_ms="5", speedup_vs_cpu="4")]
        old_columns = [c for c in BASE_COLUMNS if c not in
                       ("cpu_planning_ms", "native_planning_ms", "cpu_execution_ms", "native_execution_ms")]
        with tempfile.TemporaryDirectory() as tmp:
            no_boundary = Path(tmp) / "no_boundary.tsv"
            write_tsv(no_boundary, rows, boundary=None)
            no_columns = Path(tmp) / "no_columns.tsv"
            write_tsv(no_columns, rows, columns=old_columns)
            for tsv in (no_boundary, no_columns):
                result = run_tool(tsv, "--pretty", "never")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("tpch_benchmark_wall_time_boundary=sql_planning_and_collect", result.stderr)


if __name__ == "__main__":
    unittest.main()
