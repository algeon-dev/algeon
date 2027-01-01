import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path


DEV = Path(__file__).parents[1]
sys.path.insert(0, str(DEV))
SPEC = importlib.util.spec_from_file_location("relational_benchmarks_driver", DEV / "relational_benchmarks_driver.py")
DRIVER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DRIVER)
GENERATOR_PATH = DEV.parents[1] / "website/scripts/generate_tpch_benchmark_ts.py"
GENERATOR_SPEC = importlib.util.spec_from_file_location("generate_tpch_benchmark_ts", GENERATOR_PATH)
GENERATOR = importlib.util.module_from_spec(GENERATOR_SPEC)
assert GENERATOR_SPEC.loader is not None
GENERATOR_SPEC.loader.exec_module(GENERATOR)

TPCHGEN_MANIFEST = {
    "layout": "single_file_per_table_unsorted",
    "writer": "tpchgen-rs",
    "row_group_bytes": 134217728,
    "scale_factor": 100,
}


def tpch_tsv(query, *, parity="matched", samples=5, fingerprint="output-fnv1a64:1", rows=10,
             provenance="external_parquet_root"):
    preamble = {
        "tpch_dataset_provenance": provenance,
        "tpch_benchmark_warmups": 1,
        "tpch_benchmark_iterations": 5,
        "tpch_benchmark_wall_time_fields": "per_measured_iteration_median",
        "tpch_benchmark_wall_time_boundary": "sql_planning_and_collect",
    }
    header = ["query_id", "planning_outcome", "runtime_outcome", "parity_status", "cpu_wall_ms_samples",
              "native_wall_ms_samples", "native_output_fingerprint", "cpu_output_rows", "native_output_rows"]
    series = ",".join(["1.000"] * samples)
    row = [query, "selected", "succeeded", parity, series, series, fingerprint, str(rows), str(rows)]
    lines = [f"# {key}={value}" for key, value in preamble.items()] + ["\t".join(header), "\t".join(row)]
    return "\n".join(lines) + "\n"


def memory_tsv(query, *, limit_gib=8, failure="none", fingerprint="output-fnv1a64:1"):
    header = ["query_id", "planning_outcome", "runtime_outcome", "runtime_failure_code", "native_wall_ms_samples",
              "native_output_fingerprint", "native_wall_ms", "allocator_high_water_bytes", *GENERATOR.NEW_COLUMNS]
    outcome = "succeeded" if failure == "none" else "failed"
    row = [query, "selected", outcome, failure, ",".join(["1.000"] * 5), fingerprint, "1.000", "1024",
           *["1.000"] * len(GENERATOR.NEW_COLUMNS)]
    limit = f"# tpch_benchmark_native_device_budget_bytes={limit_gib << 30}"
    return "\n".join([limit, "\t".join(header), "\t".join(row)]) + "\n"


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        DRIVER.OUT = Path(self.tmp.name)

    def write_dataset(self, dataset_id, *, manifest=TPCHGEN_MANIFEST, **overrides):
        directory = DRIVER.stage_dir("tpch", dataset_id)
        directory.mkdir(parents=True)
        for query in DRIVER.TPCH_QUERIES:
            (directory / f"{query}.tsv").write_text(tpch_tsv(query, **overrides.get(query, {})))
        (directory / "layout.json").write_text(json.dumps({"generation": manifest}))
        return directory

    def test_a_tpch_only_check_ignores_the_other_suites(self):
        DRIVER.stage_dir("build").mkdir(parents=True)
        (DRIVER.stage_dir("build") / "DONE").write_text("")
        for dataset_id, scale_factor in DRIVER.TPCH_DATASETS.items():
            directory = self.write_dataset(dataset_id, manifest={**TPCHGEN_MANIFEST, "scale_factor": scale_factor})
            (directory / "DONE").write_text("")
            memory = DRIVER.stage_dir("tpch-memory", dataset_id)
            memory.mkdir(parents=True)
            (memory / "DONE").write_text("")
        with mock.patch.object(DRIVER, "load_build", return_value={}), \
                mock.patch.object(DRIVER, "build_drift", return_value=[]), \
                mock.patch.object(DRIVER, "check_tpch_memory", return_value=[]):
            self.assertEqual(DRIVER.check_all(only="tpch"), [])
            with mock.patch.object(sys, "argv", ["driver", "--out-dir", self.tmp.name, "check", "--only", "tpch"]):
                DRIVER.main()
            self.assertEqual(DRIVER.check_all(), ["tpcds/sf100 has not finished", "tpcds-memory/sf100 has not finished",
                                                  "tpcds/sf1000 has not finished", "tpcds-memory/sf1000 has not finished",
                                                  "server-load has not finished"])

    def test_a_clean_dataset_passes(self):
        self.write_dataset("sf100")
        self.assertEqual(DRIVER.check_tpch_dataset("sf100"), [])

    def test_a_mismatched_row_blocks_publication(self):
        self.write_dataset("sf100", q09={"parity": "mismatched"})
        self.assertEqual(DRIVER.check_tpch_dataset("sf100"), ["q09: parity_status=mismatched, expected matched"])

    def test_a_memory_limit_run_may_only_fail_on_its_limit(self):
        reference = self.write_dataset("sf100") / "q09.tsv"
        path = Path(self.tmp.name) / "q09.tsv"
        cases = [
            ({}, []),
            ({"failure": "query_memory_limit_exceeded"}, []),
            ({"failure": "device_out_of_memory"}, ["8gib q09: failed with device_out_of_memory"]),
            ({"fingerprint": "output-fnv1a64:2"}, ["8gib q09: the output differs from the sf100 run"]),
            ({"limit_gib": 12}, [f"8gib q09: ran with the limit {12 << 30}"]),
        ]
        for tsv, reasons in cases:
            with self.subTest(tsv=tsv):
                path.write_text(memory_tsv("q09", **tsv))
                self.assertEqual(DRIVER.check_tpch_memory_query(path, "q09", 8, reference), reasons)
        # Every query succeeded under this limit in the `tpch` stage.
        path.write_text(memory_tsv("q09", limit_gib=64, failure="query_memory_limit_exceeded"))
        self.assertEqual(DRIVER.check_tpch_memory_query(path, "q09", 64, reference),
                         ["64gib q09: failed with query_memory_limit_exceeded"])

    def write_memory_limits(self, dataset_id):
        """Run the tpch-memory stage with a stand-in for the bench process."""
        def run_query(directory, _dataset_id, query, limit_gib, _extra_env):
            (directory / f"{query}.tsv").write_text(memory_tsv(query, limit_gib=limit_gib))
            return []

        (self.write_dataset(dataset_id) / "DONE").write_text("")
        residency = {"total_bytes": 10, "resident_fraction_by_bytes": 1.0, "min_file_fraction": 1.0}
        with mock.patch.object(DRIVER, "DATA", {f"tpch_{dataset_id}": Path(self.tmp.name)}), \
                mock.patch.object(DRIVER, "guard"), \
                mock.patch.object(DRIVER, "load_build", return_value={}), \
                mock.patch.object(DRIVER, "build_drift", return_value=[]), \
                mock.patch.object(DRIVER, "residency_summary", return_value=residency), \
                mock.patch.object(DRIVER, "run_tpch_query", side_effect=run_query):
            DRIVER.cmd_tpch_memory(dataset_id)
        return DRIVER.stage_dir("tpch-memory", dataset_id)

    def test_each_memory_limit_carries_its_page_cache_record_to_the_page(self):
        directory = self.write_memory_limits("sf500")
        self.assertEqual(DRIVER.check_tpch_memory("sf500"), [])
        limits = GENERATOR.load_memory_limits(DRIVER.OUT, "sf500", 64 << 30)
        self.assertEqual([limit["limitBytes"] >> 30 for limit in limits], [64, 48, 32, 24, 16])
        for limit in limits:
            self.assertEqual(limit["pageCache"],
                             {"totalBytes": 10, "residentFractionBefore": 1.0, "residentFractionAfter": 1.0})

        record = directory / "48gib/page-cache.json"
        record.unlink()
        self.assertEqual(DRIVER.check_tpch_memory("sf500"), [f"{record} is missing"])

    def test_the_largest_memory_limit_must_be_the_main_run_limit(self):
        shutil.rmtree(self.write_memory_limits("sf500") / "64gib")
        with self.assertRaisesRegex(SystemExit, "expected the main run's"):
            GENERATOR.load_memory_limits(DRIVER.OUT, "sf500", 64 << 30)

    def test_an_iceberg_run_blocks_publication(self):
        self.write_dataset("sf100", q05={"provenance": "iceberg_catalog"})
        self.assertEqual(
            DRIVER.check_tpch_dataset("sf100"),
            ["q05: tpch_dataset_provenance=iceberg_catalog, expected external_parquet_root"],
        )

    def test_a_sample_count_other_than_five_blocks_publication(self):
        self.write_dataset("sf100", q03={"samples": 4})
        self.assertEqual(
            DRIVER.check_tpch_dataset("sf100"),
            ["q03: cpu_wall_ms_samples holds 4 samples, expected 5", "q03: native_wall_ms_samples holds 4 samples, expected 5"],
        )

    def test_a_bench_binary_without_the_planning_boundary_blocks_publication(self):
        directory = self.write_dataset("sf100")
        text = (directory / "q01.tsv").read_text().replace("sql_planning_and_collect", "collect")
        (directory / "q01.tsv").write_text(text)
        reasons = DRIVER.check_tpch_dataset("sf100")
        self.assertEqual(len(reasons), 1)
        self.assertIn("predates the planning boundary", reasons[0])

    def test_a_manifest_other_than_tpchgen_output_blocks_publication(self):
        # A Spark rewrite of tpchgen's rows keeps the unsorted layout name but changes the writer.
        for field, value in (("layout", "single_file_per_table_sorted_row_groups"), ("writer", "spark"),
                             ("row_group_bytes", 8 * 1024 * 1024), ("scale_factor", 500)):
            with self.subTest(field=field):
                directory = self.write_dataset("sf100", manifest={**TPCHGEN_MANIFEST, field: value})
                reasons = DRIVER.check_tpch_dataset("sf100")
                self.assertEqual(len(reasons), 1)
                self.assertIn(f"manifest {field} {value}, expected {TPCHGEN_MANIFEST[field]}", reasons[0])
                shutil.rmtree(directory)


TPCDS_QUERIES = [f"q{i:02d}" for i in range(1, 100)]


def tpcds_tsv(limit_gib, **overrides):
    """A tpcds_gpu_cpu_bench TSV; `overrides` replace fields in every measured row of a query."""
    preamble = {"wall_time_boundary": "sql_planning_and_collect", "warmups": 1, "iterations": 5, "query_timeout_seconds": 600,
                "native_device_budget_bytes": limit_gib << 30, "native_max_source_chunk_bytes": 2**64 - 1,
                "native_source_chunk_planning_mode": "parquet_throughput"}
    columns = ["query_id", "iteration", "warmup", "outcome", "failure_code", "output_fingerprint"]
    lines = [f"# tpcds_benchmark_{key}={value}" for key, value in preamble.items()] + ["\t".join(columns)]
    for query in TPCDS_QUERIES:
        for iteration, warmup in [(0, "true"), *((i, "false") for i in range(5))]:
            row = {"query_id": query, "iteration": iteration, "warmup": warmup, "outcome": "succeeded", "failure_code": "",
                   "output_fingerprint": "output-fnv1a64:1", **overrides.get(query, {})}
            lines.append("\t".join(str(row[column]) for column in columns))
    return "\n".join(lines) + "\n"


def parity_tsv(queries, column="parity_status", **statuses):
    return f"query_id\t{column}\n" + "".join(f"{query}\t{statuses.get(query, 'matched')}\n" for query in queries)


class TpcdsCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        DRIVER.OUT = Path(self.tmp.name)
        self.directory = DRIVER.stage_dir("tpcds", "sf100")
        self.directory.mkdir(parents=True)
        (self.directory / "cpu.tsv").write_text(tpcds_tsv(0))
        (self.directory / "gpu.tsv").write_text(tpcds_tsv(64))
        (self.directory / "parity.tsv").write_text(parity_tsv(TPCDS_QUERIES))
        (self.directory / "layout.json").write_text(json.dumps({"generation": TPCHGEN_MANIFEST}))

    def test_the_tpcds_stage_needs_matched_answers_and_the_published_settings(self):
        self.assertEqual(DRIVER.check_tpcds("sf100"), [])
        (self.directory / "parity.tsv").write_text(parity_tsv(TPCDS_QUERIES[:-1], q14="mismatched"))
        (self.directory / "gpu.tsv").write_text(tpcds_tsv(48))
        self.assertEqual(DRIVER.check_tpcds("sf100"),
                         [f"sf100/gpu.tsv: native_device_budget_bytes={48 << 30}, expected {64 << 30}",
                          "sf100 q14: parity_status=mismatched", "sf100 q99: parity_status=None"])

    def test_a_query_over_the_cpu_memory_limit_needs_an_answer_verified_by_duckdb(self):
        over_limit = {"outcome": "execution_failed", "failure_code": "resources_exhausted"}
        (self.directory / "cpu.tsv").write_text(tpcds_tsv(0, q78=over_limit))
        (self.directory / "parity.tsv").write_text(parity_tsv(TPCDS_QUERIES, q78="cpu_failed"))
        oracle = self.directory / "parity-duckdb.tsv"
        self.assertEqual(DRIVER.check_tpcds("sf100"), [f"{oracle} is missing"])
        oracle.write_text(parity_tsv(["q78"], "duckdb_native_parity_status", q78="mismatched"))
        self.assertEqual(DRIVER.check_tpcds("sf100"), ["sf100 q78: duckdb_native_parity_status=mismatched"])
        oracle.write_text(parity_tsv(["q78"], "duckdb_native_parity_status"))
        self.assertEqual(DRIVER.check_tpcds("sf100"), [])
        # Any other failure, and a GPU failure of any kind, still blocks publication.
        (self.directory / "cpu.tsv").write_text(tpcds_tsv(0, q78={"outcome": "execution_failed"}))
        self.assertIn("cpu.tsv q78 iteration 0: outcome=execution_failed", DRIVER.check_tpcds("sf100"))
        (self.directory / "cpu.tsv").write_text(tpcds_tsv(0, q78=over_limit))
        (self.directory / "gpu.tsv").write_text(tpcds_tsv(64, q78=over_limit))
        self.assertIn("gpu.tsv q78 iteration 0: outcome=execution_failed", DRIVER.check_tpcds("sf100"))

    def test_a_cpu_query_that_reached_the_time_limit_has_one_row_and_an_answer_verified_by_duckdb(self):
        lines = tpcds_tsv(0, q72={"outcome": "execution_failed", "failure_code": "query_timeout"}).splitlines()
        warmup = next(line for line in lines if line.startswith("q72\t"))
        timed_out = "\n".join(line for line in lines if line == warmup or not line.startswith("q72\t")) + "\n"
        (self.directory / "cpu.tsv").write_text(timed_out)
        (self.directory / "parity.tsv").write_text(parity_tsv(TPCDS_QUERIES, q72="cpu_failed"))
        oracle = self.directory / "parity-duckdb.tsv"
        self.assertEqual(DRIVER.check_tpcds("sf100"), [f"{oracle} is missing"])
        oracle.write_text(parity_tsv(["q72"], "duckdb_native_parity_status"))
        self.assertEqual(DRIVER.check_tpcds("sf100"), [])
        (self.directory / "gpu.tsv").write_text(timed_out.replace("budget_bytes=0", f"budget_bytes={64 << 30}"))
        self.assertEqual(DRIVER.check_tpcds("sf100"), ["gpu.tsv q72 iteration 0: outcome=execution_failed"])

    def test_a_memory_limit_run_may_only_fail_on_its_limit_or_return_a_verified_answer(self):
        directory = DRIVER.stage_dir("tpcds-memory", "sf100", "8gib")
        directory.mkdir(parents=True)
        (directory / "page-cache.json").write_text("{}")
        over_limit = {"outcome": "execution_failed", "failure_code": "query_memory_limit_exceeded"}
        out_of_memory = {"outcome": "execution_failed", "failure_code": "device_out_of_memory"}
        other_answer = {"output_fingerprint": "output-fnv1a64:2"}
        cases = [
            ({}, None, []),
            (over_limit, None, []),
            (out_of_memory, None, ["8gib q67: ['device_out_of_memory']"]),
            (other_answer, None, [f"{directory / 'parity.tsv'} is missing"]),
            (other_answer, parity_tsv(["q67"], q67="mismatched"), ["8gib q67: parity_status=mismatched"]),
            (other_answer, parity_tsv(["q67"]), []),
        ]
        for fields, parity, reasons in cases:
            with self.subTest(fields=fields, parity=parity):
                (directory / "gpu.tsv").write_text(tpcds_tsv(8, q67=fields))
                if parity is not None:
                    (directory / "parity.tsv").write_text(parity)
                self.assertEqual(DRIVER.check_tpcds_memory_limit(directory, "sf100", 8), reasons)
        # A query close to the limit can run out of it in some iterations only.
        complete, failed = (tpcds_tsv(8, q67=fields).splitlines() for fields in ({}, over_limit))
        last = max(index for index, line in enumerate(failed) if line.startswith("q67\t"))
        (directory / "gpu.tsv").write_text("\n".join(complete[:last] + failed[last:]) + "\n")
        self.assertEqual(DRIVER.check_tpcds_memory_limit(directory, "sf100", 8), [])
        # Every query succeeded under this limit in the `tpcds` stage.
        (directory / "gpu.tsv").write_text(tpcds_tsv(64, q67=over_limit))
        self.assertEqual(DRIVER.check_tpcds_memory_limit(directory, "sf100", 64), ["64gib q67: ['query_memory_limit_exceeded']"])


class HostFactsTests(unittest.TestCase):
    def test_host_facts_may_not_carry_keys_the_driver_owns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.json"
            facts = {key: 1 for key in DRIVER.REQUIRED_HOST_FACTS}
            path.write_text(json.dumps(facts))
            self.assertEqual(DRIVER.load_host_facts(path), facts)
            for key in ("sourceRevision", "cpuTuning"):
                path.write_text(json.dumps({**facts, key: 1}))
                with self.assertRaisesRegex(SystemExit, key):
                    DRIVER.load_host_facts(path)


if __name__ == "__main__":
    unittest.main()
