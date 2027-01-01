#!/usr/bin/env python3
"""Regenerate website/src/data/tpcdsBenchmark.ts from a relational benchmark run directory.

Usage:
  python3 website/scripts/generate_tpcds_benchmark_ts.py \
    --run-dir target/relational-benchmarks/RUN \
    --out website/src/data/tpcdsBenchmark.ts

The run directory comes from scripts/dev/relational_benchmarks_driver.py. tpcds/ID/ holds
cpu.tsv and gpu.tsv (tpcds_gpu_cpu_bench, one row per iteration), parity.tsv
(native_tpcds_parity_report), parity-duckdb.tsv when a query reached the memory or time limit of the CPU path,
layout.json and page-cache.json; tpcds-memory/ID/LIMITgib/ holds
gpu.tsv and page-cache.json for the GPU path under each per-attempt memory limit. The
driver has checked every row. The data has the shape of tpchBenchmark.ts, and the page
renders both with one component.

The generator refuses timing TSVs that differ in dataset root, warm-up count, iteration count or time limit,
a parity report over another dataset root, query set, table sizes or CPU settings, and
memory limits whose largest is not the limit of the tpcds run.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_tpch_benchmark_ts import (
    UNSET_SOURCE_CHUNK_BYTES,
    WALL_TIME_BOUNDARY,
    fail,
    fnum,
    page_cache_record,
    parse_counts,
    required_meta,
)

QUERY_COUNT = 99
QUERY_TIMEOUT = "query_timeout"
# id, label
DATASETS = (("sf100", "SF100"), ("sf1000", "SF1000"))


def read_tsv(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    """`# key=value` metadata comments and data rows as dicts."""
    meta: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            key, sep, value = line[1:].partition("=")
            if sep:
                meta[key.strip()] = value.strip()
            continue
        cells = line.split("\t")
        if header is None:
            header = cells
        else:
            rows.append(dict(zip(header, cells)))
    return meta, rows


def load_timing(path: Path, mixed_outcomes: bool = False) -> tuple[dict[str, str], dict[str, list[dict[str, str]]]]:
    """The preamble and the measured rows of each query, in query order.

    A row that reached the time limit ends its query and stands for it, whether it was the
    warm-up or a measured iteration.
    """
    meta, rows = read_tsv(path)
    if required_meta(meta, "tpcds_benchmark_wall_time_boundary", path) != WALL_TIME_BOUNDARY:
        fail(f"{path}: wall time boundary is {meta['tpcds_benchmark_wall_time_boundary']}, expected {WALL_TIME_BOUNDARY}")
    iterations = int(required_meta(meta, "tpcds_benchmark_iterations", path))
    measured: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row["failure_code"] == QUERY_TIMEOUT:
            measured[row["query_id"]] = [row]
        elif row["warmup"] != "true":
            measured.setdefault(row["query_id"], []).append(row)
    if len(measured) != QUERY_COUNT:
        fail(f"{path} holds {len(measured)} queries, expected {QUERY_COUNT}")
    for query, query_rows in measured.items():
        if query_rows[0]["failure_code"] == QUERY_TIMEOUT:
            continue
        if len(query_rows) != iterations:
            fail(f"{path}: {query} has {len(query_rows)} measured rows, expected {iterations}")
        if not mixed_outcomes and len({row["outcome"] for row in query_rows}) != 1:
            fail(f"{path}: {query} has different outcomes across its measured iterations")
    return meta, {query: measured[query] for query in sorted(measured)}


def median(rows: list[dict[str, str]], column: str, path: Path) -> float:
    values = [fnum(row[column]) for row in rows]
    if any(value is None for value in values):
        fail(f"{path}: {column} is empty for {rows[0]['query_id']}")
    return round(statistics.median(values), 3)


def largest(rows: list[dict[str, str]], column: str, path: Path) -> int:
    values = [fnum(row[column]) for row in rows]
    if any(value is None for value in values):
        fail(f"{path}: {column} is empty for {rows[0]['query_id']}")
    return int(max(values))


def check_same_run(cpu_path: Path, cpu_meta: dict[str, str], gpu_path: Path, gpu_meta: dict[str, str]) -> None:
    for key in ("tpcds_benchmark_root", "tpcds_benchmark_warmups", "tpcds_benchmark_iterations", "tpcds_benchmark_query_timeout_seconds"):
        if required_meta(cpu_meta, key, cpu_path) != required_meta(gpu_meta, key, gpu_path):
            fail(f"{key} differs between {cpu_path} and {gpu_path}")


def load_parity(path: Path, root: str, queries: set[str], environment: dict, layout: dict):
    meta, rows = read_tsv(path)
    if Path(required_meta(meta, "dataset_root", path)).resolve() != Path(root).resolve():
        fail(f"{path} dataset_root={meta['dataset_root']}, but the timing runs read {root}")
    parity = {row["query_id"]: row for row in rows}
    if set(parity) != queries:
        fail(f"{path} and the timing TSVs differ in queries {sorted(set(parity) ^ queries)}")
    for setting, key in (("target_partitions", "cpu_target_partitions"), ("batch_size", "cpu_batch_size")):
        recorded = environment["cpuSettings"][f"datafusion.execution.{setting}"]
        if int(required_meta(meta, key, path)) != recorded:
            fail(f"{path} {key}={meta[key]}, but the environment records {setting}={recorded}")
    for key, field in (("dataset_table_row_counts", "rows"), ("dataset_table_byte_sizes", "bytes")):
        if parse_counts(required_meta(meta, key, path)) != {name: table[field] for name, table in layout["tables"].items()}:
            fail(f"{path} {key} differs from layout.json")
    return meta, parity


def website_row(query: str, cpu_path: Path, cpu: list, gpu_path: Path, gpu: list, parity: dict[str, str]) -> dict:
    # The driver accepts a CPU query that reached the memory or time limit; it has no CPU time.
    completed = cpu[0]["outcome"] == "succeeded"
    cpu_ms, gpu_ms = median(cpu, "wall_ms", cpu_path) if completed else None, median(gpu, "wall_ms", gpu_path)
    return {
        "queryId": query.upper(),
        "cpuMs": cpu_ms,
        "cpuFailureCode": None if completed else cpu[0]["failure_code"],
        "gpuMs": gpu_ms,
        "speedup": round(cpu_ms / gpu_ms, 3) if completed else None,
        "cpuPlanningMs": median(cpu, "planning_ms", cpu_path) if completed else None,
        "gpuPlanningMs": median(gpu, "planning_ms", gpu_path),
        "cpuExecutionMs": median(cpu, "execution_ms", cpu_path) if completed else None,
        "gpuExecutionMs": median(gpu, "execution_ms", gpu_path),
        "runtimeOutcome": gpu[0]["outcome"],
        "parityStatus": parity["parity_status"],
        "comparisonMode": parity["comparison_mode"],
        "rowGroupsSelected": largest(gpu, "row_groups_selected", gpu_path),
        "peakGpuMemoryBytes": largest(gpu, "allocator_high_water_bytes", gpu_path),
    }


def load_memory_limits(run_dir: Path, dataset_id: str, main_limit_bytes: int) -> list[dict]:
    """The GPU path under each per-attempt memory limit, largest limit first."""
    limits = []
    for directory in (path for path in (run_dir / "tpcds-memory" / dataset_id).iterdir() if path.is_dir() and path.name.endswith("gib")):
        path = directory / "gpu.tsv"
        meta, measured = load_timing(path, mixed_outcomes=True)
        rows = []
        for query, query_rows in measured.items():
            # A query close to the limit can run out of it in some iterations; the others give its time.
            finished = [row for row in query_rows if row["outcome"] == "succeeded"]
            rows.append(
                {
                    "queryId": query.upper(),
                    "gpuMs": median(finished, "wall_ms", path) if finished else None,
                    "peakGpuMemoryBytes": largest(finished, "allocator_high_water_bytes", path) if finished else None,
                    "failureCode": None if finished else query_rows[0]["failure_code"],
                }
            )
        completed = [row for row in rows if row["failureCode"] is None]
        limits.append(
            {
                "limitBytes": int(required_meta(meta, "tpcds_benchmark_native_device_budget_bytes", path)),
                "completedCount": len(completed),
                "gpuTotalMs": round(sum(row["gpuMs"] for row in completed), 3) if len(completed) == len(rows) else None,
                "maxPeakGpuMemoryBytes": max(row["peakGpuMemoryBytes"] for row in completed),
                "pageCache": page_cache_record(json.loads((directory / "page-cache.json").read_text())),
                "rows": rows,
            }
        )
    limits.sort(key=lambda limit: -limit["limitBytes"])
    if not limits or limits[0]["limitBytes"] != main_limit_bytes:
        fail(f"{dataset_id}: the largest tpcds-memory limit is {limits[0]['limitBytes'] if limits else None}, expected the main run's {main_limit_bytes}")
    return limits


def summarize(rows: list[dict]) -> dict:
    """Totals and their ratio cover the queries that finished on both paths."""
    compared = [row for row in rows if row["cpuMs"] is not None]

    def total(column: str) -> float:
        return sum(row[column] for row in compared)

    return {
        "queryCount": len(rows),
        "comparedCount": len(compared),
        "cpuTotalMs": round(total("cpuMs"), 3),
        "gpuTotalMs": round(total("gpuMs"), 3),
        "speedup": round(total("cpuMs") / total("gpuMs"), 3),
        "cpuPlanningTotalMs": round(total("cpuPlanningMs"), 3),
        "gpuPlanningTotalMs": round(total("gpuPlanningMs"), 3),
        "cpuPlanningShare": round(total("cpuPlanningMs") / total("cpuMs"), 5),
        "gpuPlanningShare": round(total("gpuPlanningMs") / total("gpuMs"), 5),
        "nativeQueryCount": sum(row["runtimeOutcome"] == "succeeded" for row in rows),
        "parityMatchedCount": sum(row["parityStatus"] == "matched" for row in rows),
        "parityComparisonModeCounts": dict(Counter(row["comparisonMode"] for row in rows)),
        "maxPeakGpuMemoryBytes": max(row["peakGpuMemoryBytes"] for row in rows),
    }


def build_config(cpu_meta: dict[str, str], cpu_path: Path, meta: dict[str, str], path: Path, parity_meta: dict[str, str], parity_path: Path) -> dict:
    def req(name: str) -> str:
        return required_meta(meta, f"tpcds_benchmark_{name}", path)

    source_chunk_bytes = int(req("native_max_source_chunk_bytes"))
    return {
        "warmups": int(req("warmups")),
        "iterations": int(req("iterations")),
        "wallTimeBoundary": req("wall_time_boundary"),
        "cpuMemoryLimitBytes": int(required_meta(cpu_meta, "tpcds_benchmark_cpu_memory_limit_bytes", cpu_path)),
        "queryTimeoutSeconds": int(req("query_timeout_seconds")),
        "relationalExecution": req("relational_execution"),
        "nativeDeviceBudgetBytes": int(req("native_device_budget_bytes")),
        "nativeMaxSourceChunkBytes": None if source_chunk_bytes == UNSET_SOURCE_CHUNK_BYTES else source_chunk_bytes,
        "nativeMaxRowGroupsPerChunk": int(req("native_max_row_groups_per_chunk")),
        "nativeMaxRetryAttempts": int(req("native_max_retry_attempts")),
        "nativeMinRetryChunkRowGroups": int(req("native_min_retry_chunk_row_groups")),
        "nativeSourceChunkPlanningMode": req("native_source_chunk_planning_mode"),
        "nativeStatisticalAggregateExecutionMode": req("native_statistical_aggregate_execution_mode"),
        "parity": {
            "floatToleranceAbsolute": float(required_meta(parity_meta, "parity_float_tolerance_absolute", parity_path)),
            "floatToleranceRelative": float(required_meta(parity_meta, "parity_float_tolerance_relative", parity_path)),
        },
    }


TYPE_BLOCK = """import type {TpchMemoryLimit} from './tpchBenchmark';

export type TpcdsBenchmarkRow = {
  queryId: string;
  /** Null when the query reached a limit of the CPU path. */
  cpuMs: number | null;
  cpuFailureCode: string | null;
  gpuMs: number;
  speedup: number | null;
  cpuPlanningMs: number | null;
  gpuPlanningMs: number;
  cpuExecutionMs: number | null;
  gpuExecutionMs: number;
  runtimeOutcome: string;
  parityStatus: string;
  comparisonMode: string;
  rowGroupsSelected: number;
  peakGpuMemoryBytes: number;
};
"""


def load_dataset(run_dir: Path, dataset_id: str, label: str, environment: dict) -> tuple[dict, dict]:
    """The page's record of one dataset and the settings it ran with."""
    directory = run_dir / "tpcds" / dataset_id
    cpu_path, gpu_path, parity_path = (directory / name for name in ("cpu.tsv", "gpu.tsv", "parity.tsv"))
    layout = json.loads((directory / "layout.json").read_text())
    cpu_meta, cpu = load_timing(cpu_path)
    gpu_meta, gpu = load_timing(gpu_path)
    check_same_run(cpu_path, cpu_meta, gpu_path, gpu_meta)
    parity_meta, parity = load_parity(parity_path, gpu_meta["tpcds_benchmark_root"], set(gpu), environment, layout)
    config = build_config(cpu_meta, cpu_path, gpu_meta, gpu_path, parity_meta, parity_path)
    rows = [website_row(query, cpu_path, cpu[query], gpu_path, gpu[query], parity[query]) for query in gpu]
    oracle_path = directory / "parity-duckdb.tsv"
    if oracle_path.exists():
        oracle = {row["query_id"].upper(): row for row in read_tsv(oracle_path)[1]}
        for row in rows:
            if row["cpuMs"] is None:
                row["parityStatus"] = oracle[row["queryId"]]["duckdb_native_parity_status"]
                row["comparisonMode"] = "duckdb"
    return config, {
        "id": dataset_id,
        "label": label,
        "scaleFactor": dataset_id,
        "generationCommand": required_meta(parity_meta, "dataset_generation_command", parity_path),
        "layout": layout,
        "pageCache": page_cache_record(json.loads((directory / "page-cache.json").read_text())),
        "summary": summarize(rows),
        "rows": rows,
        "memoryLimits": load_memory_limits(run_dir, dataset_id, config["nativeDeviceBudgetBytes"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    environment = json.loads((args.run_dir / "environment.json").read_text())
    configs, datasets = zip(*(load_dataset(args.run_dir, dataset_id, label, environment) for dataset_id, label in DATASETS))
    for config, dataset in zip(configs, datasets):
        if config != configs[0]:
            differing = sorted(key for key in config if config[key] != configs[0][key])
            fail(f"config of {dataset['id']} differs from {datasets[0]['id']} in {differing}")
    body = json.dumps({"environment": environment, "config": configs[0], "datasets": datasets}, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        f"// Generated from {args.run_dir.name}/tpcds/*/*.tsv, tpcds-memory/*/*/gpu.tsv, layout.json and page-cache.json.\n"
        f"// Do not hand-edit benchmark values; regenerate from the run directory.\n\n"
        f"{TYPE_BLOCK}\n"
        f"export const tpcdsBenchmark = {body} as const satisfies "
        f"{{ datasets: readonly {{ rows: readonly TpcdsBenchmarkRow[]; memoryLimits: readonly TpchMemoryLimit[]; [key: string]: unknown }}[]; [key: string]: unknown }};\n"
    )
    print(f"wrote {args.out}")
    for dataset in datasets:
        s = dataset["summary"]
        print(
            f"{dataset['id']}: queries={s['queryCount']} cpu_s={s['cpuTotalMs'] / 1000:.3f} gpu_s={s['gpuTotalMs'] / 1000:.3f} "
            f"speedup={s['speedup']:.3f} parity_ok={s['parityMatchedCount'] == s['queryCount']}"
        )


if __name__ == "__main__":
    main()
