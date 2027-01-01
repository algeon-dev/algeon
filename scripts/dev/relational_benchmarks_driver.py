#!/usr/bin/env python3
"""Relational benchmark driver behind the website's TPC-H, TPC-DS and server-load numbers.

One run directory holds one build and every measurement the benchmarks page shows:
TPC-H at SF100 and SF500 and TPC-DS at SF100 and SF1000, the same queries under several GPU memory
limits, and the server load matrix. Each stage writes
DONE on success or STOP (with reasons) and the driver then exits non-zero.
Re-running a stage skips a stage directory that holds DONE and refuses one that exists
without it, except `server-load`, which resumes through server_load_driver.py.

This driver does not take /tmp/cudf-gpu.lock. bench_one.sh, native_tpcds_parity_report
(through flock) and server_load_driver.py take it for each GPU process, so an outer lock
would deadlock them.

Every subprocess runs without LD_LIBRARY_PATH, so each binary loads the libraries its
RUNPATH names and the recorded library hashes are the ones the measurements loaded.

Prerequisites
  * A clean worktree: the build stage and every measurement stage stop on `git status
    --porcelain` output, on a HEAD change and on a binary or native library sha256 change.
  * The four Parquet directories written by fixture/tpc-h/generate.py and
    fixture/tpc-ds/generate.py, each with its _generation.json, one table per file:
    --tpch-sf100, --tpch-sf500, --tpcds-sf100 and --tpcds-sf1000, written by tpcgen-cli as
    it generates them (generate.py --variant raw --row-group-bytes 134217728).
  * --host-facts: a JSON file with the hardware description and the TPC-DS `cpuSettings`
    (instanceType, cpu, cpuThreads, memoryGiB, gpu, gpuMemoryGB, gpuDriver, cudaToolkit,
    dataFusionVersion, cpuSettings, and any other fixed fact for the page). It must not
    contain the keys this driver owns: sourceRevision, cudfRevision, treeHash,
    measuredAtUtcDate, worktreeChanges, binarySha256, nativeLibSha256, or the retired keys
    cpuTuning, warmups, iterations and sourceCachePolicy.
  * Python 3 with pyarrow (describe_layout reads the Parquet footers) and the native
    cuDF install under target/native.

Commands (global options first, then the command)
  python3 scripts/dev/relational_benchmarks_driver.py --out-dir target/relational-benchmarks/RUN \\
      --tpch-sf100 DIR --tpch-sf500 DIR --tpcds-sf100 DIR \
      --tpcds-sf1000 DIR --host-facts FILE run-all

  build           clean-worktree check, release build of the three bench binaries,
                  algeon_server and algeon_tools; records HEAD, tree hash, cuDF revision,
                  binary sha256, the sha256 of libcudf.so and libcudf_rust.so as the bench
                  binary's RUNPATH resolves them, and a hardware probe
  tpch ID         ID is sf100 or sf500; evicts the other datasets from the page cache, reads
                  this one into it, runs the 22 queries one process each with 1 warm-up and
                  5 measured iterations, checks every row as it lands, then writes layout.json
                  (describe_layout) and page-cache.json
  tpch-memory ID  the GPU path of the 22 queries under each per-attempt memory limit in
                  TPCH_MEMORY_LIMITS_GIB, the limit of the `tpch` stage included; reads the
                  dataset into the page cache and records its residency for each limit. Needs
                  the finished `tpch ID` stage, whose CPU-checked GPU answers it compares
                  output fingerprints with
  tpcds ID        parity report, then the CPU and GPU runs of all 99 queries, one process per
                  path with 1 warm-up and 5 measured iterations, layout.json and
                  page-cache.json. An execution longer than TPCDS_QUERY_TIMEOUT_SECONDS is stopped
                  and the query is not run again. A query may run out of the CPU memory limit or
                  time on the CPU path; DuckDB, which must be on PATH then, verifies its GPU
                  answer in parity-duckdb.tsv
  tpcds-memory ID the GPU path of the 99 queries under each limit in TPCDS_MEMORY_LIMITS_GIB,
                  one process per limit. Needs the finished `tpcds ID` stage. A query whose
                  output fingerprint differs from that stage's is compared with the CPU path
                  by value: the parity report runs again under the limit for those queries
  server-load     server_load_driver.py stage and run-all on the sf100 directory,
                  then server_load_analyze.py; stops when any run directory holds STOP
  check           the release gate below, printed as a list of reasons; exit 1 when any;
                  `check --only tpch` or `--only tpcds` checks the build and that suite alone
  website         check, environment.json, then the three website generators; with
                  `website --only tpch` or `--only tpcds` only the build and that suite are
                  checked and only its data file is written, so the others keep their data
  run-all         build, tpch and tpch-memory of each TPC-H dataset, tpcds and tpcds-memory of
                  each TPC-DS dataset, check, server-load, website

Release gate (a violated condition writes STOP and publishes no data file)
  * The worktree is not clean at the start or end of a stage, or HEAD or a binary sha256
    changed during the run.
  * A TPC-H row has planning_outcome other than selected, runtime_outcome other than
    succeeded, parity_status other than matched, or a sample count other than 5, or its
    TSV read another source than a local Parquet root (tpch_dataset_provenance).
  * A tpch-memory query failed for another reason than its limit
    (query_memory_limit_exceeded), failed under the limit of the `tpch` stage, where every
    query succeeded, or returned another answer than that stage; or a limit has no
    page-cache.json.
  * A TPC-DS parity row is not matched, a measured GPU row did not succeed or ran with
    other source chunk settings than the TPC-H runs, a CPU row failed for another reason than
    the memory or time limit, or a tpcds-memory query failed for
    another reason than its limit, failed under the limit of the `tpcds` stage or returned
    an answer that is neither that stage's nor matched by the parity report.
  * describe_layout finds a manifest and footer mismatch, or the manifest is not the
    expected layout, scale factor, tpchgen-rs writer and 134217728 row-group bytes of the
    recorded generation command.
  * A server-load run directory holds STOP.
  * `git diff X HEAD` is not empty over crates, components, fixture, scripts, Cargo.toml
    and Cargo.lock, where X is the measured revision. Any code change means a full re-run.

Output layout under --out-dir
  build/                       build.json, build.log
  tpch/ID/                     qNN.tsv, artifacts/ (sidecars), logs/, layout.json, page-cache.json
  tpch-memory/ID/LIMITgib/     qNN.tsv, logs/ and page-cache.json per limit
  tpcds/ID/                    parity.tsv, cpu.tsv, gpu.tsv, logs/, layout.json, page-cache.json
  tpcds-memory/ID/LIMITgib/    gpu.tsv, logs/, page-cache.json, and parity.tsv for the queries
                               whose output fingerprint differs from tpcds/ID/gpu.tsv
  server-load/                 server_load_driver.py output directory
  environment.json             written by `website`: host facts plus the keys this driver owns
  server-load-environment.json written by `website` for the server-load generator

Every option except the command also reads an environment variable (RELATIONAL_BENCH_OUT,
RELATIONAL_BENCH_TPCH_SF100, RELATIONAL_BENCH_TPCH_SF500, RELATIONAL_BENCH_TPCDS_SF100,
RELATIONAL_BENCH_TPCDS_SF1000, RELATIONAL_BENCH_HOST_FACTS).
"""
import argparse, datetime, hashlib, json, os, shutil, signal, subprocess, sys
from functools import partial
from pathlib import Path

import page_cache

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'target/relational-benchmarks/run'
# cargo writes release binaries under CARGO_TARGET_DIR when it is set.
RELEASE = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'target')) / 'release'
BENCH_BINARIES = ('native_tpch_benchmark', 'tpcds_gpu_cpu_bench', 'native_tpcds_parity_report')
SERVER_BINARIES = ('algeon_server', 'algeon_tools')
NATIVE_LIBS = ('libcudf.so', 'libcudf_rust.so')
BUILD_COMMANDS = (
    'cargo build --release -p bench --all-features --bins',
    'cargo build --release -p algeon-server --bin algeon_server',
    'cargo build --release -p tools --features flight-sql-stress-check',
)
CODE_PATHS = ('crates', 'components', 'fixture', 'scripts', 'Cargo.toml', 'Cargo.lock')

WARMUPS = 1
ITERATIONS = 5
TPCH_QUERIES = [f'q{i:02d}' for i in range(1, 23)]
# id: scale factor
TPCH_DATASETS = {'sf100': 100, 'sf500': 500}
# dsdgen defines row counts for 1, 10, 100, 300, 1000 and larger scale factors only. Between them it
# interpolates from the SF1 counts, so the dimension tables of SF500 are smaller than those of SF100.
TPCDS_DATASETS = {'sf100': 100, 'sf1000': 1000}
# The generate.py flags of every dataset and the manifest fields describe_layout must
# report for them. tpcgen-cli keeps generation order; --row-group-bytes is its approximate
# uncompressed row-group size.
ROW_GROUP_BYTES = 128 * 1024 * 1024
GENERATION_FLAGS = f'--variant raw --row-group-bytes {ROW_GROUP_BYTES}'
RAW_MANIFEST = {'layout': 'single_file_per_table_unsorted', 'writer': 'tpchgen-rs', 'row_group_bytes': ROW_GROUP_BYTES}
TPCDS_QUERY_COUNT = 99
QUERY_TIMEOUT_SECONDS = 3 * 3600
# One execution of a TPC-DS query, on either path and in the parity report.
TPCDS_QUERY_TIMEOUT_SECONDS = 600
# A TPC-DS process runs all 99 queries.
TPCDS_TIMEOUT_SECONDS = 24 * 3600
# Hash joins of DataFusion 56 do not spill. Under this limit a query that needs more than the 256 GiB host fails on
# its own, before the kernel kills the process that runs the other queries. The pool counts more than the process
# holds: TPC-DS Q67 at SF1000 fails at 180 GiB and completes at 240 GiB with 121 GiB resident.
CPU_MEMORY_LIMIT_GIB = 240
QUERY_TIMEOUT_FAILURE = 'query_timeout'
CPU_MEMORY_LIMIT_FAILURE = 'resources_exhausted'
TPCDS_CPU_ENV = {'ALGEON_TPCDS_CPU_TARGET_PARTITIONS': '32', 'ALGEON_TPCDS_CPU_BATCH_SIZE': '32768',
                 'ALGEON_TPCDS_CPU_MEMORY_LIMIT_BYTES': str(CPU_MEMORY_LIMIT_GIB << 30)}
PARITY_TOLERANCE_ENV = {
    'ALGEON_TPCDS_PARITY_FLOAT_ABS_TOLERANCE': '0.00000001',
    'ALGEON_TPCDS_PARITY_FLOAT_REL_TOLERANCE': '0.00000001',
}
# Per-attempt GPU memory limit of the `tpch` and `tpcds` stages, about two thirds of the device. The automatic limit is
# all free device memory: it leaves no room for the space the allocator pool loses to fragmentation, and
# TPC-H Q9 at SF500 can then run out of physical memory.
MEMORY_LIMIT_GIB = 64
# Limits of the tpch-memory stage. It repeats the `tpch` limit because that stage also runs the CPU path,
# which displaces SF500 files from the page cache; these GPU-only runs all start with the files read into it.
TPCH_MEMORY_LIMITS_GIB = {'sf100': (MEMORY_LIMIT_GIB, 48, 32, 24, 16, 12, 8),
                          'sf500': (MEMORY_LIMIT_GIB, 48, 32, 24, 16)}
TPCDS_MEMORY_LIMITS_GIB = {'sf100': (MEMORY_LIMIT_GIB, 48, 32, 24, 16, 12, 8),
                           'sf1000': (MEMORY_LIMIT_GIB, 48, 32, 24, 16)}
MEMORY_LIMIT_FAILURE = 'query_memory_limit_exceeded'
# Source chunk settings of the published TPC-H and TPC-DS runs: the product defaults. The bench binaries' own defaults
# for these two differ (512 MiB chunks, conservative planning), so they are set here; u64::MAX leaves the
# chunk size to the memory grant. Row groups per chunk, retry attempts and concurrent reads stay unset: the
# bench defaults equal the product's. No bench profile is selected: sf100_gpu_throughput sets 1,024 row
# groups per chunk, and the planner applies its 4 GiB preference for join inputs only when it raised the
# default of one row group itself.
MAX_SOURCE_CHUNK_BYTES = str(2**64 - 1)
SOURCE_CHUNK_PLANNING_MODE = 'parquet_throughput'
TPCH_ENV = {'ALGEON_TPCH_CPU_TARGET_PARTITIONS': '32',
            'ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES': MAX_SOURCE_CHUNK_BYTES,
            'ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE': SOURCE_CHUNK_PLANNING_MODE}
TPCDS_NATIVE_ENV = {'ALGEON_TPCDS_NATIVE_MAX_SOURCE_CHUNK_BYTES': MAX_SOURCE_CHUNK_BYTES,
                    'ALGEON_TPCDS_NATIVE_SOURCE_CHUNK_PLANNING_MODE': SOURCE_CHUNK_PLANNING_MODE,
                    'ALGEON_TPCDS_NATIVE_STATISTICAL_AGGREGATE_EXECUTION_MODE': 'gpu_native_tolerant'}
DRIVER_ENVIRONMENT_KEYS = ('sourceRevision', 'cudfRevision', 'treeHash', 'measuredAtUtcDate', 'worktreeChanges',
                           'binarySha256', 'nativeLibSha256')
RETIRED_ENVIRONMENT_KEYS = ('cpuTuning', 'warmups', 'iterations', 'sourceCachePolicy')
REQUIRED_HOST_FACTS = ('instanceType', 'cpu', 'cpuThreads', 'gpu', 'gpuDriver', 'dataFusionVersion', 'cpuSettings')
SERVER_LOAD_CPU_PATH_SETTINGS = {'datafusion.execution.target_partitions': 32, 'datafusion.execution.batch_size': 32768}

OUT = None
DATA = {}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(msg):
    print(now(), msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- stage markers

class Stop(Exception):
    pass


def stage_dir(*parts):
    return OUT.joinpath(*parts)


def begin(directory, resumable=False):
    """Create the stage directory; False when it already holds DONE."""
    if (directory / 'DONE').exists():
        log(f'{directory.relative_to(OUT)}: DONE, skipping')
        return False
    if (directory / 'STOP').exists():
        raise SystemExit(f'{directory} holds STOP:\n{(directory / "STOP").read_text()}Remove the directory to run it again.')
    if directory.exists() and not resumable:
        raise SystemExit(f'{directory} exists without DONE; remove it to run the stage again')
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / 'STARTED').exists():
        (directory / 'STARTED').write_text(now() + '\n')
    return True


def finish(directory, reasons):
    if reasons:
        (directory / 'STOP').write_text(''.join(f'{r}\n' for r in reasons))
        log(f'{directory.relative_to(OUT)}: STOP')
        for reason in reasons:
            log(f'  {reason}')
        raise SystemExit(1)
    (directory / 'DONE').write_text(now() + '\n')
    log(f'{directory.relative_to(OUT)}: DONE')


# ---------------------------------------------------------------- build state

def worktree_state():
    return {
        'head': git('rev-parse', 'HEAD'),
        'treeHash': git('rev-parse', 'HEAD^{tree}'),
        'cudfRevision': git('-C', 'components/cudf/cudf', 'rev-parse', 'HEAD'),
        'dirty': git('status', '--porcelain').splitlines(),
    }


def runpath_env():
    """os.environ without LD_LIBRARY_PATH, so every binary loads the libraries its RUNPATH names.

    target/native/cudf-install/lib can hold an older libcudf_rust.so than the shim the build
    writes under the build output; an LD_LIBRARY_PATH that names that directory would put the
    older shim ahead of the RUNPATH.
    """
    return {key: value for key, value in os.environ.items() if key != 'LD_LIBRARY_PATH'}


def resolved_native_libs():
    """Paths of NATIVE_LIBS as the TPC-H bench binary resolves them through its RUNPATH."""
    text = subprocess.run(['ldd', str(RELEASE / 'native_tpch_benchmark')], env=runpath_env(), capture_output=True,
                          text=True, check=True).stdout
    paths = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] in NATIVE_LIBS and parts[1] == '=>':
            paths[parts[0]] = Path(parts[2])
    missing = [name for name in NATIVE_LIBS if name not in paths]
    if missing:
        raise SystemExit(f'ldd of native_tpch_benchmark does not resolve {missing}')
    return paths


def artifact_hashes():
    binaries = {name: sha256(RELEASE / name) for name in (*BENCH_BINARIES, *SERVER_BINARIES)}
    libs = {name: sha256(path) for name, path in resolved_native_libs().items()}
    return binaries, libs


def hardware_probe():
    def sh(cmd):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    gpu = sh('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits')
    name, driver, memory = ([part.strip() for part in gpu.splitlines()[0].split(',')] + [None] * 3)[:3] if gpu else (None,) * 3
    return {
        'cpuModel': sh("lscpu | sed -n 's/^Model name:[[:space:]]*//p'"),
        'cpuThreads': os.cpu_count(),
        'memTotalKiB': int(page_cache.meminfo()['MemTotal'].split()[0]),
        'gpu': name, 'gpuDriver': driver, 'gpuMemoryMiB': memory,
        'nvcc': sh('/usr/local/cuda/bin/nvcc --version | tail -1'),
        'kernel': sh('uname -r'),
    }


def load_build():
    path = stage_dir('build', 'build.json')
    if not (stage_dir('build', 'DONE')).exists():
        raise SystemExit('the build stage has not finished; run `build` first')
    return json.loads(path.read_text())


def build_drift(build, strict):
    """Reasons the current worktree and artifacts differ from the recorded build.

    `strict` also requires a clean worktree and an unchanged HEAD, as every measurement
    stage does; the release gate instead accepts new commits that leave CODE_PATHS alone.
    """
    reasons = []
    state = worktree_state()
    if strict and state['dirty']:
        reasons.append(f'the worktree is not clean: {state["dirty"][:5]}')
    if strict and state['head'] != build['head']:
        reasons.append(f'HEAD changed from {build["head"]} to {state["head"]}')
    if not strict:
        if state['head'] != build['head'] and subprocess.run(
                ['git', '-C', str(ROOT), 'diff', '--quiet', build['head'], state['head'], '--', *CODE_PATHS]).returncode:
            reasons.append(f'code changed between the measured revision {build["head"]} and {state["head"]}; re-measure everything')
        dirty_code = git('status', '--porcelain', '--', *CODE_PATHS)
        if dirty_code:
            reasons.append(f'uncommitted changes under the code paths: {dirty_code.splitlines()[:5]}')
    binaries, libs = artifact_hashes()
    for kind, now_hashes, then in (('binary', binaries, build['binarySha256']), ('native library', libs, build['nativeLibSha256'])):
        for name, digest in now_hashes.items():
            if then.get(name) != digest:
                reasons.append(f'{kind} {name} sha256 changed since the build stage')
    return reasons


def guard(directory):
    """Stop the stage when the worktree or the build artifacts differ from the build stage."""
    reasons = build_drift(load_build(), strict=True)
    if reasons:
        finish(directory, reasons)


# ---------------------------------------------------------------- build stage

def run_logged(cmd, log_path, env=None, timeout=None, shell=False, stdout_path=None):
    """Run `cmd` in its own process group; stdout and stderr go to `log_path`, or stdout to `stdout_path`.

    Returns the exit code, or 'timeout' after killing the group.
    """
    with open(log_path, 'w') as log_file, open(stdout_path or log_path, 'a' if stdout_path is None else 'w') as out:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=log_file if stdout_path else subprocess.STDOUT,
                                start_new_session=True, shell=shell, executable='/bin/bash' if shell else None)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return 'timeout'


def cmd_build():
    directory = stage_dir('build')
    if not begin(directory):
        return
    state = worktree_state()
    if state['dirty']:
        finish(directory, [f'the worktree is not clean: {state["dirty"][:5]}'])
    script = 'set -euo pipefail; [ -f env.sh ] && source env.sh; ' + ' && '.join(BUILD_COMMANDS)
    rc = run_logged(script, directory / 'build.log', env=runpath_env(), shell=True)
    if rc != 0:
        finish(directory, [f'cargo build failed with {rc}; see {directory / "build.log"}'])
    after = worktree_state()
    if after['dirty'] or after['head'] != state['head']:
        finish(directory, [f'the build changed the worktree: {after["dirty"][:5]}'])
    binaries, libs = artifact_hashes()
    (directory / 'build.json').write_text(json.dumps({
        'head': state['head'], 'treeHash': state['treeHash'], 'cudfRevision': state['cudfRevision'],
        'builtAtUtc': now(), 'commands': list(BUILD_COMMANDS),
        'binarySha256': binaries, 'nativeLibSha256': libs, 'hardware': hardware_probe(),
    }, indent=1))
    finish(directory, [])


# ---------------------------------------------------------------- TSV helpers

def read_tsv(path):
    """`# key=value` comments and data rows as dicts."""
    meta, header, rows = {}, None, []
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        if line.startswith('#'):
            key, sep, value = line[1:].strip().partition('=')
            if sep:
                meta[key.strip()] = value.strip()
            continue
        cells = line.split('\t')
        if header is None:
            header = cells
        else:
            rows.append(dict(zip(header, cells)))
    return meta, rows


def sample_count(text):
    return len([s for s in (text or '').split(',') if s.strip()])


def check_tpch_query(path, query):
    """Reasons a TPC-H qNN.tsv cannot be published."""
    if not Path(path).exists():
        return [f'{path} is missing']
    meta, rows = read_tsv(path)
    if len(rows) != 1 or rows[0].get('query_id') != query:
        return [f'{path} holds {len(rows)} rows, expected one row for {query}']
    row = rows[0]
    reasons = []
    for key, wanted in (('tpch_benchmark_wall_time_boundary', 'sql_planning_and_collect'),
                        ('tpch_benchmark_wall_time_fields', 'per_measured_iteration_median')):
        if meta.get(key) != wanted:
            reasons.append(f'{query}: {key}={meta.get(key)}, expected {wanted}; the bench binary predates the planning boundary')
    # The page describes local Parquet datasets by their layout.json; an Iceberg run has none.
    if meta.get('tpch_dataset_provenance') != 'external_parquet_root':
        reasons.append(f'{query}: tpch_dataset_provenance={meta.get("tpch_dataset_provenance")}, expected external_parquet_root')
    if meta.get('tpch_benchmark_warmups') != str(WARMUPS) or meta.get('tpch_benchmark_iterations') != str(ITERATIONS):
        reasons.append(f'{query}: warmups={meta.get("tpch_benchmark_warmups")} iterations={meta.get("tpch_benchmark_iterations")}, '
                       f'expected {WARMUPS} and {ITERATIONS}')
    for column, wanted in (('planning_outcome', 'selected'), ('runtime_outcome', 'succeeded'), ('parity_status', 'matched')):
        if row.get(column) != wanted:
            reasons.append(f'{query}: {column}={row.get(column)}, expected {wanted}')
    for column in ('cpu_wall_ms_samples', 'native_wall_ms_samples'):
        if sample_count(row.get(column)) != ITERATIONS:
            reasons.append(f'{query}: {column} holds {sample_count(row.get(column))} samples, expected {ITERATIONS}')
    return reasons


def check_tpch_dataset(dataset_id):
    directory = stage_dir('tpch', dataset_id)
    reasons = []
    for query in TPCH_QUERIES:
        reasons += check_tpch_query(directory / f'{query}.tsv', query)
    return reasons + check_layout_file(directory / 'layout.json', tpch_manifest(dataset_id))


def check_tpch_memory_query(path, query, limit_gib, reference_path):
    """Reasons a tpch-memory qNN.tsv cannot be published.

    Running out of a limit below the `tpch` stage's is a result."""
    if not Path(path).exists():
        return [f'{path} is missing']
    meta, rows = read_tsv(path)
    if len(rows) != 1 or rows[0].get('query_id') != query:
        return [f'{path} holds {len(rows)} rows, expected one row for {query}']
    row, name = rows[0], f'{limit_gib}gib {query}'
    limit_bytes = meta.get('tpch_benchmark_native_device_budget_bytes')
    if limit_bytes != str(limit_gib << 30):
        return [f'{name}: ran with the limit {limit_bytes}']
    if row.get('planning_outcome') != 'selected':
        return [f'{name}: planning_outcome={row.get("planning_outcome")}, expected selected']
    if row.get('runtime_outcome') != 'succeeded':
        code = row.get('runtime_failure_code')
        return [] if code == MEMORY_LIMIT_FAILURE and limit_gib < MEMORY_LIMIT_GIB else [f'{name}: failed with {code}']
    reasons = []
    if sample_count(row.get('native_wall_ms_samples')) != ITERATIONS:
        reasons.append(f'{name}: {sample_count(row.get("native_wall_ms_samples"))} samples, expected {ITERATIONS}')
    _, reference = read_tsv(reference_path)
    if row.get('native_output_fingerprint') != reference[0].get('native_output_fingerprint'):
        reasons.append(f'{name}: the output differs from the {Path(reference_path).parent.name} run')
    return reasons


def check_tpch_memory(dataset_id):
    reasons = []
    for limit in TPCH_MEMORY_LIMITS_GIB[dataset_id]:
        directory = stage_dir('tpch-memory', dataset_id, f'{limit}gib')
        for query in TPCH_QUERIES:
            reasons += check_tpch_memory_query(directory / f'{query}.tsv', query, limit, stage_dir('tpch', dataset_id, f'{query}.tsv'))
        if not (directory / 'page-cache.json').exists():
            reasons.append(f'{directory / "page-cache.json"} is missing')
    return reasons


def tpch_manifest(dataset_id):
    return {**RAW_MANIFEST, 'scale_factor': TPCH_DATASETS[dataset_id]}


def check_layout_file(path, expected):
    """Reasons the `_generation.json` manifest in a layout.json differs from the `expected` fields."""
    if not Path(path).exists():
        return [f'{path} is missing']
    generation = json.loads(Path(path).read_text())['generation']
    return [f'{path}: manifest {key} {generation.get(key)}, expected {value}'
            for key, value in expected.items() if generation.get(key) != value]


def check_parity_tsv(path, queries, column='parity_status'):
    """Reasons the parity report at `path` does not match the GPU answer for each of `queries`; `column` names the comparison."""
    if not path.exists():
        return [f'{path} is missing']
    status = {row['query_id']: row.get(column) for row in read_tsv(path)[1]}
    return [f'{path.parent.name} {query}: {column}={status.get(query)}' for query in queries if status.get(query) != 'matched']


def tpcds_cpu_over_limit(path):
    """Queries of a CPU timing TSV that reached the time limit, or ran out of the memory limit in every measured iteration."""
    return [query for query, rows in tpcds_measured_rows(path)[1].items()
            if timed_out(rows) or {row['failure_code'] for row in rows} == {CPU_MEMORY_LIMIT_FAILURE}]


def timed_out(rows):
    """Whether a query reached the time limit, which ends its rows."""
    return rows[-1]['failure_code'] == QUERY_TIMEOUT_FAILURE


def tpcds_measured_rows(path):
    """The preamble of a tpcds_gpu_cpu_bench TSV and its measured rows by query. A warm-up that reached the
    time limit counts as measured, because it is the only row of its query."""
    meta, rows = read_tsv(path)
    measured = {}
    for row in rows:
        if row.get('warmup') != 'true' or row['failure_code'] == QUERY_TIMEOUT_FAILURE:
            measured.setdefault(row['query_id'], []).append(row)
    return meta, measured


def check_tpcds_timing(path, limit_gib=None):
    """Reasons the preamble or the sample counts of a TPC-DS timing TSV cannot be published; `limit_gib` marks a GPU run."""
    name = f'{path.parent.name}/{path.name}'
    if not path.exists():
        return [f'{path} is missing']
    meta, measured = tpcds_measured_rows(path)
    wanted = {'wall_time_boundary': 'sql_planning_and_collect', 'warmups': str(WARMUPS), 'iterations': str(ITERATIONS),
              'query_timeout_seconds': str(TPCDS_QUERY_TIMEOUT_SECONDS)}
    if limit_gib is not None:
        wanted |= {'native_device_budget_bytes': str(limit_gib << 30), 'native_max_source_chunk_bytes': MAX_SOURCE_CHUNK_BYTES,
                   'native_source_chunk_planning_mode': SOURCE_CHUNK_PLANNING_MODE}
    reasons = [f'{name}: {key}={meta.get(f"tpcds_benchmark_{key}")}, expected {value}'
               for key, value in wanted.items() if meta.get(f'tpcds_benchmark_{key}') != value]
    if len(measured) != TPCDS_QUERY_COUNT:
        reasons.append(f'{name} holds {len(measured)} queries, expected {TPCDS_QUERY_COUNT}')
    return reasons + [f'{name} {query}: {len(rows)} measured rows, expected {ITERATIONS}'
                      for query, rows in measured.items() if len(rows) != ITERATIONS and not timed_out(rows)]


def check_tpcds(dataset_id):
    directory = stage_dir('tpcds', dataset_id)
    missing = [f'{directory / name} is missing' for name in ('parity.tsv', 'cpu.tsv', 'gpu.tsv', 'layout.json')
               if not (directory / name).exists()]
    if missing:
        return missing
    reasons = check_tpcds_timing(directory / 'cpu.tsv') + check_tpcds_timing(directory / 'gpu.tsv', MEMORY_LIMIT_GIB)
    over_limit = tpcds_cpu_over_limit(directory / 'cpu.tsv')
    for name in ('cpu.tsv', 'gpu.tsv'):
        measured = tpcds_measured_rows(directory / name)[1]
        for query, rows in measured.items():
            if name == 'cpu.tsv' and query in over_limit:
                continue
            reasons += [f'{name} {query} iteration {row.get("iteration")}: outcome={row.get("outcome")}'
                        for row in rows if row.get('outcome') != 'succeeded']
    # A query with no parity row has no status and is reported as unmatched.
    reasons += check_parity_tsv(directory / 'parity.tsv', [query for query in measured if query not in over_limit])
    if over_limit:
        reasons += check_parity_tsv(directory / 'parity-duckdb.tsv', over_limit, 'duckdb_native_parity_status')
    return reasons + check_layout_file(directory / 'layout.json', {**RAW_MANIFEST, 'scale_factor': TPCDS_DATASETS[dataset_id]})


def tpcds_unverified_queries(path, dataset_id):
    """Queries of a tpcds-memory TSV with an answer whose fingerprint the `tpcds` stage did not produce."""
    reference = tpcds_measured_rows(stage_dir('tpcds', dataset_id, 'gpu.tsv'))[1]
    return [query for query, rows in tpcds_measured_rows(path)[1].items()
            if {row['output_fingerprint'] for row in rows if row['outcome'] == 'succeeded'}
            - {row['output_fingerprint'] for row in reference.get(query, [])}]


def check_tpcds_memory_limit(directory, dataset_id, limit_gib):
    """Reasons a tpcds-memory limit cannot be published. Running out of a limit below the `tpcds` stage's
    is a result, in some or all of the iterations."""
    path = directory / 'gpu.tsv'
    reasons = check_tpcds_timing(path, limit_gib)
    if not path.exists():
        return reasons
    for query, rows in tpcds_measured_rows(path)[1].items():
        outcomes = {'succeeded' if row['outcome'] == 'succeeded' else row['failure_code'] or row['outcome'] for row in rows}
        allowed = {'succeeded'} if limit_gib == MEMORY_LIMIT_GIB else {'succeeded', MEMORY_LIMIT_FAILURE}
        if not outcomes <= allowed:
            reasons.append(f'{limit_gib}gib {query}: {sorted(outcomes)}')
    unverified = tpcds_unverified_queries(path, dataset_id)
    if unverified:
        reasons += check_parity_tsv(directory / 'parity.tsv', unverified)
    if not (directory / 'page-cache.json').exists():
        reasons.append(f'{directory / "page-cache.json"} is missing')
    return reasons


def check_tpcds_memory(dataset_id):
    return [reason for limit in TPCDS_MEMORY_LIMITS_GIB[dataset_id]
            for reason in check_tpcds_memory_limit(stage_dir('tpcds-memory', dataset_id, f'{limit}gib'), dataset_id, limit)]


def check_server_load(directory):
    stops = sorted(directory.rglob('STOP'))
    return [f'{stop.parent} holds STOP' for stop in stops]


def check_all(only=None):
    """Every release-gate reason over the run directory; empty when the data may be published.

    `only='tpch'` or `only='tpcds'` checks the build and that suite's stages alone, for a run
    that refreshes only its data."""
    reasons = []
    if not stage_dir('build', 'DONE').exists():
        return ['the build stage has not finished']
    reasons += build_drift(load_build(), strict=False)
    stages = []
    if only in (None, 'tpch'):
        for dataset_id in TPCH_DATASETS:
            stages += [(f'tpch/{dataset_id}', partial(check_tpch_dataset, dataset_id)),
                       (f'tpch-memory/{dataset_id}', partial(check_tpch_memory, dataset_id))]
    if only in (None, 'tpcds'):
        for dataset_id in TPCDS_DATASETS:
            stages += [(f'tpcds/{dataset_id}', partial(check_tpcds, dataset_id)),
                       (f'tpcds-memory/{dataset_id}', partial(check_tpcds_memory, dataset_id))]
    if only is None:
        stages.append(('server-load', lambda: check_server_load(stage_dir('server-load'))))
    for name, check in stages:
        reasons += check() if stage_dir(name, 'DONE').exists() else [f'{name} has not finished']
    return reasons


def cmd_check(only=None):
    reasons = check_all(only)
    for reason in reasons:
        print(reason)
    if reasons:
        raise SystemExit(1)
    log('check passed')


# ---------------------------------------------------------------- page cache

def residency_summary(data_dir):
    r = page_cache.residency(data_dir)
    return {'total_bytes': r['total_bytes'], 'resident_fraction_by_bytes': r['resident_fraction_by_bytes'],
            'min_file_fraction': min(v['resident_fraction'] or 0 for v in r['files'].values())}


def evict_others(current):
    others = [str(path) for path in DATA.values() if path is not None and Path(path) != Path(current)]
    for path in others:
        page_cache.evict(path)
    return others


def measure_page_cache(directory, data_dir, body):
    """Run `body` with the dataset in the page cache; the CPU path's working set can displace it again."""
    evicted = evict_others(data_dir)
    page_cache.warm(data_dir)
    record = {'evicted': evicted, 'meminfoBefore': page_cache.meminfo(), 'before': residency_summary(data_dir)}
    body()
    record['after'] = residency_summary(data_dir)
    record['meminfoAfter'] = page_cache.meminfo()
    (directory / 'page-cache.json').write_text(json.dumps(record, indent=1))


def write_layout(directory, data_dir):
    cmd = [sys.executable, str(ROOT / 'fixture/tpc/describe_layout.py'), str(data_dir), '--out', str(directory / 'layout.json')]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return [f'describe_layout {data_dir} failed: {r.stderr.strip().splitlines()[-1:]}']
    return []


# ---------------------------------------------------------------- measurement stages

def bench_env(extra):
    env = runpath_env()
    env.update(extra)
    return env


def required_data(suite, dataset_id):
    if DATA[f'{suite}_{dataset_id}'] is None:
        raise SystemExit(f'--{suite}-{dataset_id} is required')
    return DATA[f'{suite}_{dataset_id}']


def tpch_data(dataset_id):
    return required_data('tpch', dataset_id)


def run_tpch_query(directory, dataset_id, query, limit_gib, extra_env):
    """Run one query in its own process into directory/qNN.tsv; reasons when the process failed."""
    scale, data = TPCH_DATASETS[dataset_id], tpch_data(dataset_id)
    env = bench_env({
        **TPCH_ENV,
        'ALGEON_TPCH_SCALE_FACTOR': f'sf{scale}',
        'ALGEON_TPCH_GENERATION_COMMAND': f'python3 fixture/tpc-h/generate.py --scale {scale} {GENERATION_FLAGS} --out {data}',
        'ALGEON_TPCH_BENCH_NATIVE_DEVICE_BUDGET_BYTES': str(limit_gib << 30),
        **extra_env,
    })
    cmd = ['bash', 'scripts/dev/bench_one.sh', 'tpch', query, '--scale', str(scale), '--warmups', str(WARMUPS),
           '--iterations', str(ITERATIONS), '--parquet-dir', str(data), '--out', str(directory / f'{query}.tsv'), '--no-review']
    log(f'{directory.relative_to(OUT)} {query}')
    log_path = directory / 'logs' / f'{query}.log'
    rc = run_logged(cmd, log_path, env=env, timeout=QUERY_TIMEOUT_SECONDS)
    return [f'{query}: bench_one.sh returned {rc}; see {log_path}'] if rc != 0 else []


def cmd_tpch(dataset_id):
    data = tpch_data(dataset_id)
    directory = stage_dir('tpch', dataset_id)
    if not begin(directory):
        return
    guard(directory)
    (directory / 'logs').mkdir()
    (directory / 'artifacts').mkdir()

    def body():
        for query in TPCH_QUERIES:
            reasons = run_tpch_query(directory, dataset_id, query, MEMORY_LIMIT_GIB,
                                     {'ALGEON_TPCH_BENCH_ARTIFACT_DIR': str(directory / 'artifacts')})
            reasons = reasons or check_tpch_query(directory / f'{query}.tsv', query)
            if reasons:
                finish(directory, reasons)

    measure_page_cache(directory, data, body)
    reasons = write_layout(directory, data)
    if not reasons:
        reasons = check_layout_file(directory / 'layout.json', tpch_manifest(dataset_id))
    finish(directory, reasons + build_drift(load_build(), strict=True))


def cmd_tpch_memory(dataset_id):
    data = tpch_data(dataset_id)
    if not stage_dir('tpch', dataset_id, 'DONE').exists():
        raise SystemExit(f'run `tpch {dataset_id}` first; tpch-memory compares its answers with that stage')
    directory = stage_dir('tpch-memory', dataset_id)
    if not begin(directory):
        return
    guard(directory)

    for limit in TPCH_MEMORY_LIMITS_GIB[dataset_id]:
        limit_dir = directory / f'{limit}gib'
        (limit_dir / 'logs').mkdir(parents=True)

        def body():
            for query in TPCH_QUERIES:
                reasons = run_tpch_query(limit_dir, dataset_id, query, limit, {'ALGEON_TPCH_BENCH_SKIP_CPU': '1'}) or check_tpch_memory_query(
                    limit_dir / f'{query}.tsv', query, limit, stage_dir('tpch', dataset_id, f'{query}.tsv'))
                if reasons:
                    finish(directory, reasons)

        measure_page_cache(limit_dir, data, body)
    finish(directory, build_drift(load_build(), strict=True))


def tpcds_env(dataset_id, limit_gib):
    scale, data = TPCDS_DATASETS[dataset_id], required_data('tpcds', dataset_id)
    return bench_env({
        **TPCDS_CPU_ENV, **TPCDS_NATIVE_ENV, **PARITY_TOLERANCE_ENV,
        'ALGEON_TPCDS_QUERY_TIMEOUT_SECONDS': str(TPCDS_QUERY_TIMEOUT_SECONDS),
        'ALGEON_TPCDS_NATIVE_DEVICE_BUDGET_BYTES': str(limit_gib << 30),
        'ALGEON_TPCDS_SCALE_FACTOR': f'sf{scale}',
        'ALGEON_TPCDS_GENERATION_COMMAND':
            f'python3 fixture/tpc-ds/generate.py --scale {scale} {GENERATION_FLAGS} --out {data}',
        'ALGEON_PARQUET_DIR': str(data),
    })


def run_tpcds_parity(directory, dataset_id, limit_gib, queries=None, name='parity', duckdb=None):
    """Write directory/NAME.tsv for `queries`, all of them by default; reasons when the process failed.

    `duckdb` is the binary of the oracle that also answers the queries."""
    log(f'{directory.relative_to(OUT)} parity report{"" if queries is None else " " + ",".join(queries)}')
    env = tpcds_env(dataset_id, limit_gib) | ({} if queries is None else {'ALGEON_TPCDS_PARITY_QUERY_IDS': ','.join(queries)})
    env |= {} if duckdb is None else {'ALGEON_TPCDS_PARITY_DUCKDB_BIN': duckdb}
    cmd = ['flock', '/tmp/cudf-gpu.lock', 'cargo', 'run', '--release', '-p', 'bench', '--all-features', '--bin',
           'native_tpcds_parity_report']
    rc = run_logged(cmd, directory / 'logs' / f'{name}.log', env=env, timeout=TPCDS_TIMEOUT_SECONDS, stdout_path=directory / f'{name}.tsv')
    return [f'native_tpcds_parity_report returned {rc}; see {directory / "logs" / f"{name}.log"}'] if rc != 0 else []


def run_tpcds_engine(directory, dataset_id, engine, name, limit_gib):
    """Write directory/NAME.tsv with every query on one path; reasons when the process failed."""
    log(f'{directory.relative_to(OUT)} {engine}')
    cmd = ['bash', 'scripts/dev/bench_one.sh', 'tpcds', 'all', '--engine', engine, '--scale', str(TPCDS_DATASETS[dataset_id]),
           '--warmups', str(WARMUPS), '--iterations', str(ITERATIONS), '--parquet-dir', str(required_data('tpcds', dataset_id)),
           '--out', str(directory / f'{name}.tsv'), '--no-review']
    log_path = directory / 'logs' / f'{name}.log'
    rc = run_logged(cmd, log_path, env=tpcds_env(dataset_id, limit_gib), timeout=TPCDS_TIMEOUT_SECONDS)
    return [f'tpcds {engine} returned {rc}; see {log_path}'] if rc != 0 else []


def cmd_tpcds(dataset_id):
    data = required_data('tpcds', dataset_id)
    directory = stage_dir('tpcds', dataset_id)
    if not begin(directory):
        return
    guard(directory)
    (directory / 'logs').mkdir()

    def body():
        reasons = run_tpcds_parity(directory, dataset_id, MEMORY_LIMIT_GIB)
        for engine, name in (('cpu_datafusion', 'cpu'), ('native_gpu', 'gpu')):
            reasons = reasons or run_tpcds_engine(directory, dataset_id, engine, name, MEMORY_LIMIT_GIB)
        over_limit = [] if reasons else tpcds_cpu_over_limit(directory / 'cpu.tsv')
        if over_limit:
            # The CPU path has no answer to compare, so DuckDB provides it.
            duckdb = shutil.which('duckdb')
            reasons = [f'{over_limit} reached a limit of the CPU path; install duckdb to verify the GPU answers'] if duckdb is None else \
                run_tpcds_parity(directory, dataset_id, MEMORY_LIMIT_GIB, over_limit, 'parity-duckdb', duckdb)
        if reasons:
            finish(directory, reasons)

    measure_page_cache(directory, data, body)
    reasons = write_layout(directory, data)
    if not reasons:
        reasons = check_tpcds(dataset_id)
    finish(directory, reasons + build_drift(load_build(), strict=True))


def cmd_tpcds_memory(dataset_id):
    data = required_data('tpcds', dataset_id)
    if not stage_dir('tpcds', dataset_id, 'DONE').exists():
        raise SystemExit(f'run `tpcds {dataset_id}` first; tpcds-memory compares its answers with that stage')
    directory = stage_dir('tpcds-memory', dataset_id)
    if not begin(directory):
        return
    guard(directory)

    for limit in TPCDS_MEMORY_LIMITS_GIB[dataset_id]:
        limit_dir = directory / f'{limit}gib'
        (limit_dir / 'logs').mkdir(parents=True)

        def body():
            reasons = run_tpcds_engine(limit_dir, dataset_id, 'native_gpu', 'gpu', limit)
            if reasons:
                finish(directory, reasons)

        measure_page_cache(limit_dir, data, body)
        unverified = tpcds_unverified_queries(limit_dir / 'gpu.tsv', dataset_id)
        reasons = run_tpcds_parity(limit_dir, dataset_id, limit, unverified) if unverified else []
        reasons = reasons or check_tpcds_memory_limit(limit_dir, dataset_id, limit)
        if reasons:
            finish(directory, reasons)
    finish(directory, build_drift(load_build(), strict=True))


def cmd_server_load():
    data = tpch_data('sf100')
    directory = stage_dir('server-load')
    if not begin(directory, resumable=True):
        return
    guard(directory)
    evict_others(data)
    driver = [sys.executable, str(ROOT / 'scripts/dev/server_load_driver.py'), '--out-dir', str(directory), '--data', str(data),
              '--release-dir', str(RELEASE)]
    for step in (['stage'], ['run-all']):
        rc = subprocess.run([*driver, *step], cwd=ROOT, env=runpath_env()).returncode
        if rc != 0:
            finish(directory, [f'server_load_driver.py {step[0]} returned {rc}'] + check_server_load(directory))
    rc = subprocess.run([sys.executable, str(ROOT / 'scripts/dev/server_load_analyze.py'), '--out-dir', str(directory)], cwd=ROOT).returncode
    reasons = ([f'server_load_analyze.py returned {rc}'] if rc else []) + check_server_load(directory) + build_drift(load_build(), strict=True)
    finish(directory, reasons)


# ---------------------------------------------------------------- website stage

def load_host_facts(path):
    if path is None:
        raise SystemExit('--host-facts is required')
    facts = json.loads(Path(path).read_text())
    owned = [key for key in (*DRIVER_ENVIRONMENT_KEYS, *RETIRED_ENVIRONMENT_KEYS) if key in facts]
    if owned:
        raise SystemExit(f'{path} contains {owned}; the driver writes the first group and the page no longer carries the retired keys')
    missing = [key for key in REQUIRED_HOST_FACTS if key not in facts]
    if missing:
        raise SystemExit(f'{path} is missing {missing}')
    return facts


def hardware_mismatches(facts, probe):
    reasons = []
    for fact, measured in (('cpuThreads', probe['cpuThreads']), ('gpu', probe['gpu']), ('gpuDriver', probe['gpuDriver'])):
        if facts[fact] != measured:
            reasons.append(f'host facts {fact}={facts[fact]!r} but this host reports {measured!r}')
    return reasons


def measured_date(only=None):
    stages = []
    if only != 'tpcds':
        stages += [stage_dir(suite, dataset_id) for suite in ('tpch', 'tpch-memory') for dataset_id in TPCH_DATASETS]
    if only != 'tpch':
        stages += [stage_dir(suite, dataset_id) for suite in ('tpcds', 'tpcds-memory') for dataset_id in TPCDS_DATASETS]
    return min((stage / 'STARTED').read_text().strip() for stage in stages)[:10]


def server_load_environment(facts, environment):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import server_load_driver
    return {
        **{key: facts[key] for key in ('instanceType', 'cpu', 'cpuThreads', 'memoryGiB', 'gpu', 'gpuMemoryGB', 'gpuDriver',
                                       'cudaToolkit', 'dataFusionVersion') if key in facts},
        'measuredDate': environment['measuredAtUtcDate'],
        'sourceRevision': environment['sourceRevision'],
        'serverBinarySha256': environment['binarySha256']['algeon_server'],
        'serverBuild': 'cargo build --release -p algeon-server --bin algeon_server',
        'serverCpuThreads': len(server_load_driver.cpu_set(server_load_driver.DEFAULT_SERVER_CPUS)),
        'clientCpuThreads': len(server_load_driver.cpu_set(server_load_driver.DEFAULT_CLIENT_CPUS)),
        'cpuPathSettings': SERVER_LOAD_CPU_PATH_SETTINGS,
    }


def generator_commands(server_environment_path, data_dir):
    scripts = ROOT / 'website/scripts'
    sl = stage_dir('server-load')
    profiles = [arg for name in ('gpu-a1', 'gpu-a2', 'gpu-a3', 'cpu') for arg in ('--profile', str(sl / 'configs' / f'{name}.toml'))]
    py = sys.executable
    return [
        [py, str(scripts / 'generate_tpch_benchmark_ts.py'), '--run-dir', str(OUT), '--out', str(data_dir / 'tpchBenchmark.ts')],
        [py, str(scripts / 'generate_tpcds_benchmark_ts.py'), '--run-dir', str(OUT), '--out', str(data_dir / 'tpcdsBenchmark.ts')],
        [py, str(scripts / 'generate_server_load_benchmark_ts.py'), *profiles,
         '--streams-root', str(sl / 'streams'), '--overload-root', str(sl / 'overload'), '--reference', str(sl / 'reference/run'),
         '--environment', str(server_environment_path), '--out', str(data_dir / 'serverLoadBenchmark.ts')],
    ]


def cmd_website(host_facts_path, only=None):
    facts = load_host_facts(host_facts_path)
    directory = stage_dir('website')
    if not begin(directory):
        return
    reasons = check_all(only)
    if reasons:
        finish(directory, reasons)
    build = load_build()
    reasons = build_drift(build, strict=True) + hardware_mismatches(facts, build['hardware'])
    if reasons:
        finish(directory, reasons)
    environment = {**facts, 'sourceRevision': build['head'], 'cudfRevision': build['cudfRevision'], 'treeHash': build['treeHash'],
                   'measuredAtUtcDate': measured_date(only), 'worktreeChanges': False,
                   'binarySha256': build['binarySha256'], 'nativeLibSha256': build['nativeLibSha256']}
    (OUT / 'environment.json').write_text(json.dumps(environment, indent=1))
    server_environment_path = OUT / 'server-load-environment.json'
    commands = generator_commands(server_environment_path, ROOT / 'website/src/data')
    if only is not None:
        commands = [commands[('tpch', 'tpcds').index(only)]]
    else:
        server_environment_path.write_text(json.dumps(server_load_environment(facts, environment), indent=1))
    for cmd in commands:
        log(' '.join(cmd))
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        if rc != 0:
            finish(directory, [f'{Path(cmd[1]).name} returned {rc}'])
    finish(directory, [])


# ---------------------------------------------------------------- command line

def env_default(name, default=None):
    return os.environ.get(name, default if default is None else str(default))


def configure(args):
    global OUT, DATA
    OUT = Path(args.out_dir).resolve()
    DATA = {'tpch_sf100': args.tpch_sf100, 'tpch_sf500': args.tpch_sf500, 'tpcds_sf100': args.tpcds_sf100, 'tpcds_sf1000': args.tpcds_sf1000}
    DATA = {key: (Path(value).absolute() if value else None) for key, value in DATA.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out-dir', default=env_default('RELATIONAL_BENCH_OUT', DEFAULT_OUT), help='run directory (default: %(default)s)')
    ap.add_argument('--tpch-sf100', default=env_default('RELATIONAL_BENCH_TPCH_SF100'),
                    help=f'TPC-H SF100 Parquet directory (generate.py {GENERATION_FLAGS})')
    ap.add_argument('--tpch-sf500', default=env_default('RELATIONAL_BENCH_TPCH_SF500'),
                    help=f'TPC-H SF500 Parquet directory (generate.py {GENERATION_FLAGS})')
    ap.add_argument('--tpcds-sf100', default=env_default('RELATIONAL_BENCH_TPCDS_SF100'),
                    help=f'TPC-DS SF100 Parquet directory (generate.py {GENERATION_FLAGS})')
    ap.add_argument('--tpcds-sf1000', default=env_default('RELATIONAL_BENCH_TPCDS_SF1000'),
                    help=f'TPC-DS SF1000 Parquet directory (generate.py {GENERATION_FLAGS})')
    ap.add_argument('--host-facts', default=env_default('RELATIONAL_BENCH_HOST_FACTS'), help='JSON file with the hardware description and cpuSettings')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, text in (('build', 'clean-worktree check and release build, with hashes and a hardware probe'),
                       ('server-load', 'server_load_driver.py stage and run-all, then server_load_analyze.py'),
                       ('run-all', 'build, the dataset stages, check, server-load and website')):
        sub.add_parser(name, help=text)
    c = sub.add_parser('check', help='print every release-gate reason; exit 1 when any')
    c.add_argument('--only', choices=['tpch', 'tpcds'], help='check only the build and the stages of this suite')
    w = sub.add_parser('website', help='check, write environment.json and run the three website generators')
    w.add_argument('--only', choices=['tpch', 'tpcds'], help='check and publish only the build and the stages of this suite')
    for name, datasets, text in (('tpch', TPCH_DATASETS, 'TPC-H, one query per process'),
                                 ('tpch-memory', TPCH_DATASETS, 'TPC-H on the GPU under each memory limit'),
                                 ('tpcds', TPCDS_DATASETS, 'TPC-DS parity report and the CPU and GPU runs, all queries in one process'),
                                 ('tpcds-memory', TPCDS_DATASETS, 'TPC-DS on the GPU under each memory limit')):
        t = sub.add_parser(name, help=text)
        t.add_argument('dataset', choices=sorted(datasets))
    a = ap.parse_args()
    configure(a)
    if a.cmd == 'build':
        cmd_build()
    elif a.cmd == 'tpch':
        cmd_tpch(a.dataset)
    elif a.cmd == 'tpch-memory':
        cmd_tpch_memory(a.dataset)
    elif a.cmd == 'tpcds':
        cmd_tpcds(a.dataset)
    elif a.cmd == 'tpcds-memory':
        cmd_tpcds_memory(a.dataset)
    elif a.cmd == 'server-load':
        cmd_server_load()
    elif a.cmd == 'check':
        cmd_check(a.only)
    elif a.cmd == 'website':
        cmd_website(a.host_facts, a.only)
    elif a.cmd == 'run-all':
        missing = [name for name, path in (*DATA.items(), ('host_facts', a.host_facts)) if not path]
        if missing:
            raise SystemExit(f'run-all needs all dataset directories and --host-facts; missing {missing}')
        load_host_facts(a.host_facts)
        cmd_build()
        for dataset_id in TPCH_DATASETS:
            cmd_tpch(dataset_id)
            cmd_tpch_memory(dataset_id)
        for dataset_id in TPCDS_DATASETS:
            cmd_tpcds(dataset_id)
            cmd_tpcds_memory(dataset_id)
        cmd_server_load()
        cmd_website(a.host_facts)
        log('ALL_DONE')


if __name__ == '__main__':
    main()
