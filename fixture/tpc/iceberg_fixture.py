#!/usr/bin/env python3
"""Write verified tpchgen Parquet tables into an Iceberg catalog and record a manifest.

Spark with the Iceberg runtime writes the tables (`iceberg_write.py`), PyIceberg
describes and counts them (`iceberg_inspect.py`), and this module checks the
results and assembles the manifest. Job files hold catalog properties and paths;
credentials stay in the AWS default chain of the calling environment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import pyarrow.parquet as pq

from parquet_layout import (
    SPARK_VERSION,
    TPCHGEN_WRITER,
    TableLayout,
    available_memory_bytes,
    check_spark_writer,
    run,
    scale_label,
)


# The Iceberg runtime Spark resolves from Maven Central through spark.jars.packages.
# 1.10.1 is also the version of the local REST catalog image
# (crates/tools/fixtures/iceberg-local/compose.yaml).
ICEBERG_VERSION = "1.10.1"
ICEBERG_SPARK_PACKAGES = (
    f"org.apache.iceberg:iceberg-spark-runtime-{SPARK_VERSION.rsplit('.', 1)[0]}_2.13:{ICEBERG_VERSION}",
    f"org.apache.iceberg:iceberg-aws-bundle:{ICEBERG_VERSION}",
)
# Iceberg's writer defaults, set as table properties at creation so catalog-level
# table defaults cannot change them. format-version is stated because newer Iceberg
# releases may create tables of a later format by default.
ICEBERG_TABLE_PROPERTIES = {
    "format-version": "2",
    "write.parquet.compression-codec": "zstd",
    "write.target-file-size-bytes": str(512 * 1024 * 1024),
    "write.parquet.row-group-size-bytes": str(128 * 1024 * 1024),
}
PYICEBERG_VERSION = "0.12.0"
PYICEBERG_INSTALL_HINT = (
    f'install it with `pip install "pyiceberg[pyarrow,glue]=={PYICEBERG_VERSION}"` in its own environment '
    "and pass --pyiceberg-python or set ALGEON_PYICEBERG_PYTHON to that interpreter"
)
ICEBERG_WRITE_SCRIPT = Path(__file__).resolve().with_name("iceberg_write.py")
ICEBERG_INSPECT_SCRIPT = Path(__file__).resolve().with_name("iceberg_inspect.py")
SPARK_CATALOG_NAME = "algeon"
# Local mode runs every task in the driver JVM. A quarter of the memory the host
# reports as available leaves room for co-tenant jobs; the cap is far above what
# one 128 MiB row-group buffer per core needs.
SPARK_DRIVER_MEMORY_FRACTION = 0.25
SPARK_DRIVER_MEMORY_MIN_GIB = 4
SPARK_DRIVER_MEMORY_MAX_GIB = 64

# The evolved variant writes lineitem in two appends split on this column and adds
# one optional column between them. TPC-H queries never read the added column.
EVOLVED_TABLE = "lineitem"
EVOLVED_SPLIT_COLUMN = "l_orderkey"
EVOLVED_ADDED_COLUMN = {
    "name": "l_receipt_lag",
    "type": "int",
    "expression": "datediff(l_receiptdate, l_shipdate)",
    "comment": "Days from l_shipdate to l_receiptdate; added between the two lineitem appends",
}

# generate.py options that only the Iceberg output reads, and the generation
# options it rejects, as (argparse dest, flag).
ICEBERG_OPTIONS = (
    ("source_parquet", "--source-parquet"),
    ("iceberg_uri", "--iceberg-uri"),
    ("iceberg_warehouse", "--iceberg-warehouse"),
    ("iceberg_namespace", "--iceberg-namespace"),
    ("s3_endpoint", "--s3-endpoint"),
    ("glue_endpoint", "--glue-endpoint"),
    ("evolve_lineitem", "--evolve-lineitem"),
    ("spark_cores", "--spark-cores"),
    ("iceberg_manifest", "--iceberg-manifest"),
)
GENERATION_OPTIONS = (
    ("scale", "--scale"),
    ("out", "--out"),
    ("out_root", "--out-root"),
    ("variant", "--variant"),
    ("row_group_bytes", "--row-group-bytes"),
    ("compression", "--compression"),
    ("tpchgen_root", "--tpchgen-root"),
    ("profile", "--profile"),
    ("num_threads", "--num-threads"),
    ("parts", "--parts"),
    ("optimize_engine", "--optimize-engine"),
    ("unsorted", "--unsorted"),
)


@dataclass(frozen=True)
class IcebergCatalog:
    """Where the tables go. Holds no credentials, so it can be logged and recorded."""

    kind: str
    uri: str | None = None
    warehouse: str | None = None
    region: str | None = None
    s3_endpoint: str | None = None
    glue_endpoint: str | None = None

    def record(self) -> dict[str, object]:
        return {key: value for key, value in self.__dict__.items() if value is not None}


def changed_options(args: object, defaults: Mapping[str, object], options: Sequence[tuple[str, str]]) -> list[str]:
    """Flags among `options` whose parsed value differs from the parser default."""
    return [flag for dest, flag in options if getattr(args, dest) != defaults[dest]]


def resolve_catalog(
    *,
    kind: str,
    uri: str | None,
    warehouse: str | None,
    s3_endpoint: str | None,
    glue_endpoint: str | None,
    environ: Mapping[str, str],
) -> IcebergCatalog:
    """Validate the catalog options; the region comes from AWS_REGION or AWS_DEFAULT_REGION."""
    region = environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION") or None
    if kind == "rest":
        if uri is None:
            raise ValueError("--iceberg-catalog rest needs --iceberg-uri")
        if glue_endpoint is not None:
            raise ValueError("--glue-endpoint needs --iceberg-catalog glue")
    elif kind == "glue":
        if uri is not None:
            raise ValueError("--iceberg-uri needs --iceberg-catalog rest; Glue is addressed by region")
        if warehouse is None or not warehouse.startswith("s3://"):
            raise ValueError("--iceberg-catalog glue needs --iceberg-warehouse s3://bucket/prefix")
        if region is None:
            raise ValueError("--iceberg-catalog glue needs AWS_REGION (or AWS_DEFAULT_REGION) in the environment")
    else:
        raise ValueError(f"unsupported Iceberg catalog kind: {kind}")
    return IcebergCatalog(
        kind=kind, uri=uri, warehouse=warehouse, region=region, s3_endpoint=s3_endpoint, glue_endpoint=glue_endpoint
    )


def spark_catalog_properties(catalog: IcebergCatalog) -> dict[str, str]:
    """Properties of the Spark catalog `spark.sql.catalog.<name>`, without credentials."""
    if catalog.kind == "rest":
        properties = {"type": "rest", "uri": str(catalog.uri)}
    else:
        properties = {"catalog-impl": "org.apache.iceberg.aws.glue.GlueCatalog"}
    if catalog.warehouse is not None:
        properties["warehouse"] = catalog.warehouse
    properties["io-impl"] = "org.apache.iceberg.aws.s3.S3FileIO"
    if catalog.region is not None:
        properties["client.region"] = catalog.region
    if catalog.s3_endpoint is not None:
        properties["s3.endpoint"] = catalog.s3_endpoint
        properties["s3.path-style-access"] = "true"
    if catalog.glue_endpoint is not None:
        properties["glue.endpoint"] = catalog.glue_endpoint
    return properties


def pyiceberg_catalog_properties(catalog: IcebergCatalog) -> dict[str, str]:
    """Properties of the PyIceberg catalog, without credentials."""
    properties = {"type": catalog.kind}
    if catalog.uri is not None:
        properties["uri"] = catalog.uri
    if catalog.warehouse is not None:
        properties["warehouse"] = catalog.warehouse
    if catalog.region is not None:
        properties["s3.region"] = catalog.region
        if catalog.kind == "glue":
            properties["glue.region"] = catalog.region
    if catalog.s3_endpoint is not None:
        # pyarrow's S3 filesystem addresses a custom endpoint path-style.
        properties["s3.endpoint"] = catalog.s3_endpoint
    if catalog.glue_endpoint is not None:
        properties["glue.endpoint"] = catalog.glue_endpoint
    return properties


def default_namespace(scale: float, *, evolve_lineitem: bool) -> str:
    return f"tpch_{scale_label(scale)}" + ("_evolved" if evolve_lineitem else "")


def default_manifest_path(fixture_data: Path, catalog: IcebergCatalog, namespace: str) -> Path:
    return fixture_data / "iceberg" / f"{catalog.kind}-{namespace}.json"


def spark_driver_memory(available_bytes: int) -> str:
    gib = int(available_bytes * SPARK_DRIVER_MEMORY_FRACTION) // 2**30
    return f"{max(SPARK_DRIVER_MEMORY_MIN_GIB, min(SPARK_DRIVER_MEMORY_MAX_GIB, gib))}g"


def split_threshold(min_key: int, max_key: int) -> int:
    """Largest split-column value of the first append: the midpoint of the key range.

    tpchgen draws 1 to 7 lines for each order key and spreads the keys evenly over
    the range, so the midpoint splits lineitem into two halves of about equal rows.
    """
    if min_key > max_key:
        raise ValueError(f"empty key range {min_key}..{max_key}")
    return (min_key + max_key) // 2


def column_range(file: Path, column: str) -> tuple[int, int]:
    """Min and max of `column` over the row-group statistics of `file`."""
    metadata = pq.ParquetFile(file).metadata
    index = metadata.schema.names.index(column)
    stats = [metadata.row_group(rg).column(index).statistics for rg in range(metadata.num_row_groups)]
    if not stats or any(stat is None or not stat.has_min_max for stat in stats):
        raise RuntimeError(f"{file} has no min/max statistics for {column}")
    return min(stat.min for stat in stats), max(stat.max for stat in stats)


def read_source(source_dir: Path, layouts: Sequence[TableLayout]) -> dict[str, object]:
    """Facts of a verified raw tpchgen directory: its `_generation.json` and each table's footer."""
    manifest_file = source_dir / "_generation.json"
    if not manifest_file.exists():
        raise ValueError(f"{source_dir} has no _generation.json; generate it with --variant raw and verification")
    generation = json.loads(manifest_file.read_text())
    if generation.get("writer") != TPCHGEN_WRITER or generation.get("layout") != "single_file_per_table_unsorted":
        raise ValueError(
            f"{source_dir} was written by {generation.get('writer')!r} as {generation.get('layout')!r}; "
            f"the Iceberg output reads {TPCHGEN_WRITER} single_file_per_table_unsorted directories"
        )
    expected = sorted(layout.name for layout in layouts)
    recorded = sorted(table["name"] for table in generation["tables"])
    if recorded != expected:
        raise ValueError(f"{manifest_file} lists tables {recorded}, expected {expected}")
    tables = {}
    for name in expected:
        file = source_dir / f"{name}.parquet"
        metadata = pq.ParquetFile(file).metadata
        tables[name] = {"bytes": file.stat().st_size, "rows": metadata.num_rows, "row_groups": metadata.num_row_groups}
    return {
        "directory": str(source_dir.resolve()),
        "generation": {key: value for key, value in generation.items() if key != "tables"},
        "tables": tables,
    }


def evolution_plan(source_dir: Path) -> dict[str, object]:
    min_key, max_key = column_range(source_dir / f"{EVOLVED_TABLE}.parquet", EVOLVED_SPLIT_COLUMN)
    return {
        "table": EVOLVED_TABLE,
        "split_column": EVOLVED_SPLIT_COLUMN,
        "rule": f"the first append holds the rows with {EVOLVED_SPLIT_COLUMN} <= threshold, "
        f"threshold = (min + max) // 2 over the source footer statistics",
        "source_min": min_key,
        "source_max": max_key,
        "threshold": split_threshold(min_key, max_key),
        "added_column": dict(EVOLVED_ADDED_COLUMN),
    }


def spark_job(
    *,
    catalog: IcebergCatalog,
    namespace: str,
    source_dir: Path,
    layouts: Sequence[TableLayout],
    evolution: dict[str, object] | None,
    replace: bool,
    cores: int,
    driver_memory: str,
    work_dir: Path,
) -> dict[str, object]:
    tables = []
    for layout in layouts:
        entry: dict[str, object] = {"name": layout.name, "source": str(source_dir / f"{layout.name}.parquet")}
        if evolution is not None and evolution["table"] == layout.name:
            entry["split"] = {
                "column": evolution["split_column"],
                "threshold": evolution["threshold"],
                "added_column": evolution["added_column"],
            }
        tables.append(entry)
    return {
        "master": f"local[{cores}]",
        "driver_memory": driver_memory,
        "local_dir": str(work_dir / "spark-local"),
        "packages": list(ICEBERG_SPARK_PACKAGES),
        "catalog_name": SPARK_CATALOG_NAME,
        "catalog_properties": spark_catalog_properties(catalog),
        "namespace": namespace,
        "replace": replace,
        "table_properties": dict(ICEBERG_TABLE_PROPERTIES),
        "tables": tables,
        "result_file": str(work_dir / "spark-result.json"),
    }


def inspect_job(
    *, catalog: IcebergCatalog, namespace: str, layouts: Sequence[TableLayout], evolution: dict[str, object] | None, work_dir: Path
) -> dict[str, object]:
    job: dict[str, object] = {
        "catalog_properties": pyiceberg_catalog_properties(catalog),
        "namespace": namespace,
        "tables": [layout.name for layout in layouts],
        "result_file": str(work_dir / "inspect-result.json"),
    }
    if evolution is not None:
        job["evolution"] = {
            "table": evolution["table"],
            "split_column": evolution["split_column"],
            "threshold": evolution["threshold"],
            "added_column": evolution["added_column"]["name"],
        }
    return job


def check_pyiceberg_reader(python: str) -> None:
    """Fail before any write when `python` cannot run the pinned PyIceberg verifier."""
    try:
        probe = subprocess.run([python, "-c", "import pyiceberg, pyarrow; print(pyiceberg.__version__)"], capture_output=True, text=True)
    except OSError as error:
        raise RuntimeError(f"cannot run PyIceberg interpreter {python}: {error}; {PYICEBERG_INSTALL_HINT}") from error
    version = probe.stdout.strip().splitlines()[-1] if probe.returncode == 0 and probe.stdout.strip() else ""
    if version != PYICEBERG_VERSION:
        found = f"PyIceberg {version}" if version else "no PyIceberg with pyarrow"
        raise RuntimeError(f"{python} has {found}; the fixture pins {PYICEBERG_VERSION}; {PYICEBERG_INSTALL_HINT}")


def parquet_java_version(created_by: str) -> str:
    prefix = "parquet-mr version "
    if not created_by.startswith(prefix):
        raise RuntimeError(f"data file written by {created_by!r}, expected parquet-mr")
    return created_by[len(prefix) :].split(" ", 1)[0]


def table_facts(name: str, inspected: Mapping[str, object], spark_snapshots: Sequence[int]) -> dict[str, object]:
    """Check one inspected table against its data files and Spark's commits; return its manifest entry."""
    files = inspected["data_files"]
    if not files:
        raise RuntimeError(f"{name} has no data files")
    if inspected["delete_files"]:
        raise RuntimeError(f"{name} has {inspected['delete_files']} delete files")
    for file in files:
        if file["footer"]["rows"] != file["record_count"]:
            raise RuntimeError(f"{file['path']} footer has {file['footer']['rows']} rows, the manifest {file['record_count']}")
    snapshot_ids = [snapshot["snapshot_id"] for snapshot in inspected["snapshots"]]
    if snapshot_ids != list(spark_snapshots) or inspected["current_snapshot_id"] != snapshot_ids[-1]:
        raise RuntimeError(f"{name} has snapshots {snapshot_ids}, Spark committed {list(spark_snapshots)}")
    rows = sum(file["record_count"] for file in files)
    if inspected["scan"]["rows"] != rows:
        raise RuntimeError(f"PyIceberg scanned {inspected['scan']['rows']} rows of {name}, its data files hold {rows}")
    return {
        "name": name,
        "metadata_location": inspected["metadata_location"],
        "format_version": inspected["format_version"],
        "properties": inspected["properties"],
        "snapshots": [{"snapshot_id": s["snapshot_id"], "operation": s["operation"]} for s in inspected["snapshots"]],
        "current_snapshot_id": inspected["current_snapshot_id"],
        "schema_id": inspected["schema_id"],
        "data_files": len(files),
        "data_bytes": sum(file["size"] for file in files),
        "rows": rows,
        "row_groups": sum(file["footer"]["row_groups"] for file in files),
    }


def evolution_facts(evolution: Mapping[str, object], inspected: Mapping[str, object]) -> dict[str, object]:
    """Check that the first append's files lack the added column and the second's carry it."""
    added = evolution["added_column"]["name"]
    threshold = evolution["threshold"]
    first = [file for file in inspected["data_files"] if added not in file["footer"]["columns"]]
    second = [file for file in inspected["data_files"] if added in file["footer"]["columns"]]
    if not first or not second:
        raise RuntimeError(f"{evolution['table']} has {len(first)} files without {added} and {len(second)} with it; expected both")
    if max(file["footer"]["split_max"] for file in first) > threshold or min(file["footer"]["split_min"] for file in second) <= threshold:
        raise RuntimeError(f"{evolution['table']} files do not split at {evolution['split_column']} = {threshold}")
    first_rows = sum(file["record_count"] for file in first)
    scan = inspected["scan"]
    if scan["added_column_nulls"] != first_rows or scan["rows_at_or_below_threshold"] != first_rows:
        raise RuntimeError(
            f"PyIceberg read {scan['added_column_nulls']} NULL {added} values and {scan['rows_at_or_below_threshold']} rows "
            f"at or below the threshold; the first append's files hold {first_rows} rows"
        )
    field = inspected["schema"][-1]
    if field["name"] != added or field["required"]:
        raise RuntimeError(f"{evolution['table']} schema ends with {field}, expected optional {added}")
    return {
        **evolution,
        "added_field_id": field["id"],
        "first_append": {"data_files": len(first), "rows": first_rows},
        "second_append": {"data_files": len(second), "rows": sum(file["record_count"] for file in second)},
    }


def assemble_manifest(
    *,
    source: Mapping[str, object],
    catalog: IcebergCatalog,
    namespace: str,
    spark_master: str,
    spark_result: Mapping[str, object],
    inspected: Mapping[str, object],
    evolution: Mapping[str, object] | None,
    expected_rows: Mapping[str, int] | None,
) -> dict[str, object]:
    """Check the written tables and return the manifest; raise on the first disagreement."""
    tables = []
    java_versions = set()
    for name in sorted(source["tables"]):
        snapshots = [snapshot["snapshot_id"] for snapshot in spark_result["tables"][name]["snapshots"]]
        entry = table_facts(name, inspected["tables"][name], snapshots)
        expected_snapshots = 2 if evolution is not None and evolution["table"] == name else 1
        if len(entry["snapshots"]) != expected_snapshots:
            raise RuntimeError(f"{name} has {len(entry['snapshots'])} snapshots, expected {expected_snapshots}")
        if entry["format_version"] != int(ICEBERG_TABLE_PROPERTIES["format-version"]):
            raise RuntimeError(f"{name} has format version {entry['format_version']}")
        source_rows = source["tables"][name]["rows"]
        if entry["rows"] != source_rows:
            raise RuntimeError(f"{name} has {entry['rows']} rows, the source file {source_rows}")
        if expected_rows is not None and entry["rows"] != expected_rows[name]:
            raise RuntimeError(f"{name} has {entry['rows']} rows, expected {expected_rows[name]}")
        java_versions.update(parquet_java_version(file["footer"]["created_by"]) for file in inspected["tables"][name]["data_files"])
        tables.append(entry)
    if len(java_versions) != 1:
        raise RuntimeError(f"data files were written by parquet-java {sorted(java_versions)}")
    manifest: dict[str, object] = {
        "layout": "iceberg_unpartitioned" if evolution is None else "iceberg_unpartitioned_lineitem_added_column",
        "scale_factor": source["generation"]["scale_factor"],
        "writer": "spark-iceberg",
        "spark_version": spark_result["spark_version"],
        "iceberg_version": ICEBERG_VERSION,
        "parquet_java_version": java_versions.pop(),
        "spark_master": spark_master,
        "table_properties_set": dict(ICEBERG_TABLE_PROPERTIES),
        "source": dict(source),
        "catalog": catalog.record(),
        "namespace": namespace,
        "verification": {
            "reader": inspected["reader"],
            "pyiceberg_version": inspected["pyiceberg_version"],
            "pyarrow_version": inspected["pyarrow_version"],
            "expected_rows": expected_rows is not None,
        },
        "tables": tables,
    }
    if evolution is not None:
        manifest["evolution"] = evolution_facts(evolution, inspected["tables"][evolution["table"]])
    return manifest


def write_iceberg_fixture(
    *,
    source_dir: Path,
    layouts: Sequence[TableLayout],
    catalog: IcebergCatalog,
    namespace: str | None,
    evolve_lineitem: bool,
    manifest_path: Path | None,
    fixture_data: Path,
    expected_rows: Mapping[str, Mapping[str, int]],
    replace: bool,
    verify: bool,
    cores: int,
    spark_python: str,
    pyiceberg_python: str,
    staging_root: Path | None,
) -> Path | None:
    """Write the tables, then unless `verify` is false check them and write the manifest; return its path."""
    source = read_source(source_dir, layouts)
    scale = float(source["generation"]["scale_factor"])
    namespace = namespace or default_namespace(scale, evolve_lineitem=evolve_lineitem)
    manifest_path = manifest_path or default_manifest_path(fixture_data, catalog, namespace)
    check_spark_writer(spark_python)
    if verify:
        check_pyiceberg_reader(pyiceberg_python)
    evolution = evolution_plan(source_dir) if evolve_lineitem else None
    work_parent = staging_root if staging_root is not None else manifest_path.parent
    work_parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=".iceberg-work.", dir=work_parent))
    try:
        job = spark_job(
            catalog=catalog,
            namespace=namespace,
            source_dir=source_dir,
            layouts=layouts,
            evolution=evolution,
            replace=replace,
            cores=cores,
            driver_memory=spark_driver_memory(available_memory_bytes()),
            work_dir=work_dir,
        )
        job_file = work_dir / "spark-job.json"
        job_file.write_text(json.dumps(job, indent=2) + "\n")
        started = time.monotonic()
        run([spark_python, str(ICEBERG_WRITE_SCRIPT), str(job_file)])
        print(f"Spark wrote {len(layouts)} tables to {namespace} in {time.monotonic() - started:.0f} s", file=sys.stderr)
        spark_result = json.loads(Path(job["result_file"]).read_text())
        if not verify:
            return None
        inspect = inspect_job(catalog=catalog, namespace=namespace, layouts=layouts, evolution=evolution, work_dir=work_dir)
        inspect_file = work_dir / "inspect-job.json"
        inspect_file.write_text(json.dumps(inspect, indent=2) + "\n")
        started = time.monotonic()
        run([pyiceberg_python, "-I", str(ICEBERG_INSPECT_SCRIPT), str(inspect_file)])
        print(f"PyIceberg described and scanned {namespace} in {time.monotonic() - started:.0f} s", file=sys.stderr)
        manifest = assemble_manifest(
            source=source,
            catalog=catalog,
            namespace=namespace,
            spark_master=str(job["master"]),
            spark_result=spark_result,
            inspected=json.loads(Path(inspect["result_file"]).read_text()),
            evolution=evolution,
            expected_rows=expected_rows.get(scale_label(scale)),
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        staged = manifest_path.with_name(f".{manifest_path.name}.tmp")
        staged.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(staged, manifest_path)
        summary = ", ".join(f"{t['name']} {t['data_files']} files {t['row_groups']} row groups" for t in manifest["tables"])
        print(f"verified {len(manifest['tables'])} Iceberg tables in {namespace}: {summary}; manifest {manifest_path}", file=sys.stderr)
        return manifest_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
