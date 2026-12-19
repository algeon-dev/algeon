#!/usr/bin/env python3
"""Generate optimized TPC-H Parquet fixtures with tpchgen-rs, or write a raw directory into an Iceberg catalog."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tpc"))

from iceberg_fixture import (
    GENERATION_OPTIONS,
    ICEBERG_OPTIONS,
    changed_options,
    resolve_catalog,
    write_iceberg_fixture,
)
from parquet_layout import (
    DEFAULT_ROW_GROUP_BYTES,
    TPCHGEN_WRITER,
    TableLayout,
    check_spark_writer,
    optimize_layout,
    parse_scales,
    print_summary,
    record_tpchgen_layout,
    replace_with_empty_dir,
    resolve_output_dir,
    run,
    scale_label,
    verify_layout,
)


TPCH_TABLES = (
    TableLayout("customer", ("c_nationkey", "c_custkey")),
    TableLayout("lineitem", ("l_shipdate", "l_receiptdate", "l_commitdate", "l_orderkey", "l_linenumber")),
    TableLayout("nation", ("n_regionkey", "n_nationkey")),
    TableLayout("orders", ("o_orderdate", "o_orderkey", "o_custkey")),
    TableLayout("part", ("p_brand", "p_type", "p_size", "p_partkey")),
    TableLayout("partsupp", ("ps_partkey", "ps_suppkey")),
    TableLayout("region", ("r_regionkey",)),
    TableLayout("supplier", ("s_nationkey", "s_suppkey")),
)


# Per-scale table row counts, shared with the Rust TPC-H benchmark's dataset
# validation. Lineitem rows are the sum of tpchgen's 1-to-7 lines-per-order draws
# over the 1,500,000 * SF orders, so they are not a multiple of the scale factor.
TPCH_EXPECTED_ROWS: dict[str, dict[str, int]] = json.loads(
    Path(__file__).resolve().with_name("expected_rows.json").read_text()
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="append", help="Scale factor to generate; repeat for multiple scales")
    parser.add_argument("--out", type=Path, help="Output parquet directory for a single scale")
    parser.add_argument("--out-root", type=Path, help="Root containing sfN/parquet output directories")
    parser.add_argument("--variant", choices=("raw", "optimized", "both"), default="optimized")
    parser.add_argument("--force", action="store_true", help="Replace existing output directories")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip Parquet metadata verification; --variant raw output then has no _generation.json "
        "and Iceberg output no manifest",
    )
    parser.add_argument("--row-group-bytes", type=int, default=DEFAULT_ROW_GROUP_BYTES)
    parser.add_argument("--compression", default="SNAPPY")
    parser.add_argument("--tpchgen-root", type=Path, default=Path.home() / "code" / "tpchgen-rs")
    parser.add_argument("--profile", choices=("debug", "release"), default="release")
    parser.add_argument("--num-threads", type=int, default=32)
    parser.add_argument("--parts", type=int, help="Generate partitioned raw TPC-H tables before optimization")
    parser.add_argument(
        "--optimize-engine",
        choices=("spark", "duckdb", "pyarrow"),
        default="spark",
        help="spark: DuckDB sorts and Spark writes each file with parquet-java (default)",
    )
    parser.add_argument(
        "--unsorted",
        action="store_true",
        help="Keep tpchgen's row order instead of sorting by the pruning keys; needs the spark engine",
    )
    parser.add_argument(
        "--spark-python",
        default=os.environ.get("ALGEON_SPARK_PYTHON", sys.executable),
        help="Python interpreter with PySpark for the spark engine (default: $ALGEON_SPARK_PYTHON or this interpreter)",
    )
    parser.add_argument("--staging-root", type=Path, help="Root for temporary raw parquet staging and Iceberg work files")
    iceberg = parser.add_argument_group(
        "Iceberg output", "Write a verified --variant raw directory into an Iceberg catalog instead of generating Parquet"
    )
    iceberg.add_argument("--iceberg-catalog", choices=("rest", "glue"), help="Catalog kind; selects the Iceberg output")
    iceberg.add_argument("--source-parquet", type=Path, help="Raw tpchgen directory with _generation.json to read")
    iceberg.add_argument("--iceberg-uri", help="REST catalog URI")
    iceberg.add_argument("--iceberg-warehouse", help="Glue: s3://bucket/prefix for table locations; REST: optional warehouse")
    iceberg.add_argument("--iceberg-namespace", help="Namespace to write (default: tpch_sfN, tpch_sfN_evolved with --evolve-lineitem)")
    iceberg.add_argument("--s3-endpoint", help="S3-compatible endpoint, addressed path-style (default: AWS S3)")
    iceberg.add_argument("--glue-endpoint", help="Glue API endpoint (default: AWS Glue in the region)")
    iceberg.add_argument(
        "--evolve-lineitem", action="store_true", help="Write lineitem in two appends with one column added between them"
    )
    iceberg.add_argument("--spark-cores", type=int, default=os.cpu_count(), help="Spark local[N] cores (default: all)")
    iceberg.add_argument(
        "--iceberg-manifest",
        type=Path,
        help="Manifest path (default: fixture/tpc-h/data/iceberg/<catalog>-<namespace>.json)",
    )
    iceberg.add_argument(
        "--pyiceberg-python",
        default=os.environ.get("ALGEON_PYICEBERG_PYTHON", sys.executable),
        help="Python interpreter with PyIceberg for verification (default: $ALGEON_PYICEBERG_PYTHON or this interpreter)",
    )
    args = parser.parse_args()

    defaults = {dest: parser.get_default(dest) for dest, _ in (*ICEBERG_OPTIONS, *GENERATION_OPTIONS)}
    if args.iceberg_catalog is None:
        iceberg_only = changed_options(args, defaults, ICEBERG_OPTIONS)
        if iceberg_only:
            parser.error(f"these options need --iceberg-catalog: {', '.join(iceberg_only)}")
    else:
        generation = changed_options(args, defaults, GENERATION_OPTIONS)
        if generation:
            parser.error(f"--iceberg-catalog reads --source-parquet and does not generate; remove {', '.join(generation)}")
        if args.source_parquet is None:
            parser.error("--iceberg-catalog needs --source-parquet")
        if args.spark_cores is None or args.spark_cores < 1:
            parser.error("--spark-cores must be at least 1")
        try:
            catalog = resolve_catalog(
                kind=args.iceberg_catalog,
                uri=args.iceberg_uri,
                warehouse=args.iceberg_warehouse,
                s3_endpoint=args.s3_endpoint,
                glue_endpoint=args.glue_endpoint,
                environ=os.environ,
            )
        except ValueError as error:
            parser.error(str(error))
        try:
            write_iceberg_fixture(
                source_dir=args.source_parquet,
                layouts=TPCH_TABLES,
                catalog=catalog,
                namespace=args.iceberg_namespace,
                evolve_lineitem=args.evolve_lineitem,
                manifest_path=args.iceberg_manifest,
                fixture_data=Path(__file__).resolve().with_name("data"),
                expected_rows=TPCH_EXPECTED_ROWS,
                replace=args.force,
                verify=not args.no_verify,
                cores=args.spark_cores,
                spark_python=args.spark_python,
                pyiceberg_python=args.pyiceberg_python,
                staging_root=args.staging_root,
            )
        except (ValueError, RuntimeError) as error:
            parser.exit(2, f"{parser.prog}: error: {error}\n")
        return

    scales = parse_scales(args.scale)
    if args.out is not None and len(scales) != 1:
        parser.error("--out can only be used with exactly one --scale")
    if args.unsorted and args.optimize_engine != "spark":
        parser.error("--unsorted needs --optimize-engine spark")
    if args.optimize_engine == "spark" and args.variant != "raw":
        try:
            check_spark_writer(args.spark_python)
        except RuntimeError as error:
            parser.exit(2, f"{parser.prog}: error: {error}\n")

    cli = args.tpchgen_root / "target" / args.profile / "tpcgen-cli"
    if not cli.exists():
        build_cmd = ["cargo", "build", "-p", "tpcgen-cli"]
        if args.profile == "release":
            build_cmd.append("--release")
        run(build_cmd, cwd=args.tpchgen_root)
    if not cli.exists():
        raise FileNotFoundError(f"missing tpcgen-cli at {cli}")

    generated_outputs: list[Path] = []
    for scale in scales:
        output_dir = resolve_output_dir(workload="tpch", scale=scale, out=args.out, out_root=args.out_root)
        staging_root = (
            args.staging_root / "tpch" / scale_label(scale)
            if args.staging_root is not None
            else output_dir.parent / ".staging"
        )
        raw_dir = output_dir if args.variant == "raw" else staging_root / "raw"
        replace_with_empty_dir(raw_dir, force=args.force if args.variant == "raw" else True)

        cmd = [
            str(cli),
            "tpch",
            "parquet",
            "--scale-factor",
            str(scale),
            "--output-dir",
            str(raw_dir),
            "--compression",
            args.compression.upper(),
            "--row-group-bytes",
            str(args.row_group_bytes),
            "--num-threads",
            str(args.num_threads),
            "--no-progress",
        ]
        if args.parts is not None:
            cmd.extend(["--parts", str(args.parts)])
        run(cmd, cwd=args.tpchgen_root)

        if args.variant == "raw":
            if not args.no_verify:
                verify_layout(
                    output_dir=output_dir,
                    layouts=TPCH_TABLES,
                    compression=args.compression,
                    require_sorted=False,
                    expected_rows=TPCH_EXPECTED_ROWS.get(scale_label(scale)),
                    writer=TPCHGEN_WRITER,
                )
                record_tpchgen_layout(
                    output_dir=output_dir,
                    layouts=TPCH_TABLES,
                    row_group_bytes=args.row_group_bytes,
                    compression=args.compression,
                    scale=scale,
                )
            generated_outputs.append(output_dir)
            continue

        if args.variant == "both":
            raw_output = output_dir.parent / "raw_parquet"
            replace_with_empty_dir(raw_output, force=args.force)
            shutil.rmtree(raw_output)
            shutil.copytree(raw_dir, raw_output)

        optimize_layout(
            raw_dir=raw_dir,
            output_dir=output_dir,
            layouts=TPCH_TABLES,
            row_group_bytes=args.row_group_bytes,
            compression=args.compression,
            force=args.force,
            scale=scale,
            engine=args.optimize_engine,
            sort_rows=not args.unsorted,
            spark_python=args.spark_python,
        )
        if not args.no_verify:
            verify_layout(
                output_dir=output_dir,
                layouts=TPCH_TABLES,
                compression=args.compression,
                require_sorted=not args.unsorted,
                expected_rows=TPCH_EXPECTED_ROWS.get(scale_label(scale)),
                writer=args.optimize_engine,
            )
        if staging_root.exists():
            shutil.rmtree(staging_root)
        generated_outputs.append(output_dir)

    print_summary(generated_outputs)


if __name__ == "__main__":
    main()
