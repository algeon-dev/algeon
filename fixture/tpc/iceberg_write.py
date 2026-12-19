#!/usr/bin/env python3
"""Write TPC-H Parquet tables as Iceberg tables through PySpark and the Iceberg runtime.

`iceberg_fixture.write_iceberg_tables` runs this script under the interpreter that
has PySpark and passes a JSON job file. The job file holds catalog properties and
paths only; S3 and Glue clients take credentials from the AWS default chain of the
environment this process inherits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def table_snapshots(spark: SparkSession, table: str) -> list[dict[str, object]]:
    rows = spark.sql(f"SELECT snapshot_id, operation FROM {table}.snapshots ORDER BY committed_at").collect()
    return [{"snapshot_id": row.snapshot_id, "operation": row.operation} for row in rows]


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    catalog = job["catalog_name"]
    builder = (
        SparkSession.builder.master(job["master"])
        .appName("algeon-tpc-iceberg-fixture")
        .config("spark.driver.memory", job["driver_memory"])
        .config("spark.local.dir", job["local_dir"])
        .config("spark.ui.enabled", "false")
        # Spark's defaults, set so a site configuration cannot change them: they
        # size the read splits, and each split that holds rows becomes at least one
        # data file because an unpartitioned, unsorted Iceberg table asks for no
        # shuffle before the write.
        .config("spark.sql.files.maxPartitionBytes", str(128 * 1024 * 1024))
        .config("spark.sql.files.openCostInBytes", str(4 * 1024 * 1024))
        .config("spark.jars.packages", ",".join(job["packages"]))
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config(f"spark.sql.catalog.{catalog}", "org.apache.iceberg.spark.SparkCatalog")
    )
    for key, value in job["catalog_properties"].items():
        builder = builder.config(f"spark.sql.catalog.{catalog}.{key}", value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        namespace = f"{catalog}.{job['namespace']}"
        spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {namespace}")
        results: dict[str, dict[str, object]] = {}
        for entry in job["tables"]:
            table = f"{namespace}.{entry['name']}"
            if job["replace"]:
                spark.sql(f"DROP TABLE IF EXISTS {table} PURGE")
            frame = spark.read.parquet(entry["source"])
            split = entry.get("split")
            if split is None:
                writer = frame.writeTo(table)
                for key, value in job["table_properties"].items():
                    writer = writer.tableProperty(key, value)
                writer.create()
            else:
                # Two appends with one added optional column between them, so the
                # files of the first append lack the column and the second carry it.
                key = split["column"]
                first = frame.where(F.col(key) <= F.lit(split["threshold"]))
                second = frame.where(F.col(key) > F.lit(split["threshold"]))
                writer = first.writeTo(table)
                for prop, value in job["table_properties"].items():
                    writer = writer.tableProperty(prop, value)
                writer.create()
                added = split["added_column"]
                spark.sql(
                    f"ALTER TABLE {table} ADD COLUMN {added['name']} {added['type']} COMMENT {json.dumps(added['comment'])}"
                )
                second.withColumn(added["name"], F.expr(added["expression"]).cast(added["type"])).writeTo(table).append()
            results[entry["name"]] = {"snapshots": table_snapshots(spark, table)}
        Path(job["result_file"]).write_text(json.dumps({"spark_version": spark.version, "tables": results}, indent=2) + "\n")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
