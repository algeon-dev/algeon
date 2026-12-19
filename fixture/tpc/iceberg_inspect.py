#!/usr/bin/env python3
"""Describe and count Iceberg tables with PyIceberg, a reader independent of Spark.

`iceberg_fixture.write_iceberg_fixture` runs this script under the interpreter that
has PyIceberg and passes a JSON job file. For each table the script reports what
the catalog returns (metadata location, format version, properties, snapshots,
schema), each current data file with its footer facts, and the rows a PyIceberg
scan returns. The generator checks these facts; this script only collects them.
Credentials come from the AWS default chain of the inherited environment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyiceberg
from pyiceberg.catalog import load_catalog


def footer_facts(table, path: str, split_column: str | None) -> dict[str, object]:
    with table.io.new_input(path).open() as handle:
        metadata = pq.ParquetFile(handle).metadata
    facts: dict[str, object] = {
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "created_by": metadata.created_by,
        "columns": [metadata.schema.column(index).name for index in range(metadata.num_columns)],
    }
    if split_column is not None:
        index = facts["columns"].index(split_column)
        stats = [metadata.row_group(rg).column(index).statistics for rg in range(metadata.num_row_groups)]
        if any(stat is None or not stat.has_min_max for stat in stats):
            raise RuntimeError(f"{path} has no min/max statistics for {split_column}")
        facts["split_min"] = min(stat.min for stat in stats)
        facts["split_max"] = max(stat.max for stat in stats)
    return facts


def scan_counts(table, columns: list[str], evolution: dict[str, object] | None) -> dict[str, int]:
    counts = {"rows": 0}
    if evolution is not None:
        counts["added_column_nulls"] = 0
        counts["rows_at_or_below_threshold"] = 0
    for batch in table.scan(selected_fields=tuple(columns)).to_arrow_batch_reader():
        counts["rows"] += batch.num_rows
        if evolution is not None:
            counts["added_column_nulls"] += batch.column(evolution["added_column"]).null_count
            at_or_below = pc.less_equal(batch.column(evolution["split_column"]), evolution["threshold"])
            counts["rows_at_or_below_threshold"] += pc.sum(at_or_below).as_py() or 0
    return counts


def describe_table(catalog, namespace: str, name: str, evolution: dict[str, object] | None) -> dict[str, object]:
    table = catalog.load_table((namespace, name))
    metadata = table.metadata
    split_column = evolution["split_column"] if evolution is not None else None
    data_files = []
    delete_files = 0
    for task in table.scan().plan_files():
        delete_files += len(task.delete_files)
        file = task.file
        data_files.append(
            {
                "path": file.file_path,
                "size": file.file_size_in_bytes,
                "record_count": file.record_count,
                "footer": footer_facts(table, file.file_path, split_column),
            }
        )
    schema = table.schema()
    if evolution is not None:
        columns = [evolution["split_column"], evolution["added_column"]]
    else:
        columns = [schema.fields[0].name]
    return {
        "metadata_location": table.metadata_location,
        "format_version": metadata.format_version,
        "properties": dict(table.properties),
        "current_snapshot_id": metadata.current_snapshot_id,
        "snapshots": [
            {
                "snapshot_id": snapshot.snapshot_id,
                "parent_snapshot_id": snapshot.parent_snapshot_id,
                "operation": snapshot.summary.operation.value if snapshot.summary is not None else None,
                "schema_id": snapshot.schema_id,
            }
            for snapshot in metadata.snapshots
        ],
        "schema_id": schema.schema_id,
        "schema": [
            {"id": field.field_id, "name": field.name, "type": str(field.field_type), "required": field.required}
            for field in schema.fields
        ],
        "data_files": data_files,
        "delete_files": delete_files,
        "scan": scan_counts(table, columns, evolution),
    }


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    catalog = load_catalog("algeon", **job["catalog_properties"])
    evolution = job.get("evolution")
    tables = {
        name: describe_table(catalog, job["namespace"], name, evolution if evolution and evolution["table"] == name else None)
        for name in job["tables"]
    }
    result = {"reader": "pyiceberg", "pyiceberg_version": pyiceberg.__version__, "pyarrow_version": pyarrow.__version__, "tables": tables}
    Path(job["result_file"]).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
