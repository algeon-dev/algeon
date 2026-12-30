---
sidebar_position: 4
description: Which Arrow types the GPU relational path holds, which it only carries, and what the UDTF families accept.
---

# Data Type Support

Algeon checks Arrow types before selecting a plan fragment for GPU execution.
With `native_preferred`, a fragment that uses an unsupported type stays on
the CPU. With `native_required`, Algeon rejects the plan. See
[Native SQL Support](./native-sql-support.mdx) for operator and function
support, or check a query with
[`algeon_explain_coverage`](../integration/gpu-coverage-validation.mdx).

The table uses two levels of support.

| Support | Where the column may appear |
| --- | --- |
| Full | Anywhere the operator allows: expressions, predicates, join keys, grouping keys, sort keys, aggregate and window inputs. |
| Carry | Read from a source, selected, aliased, kept through row selection, `UNION ALL` and the non-key side of a join or aggregation, and returned unchanged. |

A candidate that uses a Carry column as an expression value, a key, a sort or
partition value, a literal, or an aggregate or window input keeps the
DataFusion baseline, with three exceptions:

- A [list function](./native-sql-support.mdx#scalar-functions) and
  [`unnest`](./native-sql-support.mdx#unnest) read a `List` or `LargeList` and
  return a `Full` type.
- A global `COUNT(column)` without `DISTINCT`, `FILTER` or `GROUP BY` over a
  `List`, `LargeList` or `FixedSizeList` column reads only the top-level
  validity of the column.
- `first_value`, `last_value` and `SELECT DISTINCT ON` return the column of the
  selected row unchanged.

## Relational columns

| Arrow type | Support | Notes |
| --- | --- | --- |
| `Boolean` | Full | |
| `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`, `UInt32`, `UInt64` | Full | |
| `Float32`, `Float64` | Full | |
| `Decimal128(P, S)` | Full | Valid Arrow precision and scale. |
| `Utf8`, `LargeUtf8`, `Utf8View` | Full | |
| `Date32`, `Date64` | Full | Some temporal functions accept `Date32` but not `Date64`. See the function table. |
| `Time32`, `Time64` | Full | At their Arrow resolutions. |
| `Timestamp` without a time zone | Full | Second to nanosecond resolution. |
| `Duration` | Full | Second to nanosecond resolution. |
| `Timestamp` with a time zone | Full | Compared, sorted and grouped as UTC instants. Date functions, arithmetic and conversion to text or `DATE` are not native. |
| `Decimal32(P, S)`, `Decimal64(P, S)` | Carry | Returned as declared when the query has an Arrow schema. Untyped cuDF output maps to `Decimal128(38, S)`. |
| `List<T>`, `LargeList<T>` | Carry | `T` is `Boolean`, an integer type, `Float32`, `Float64` or a string type. Output keeps `List` versus `LargeList`, the child field and nullability. |
| `FixedSizeList<T, D>` | Carry | `T` is an integer type, `Float32` or `Float64`. `D` is positive. Output keeps `D`, the child field and nullability. |
| `Float16`, `Decimal256` | None | |
| `Binary`, `LargeBinary`, `FixedSizeBinary`, `BinaryView` | None | |
| `Interval` | None | |
| `Struct` | None | A field of a Parquet struct column is native, see [Struct fields](#struct-fields). |
| `Map`, `Union`, `Dictionary`, `ListView`, `LargeListView`, `RunEndEncoded` | None | |
| `List`, `LargeList`, `FixedSizeList` with any other child | None | No implicit cast of the child type. |
| `Null` | None | The untyped null column type. |

`array_agg` returns `List<T>` for the element types that `List<T>` carries and
is rejected for any other input type.

## Struct fields

`payload.user` and `payload.address.city` read one field of a Parquet struct
column at any depth. The scan reads the field as a column of its own, so it
has the support its own type has in the table above and the other fields are
not decoded. The field is `NULL` where any struct above it is `NULL`.

These stay on DataFusion:

- the struct itself, as a result column or in `payload IS NOT NULL`
- a list or map inside a struct
- a field below a list, such as a list of structs
- a field whose path has a name containing a dot, or whose dotted path is
  also the name of a column. A file with a column `c.y` and a struct `c` with a
  field `y` keeps both the field and the column on DataFusion.
- struct columns of in-memory tables

## List column limits

A GPU column can hold at most **2,147,483,647 rows**. For lists, the same
limit applies to the total number of child elements in each result, including
intermediate results. At 2,048 elements per row, that gives 1,048,575 rows.
Offsets and child lengths must fit in a nonnegative `Int32`, even for `LargeList`.
The dataset of a cuVS kNN search [can be larger](../design/gpu-table-functions.mdx#dataset-shards).

- **`size_overflow`**. Filter the input to the row count in the error,
  or process ranges separately if the operation allows it.
- **Oversized Parquet row group**. Scans can split large files. If a single
  row group exceeds the limit, rewrite the file with the smaller row group
  size in the planning error.

Each non-null `FixedSizeList` row has exactly `D` positions. Carry operations
preserve null lists, null elements, empty lists, NaN, infinities and signed zero.

## UDTF inputs

Each UDTF family checks its own input types, separately from the relational
path. `gpu_describe_function('<udtf>')` returns the contract and
`gpu_validate_call('<udtf>', '<call_json>')` validates a call before it runs.

### cuGraph edge columns

- Source and destination columns use a numeric type listed for the UDTF in
  the [vertex ID matrix](../cugraph/graph-inputs.mdx#vertex-id-support-by-udtf),
  or both are strings (`Utf8`, `LargeUtf8`, `Utf8View`) when the UDTF lists
  logical string support. String endpoints share one codebook even when their
  physical types differ, and vertex identity outputs are returned as `Utf8`.
- Edge weights and personalization values are `Float32`, `Float64` or an
  integer of at most 32 bits, which is cast to `Float64`. An `Int64` or
  `UInt64` column fails unless it is a literal in the query that `Float64`
  represents exactly. See [weight types](../cugraph/graph-inputs.mdx#weight-types).
- `edge_id` is `Int32` or `Int64`. If the IDs of a call mix the two, all of them
  are [read as `Int64`](../cugraph/graph-inputs.mdx#vertex-id-width). String
  vertex mapping does not support `edge_id` or the `include_edge_id*` options.

### cuVS vector elements

- Vectors arrive as wide feature columns or one list column, and every
  feature column and vector binding in a call has the same element type. The
  [element and metric matrix](../cuvs/vector-inputs.mdx#vector-element-and-metric-support-by-udtf)
  lists the supported combinations. Integer IVF-PQ does not support cosine.
- Floating elements must be finite. Elements are not cast implicitly; use
  `CAST` in the subquery. `Float16` has no cuDF representation.
- Pairwise `distance` matches its `Float32` or `Float64` input, ANN distance is
  `Float32` and KMeans `cluster_id` is `Int32`.

### cuML feature relations

- Features are `Float32` or `Float64`, as wide columns or one list column
  under any name: a `FixedSizeList`, or a uniform `List` or `LargeList`.
  `Float64` is narrowed to `Float32` on the device, and the values cuML reads
  must be finite and not null.
- `cuml_forest_predict` also takes integers of 8 to 64 bits, mixed column
  types, and null or NaN as a missing value. It converts each column to the
  [model's precision](../cuml/ml-inputs.mdx#forest-values).
- Every relation has an `id` of type `Int32`, `Int64`, `Utf8`, `LargeUtf8` or
  `Utf8View`. Repeated IDs are allowed. `row_ordinal UInt64` identifies each
  output row, beside an `id` of the input type.
- Classifiers take `Int32` labels and the regressor finite `Float32` targets
  in `training`. `predict` rejects a `label` column, and unsupervised `input`
  treats every non-`id` column as a feature, including one named `label`.
- Nullability is not checked in the schema. A null value fails the query with
  an invalid-input error that names the column.

[cuML SQL inputs](../cuml/ml-inputs.mdx) describes relation bindings and the
[cuML UDTF index](../cuml/udtfs/index.mdx) each UDTF's output schema.
