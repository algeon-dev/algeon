// Generated from tpcds-30a43d675/tpcds/*.tsv, tpcds-memory/*/gpu.tsv, layout.json and page-cache.json.
// Do not hand-edit benchmark values; regenerate from the run directory.

import type {TpchMemoryLimit} from './tpchBenchmark';

export type TpcdsBenchmarkRow = {
  queryId: string;
  cpuMs: number;
  gpuMs: number;
  speedup: number;
  cpuPlanningMs: number;
  gpuPlanningMs: number;
  cpuExecutionMs: number;
  gpuExecutionMs: number;
  runtimeOutcome: string;
  parityStatus: string;
  comparisonMode: string;
  rowGroupsSelected: number;
  peakGpuMemoryBytes: number;
};

export const tpcdsSf100Benchmark = {
  "environment": {
    "instanceType": "g7e.8xlarge",
    "cpu": "Intel Xeon Platinum 8559C",
    "cpuCores": 16,
    "cpuThreads": 32,
    "memoryGiB": 256,
    "memoryVisibleGiB": 249.7,
    "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "gpuMemoryGB": 96,
    "gpuDriver": "595.112.07",
    "cudaToolkit": "13.2",
    "storage": "EC2 instance-store NVMe",
    "parquetIo": "KvikIO compatibility mode with Algeon's default 64 I/O threads and 4 MiB tasks; GPUDirect Storage not used",
    "dataFusionVersion": "56.1.0",
    "cpuTargetPartitions": 32,
    "cpuBatchSize": 32768,
    "executionMode": "NativeRequired",
    "cpuParquetPushdownFilters": false,
    "cpuParquetReorderFilters": false,
    "buildProfile": "release",
    "cpuTarget": "x86-64-v3",
    "cpuSettings": {
      "datafusion.execution.target_partitions": 32,
      "datafusion.execution.batch_size": 32768,
      "datafusion.optimizer.repartition_file_scans": true,
      "datafusion.optimizer.repartition_aggregations": true,
      "datafusion.optimizer.repartition_joins": true,
      "datafusion.optimizer.repartition_sorts": true,
      "datafusion.optimizer.enable_dynamic_filter_pushdown": true,
      "datafusion.optimizer.enable_join_dynamic_filter_pushdown": true,
      "datafusion.optimizer.enable_topk_dynamic_filter_pushdown": true,
      "datafusion.optimizer.enable_aggregate_dynamic_filter_pushdown": true,
      "datafusion.execution.parquet.pushdown_filters": false,
      "datafusion.execution.parquet.reorder_filters": false,
      "datafusion.execution.collect_statistics": true,
      "datafusion.execution.parquet.pruning": true,
      "datafusion.execution.parquet.enable_page_index": true
    },
    "sourceRevision": "30a43d6751dfb1f0ba34e0ceb3bab24244a268ea",
    "cudfRevision": "7296622515aa0800bd5f8232364ca9915e8d2746",
    "treeHash": "60da2ce7de063b62067ed47f26e0968518e9ceb8",
    "measuredAtUtcDate": "2026-12-31",
    "worktreeChanges": false,
    "binarySha256": {
      "native_tpch_benchmark": "c95d29fb3f156f2b951fd95cbb4d5314ce28838d3d375371dc0226203ce78d78",
      "tpcds_gpu_cpu_bench": "693a47f5b964afb790aaf05a482ba1370763e3f4db7c2a6d752e03ce040fc12d",
      "native_tpcds_parity_report": "f02230ce01ab81796de9f6509e3f1fe2d5db6e670df509d8fff220793d174fb2",
      "algeon_server": "ea800f4463014c35fa1e1088b949333c3ee5cb03b733b4afe6fa609bcdb2523b",
      "algeon_tools": "1f6a30c3640023737d689e2c52343f16e806d6ed81aa2f0e942f805dda9b1e66"
    },
    "nativeLibSha256": {
      "libcudf_rust.so": "55e76b93957da50a946df161fdb9a4c9279eab9158c9705c1e162de0f7b60c11",
      "libcudf.so": "8f20713472905650ce7f792cbd2f74b3092018f3ee86fb3998a3f355f7fdb8ff"
    }
  },
  "config": {
    "warmups": 1,
    "iterations": 5,
    "wallTimeBoundary": "sql_planning_and_collect",
    "relationalExecution": "native_no_datafusion_cpu",
    "nativeDeviceBudgetBytes": 68719476736,
    "nativeMaxSourceChunkBytes": null,
    "nativeMaxRowGroupsPerChunk": 1,
    "nativeMaxRetryAttempts": 3,
    "nativeMinRetryChunkRowGroups": 1,
    "nativeSourceChunkPlanningMode": "parquet_throughput",
    "nativeStatisticalAggregateExecutionMode": "gpu_native_tolerant",
    "parity": {
      "floatToleranceAbsolute": 1e-08,
      "floatToleranceRelative": 1e-08
    }
  },
  "datasets": [
    {
      "id": "sf100",
      "label": "SF100",
      "scaleFactor": "sf100",
      "generationCommand": "python3 fixture/tpc-ds/generate.py --scale 100 --variant raw --row-group-bytes 134217728 --out /mnt/algeon-nvme/algeon/fixture/tpcds/sf100-tpchgen/parquet",
      "layout": {
        "generation": {
          "layout": "single_file_per_table_unsorted",
          "scale_factor": 100,
          "writer": "tpchgen-rs",
          "parquet_rs_version": "60.2.0",
          "row_group_bytes": 134217728,
          "compression": "SNAPPY",
          "parquet_sorting_columns_metadata": false,
          "tables": [
            {
              "name": "call_center",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "catalog_page",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "catalog_returns",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "catalog_sales",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "customer",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "customer_address",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "customer_demographics",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "date_dim",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "household_demographics",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "income_band",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "inventory",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "item",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "promotion",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "reason",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "ship_mode",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "store",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "store_returns",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "store_sales",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "time_dim",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "warehouse",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "web_page",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "web_returns",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "web_sales",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "web_site",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            }
          ]
        },
        "partitioning": {
          "kind": "single_file_per_table",
          "fileCount": 24,
          "hiveKeys": []
        },
        "tables": {
          "call_center": {
            "file": "call_center.parquet",
            "bytes": 14508,
            "rows": 30,
            "columns": 31,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 30,
              "median": 30,
              "max": 30
            },
            "rowGroupUncompressedBytes": {
              "min": 6894,
              "median": 6894,
              "max": 6894
            },
            "dataPages": 31,
            "rowsPerPage": {
              "median": 30,
              "max": 30
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 31,
            "columnChunks": 31,
            "nonOverlappingColumns": []
          },
          "catalog_page": {
            "file": "catalog_page.parquet",
            "bytes": 1307287,
            "rows": 20400,
            "columns": 9,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 20400,
              "median": 20400,
              "max": 20400
            },
            "rowGroupUncompressedBytes": {
              "min": 2207464,
              "median": 2207464,
              "max": 2207464
            },
            "dataPages": 18,
            "rowsPerPage": {
              "median": 6914,
              "max": 20096
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 9,
            "columnChunks": 9,
            "nonOverlappingColumns": []
          },
          "catalog_returns": {
            "file": "catalog_returns.parquet",
            "bytes": 962021044,
            "rows": 14404374,
            "columns": 27,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 8,
            "rowGroupRows": {
              "min": 1797083,
              "median": 1800550,
              "max": 1802785
            },
            "rowGroupUncompressedBytes": {
              "min": 131768041,
              "median": 132138738,
              "max": 132377499
            },
            "dataPages": 19065,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 216,
            "columnChunks": 216,
            "nonOverlappingColumns": [
              "cr_order_number"
            ]
          },
          "catalog_sales": {
            "file": "catalog_sales.parquet",
            "bytes": 10066046912,
            "rows": 143997065,
            "columns": 34,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 80,
            "rowGroupRows": {
              "min": 1796006,
              "median": 1799891,
              "max": 1803484
            },
            "rowGroupUncompressedBytes": {
              "min": 133647639,
              "median": 134055132,
              "max": 134308472
            },
            "dataPages": 239958,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 2720,
            "columnChunks": 2720,
            "nonOverlappingColumns": [
              "cs_sold_date_sk",
              "cs_order_number"
            ]
          },
          "customer": {
            "file": "customer.parquet",
            "bytes": 110219039,
            "rows": 2000000,
            "columns": 18,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 2,
            "rowGroupRows": {
              "min": 1000000,
              "median": 1000000,
              "max": 1000000
            },
            "rowGroupUncompressedBytes": {
              "min": 77605573,
              "median": 77605573,
              "max": 77606065
            },
            "dataPages": 1754,
            "rowsPerPage": {
              "median": 20928,
              "max": 24000
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 36,
            "columnChunks": 36,
            "nonOverlappingColumns": [
              "c_customer_sk"
            ]
          },
          "customer_address": {
            "file": "customer_address.parquet",
            "bytes": 20252000,
            "rows": 1000000,
            "columns": 13,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 1000000,
              "median": 1000000,
              "max": 1000000
            },
            "rowGroupUncompressedBytes": {
              "min": 35625313,
              "median": 35625313,
              "max": 35625313
            },
            "dataPages": 638,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 13,
            "columnChunks": 13,
            "nonOverlappingColumns": []
          },
          "customer_demographics": {
            "file": "customer_demographics.parquet",
            "bytes": 8387331,
            "rows": 1920800,
            "columns": 9,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 1920800,
              "median": 1920800,
              "max": 1920800
            },
            "rowGroupUncompressedBytes": {
              "min": 9714121,
              "median": 9714121,
              "max": 9714121
            },
            "dataPages": 846,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 9,
            "columnChunks": 9,
            "nonOverlappingColumns": []
          },
          "date_dim": {
            "file": "date_dim.parquet",
            "bytes": 2551135,
            "rows": 73049,
            "columns": 28,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 73049,
              "median": 73049,
              "max": 73049
            },
            "rowGroupUncompressedBytes": {
              "min": 3838099,
              "median": 3838099,
              "max": 3838099
            },
            "dataPages": 113,
            "rowsPerPage": {
              "median": 20096,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 28,
            "columnChunks": 28,
            "nonOverlappingColumns": []
          },
          "household_demographics": {
            "file": "household_demographics.parquet",
            "bytes": 42870,
            "rows": 7200,
            "columns": 5,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 7200,
              "median": 7200,
              "max": 7200
            },
            "rowGroupUncompressedBytes": {
              "min": 46376,
              "median": 46376,
              "max": 46376
            },
            "dataPages": 5,
            "rowsPerPage": {
              "median": 7200,
              "max": 7200
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 5,
            "columnChunks": 5,
            "nonOverlappingColumns": []
          },
          "income_band": {
            "file": "income_band.parquet",
            "bytes": 1396,
            "rows": 20,
            "columns": 3,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 20,
              "median": 20,
              "max": 20
            },
            "rowGroupUncompressedBytes": {
              "min": 402,
              "median": 402,
              "max": 402
            },
            "dataPages": 3,
            "rowsPerPage": {
              "median": 20,
              "max": 20
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 3,
            "columnChunks": 3,
            "nonOverlappingColumns": []
          },
          "inventory": {
            "file": "inventory.parquet",
            "bytes": 1375550275,
            "rows": 399330000,
            "columns": 4,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 11,
            "rowGroupRows": {
              "min": 36302720,
              "median": 36302728,
              "max": 36302728
            },
            "rowGroupUncompressedBytes": {
              "min": 125221660,
              "median": 125226431,
              "max": 127960021
            },
            "dataPages": 77660,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 44,
            "columnChunks": 44,
            "nonOverlappingColumns": [
              "inv_date_sk"
            ]
          },
          "item": {
            "file": "item.parquet",
            "bytes": 20121558,
            "rows": 204000,
            "columns": 22,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 204000,
              "median": 204000,
              "max": 204000
            },
            "rowGroupUncompressedBytes": {
              "min": 38523436,
              "median": 38523436,
              "max": 38523436
            },
            "dataPages": 232,
            "rowsPerPage": {
              "median": 20096,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 22,
            "columnChunks": 22,
            "nonOverlappingColumns": []
          },
          "promotion": {
            "file": "promotion.parquet",
            "bytes": 61124,
            "rows": 1000,
            "columns": 19,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 1000,
              "median": 1000,
              "max": 1000
            },
            "rowGroupUncompressedBytes": {
              "min": 85660,
              "median": 85660,
              "max": 85660
            },
            "dataPages": 19,
            "rowsPerPage": {
              "median": 1000,
              "max": 1000
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 19,
            "columnChunks": 19,
            "nonOverlappingColumns": []
          },
          "reason": {
            "file": "reason.parquet",
            "bytes": 2375,
            "rows": 55,
            "columns": 3,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 55,
              "median": 55,
              "max": 55
            },
            "rowGroupUncompressedBytes": {
              "min": 2522,
              "median": 2522,
              "max": 2522
            },
            "dataPages": 3,
            "rowsPerPage": {
              "median": 55,
              "max": 55
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 3,
            "columnChunks": 3,
            "nonOverlappingColumns": []
          },
          "ship_mode": {
            "file": "ship_mode.parquet",
            "bytes": 2865,
            "rows": 20,
            "columns": 6,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 20,
              "median": 20,
              "max": 20
            },
            "rowGroupUncompressedBytes": {
              "min": 1434,
              "median": 1434,
              "max": 1434
            },
            "dataPages": 6,
            "rowsPerPage": {
              "median": 20,
              "max": 20
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 6,
            "columnChunks": 6,
            "nonOverlappingColumns": []
          },
          "store": {
            "file": "store.parquet",
            "bytes": 45465,
            "rows": 402,
            "columns": 29,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 402,
              "median": 402,
              "max": 402
            },
            "rowGroupUncompressedBytes": {
              "min": 52967,
              "median": 52967,
              "max": 52967
            },
            "dataPages": 29,
            "rowsPerPage": {
              "median": 402,
              "max": 402
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 29,
            "columnChunks": 29,
            "nonOverlappingColumns": []
          },
          "store_returns": {
            "file": "store_returns.parquet",
            "bytes": 1436992685,
            "rows": 28795080,
            "columns": 20,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 12,
            "rowGroupRows": {
              "min": 2396446,
              "median": 2399729,
              "max": 2402734
            },
            "rowGroupUncompressedBytes": {
              "min": 132539512,
              "median": 132704638,
              "max": 132912127
            },
            "dataPages": 28141,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 240,
            "columnChunks": 240,
            "nonOverlappingColumns": [
              "sr_ticket_number"
            ]
          },
          "store_sales": {
            "file": "store_sales.parquet",
            "bytes": 12376834993,
            "rows": 287997024,
            "columns": 23,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 104,
            "rowGroupRows": {
              "min": 2766620,
              "median": 2769255,
              "max": 2772721
            },
            "rowGroupUncompressedBytes": {
              "min": 133598989,
              "median": 133709679,
              "max": 133864925
            },
            "dataPages": 323379,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 2392,
            "columnChunks": 2392,
            "nonOverlappingColumns": [
              "ss_ticket_number"
            ]
          },
          "time_dim": {
            "file": "time_dim.parquet",
            "bytes": 1581729,
            "rows": 86400,
            "columns": 10,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 86400,
              "median": 86400,
              "max": 86400
            },
            "rowGroupUncompressedBytes": {
              "min": 2939169,
              "median": 2939169,
              "max": 2939169
            },
            "dataPages": 49,
            "rowsPerPage": {
              "median": 20096,
              "max": 25280
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 10,
            "columnChunks": 10,
            "nonOverlappingColumns": []
          },
          "warehouse": {
            "file": "warehouse.parquet",
            "bytes": 5701,
            "rows": 15,
            "columns": 14,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 15,
              "median": 15,
              "max": 15
            },
            "rowGroupUncompressedBytes": {
              "min": 2352,
              "median": 2352,
              "max": 2352
            },
            "dataPages": 14,
            "rowsPerPage": {
              "median": 15,
              "max": 15
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 14,
            "columnChunks": 14,
            "nonOverlappingColumns": []
          },
          "web_page": {
            "file": "web_page.parquet",
            "bytes": 44306,
            "rows": 2040,
            "columns": 14,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 2040,
              "median": 2040,
              "max": 2040
            },
            "rowGroupUncompressedBytes": {
              "min": 56331,
              "median": 56331,
              "max": 56331
            },
            "dataPages": 14,
            "rowsPerPage": {
              "median": 2040,
              "max": 2040
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 14,
            "columnChunks": 14,
            "nonOverlappingColumns": []
          },
          "web_returns": {
            "file": "web_returns.parquet",
            "bytes": 480819559,
            "rows": 7197670,
            "columns": 24,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 4,
            "rowGroupRows": {
              "min": 1798843,
              "median": 1798948,
              "max": 1799976
            },
            "rowGroupUncompressedBytes": {
              "min": 129741310,
              "median": 129773063,
              "max": 129831594
            },
            "dataPages": 8471,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 96,
            "columnChunks": 96,
            "nonOverlappingColumns": [
              "wr_order_number"
            ]
          },
          "web_sales": {
            "file": "web_sales.parquet",
            "bytes": 4611624080,
            "rows": 72001237,
            "columns": 34,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 36,
            "rowGroupRows": {
              "min": 1998116,
              "median": 1999993,
              "max": 2002003
            },
            "rowGroupUncompressedBytes": {
              "min": 133033238,
              "median": 133146019,
              "max": 133261570
            },
            "dataPages": 120035,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 1224,
            "columnChunks": 1224,
            "nonOverlappingColumns": [
              "ws_order_number"
            ]
          },
          "web_site": {
            "file": "web_site.parquet",
            "bytes": 12100,
            "rows": 24,
            "columns": 26,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 24,
              "median": 24,
              "max": 24
            },
            "rowGroupUncompressedBytes": {
              "min": 5549,
              "median": 5549,
              "max": 5549
            },
            "dataPages": 26,
            "rowsPerPage": {
              "median": 24,
              "max": 24
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 26,
            "columnChunks": 26,
            "nonOverlappingColumns": []
          }
        }
      },
      "pageCache": {
        "totalBytes": 31474542337,
        "residentFractionBefore": 1.0,
        "residentFractionAfter": 1.0
      },
      "summary": {
        "queryCount": 99,
        "cpuTotalMs": 291530.739,
        "gpuTotalMs": 35392.069,
        "speedup": 8.237,
        "cpuPlanningTotalMs": 2264.742,
        "gpuPlanningTotalMs": 2840.024,
        "cpuPlanningShare": 0.00777,
        "gpuPlanningShare": 0.08024,
        "nativeQueryCount": 99,
        "parityMatchedCount": 99,
        "parityComparisonModeCounts": {
          "ordered_exact": 75,
          "ordered_float_tolerant": 15,
          "unordered_exact": 8,
          "unordered_float_tolerant": 1
        },
        "maxPeakGpuMemoryBytes": 40999327933
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 306.136,
          "gpuMs": 67.895,
          "speedup": 4.509,
          "cpuPlanningMs": 8.488,
          "gpuPlanningMs": 8.229,
          "cpuExecutionMs": 297.649,
          "gpuExecutionMs": 59.781,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 16,
          "peakGpuMemoryBytes": 1388058519
        },
        {
          "queryId": "Q02",
          "cpuMs": 873.522,
          "gpuMs": 222.66,
          "speedup": 3.923,
          "cpuPlanningMs": 24.471,
          "gpuPlanningMs": 13.837,
          "cpuExecutionMs": 849.975,
          "gpuExecutionMs": 208.857,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 119,
          "peakGpuMemoryBytes": 6840303345
        },
        {
          "queryId": "Q03",
          "cpuMs": 358.423,
          "gpuMs": 122.352,
          "speedup": 2.929,
          "cpuPlanningMs": 19.862,
          "gpuPlanningMs": 9.088,
          "cpuExecutionMs": 338.561,
          "gpuExecutionMs": 113.38,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8094348166
        },
        {
          "queryId": "Q04",
          "cpuMs": 9047.795,
          "gpuMs": 1193.527,
          "speedup": 7.581,
          "cpuPlanningMs": 42.908,
          "gpuPlanningMs": 37.286,
          "cpuExecutionMs": 9004.368,
          "gpuExecutionMs": 1156.301,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 227,
          "peakGpuMemoryBytes": 23304408132
        },
        {
          "queryId": "Q05",
          "cpuMs": 677.774,
          "gpuMs": 350.214,
          "speedup": 1.935,
          "cpuPlanningMs": 27.232,
          "gpuPlanningMs": 41.875,
          "cpuExecutionMs": 650.752,
          "gpuExecutionMs": 308.339,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 200,
          "peakGpuMemoryBytes": 8974513763
        },
        {
          "queryId": "Q06",
          "cpuMs": 668.918,
          "gpuMs": 140.285,
          "speedup": 4.768,
          "cpuPlanningMs": 23.207,
          "gpuPlanningMs": 9.654,
          "cpuExecutionMs": 646.856,
          "gpuExecutionMs": 130.214,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 7841126965
        },
        {
          "queryId": "Q07",
          "cpuMs": 732.905,
          "gpuMs": 269.656,
          "speedup": 2.718,
          "cpuPlanningMs": 21.236,
          "gpuPlanningMs": 14.259,
          "cpuExecutionMs": 711.906,
          "gpuExecutionMs": 255.518,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 108,
          "peakGpuMemoryBytes": 9084394912
        },
        {
          "queryId": "Q08",
          "cpuMs": 396.685,
          "gpuMs": 206.483,
          "speedup": 1.921,
          "cpuPlanningMs": 24.483,
          "gpuPlanningMs": 31.551,
          "cpuExecutionMs": 371.78,
          "gpuExecutionMs": 175.224,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 7725461827
        },
        {
          "queryId": "Q09",
          "cpuMs": 1835.209,
          "gpuMs": 471.989,
          "speedup": 3.888,
          "cpuPlanningMs": 29.993,
          "gpuPlanningMs": 23.105,
          "cpuExecutionMs": 1805.37,
          "gpuExecutionMs": 448.884,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 105,
          "peakGpuMemoryBytes": 40999327933
        },
        {
          "queryId": "Q10",
          "cpuMs": 358.726,
          "gpuMs": 196.813,
          "speedup": 1.823,
          "cpuPlanningMs": 26.613,
          "gpuPlanningMs": 61.331,
          "cpuExecutionMs": 331.573,
          "gpuExecutionMs": 135.904,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5230197820
        },
        {
          "queryId": "Q11",
          "cpuMs": 5653.836,
          "gpuMs": 667.785,
          "speedup": 8.467,
          "cpuPlanningMs": 31.882,
          "gpuPlanningMs": 22.065,
          "cpuExecutionMs": 5620.945,
          "gpuExecutionMs": 645.694,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 12539311743
        },
        {
          "queryId": "Q12",
          "cpuMs": 224.981,
          "gpuMs": 89.386,
          "speedup": 2.517,
          "cpuPlanningMs": 11.035,
          "gpuPlanningMs": 10.829,
          "cpuExecutionMs": 213.888,
          "gpuExecutionMs": 78.393,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 38,
          "peakGpuMemoryBytes": 2407052696
        },
        {
          "queryId": "Q13",
          "cpuMs": 1085.285,
          "gpuMs": 342.533,
          "speedup": 3.168,
          "cpuPlanningMs": 25.317,
          "gpuPlanningMs": 24.64,
          "cpuExecutionMs": 1061.277,
          "gpuExecutionMs": 316.482,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_float_tolerant",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 9303035371
        },
        {
          "queryId": "Q14",
          "cpuMs": 5624.769,
          "gpuMs": 654.762,
          "speedup": 8.591,
          "cpuPlanningMs": 49.61,
          "gpuPlanningMs": 79.531,
          "cpuExecutionMs": 5569.14,
          "gpuExecutionMs": 575.351,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 555,
          "peakGpuMemoryBytes": 10584699432
        },
        {
          "queryId": "Q15",
          "cpuMs": 138.25,
          "gpuMs": 45.738,
          "speedup": 3.023,
          "cpuPlanningMs": 17.301,
          "gpuPlanningMs": 9.943,
          "cpuExecutionMs": 121.551,
          "gpuExecutionMs": 35.839,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 7,
          "peakGpuMemoryBytes": 487781404
        },
        {
          "queryId": "Q16",
          "cpuMs": 313.585,
          "gpuMs": 210.269,
          "speedup": 1.491,
          "cpuPlanningMs": 21.399,
          "gpuPlanningMs": 56.656,
          "cpuExecutionMs": 291.751,
          "gpuExecutionMs": 152.908,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 99,
          "peakGpuMemoryBytes": 5529619564
        },
        {
          "queryId": "Q17",
          "cpuMs": 1479.818,
          "gpuMs": 259.085,
          "speedup": 5.712,
          "cpuPlanningMs": 24.933,
          "gpuPlanningMs": 37.721,
          "cpuExecutionMs": 1454.885,
          "gpuExecutionMs": 221.1,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 129,
          "peakGpuMemoryBytes": 15722174254
        },
        {
          "queryId": "Q18",
          "cpuMs": 386.607,
          "gpuMs": 230.973,
          "speedup": 1.674,
          "cpuPlanningMs": 21.166,
          "gpuPlanningMs": 80.244,
          "cpuExecutionMs": 365.434,
          "gpuExecutionMs": 151.089,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 22,
          "peakGpuMemoryBytes": 3385571475
        },
        {
          "queryId": "Q19",
          "cpuMs": 485.338,
          "gpuMs": 192.58,
          "speedup": 2.52,
          "cpuPlanningMs": 21.689,
          "gpuPlanningMs": 20.144,
          "cpuExecutionMs": 464.119,
          "gpuExecutionMs": 172.579,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 12035110530
        },
        {
          "queryId": "Q20",
          "cpuMs": 138.478,
          "gpuMs": 65.165,
          "speedup": 2.125,
          "cpuPlanningMs": 18.303,
          "gpuPlanningMs": 11.378,
          "cpuExecutionMs": 120.446,
          "gpuExecutionMs": 53.874,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 3,
          "peakGpuMemoryBytes": 98596056
        },
        {
          "queryId": "Q21",
          "cpuMs": 310.153,
          "gpuMs": 111.427,
          "speedup": 2.783,
          "cpuPlanningMs": 8.573,
          "gpuPlanningMs": 11.037,
          "cpuExecutionMs": 301.781,
          "gpuExecutionMs": 100.515,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 5,
          "peakGpuMemoryBytes": 2646601579
        },
        {
          "queryId": "Q22",
          "cpuMs": 1251.326,
          "gpuMs": 104.509,
          "speedup": 11.973,
          "cpuPlanningMs": 6.909,
          "gpuPlanningMs": 8.233,
          "cpuExecutionMs": 1244.574,
          "gpuExecutionMs": 96.276,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 5,
          "peakGpuMemoryBytes": 3722334916
        },
        {
          "queryId": "Q23",
          "cpuMs": 8385.864,
          "gpuMs": 1029.179,
          "speedup": 8.148,
          "cpuPlanningMs": 36.142,
          "gpuPlanningMs": 50.215,
          "cpuExecutionMs": 8349.766,
          "gpuExecutionMs": 979.153,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 356,
          "peakGpuMemoryBytes": 26968242934
        },
        {
          "queryId": "Q24",
          "cpuMs": 2474.006,
          "gpuMs": 670.704,
          "speedup": 3.689,
          "cpuPlanningMs": 28.503,
          "gpuPlanningMs": 18.672,
          "cpuExecutionMs": 2445.686,
          "gpuExecutionMs": 651.615,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 227,
          "peakGpuMemoryBytes": 12610137653
        },
        {
          "queryId": "Q25",
          "cpuMs": 1651.818,
          "gpuMs": 285.909,
          "speedup": 5.777,
          "cpuPlanningMs": 24.506,
          "gpuPlanningMs": 32.829,
          "cpuExecutionMs": 1627.227,
          "gpuExecutionMs": 253.079,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 128,
          "peakGpuMemoryBytes": 12461524671
        },
        {
          "queryId": "Q26",
          "cpuMs": 222.333,
          "gpuMs": 104.947,
          "speedup": 2.119,
          "cpuPlanningMs": 18.754,
          "gpuPlanningMs": 14.139,
          "cpuExecutionMs": 203.294,
          "gpuExecutionMs": 90.627,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 21,
          "peakGpuMemoryBytes": 4360978471
        },
        {
          "queryId": "Q27",
          "cpuMs": 1990.45,
          "gpuMs": 707.925,
          "speedup": 2.812,
          "cpuPlanningMs": 29.111,
          "gpuPlanningMs": 25.796,
          "cpuExecutionMs": 1961.506,
          "gpuExecutionMs": 681.999,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 214,
          "peakGpuMemoryBytes": 8172090442
        },
        {
          "queryId": "Q28",
          "cpuMs": 2413.579,
          "gpuMs": 952.636,
          "speedup": 2.534,
          "cpuPlanningMs": 26.343,
          "gpuPlanningMs": 15.841,
          "cpuExecutionMs": 2387.566,
          "gpuExecutionMs": 936.64,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 624,
          "peakGpuMemoryBytes": 10227792359
        },
        {
          "queryId": "Q29",
          "cpuMs": 1688.458,
          "gpuMs": 290.454,
          "speedup": 5.813,
          "cpuPlanningMs": 24.473,
          "gpuPlanningMs": 28.284,
          "cpuExecutionMs": 1664.053,
          "gpuExecutionMs": 262.228,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 168,
          "peakGpuMemoryBytes": 16815871437
        },
        {
          "queryId": "Q30",
          "cpuMs": 377.699,
          "gpuMs": 133.86,
          "speedup": 2.822,
          "cpuPlanningMs": 9.535,
          "gpuPlanningMs": 53.154,
          "cpuExecutionMs": 368.111,
          "gpuExecutionMs": 78.411,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 8,
          "peakGpuMemoryBytes": 571204695
        },
        {
          "queryId": "Q31",
          "cpuMs": 1364.814,
          "gpuMs": 209.619,
          "speedup": 6.511,
          "cpuPlanningMs": 31.44,
          "gpuPlanningMs": 21.979,
          "cpuExecutionMs": 1333.374,
          "gpuExecutionMs": 187.678,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 143,
          "peakGpuMemoryBytes": 9281696995
        },
        {
          "queryId": "Q32",
          "cpuMs": 138.717,
          "gpuMs": 58.521,
          "speedup": 2.37,
          "cpuPlanningMs": 19.741,
          "gpuPlanningMs": 24.506,
          "cpuExecutionMs": 119.739,
          "gpuExecutionMs": 33.809,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 8,
          "peakGpuMemoryBytes": 444161996
        },
        {
          "queryId": "Q33",
          "cpuMs": 439.975,
          "gpuMs": 216.079,
          "speedup": 2.036,
          "cpuPlanningMs": 26.373,
          "gpuPlanningMs": 31.815,
          "cpuExecutionMs": 412.894,
          "gpuExecutionMs": 183.68,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 11455197996
        },
        {
          "queryId": "Q34",
          "cpuMs": 487.866,
          "gpuMs": 321.395,
          "speedup": 1.518,
          "cpuPlanningMs": 21.78,
          "gpuPlanningMs": 22.575,
          "cpuExecutionMs": 466.254,
          "gpuExecutionMs": 298.803,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 12981818860
        },
        {
          "queryId": "Q35",
          "cpuMs": 542.959,
          "gpuMs": 152.956,
          "speedup": 3.55,
          "cpuPlanningMs": 26.692,
          "gpuPlanningMs": 14.463,
          "cpuExecutionMs": 516.267,
          "gpuExecutionMs": 138.322,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5395675764
        },
        {
          "queryId": "Q36",
          "cpuMs": 1678.584,
          "gpuMs": 327.484,
          "speedup": 5.126,
          "cpuPlanningMs": 29.56,
          "gpuPlanningMs": 23.349,
          "cpuExecutionMs": 1648.854,
          "gpuExecutionMs": 304.135,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 9807363132
        },
        {
          "queryId": "Q37",
          "cpuMs": 202.192,
          "gpuMs": 94.316,
          "speedup": 2.144,
          "cpuPlanningMs": 17.299,
          "gpuPlanningMs": 6.643,
          "cpuExecutionMs": 184.742,
          "gpuExecutionMs": 87.664,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 93,
          "peakGpuMemoryBytes": 2304357436
        },
        {
          "queryId": "Q38",
          "cpuMs": 734.288,
          "gpuMs": 281.51,
          "speedup": 2.608,
          "cpuPlanningMs": 22.845,
          "gpuPlanningMs": 23.728,
          "cpuExecutionMs": 711.856,
          "gpuExecutionMs": 257.939,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 160,
          "peakGpuMemoryBytes": 5739786802
        },
        {
          "queryId": "Q39",
          "cpuMs": 690.255,
          "gpuMs": 96.811,
          "speedup": 7.13,
          "cpuPlanningMs": 12.832,
          "gpuPlanningMs": 11.506,
          "cpuExecutionMs": 677.423,
          "gpuExecutionMs": 85.281,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 26,
          "peakGpuMemoryBytes": 1167255472
        },
        {
          "queryId": "Q40",
          "cpuMs": 200.346,
          "gpuMs": 89.249,
          "speedup": 2.245,
          "cpuPlanningMs": 18.328,
          "gpuPlanningMs": 12.576,
          "cpuExecutionMs": 181.64,
          "gpuExecutionMs": 76.898,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 14,
          "peakGpuMemoryBytes": 1113465042
        },
        {
          "queryId": "Q41",
          "cpuMs": 42.402,
          "gpuMs": 42.144,
          "speedup": 1.006,
          "cpuPlanningMs": 7.51,
          "gpuPlanningMs": 8.987,
          "cpuExecutionMs": 34.9,
          "gpuExecutionMs": 33.157,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2,
          "peakGpuMemoryBytes": 19484329
        },
        {
          "queryId": "Q42",
          "cpuMs": 278.993,
          "gpuMs": 119.234,
          "speedup": 2.34,
          "cpuPlanningMs": 19.764,
          "gpuPlanningMs": 9.592,
          "cpuExecutionMs": 258.883,
          "gpuExecutionMs": 109.743,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9559678384
        },
        {
          "queryId": "Q43",
          "cpuMs": 364.352,
          "gpuMs": 124.18,
          "speedup": 2.934,
          "cpuPlanningMs": 20.966,
          "gpuPlanningMs": 10.34,
          "cpuExecutionMs": 343.386,
          "gpuExecutionMs": 113.869,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8098774934
        },
        {
          "queryId": "Q44",
          "cpuMs": 671.861,
          "gpuMs": 233.845,
          "speedup": 2.873,
          "cpuPlanningMs": 24.07,
          "gpuPlanningMs": 12.903,
          "cpuExecutionMs": 647.928,
          "gpuExecutionMs": 220.992,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 209,
          "peakGpuMemoryBytes": 8507248693
        },
        {
          "queryId": "Q45",
          "cpuMs": 417.073,
          "gpuMs": 110.695,
          "speedup": 3.768,
          "cpuPlanningMs": 12.9,
          "gpuPlanningMs": 11.797,
          "cpuExecutionMs": 404.173,
          "gpuExecutionMs": 98.921,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 42,
          "peakGpuMemoryBytes": 2700733301
        },
        {
          "queryId": "Q46",
          "cpuMs": 856.137,
          "gpuMs": 423.428,
          "speedup": 2.022,
          "cpuPlanningMs": 21.98,
          "gpuPlanningMs": 17.176,
          "cpuExecutionMs": 834.157,
          "gpuExecutionMs": 406.253,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 10636258389
        },
        {
          "queryId": "Q47",
          "cpuMs": 4601.101,
          "gpuMs": 458.653,
          "speedup": 10.032,
          "cpuPlanningMs": 38.183,
          "gpuPlanningMs": 36.703,
          "cpuExecutionMs": 4559.12,
          "gpuExecutionMs": 422.119,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 11148507030
        },
        {
          "queryId": "Q48",
          "cpuMs": 909.823,
          "gpuMs": 224.957,
          "speedup": 4.044,
          "cpuPlanningMs": 22.707,
          "gpuPlanningMs": 17.109,
          "cpuExecutionMs": 887.115,
          "gpuExecutionMs": 207.775,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 108,
          "peakGpuMemoryBytes": 10399788340
        },
        {
          "queryId": "Q49",
          "cpuMs": 807.217,
          "gpuMs": 367.188,
          "speedup": 2.198,
          "cpuPlanningMs": 34.758,
          "gpuPlanningMs": 37.781,
          "cpuExecutionMs": 772.118,
          "gpuExecutionMs": 328.387,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 168,
          "peakGpuMemoryBytes": 10306973121
        },
        {
          "queryId": "Q50",
          "cpuMs": 1197.576,
          "gpuMs": 212.609,
          "speedup": 5.633,
          "cpuPlanningMs": 23.577,
          "gpuPlanningMs": 13.528,
          "cpuExecutionMs": 1173.691,
          "gpuExecutionMs": 198.989,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 118,
          "peakGpuMemoryBytes": 9829524503
        },
        {
          "queryId": "Q51",
          "cpuMs": 2739.508,
          "gpuMs": 583.59,
          "speedup": 4.694,
          "cpuPlanningMs": 22.204,
          "gpuPlanningMs": 18.921,
          "cpuExecutionMs": 2717.304,
          "gpuExecutionMs": 564.777,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 141,
          "peakGpuMemoryBytes": 9336124674
        },
        {
          "queryId": "Q52",
          "cpuMs": 275.309,
          "gpuMs": 119.553,
          "speedup": 2.303,
          "cpuPlanningMs": 19.935,
          "gpuPlanningMs": 10.066,
          "cpuExecutionMs": 255.807,
          "gpuExecutionMs": 109.362,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9559715632
        },
        {
          "queryId": "Q53",
          "cpuMs": 425.244,
          "gpuMs": 198.764,
          "speedup": 2.139,
          "cpuPlanningMs": 21.141,
          "gpuPlanningMs": 67.576,
          "cpuExecutionMs": 403.66,
          "gpuExecutionMs": 130.827,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10937139800
        },
        {
          "queryId": "Q54",
          "cpuMs": 738.141,
          "gpuMs": 206.298,
          "speedup": 3.578,
          "cpuPlanningMs": 27.088,
          "gpuPlanningMs": 33.224,
          "cpuExecutionMs": 711.508,
          "gpuExecutionMs": 173.075,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 226,
          "peakGpuMemoryBytes": 9815009087
        },
        {
          "queryId": "Q55",
          "cpuMs": 276.415,
          "gpuMs": 117.83,
          "speedup": 2.346,
          "cpuPlanningMs": 19.76,
          "gpuPlanningMs": 9.717,
          "cpuExecutionMs": 256.43,
          "gpuExecutionMs": 108.201,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8599373353
        },
        {
          "queryId": "Q56",
          "cpuMs": 434.444,
          "gpuMs": 242.372,
          "speedup": 1.792,
          "cpuPlanningMs": 27.342,
          "gpuPlanningMs": 32.383,
          "cpuExecutionMs": 407.258,
          "gpuExecutionMs": 209.731,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 146,
          "peakGpuMemoryBytes": 11438073848
        },
        {
          "queryId": "Q57",
          "cpuMs": 1275.445,
          "gpuMs": 180.855,
          "speedup": 7.052,
          "cpuPlanningMs": 32.707,
          "gpuPlanningMs": 34.43,
          "cpuExecutionMs": 1242.848,
          "gpuExecutionMs": 144.087,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 23,
          "peakGpuMemoryBytes": 3102279037
        },
        {
          "queryId": "Q58",
          "cpuMs": 1303.974,
          "gpuMs": 218.649,
          "speedup": 5.964,
          "cpuPlanningMs": 27.381,
          "gpuPlanningMs": 18.125,
          "cpuExecutionMs": 1274.787,
          "gpuExecutionMs": 200.179,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 224,
          "peakGpuMemoryBytes": 9491975534
        },
        {
          "queryId": "Q59",
          "cpuMs": 1986.625,
          "gpuMs": 302.118,
          "speedup": 6.576,
          "cpuPlanningMs": 26.641,
          "gpuPlanningMs": 13.875,
          "cpuExecutionMs": 1958.993,
          "gpuExecutionMs": 288.152,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 11031911483
        },
        {
          "queryId": "Q60",
          "cpuMs": 448.182,
          "gpuMs": 242.912,
          "speedup": 1.845,
          "cpuPlanningMs": 26.11,
          "gpuPlanningMs": 31.821,
          "cpuExecutionMs": 422.099,
          "gpuExecutionMs": 210.863,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 146,
          "peakGpuMemoryBytes": 11498204568
        },
        {
          "queryId": "Q61",
          "cpuMs": 1103.321,
          "gpuMs": 383.396,
          "speedup": 2.878,
          "cpuPlanningMs": 26.531,
          "gpuPlanningMs": 43.602,
          "cpuExecutionMs": 1075.191,
          "gpuExecutionMs": 339.864,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 215,
          "peakGpuMemoryBytes": 12560333224
        },
        {
          "queryId": "Q62",
          "cpuMs": 290.317,
          "gpuMs": 111.056,
          "speedup": 2.614,
          "cpuPlanningMs": 11.959,
          "gpuPlanningMs": 12.859,
          "cpuExecutionMs": 278.358,
          "gpuExecutionMs": 98.197,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 40,
          "peakGpuMemoryBytes": 3011482823
        },
        {
          "queryId": "Q63",
          "cpuMs": 426.557,
          "gpuMs": 198.476,
          "speedup": 2.149,
          "cpuPlanningMs": 21.455,
          "gpuPlanningMs": 67.105,
          "cpuExecutionMs": 405.276,
          "gpuExecutionMs": 131.528,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10937139800
        },
        {
          "queryId": "Q64",
          "cpuMs": 6844.81,
          "gpuMs": 794.18,
          "speedup": 8.619,
          "cpuPlanningMs": 53.931,
          "gpuPlanningMs": 97.217,
          "cpuExecutionMs": 6788.089,
          "gpuExecutionMs": 696.963,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 214,
          "peakGpuMemoryBytes": 11043567800
        },
        {
          "queryId": "Q65",
          "cpuMs": 1569.827,
          "gpuMs": 250.995,
          "speedup": 6.254,
          "cpuPlanningMs": 23.237,
          "gpuPlanningMs": 13.776,
          "cpuExecutionMs": 1546.585,
          "gpuExecutionMs": 236.532,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10922762287
        },
        {
          "queryId": "Q66",
          "cpuMs": 654.773,
          "gpuMs": 258.443,
          "speedup": 2.534,
          "cpuPlanningMs": 35.528,
          "gpuPlanningMs": 58.089,
          "cpuExecutionMs": 619.244,
          "gpuExecutionMs": 199.56,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 57,
          "peakGpuMemoryBytes": 4513860077
        },
        {
          "queryId": "Q67",
          "cpuMs": 9975.616,
          "gpuMs": 1734.947,
          "speedup": 5.75,
          "cpuPlanningMs": 23.256,
          "gpuPlanningMs": 15.128,
          "cpuExecutionMs": 9951.838,
          "gpuExecutionMs": 1719.643,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 12658289124
        },
        {
          "queryId": "Q68",
          "cpuMs": 901.373,
          "gpuMs": 614.341,
          "speedup": 1.467,
          "cpuPlanningMs": 22.298,
          "gpuPlanningMs": 20.647,
          "cpuExecutionMs": 879.075,
          "gpuExecutionMs": 592.509,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 9389564928
        },
        {
          "queryId": "Q69",
          "cpuMs": 364.659,
          "gpuMs": 277.146,
          "speedup": 1.316,
          "cpuPlanningMs": 24.277,
          "gpuPlanningMs": 139.562,
          "cpuExecutionMs": 339.632,
          "gpuExecutionMs": 137.877,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5205874028
        },
        {
          "queryId": "Q70",
          "cpuMs": 1853.575,
          "gpuMs": 268.424,
          "speedup": 6.905,
          "cpuPlanningMs": 24.752,
          "gpuPlanningMs": 12.5,
          "cpuExecutionMs": 1829.08,
          "gpuExecutionMs": 255.804,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 211,
          "peakGpuMemoryBytes": 9265251145
        },
        {
          "queryId": "Q71",
          "cpuMs": 430.059,
          "gpuMs": 223.29,
          "speedup": 1.926,
          "cpuPlanningMs": 22.67,
          "gpuPlanningMs": 31.969,
          "cpuExecutionMs": 407.389,
          "gpuExecutionMs": 191.292,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 147,
          "peakGpuMemoryBytes": 11345041349
        },
        {
          "queryId": "Q72",
          "cpuMs": 140492.105,
          "gpuMs": 5074.973,
          "speedup": 27.683,
          "cpuPlanningMs": 23.969,
          "gpuPlanningMs": 84.096,
          "cpuExecutionMs": 140468.119,
          "gpuExecutionMs": 4991.062,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 44,
          "peakGpuMemoryBytes": 17932374376
        },
        {
          "queryId": "Q73",
          "cpuMs": 481.147,
          "gpuMs": 595.977,
          "speedup": 0.807,
          "cpuPlanningMs": 21.105,
          "gpuPlanningMs": 18.537,
          "cpuExecutionMs": 459.453,
          "gpuExecutionMs": 577.441,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 11275881570
        },
        {
          "queryId": "Q74",
          "cpuMs": 3076.473,
          "gpuMs": 382.349,
          "speedup": 8.046,
          "cpuPlanningMs": 29.196,
          "gpuPlanningMs": 17.848,
          "cpuExecutionMs": 3047.09,
          "gpuExecutionMs": 364.501,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 10249817239
        },
        {
          "queryId": "Q75",
          "cpuMs": 1892.091,
          "gpuMs": 705.12,
          "speedup": 2.683,
          "cpuPlanningMs": 38.847,
          "gpuPlanningMs": 65.943,
          "cpuExecutionMs": 1853.708,
          "gpuExecutionMs": 639.251,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 471,
          "peakGpuMemoryBytes": 15678751319
        },
        {
          "queryId": "Q76",
          "cpuMs": 505.982,
          "gpuMs": 257.159,
          "speedup": 1.968,
          "cpuPlanningMs": 22.319,
          "gpuPlanningMs": 11.54,
          "cpuExecutionMs": 482.87,
          "gpuExecutionMs": 244.892,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 222,
          "peakGpuMemoryBytes": 9646927614
        },
        {
          "queryId": "Q77",
          "cpuMs": 528.235,
          "gpuMs": 298.7,
          "speedup": 1.768,
          "cpuPlanningMs": 28.247,
          "gpuPlanningMs": 43.293,
          "cpuExecutionMs": 499.988,
          "gpuExecutionMs": 255.444,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 170,
          "peakGpuMemoryBytes": 9012566323
        },
        {
          "queryId": "Q78",
          "cpuMs": 28885.863,
          "gpuMs": 696.401,
          "speedup": 41.479,
          "cpuPlanningMs": 29.032,
          "gpuPlanningMs": 19.694,
          "cpuExecutionMs": 28856.958,
          "gpuExecutionMs": 676.417,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 245,
          "peakGpuMemoryBytes": 12563101480
        },
        {
          "queryId": "Q79",
          "cpuMs": 872.666,
          "gpuMs": 1603.96,
          "speedup": 0.544,
          "cpuPlanningMs": 21.371,
          "gpuPlanningMs": 16.034,
          "cpuExecutionMs": 850.677,
          "gpuExecutionMs": 1587.787,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 10177302080
        },
        {
          "queryId": "Q80",
          "cpuMs": 2150.359,
          "gpuMs": 551.464,
          "speedup": 3.899,
          "cpuPlanningMs": 31.34,
          "gpuPlanningMs": 51.339,
          "cpuExecutionMs": 2119.576,
          "gpuExecutionMs": 499.68,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 173,
          "peakGpuMemoryBytes": 11788730065
        },
        {
          "queryId": "Q81",
          "cpuMs": 369.372,
          "gpuMs": 207.663,
          "speedup": 1.779,
          "cpuPlanningMs": 11.052,
          "gpuPlanningMs": 53.063,
          "cpuExecutionMs": 358.32,
          "gpuExecutionMs": 154.601,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 9,
          "peakGpuMemoryBytes": 556965105
        },
        {
          "queryId": "Q82",
          "cpuMs": 274.552,
          "gpuMs": 124.648,
          "speedup": 2.203,
          "cpuPlanningMs": 20.014,
          "gpuPlanningMs": 6.595,
          "cpuExecutionMs": 254.598,
          "gpuExecutionMs": 117.766,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 117,
          "peakGpuMemoryBytes": 4608760870
        },
        {
          "queryId": "Q83",
          "cpuMs": 216.544,
          "gpuMs": 105.043,
          "speedup": 2.061,
          "cpuPlanningMs": 11.836,
          "gpuPlanningMs": 13.551,
          "cpuExecutionMs": 204.794,
          "gpuExecutionMs": 91.508,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 28,
          "peakGpuMemoryBytes": 846862734
        },
        {
          "queryId": "Q84",
          "cpuMs": 100.578,
          "gpuMs": 109.479,
          "speedup": 0.919,
          "cpuPlanningMs": 5.864,
          "gpuPlanningMs": 40.176,
          "cpuExecutionMs": 94.495,
          "gpuExecutionMs": 69.302,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 18,
          "peakGpuMemoryBytes": 856131214
        },
        {
          "queryId": "Q85",
          "cpuMs": 427.268,
          "gpuMs": 153.828,
          "speedup": 2.778,
          "cpuPlanningMs": 16.756,
          "gpuPlanningMs": 24.32,
          "cpuExecutionMs": 410.378,
          "gpuExecutionMs": 129.632,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 46,
          "peakGpuMemoryBytes": 5958003151
        },
        {
          "queryId": "Q86",
          "cpuMs": 152.887,
          "gpuMs": 75.81,
          "speedup": 2.017,
          "cpuPlanningMs": 11.111,
          "gpuPlanningMs": 10.691,
          "cpuExecutionMs": 141.776,
          "gpuExecutionMs": 65.306,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 38,
          "peakGpuMemoryBytes": 2580708659
        },
        {
          "queryId": "Q87",
          "cpuMs": 755.861,
          "gpuMs": 290.88,
          "speedup": 2.599,
          "cpuPlanningMs": 23.15,
          "gpuPlanningMs": 23.459,
          "cpuExecutionMs": 731.559,
          "gpuExecutionMs": 267.609,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 160,
          "peakGpuMemoryBytes": 5739786802
        },
        {
          "queryId": "Q88",
          "cpuMs": 2025.948,
          "gpuMs": 272.749,
          "speedup": 7.428,
          "cpuPlanningMs": 39.608,
          "gpuPlanningMs": 43.705,
          "cpuExecutionMs": 1986.339,
          "gpuExecutionMs": 229.053,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 6744938582
        },
        {
          "queryId": "Q89",
          "cpuMs": 472.61,
          "gpuMs": 243.581,
          "speedup": 1.94,
          "cpuPlanningMs": 23.306,
          "gpuPlanningMs": 76.951,
          "cpuExecutionMs": 450.109,
          "gpuExecutionMs": 166.591,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10933322599
        },
        {
          "queryId": "Q90",
          "cpuMs": 127.978,
          "gpuMs": 75.927,
          "speedup": 1.686,
          "cpuPlanningMs": 12.435,
          "gpuPlanningMs": 9.907,
          "cpuExecutionMs": 115.321,
          "gpuExecutionMs": 66.058,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 39,
          "peakGpuMemoryBytes": 1788178277
        },
        {
          "queryId": "Q91",
          "cpuMs": 111.369,
          "gpuMs": 70.86,
          "speedup": 1.572,
          "cpuPlanningMs": 7.617,
          "gpuPlanningMs": 14.111,
          "cpuExecutionMs": 103.752,
          "gpuExecutionMs": 55.357,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 9,
          "peakGpuMemoryBytes": 161664568
        },
        {
          "queryId": "Q92",
          "cpuMs": 176.187,
          "gpuMs": 99.907,
          "speedup": 1.764,
          "cpuPlanningMs": 12.338,
          "gpuPlanningMs": 22.816,
          "cpuExecutionMs": 161.647,
          "gpuExecutionMs": 76.897,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 74,
          "peakGpuMemoryBytes": 2414738850
        },
        {
          "queryId": "Q93",
          "cpuMs": 1232.442,
          "gpuMs": 166.414,
          "speedup": 7.406,
          "cpuPlanningMs": 19.578,
          "gpuPlanningMs": 5.953,
          "cpuExecutionMs": 1212.938,
          "gpuExecutionMs": 160.449,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 117,
          "peakGpuMemoryBytes": 11291540810
        },
        {
          "queryId": "Q94",
          "cpuMs": 209.612,
          "gpuMs": 190.945,
          "speedup": 1.098,
          "cpuPlanningMs": 13.17,
          "gpuPlanningMs": 53.098,
          "cpuExecutionMs": 196.002,
          "gpuExecutionMs": 137.847,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 79,
          "peakGpuMemoryBytes": 5039487121
        },
        {
          "queryId": "Q95",
          "cpuMs": 1309.502,
          "gpuMs": 212.916,
          "speedup": 6.15,
          "cpuPlanningMs": 14.441,
          "gpuPlanningMs": 54.529,
          "cpuExecutionMs": 1295.061,
          "gpuExecutionMs": 157.559,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 79,
          "peakGpuMemoryBytes": 4788040453
        },
        {
          "queryId": "Q96",
          "cpuMs": 326.353,
          "gpuMs": 230.95,
          "speedup": 1.413,
          "cpuPlanningMs": 19.783,
          "gpuPlanningMs": 11.572,
          "cpuExecutionMs": 306.532,
          "gpuExecutionMs": 219.365,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 6606022018
        },
        {
          "queryId": "Q97",
          "cpuMs": 744.641,
          "gpuMs": 196.802,
          "speedup": 3.784,
          "cpuPlanningMs": 21.143,
          "gpuPlanningMs": 8.184,
          "cpuExecutionMs": 723.498,
          "gpuExecutionMs": 188.618,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 185,
          "peakGpuMemoryBytes": 8410254187
        },
        {
          "queryId": "Q98",
          "cpuMs": 647.427,
          "gpuMs": 164.639,
          "speedup": 3.932,
          "cpuPlanningMs": 20.361,
          "gpuPlanningMs": 12.124,
          "cpuExecutionMs": 625.877,
          "gpuExecutionMs": 151.996,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9494109352
        },
        {
          "queryId": "Q99",
          "cpuMs": 467.256,
          "gpuMs": 148.717,
          "speedup": 3.142,
          "cpuPlanningMs": 18.268,
          "gpuPlanningMs": 13.681,
          "cpuExecutionMs": 450.346,
          "gpuExecutionMs": 135.257,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 28,
          "peakGpuMemoryBytes": 4639120520
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 99,
          "gpuTotalMs": 35518.39,
          "maxPeakGpuMemoryBytes": 41020898681,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 68.002,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 223.194,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 121.682,
              "peakGpuMemoryBytes": 8094348166,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1194.699,
              "peakGpuMemoryBytes": 23304408132,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 352.696,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 140.2,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 268.224,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 207.731,
              "peakGpuMemoryBytes": 7725461827,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 476.032,
              "peakGpuMemoryBytes": 41020898681,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.814,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 658.248,
              "peakGpuMemoryBytes": 12539311743,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 87.092,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 341.92,
              "peakGpuMemoryBytes": 9293329970,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 655.001,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.24,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 209.755,
              "peakGpuMemoryBytes": 5529619564,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 258.253,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 232.859,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 194.922,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 67.084,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.97,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 105.666,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1038.418,
              "peakGpuMemoryBytes": 26968242934,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 665.666,
              "peakGpuMemoryBytes": 12610137653,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 284.563,
              "peakGpuMemoryBytes": 12343153930,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.37,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 713.703,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 947.605,
              "peakGpuMemoryBytes": 10501993264,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 289.644,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 133.165,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 210.274,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.11,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 214.336,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 322.99,
              "peakGpuMemoryBytes": 11777164520,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 152.463,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 325.958,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.809,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 284.441,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.51,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 89.05,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.934,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 120.274,
              "peakGpuMemoryBytes": 8599550888,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 123.224,
              "peakGpuMemoryBytes": 6790402645,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 231.037,
              "peakGpuMemoryBytes": 8507248693,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 110.466,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 422.292,
              "peakGpuMemoryBytes": 10593684511,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 443.088,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 223.957,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 364.651,
              "peakGpuMemoryBytes": 10306973121,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 214.772,
              "peakGpuMemoryBytes": 9829524503,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 583.344,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 120.918,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 198.344,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 208.057,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 117.74,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 242.955,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 181.013,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 216.863,
              "peakGpuMemoryBytes": 9482624045,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 302.552,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.376,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 383.143,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 117.356,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 198.725,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 804.69,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 250.868,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 257.035,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1808.747,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 613.97,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 276.151,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 268.78,
              "peakGpuMemoryBytes": 9265236920,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 223.573,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5157.308,
              "peakGpuMemoryBytes": 17932374376,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 592.053,
              "peakGpuMemoryBytes": 12208937646,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 379.377,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 714.406,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 259.621,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 297.252,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 692.97,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1604.716,
              "peakGpuMemoryBytes": 10177302080,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 549.756,
              "peakGpuMemoryBytes": 11860383570,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 200.674,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.642,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 104.876,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.653,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 154.563,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.305,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 284.452,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 273.902,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 237.342,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 75.398,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 71.618,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 100.427,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 162.91,
              "peakGpuMemoryBytes": 11291542490,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 190.644,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 213.1,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 228.654,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.46,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 164.065,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 142.992,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 99,
          "gpuTotalMs": 35385.84,
          "maxPeakGpuMemoryBytes": 48520153458,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.753,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 223.002,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 124.333,
              "peakGpuMemoryBytes": 7863737274,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1247.97,
              "peakGpuMemoryBytes": 23304408132,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 353.539,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 140.051,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 267.805,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 205.289,
              "peakGpuMemoryBytes": 8678920815,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 520.77,
              "peakGpuMemoryBytes": 48520153458,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.057,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 648.759,
              "peakGpuMemoryBytes": 12539311743,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 85.225,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 342.393,
              "peakGpuMemoryBytes": 9293329970,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 657.367,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.234,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 214.719,
              "peakGpuMemoryBytes": 5531025824,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 258.614,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 230.203,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 191.995,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.73,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 111.628,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 103.756,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1038.727,
              "peakGpuMemoryBytes": 26968242934,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 660.16,
              "peakGpuMemoryBytes": 13206282834,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 286.113,
              "peakGpuMemoryBytes": 12343153930,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.27,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 709.623,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 934.155,
              "peakGpuMemoryBytes": 8602338929,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 289.415,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 127.541,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 210.208,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.519,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 213.927,
              "peakGpuMemoryBytes": 10880172744,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 325.271,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 153.006,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 326.232,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 92.728,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 280.447,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 96.039,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.073,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 43.282,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 118.425,
              "peakGpuMemoryBytes": 8599550888,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 122.849,
              "peakGpuMemoryBytes": 6790402645,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 231.747,
              "peakGpuMemoryBytes": 8507248693,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 109.424,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 418.652,
              "peakGpuMemoryBytes": 10636258389,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 423.881,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 226.059,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 365.313,
              "peakGpuMemoryBytes": 10306973121,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 212.445,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 585.896,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 119.966,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 199.184,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 207.255,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 118.882,
              "peakGpuMemoryBytes": 8599373353,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 240.92,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 179.739,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 218.702,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 301.589,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.549,
              "peakGpuMemoryBytes": 10897454500,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 382.788,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 115.052,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 200.521,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 799.351,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 251.042,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 254.527,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1733.412,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 612.972,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 280.312,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 264.382,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 223.211,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5061.107,
              "peakGpuMemoryBytes": 17944853544,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 600.156,
              "peakGpuMemoryBytes": 12208937646,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 396.651,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 708.826,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 256.925,
              "peakGpuMemoryBytes": 9848833725,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 297.688,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 694.739,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1595.373,
              "peakGpuMemoryBytes": 10176942820,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 552.496,
              "peakGpuMemoryBytes": 11788729718,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 200.919,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.714,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.864,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 114.029,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 153.684,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 73.046,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 281.014,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 272.387,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 244.026,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 75.97,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 69.359,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 100.61,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 163.678,
              "peakGpuMemoryBytes": 11291542490,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 193.383,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 212.989,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 229.714,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.796,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 163.434,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 144.288,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 99,
          "gpuTotalMs": 35448.302,
          "maxPeakGpuMemoryBytes": 32348385302,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.993,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 222.057,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.13,
              "peakGpuMemoryBytes": 8094348166,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1189.955,
              "peakGpuMemoryBytes": 23304408132,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 351.305,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 139.55,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 266.87,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 204.833,
              "peakGpuMemoryBytes": 7725461827,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 500.996,
              "peakGpuMemoryBytes": 32348385302,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.051,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 655.892,
              "peakGpuMemoryBytes": 12539311743,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 87.83,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 341.058,
              "peakGpuMemoryBytes": 9293329970,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 654.615,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.176,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 230.8,
              "peakGpuMemoryBytes": 5534400848,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 257.696,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 233.482,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 192.501,
              "peakGpuMemoryBytes": 11286509009,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 66.014,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 111.137,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 102.881,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1037.935,
              "peakGpuMemoryBytes": 26968242934,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 675.36,
              "peakGpuMemoryBytes": 13206282834,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 289.498,
              "peakGpuMemoryBytes": 12909598619,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 105.16,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 707.575,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 982.295,
              "peakGpuMemoryBytes": 6378858587,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 289.731,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 133.793,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 209.897,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.784,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 216.179,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 317.073,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 151.262,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 324.876,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.277,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 278.415,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 98.478,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.082,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 42.053,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 119.597,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 121.861,
              "peakGpuMemoryBytes": 6986670698,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 245.525,
              "peakGpuMemoryBytes": 5961393537,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 110.762,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 419.934,
              "peakGpuMemoryBytes": 10636258389,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 438.034,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 223.153,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 362.939,
              "peakGpuMemoryBytes": 10306973121,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 209.493,
              "peakGpuMemoryBytes": 11622072979,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 580.828,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 120.086,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 199.173,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 207.171,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 118.456,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 240.753,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 174.958,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 219.084,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 302.511,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.185,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 383.849,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 111.098,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 200.222,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 794.472,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 250.652,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 254.973,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1733.114,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 617.458,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 278.024,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 267.414,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 224.912,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5116.15,
              "peakGpuMemoryBytes": 17969811880,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 598.898,
              "peakGpuMemoryBytes": 11275881570,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 380.476,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 706.759,
              "peakGpuMemoryBytes": 16219470264,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 256.283,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 296.663,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 694.759,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1603.632,
              "peakGpuMemoryBytes": 10177302080,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 548.64,
              "peakGpuMemoryBytes": 11860383570,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 199.286,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.621,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.644,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.895,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 153.965,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 73.969,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 288.959,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 274.145,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 240.734,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 75.398,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 68.98,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 99.796,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 164.98,
              "peakGpuMemoryBytes": 11290848522,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 199.957,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 216.347,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 229.552,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.467,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 162.449,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 143.662,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 98,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 23304408544,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.167,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 219.499,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 119.841,
              "peakGpuMemoryBytes": 8094348166,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1277.823,
              "peakGpuMemoryBytes": 23304408544,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 352.907,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 138.139,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 267.801,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 204.805,
              "peakGpuMemoryBytes": 7725461827,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 492.319,
              "peakGpuMemoryBytes": 7600713131,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.995,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 707.732,
              "peakGpuMemoryBytes": 12539311743,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 87.865,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 338.505,
              "peakGpuMemoryBytes": 9293329194,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 657.649,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.742,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 243.856,
              "peakGpuMemoryBytes": 5537494620,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 260.14,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 227.42,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 195.403,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.977,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 109.924,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 103.172,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q24",
              "gpuMs": 680.686,
              "peakGpuMemoryBytes": 12610137653,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 288.75,
              "peakGpuMemoryBytes": 12909598619,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 105.097,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 701.484,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1064.121,
              "peakGpuMemoryBytes": 4683879433,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 289.748,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 129.337,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 211.847,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.136,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 215.43,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 319.451,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 152.947,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 328.599,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.608,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 283.308,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 96.912,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.582,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.377,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 117.581,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 123.181,
              "peakGpuMemoryBytes": 6790402645,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 243.125,
              "peakGpuMemoryBytes": 4422522625,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 110.279,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 420.909,
              "peakGpuMemoryBytes": 10636259013,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 441.579,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 224.693,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 365.147,
              "peakGpuMemoryBytes": 10306973121,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 211.263,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 582.304,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 120.118,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 198.347,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 204.416,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 120.067,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 241.373,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 189.256,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 218.572,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 302.939,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 242.911,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 384.848,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 115.386,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 199.6,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 804.027,
              "peakGpuMemoryBytes": 11043849052,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 249.637,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 255.35,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1994.144,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 615.333,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 278.965,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 264.353,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 223.132,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 4918.453,
              "peakGpuMemoryBytes": 17993990268,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 592.916,
              "peakGpuMemoryBytes": 12208937646,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 377.006,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 707.958,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 261.194,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 297.506,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 697.663,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1601.071,
              "peakGpuMemoryBytes": 10177302080,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 549.302,
              "peakGpuMemoryBytes": 11797225532,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 202.316,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.813,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 104.572,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 111.803,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 155.673,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.431,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 286.324,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 274.945,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 243.488,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 77.289,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 66.002,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 101.097,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 164.168,
              "peakGpuMemoryBytes": 11291542490,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 206.669,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 219.759,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 228.426,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.353,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 162.4,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 145.835,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 97,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 16799865210,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.283,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 224.418,
              "peakGpuMemoryBytes": 6811660561,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.068,
              "peakGpuMemoryBytes": 7918277822,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1412.714,
              "peakGpuMemoryBytes": 16799865210,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 356.843,
              "peakGpuMemoryBytes": 6001804519,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 138.65,
              "peakGpuMemoryBytes": 7618054271,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 265.637,
              "peakGpuMemoryBytes": 7434593744,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 215.123,
              "peakGpuMemoryBytes": 8345095679,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 509.781,
              "peakGpuMemoryBytes": 6755890314,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.009,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 742.543,
              "peakGpuMemoryBytes": 10382499611,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.903,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 352.064,
              "peakGpuMemoryBytes": 6027664742,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 667.861,
              "peakGpuMemoryBytes": 9480105890,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.285,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 269.604,
              "peakGpuMemoryBytes": 5543963416,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 272.32,
              "peakGpuMemoryBytes": 13074246315,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 231.3,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 196.691,
              "peakGpuMemoryBytes": 9747673930,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.785,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 114.471,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 106.611,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q24",
              "gpuMs": 717.928,
              "peakGpuMemoryBytes": 10853757938,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 291.026,
              "peakGpuMemoryBytes": 10315092922,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.269,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 704.145,
              "peakGpuMemoryBytes": 6689050466,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1157.402,
              "peakGpuMemoryBytes": 3878246679,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 306.342,
              "peakGpuMemoryBytes": 14178604386,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 127.431,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 212.801,
              "peakGpuMemoryBytes": 8930172458,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.473,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 225.596,
              "peakGpuMemoryBytes": 9479040699,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 335.512,
              "peakGpuMemoryBytes": 12482315752,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 153.695,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 323.306,
              "peakGpuMemoryBytes": 7790442104,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.146,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 278.694,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 96.304,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.394,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.0,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 126.096,
              "peakGpuMemoryBytes": 9375854925,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 131.236,
              "peakGpuMemoryBytes": 7787268626,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 259.277,
              "peakGpuMemoryBytes": 2951843318,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 109.672,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 422.08,
              "peakGpuMemoryBytes": 8482637157,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 450.076,
              "peakGpuMemoryBytes": 9221244542,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 233.104,
              "peakGpuMemoryBytes": 6815933860,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 377.199,
              "peakGpuMemoryBytes": 6753915340,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 225.3,
              "peakGpuMemoryBytes": 11170640124,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 586.172,
              "peakGpuMemoryBytes": 9162015827,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 126.32,
              "peakGpuMemoryBytes": 9375892173,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 202.757,
              "peakGpuMemoryBytes": 9043992544,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 208.428,
              "peakGpuMemoryBytes": 8968815615,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 123.987,
              "peakGpuMemoryBytes": 8757117430,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 250.834,
              "peakGpuMemoryBytes": 9462563399,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 179.557,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 225.155,
              "peakGpuMemoryBytes": 9309792295,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 304.517,
              "peakGpuMemoryBytes": 10474049072,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 252.257,
              "peakGpuMemoryBytes": 9512864839,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 389.698,
              "peakGpuMemoryBytes": 9880998352,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 112.916,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 205.237,
              "peakGpuMemoryBytes": 9043992544,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 813.454,
              "peakGpuMemoryBytes": 10104577584,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 245.248,
              "peakGpuMemoryBytes": 9032200567,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 277.753,
              "peakGpuMemoryBytes": 4015814270,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1798.03,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 638.578,
              "peakGpuMemoryBytes": 7535465742,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 277.226,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 275.214,
              "peakGpuMemoryBytes": 8908885317,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 234.029,
              "peakGpuMemoryBytes": 9382463980,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q73",
              "gpuMs": 613.381,
              "peakGpuMemoryBytes": 11739325586,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 422.447,
              "peakGpuMemoryBytes": 9858881727,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 731.149,
              "peakGpuMemoryBytes": 13247443008,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 267.623,
              "peakGpuMemoryBytes": 6819513327,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 297.424,
              "peakGpuMemoryBytes": 7115516632,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 757.691,
              "peakGpuMemoryBytes": 10615997524,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1606.457,
              "peakGpuMemoryBytes": 7857631544,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 565.539,
              "peakGpuMemoryBytes": 9458936333,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 213.047,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.286,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.486,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 113.87,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 154.948,
              "peakGpuMemoryBytes": 5374004359,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.954,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 287.226,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 282.559,
              "peakGpuMemoryBytes": 6491176302,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 249.926,
              "peakGpuMemoryBytes": 9041602255,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.283,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 71.846,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 101.105,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 169.53,
              "peakGpuMemoryBytes": 8402823942,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 215.938,
              "peakGpuMemoryBytes": 4224838325,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 230.834,
              "peakGpuMemoryBytes": 4294221796,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 230.126,
              "peakGpuMemoryBytes": 6352259738,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.453,
              "peakGpuMemoryBytes": 8187181365,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 167.546,
              "peakGpuMemoryBytes": 9311790409,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 141.966,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 12884901888,
          "completedCount": 97,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 12810680733,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 66.259,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 221.206,
              "peakGpuMemoryBytes": 6525105552,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 122.574,
              "peakGpuMemoryBytes": 5899901843,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1488.734,
              "peakGpuMemoryBytes": 12810680733,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 358.674,
              "peakGpuMemoryBytes": 4561363575,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 132.302,
              "peakGpuMemoryBytes": 6750978397,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 270.338,
              "peakGpuMemoryBytes": 5371710040,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 215.455,
              "peakGpuMemoryBytes": 6342267475,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 533.992,
              "peakGpuMemoryBytes": 3800801350,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 198.507,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 797.749,
              "peakGpuMemoryBytes": 7904835923,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.409,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 367.378,
              "peakGpuMemoryBytes": 4371936572,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 671.609,
              "peakGpuMemoryBytes": 7209945158,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.602,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 295.169,
              "peakGpuMemoryBytes": 5550432212,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 280.056,
              "peakGpuMemoryBytes": 9838693090,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 231.199,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 195.288,
              "peakGpuMemoryBytes": 7206475882,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 63.588,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 108.025,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 104.628,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q24",
              "gpuMs": 754.008,
              "peakGpuMemoryBytes": 8206557288,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 303.5,
              "peakGpuMemoryBytes": 7866033341,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.08,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 722.644,
              "peakGpuMemoryBytes": 4839245202,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1254.369,
              "peakGpuMemoryBytes": 3233959349,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 311.789,
              "peakGpuMemoryBytes": 10955545753,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 132.804,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 215.117,
              "peakGpuMemoryBytes": 6820759140,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.822,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 224.687,
              "peakGpuMemoryBytes": 7063912193,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 341.586,
              "peakGpuMemoryBytes": 9236877465,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 151.911,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 326.629,
              "peakGpuMemoryBytes": 5875770809,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.901,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 284.081,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.476,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.92,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.305,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 127.943,
              "peakGpuMemoryBytes": 6985967981,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 122.122,
              "peakGpuMemoryBytes": 5918006586,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 271.172,
              "peakGpuMemoryBytes": 2216566504,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 110.014,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 437.838,
              "peakGpuMemoryBytes": 6397099473,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 468.453,
              "peakGpuMemoryBytes": 6865422758,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 239.345,
              "peakGpuMemoryBytes": 5024066052,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 391.641,
              "peakGpuMemoryBytes": 4938264227,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 224.651,
              "peakGpuMemoryBytes": 8493818327,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 584.645,
              "peakGpuMemoryBytes": 6897384954,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 129.265,
              "peakGpuMemoryBytes": 6986005229,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 205.065,
              "peakGpuMemoryBytes": 6730506552,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 210.143,
              "peakGpuMemoryBytes": 6816918159,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 128.892,
              "peakGpuMemoryBytes": 6985244042,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 252.204,
              "peakGpuMemoryBytes": 7048457741,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 180.132,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 229.793,
              "peakGpuMemoryBytes": 6941056335,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 295.696,
              "peakGpuMemoryBytes": 8580975590,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 253.349,
              "peakGpuMemoryBytes": 7086438461,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 382.883,
              "peakGpuMemoryBytes": 7499049492,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 113.146,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 203.301,
              "peakGpuMemoryBytes": 6730506552,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 884.984,
              "peakGpuMemoryBytes": 8876848640,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 256.88,
              "peakGpuMemoryBytes": 7635810456,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 288.819,
              "peakGpuMemoryBytes": 4257188680,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 2172.639,
              "peakGpuMemoryBytes": 12658289124,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 657.287,
              "peakGpuMemoryBytes": 5660526907,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 283.229,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 267.897,
              "peakGpuMemoryBytes": 6770441021,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 235.819,
              "peakGpuMemoryBytes": 6984003122,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q73",
              "gpuMs": 617.138,
              "peakGpuMemoryBytes": 8687215583,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 416.395,
              "peakGpuMemoryBytes": 7773222944,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 774.579,
              "peakGpuMemoryBytes": 11078971649,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 266.421,
              "peakGpuMemoryBytes": 5489696840,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 306.225,
              "peakGpuMemoryBytes": 5312056298,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 967.895,
              "peakGpuMemoryBytes": 9375679250,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1645.645,
              "peakGpuMemoryBytes": 6079679449,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 577.868,
              "peakGpuMemoryBytes": 8273026930,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 206.173,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 122.767,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 104.774,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.198,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 156.629,
              "peakGpuMemoryBytes": 5958001974,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.305,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 285.456,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 278.526,
              "peakGpuMemoryBytes": 5574181093,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 251.63,
              "peakGpuMemoryBytes": 6729222119,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 75.87,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 71.35,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 101.975,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 172.143,
              "peakGpuMemoryBytes": 6736485958,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 225.108,
              "peakGpuMemoryBytes": 4892766940,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 234.761,
              "peakGpuMemoryBytes": 4537219243,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 227.91,
              "peakGpuMemoryBytes": 4766430222,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 192.464,
              "peakGpuMemoryBytes": 6857736551,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 173.161,
              "peakGpuMemoryBytes": 6941083457,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 130.203,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 8589934592,
          "completedCount": 96,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 8492085728,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 66.317,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 222.384,
              "peakGpuMemoryBytes": 6179989803,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 126.727,
              "peakGpuMemoryBytes": 3945683570,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1716.813,
              "peakGpuMemoryBytes": 8492085728,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 381.283,
              "peakGpuMemoryBytes": 3588014640,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 138.673,
              "peakGpuMemoryBytes": 7542300936,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 286.527,
              "peakGpuMemoryBytes": 3730998856,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 226.307,
              "peakGpuMemoryBytes": 4284804961,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 572.619,
              "peakGpuMemoryBytes": 2973499257,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 195.355,
              "peakGpuMemoryBytes": 4101085280,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 925.64,
              "peakGpuMemoryBytes": 5817427705,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.439,
              "peakGpuMemoryBytes": 2340972130,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 404.526,
              "peakGpuMemoryBytes": 2738052637,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 675.211,
              "peakGpuMemoryBytes": 5607123964,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 46.11,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 351.697,
              "peakGpuMemoryBytes": 5563369804,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 287.224,
              "peakGpuMemoryBytes": 6602193785,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 233.865,
              "peakGpuMemoryBytes": 3310369562,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 211.055,
              "peakGpuMemoryBytes": 4918863835,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.053,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.866,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 104.3,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q24",
              "gpuMs": 812.51,
              "peakGpuMemoryBytes": 5940586587,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 310.85,
              "peakGpuMemoryBytes": 5699943891,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 103.541,
              "peakGpuMemoryBytes": 3833099405,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 762.497,
              "peakGpuMemoryBytes": 3354141886,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1463.084,
              "peakGpuMemoryBytes": 1300133992,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 321.007,
              "peakGpuMemoryBytes": 7732033748,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 130.67,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 219.642,
              "peakGpuMemoryBytes": 4535923379,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.585,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 235.151,
              "peakGpuMemoryBytes": 4656086629,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 351.871,
              "peakGpuMemoryBytes": 6247324890,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 151.108,
              "peakGpuMemoryBytes": 4147218576,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 342.015,
              "peakGpuMemoryBytes": 3755831282,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.66,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 281.485,
              "peakGpuMemoryBytes": 4346655990,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.961,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 89.76,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.034,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 136.022,
              "peakGpuMemoryBytes": 4597641071,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 125.812,
              "peakGpuMemoryBytes": 3893644666,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 302.108,
              "peakGpuMemoryBytes": 1492827005,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 116.246,
              "peakGpuMemoryBytes": 2279010289,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 470.755,
              "peakGpuMemoryBytes": 4259326215,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 436.872,
              "peakGpuMemoryBytes": 5627322663,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 255.721,
              "peakGpuMemoryBytes": 3254018125,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 427.736,
              "peakGpuMemoryBytes": 3414902996,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 253.484,
              "peakGpuMemoryBytes": 5594029412,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 590.644,
              "peakGpuMemoryBytes": 5600275008,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 136.683,
              "peakGpuMemoryBytes": 4597678319,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 207.111,
              "peakGpuMemoryBytes": 4439114756,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 214.973,
              "peakGpuMemoryBytes": 4812607268,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 135.999,
              "peakGpuMemoryBytes": 4597018676,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 261.548,
              "peakGpuMemoryBytes": 4640644161,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 184.715,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 236.344,
              "peakGpuMemoryBytes": 4595211213,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 304.231,
              "peakGpuMemoryBytes": 6606363825,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 262.546,
              "peakGpuMemoryBytes": 4676976833,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 407.431,
              "peakGpuMemoryBytes": 4862975381,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 111.731,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 210.725,
              "peakGpuMemoryBytes": 4416952712,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 1072.654,
              "peakGpuMemoryBytes": 7379027162,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 265.995,
              "peakGpuMemoryBytes": 7635809944,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 300.852,
              "peakGpuMemoryBytes": 4012578673,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q68",
              "gpuMs": 699.03,
              "peakGpuMemoryBytes": 3799391382,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 273.503,
              "peakGpuMemoryBytes": 4094311768,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 283.143,
              "peakGpuMemoryBytes": 5102077014,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 243.826,
              "peakGpuMemoryBytes": 4587736416,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q73",
              "gpuMs": 640.777,
              "peakGpuMemoryBytes": 5873055536,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 466.404,
              "peakGpuMemoryBytes": 5938415380,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 798.018,
              "peakGpuMemoryBytes": 8299666137,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 289.119,
              "peakGpuMemoryBytes": 3974723811,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 309.457,
              "peakGpuMemoryBytes": 3685922719,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 1059.965,
              "peakGpuMemoryBytes": 7625687615,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1742.113,
              "peakGpuMemoryBytes": 4239057615,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 629.801,
              "peakGpuMemoryBytes": 5301992098,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 197.488,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.706,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.397,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 111.979,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 167.305,
              "peakGpuMemoryBytes": 4159213998,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 76.049,
              "peakGpuMemoryBytes": 2519034825,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 284.813,
              "peakGpuMemoryBytes": 4346655990,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 289.236,
              "peakGpuMemoryBytes": 6485555568,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 254.23,
              "peakGpuMemoryBytes": 4416500455,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.639,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 69.915,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 103.071,
              "peakGpuMemoryBytes": 2349099336,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 183.197,
              "peakGpuMemoryBytes": 4592853813,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 262.244,
              "peakGpuMemoryBytes": 4222449854,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 264.533,
              "peakGpuMemoryBytes": 4292745094,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 232.468,
              "peakGpuMemoryBytes": 6351923048,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 198.863,
              "peakGpuMemoryBytes": 8086758298,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 181.338,
              "peakGpuMemoryBytes": 4600885099,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 144.571,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        }
      ]
    }
  ]
} as const satisfies { datasets: readonly { rows: readonly TpcdsBenchmarkRow[]; memoryLimits: readonly TpchMemoryLimit[]; [key: string]: unknown }[]; [key: string]: unknown };
