// Generated from tpcds-f21d37c81/tpcds/*/*.tsv, tpcds-memory/*/*/gpu.tsv, layout.json and page-cache.json.
// Do not hand-edit benchmark values; regenerate from the run directory.

import type {TpchMemoryLimit} from './tpchBenchmark';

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

export const tpcdsBenchmark = {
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
    "sourceRevision": "f21d37c81c7f059f01789fdc0f1a161aab590aa5",
    "cudfRevision": "67b57f9319a12139de759b50a32a67488276a2d3",
    "treeHash": "8e0413eb9f07b2cdf7c4a5ef6d18359d7a41de46",
    "measuredAtUtcDate": "2026-12-31",
    "worktreeChanges": false,
    "binarySha256": {
      "native_tpch_benchmark": "671c3c645d5451680c1a8c1b46d8ee5dfa9ec48916cbd12d4042eff3d1ad8db4",
      "tpcds_gpu_cpu_bench": "39cf9c9b2d79f644ef0c240ed54d86f408b8ee420b397f9e629d7e82144097f6",
      "native_tpcds_parity_report": "ae2235d2011a62fc1f27d62b19aeeff4f0567f4c7f24390192716ce86586e7af",
      "algeon_server": "e60c603f9cb9259739f39aad652bdd5cba8dbd02ab11f9c116b3666485946232",
      "algeon_tools": "2c2926ee102ec17d4f174164ad04c8c74735e91b8119535cce4f8590d9994455"
    },
    "nativeLibSha256": {
      "libcudf_rust.so": "a2bf5769ac772a5080cfe19247a71d4f2bf73057f316fe2e8c2a4c25214ed218",
      "libcudf.so": "9793dc54b2f68a422d8bcc82acc4edd8438522b72dd978ac29247d088eb31002"
    }
  },
  "config": {
    "warmups": 1,
    "iterations": 5,
    "wallTimeBoundary": "sql_planning_and_collect",
    "cpuMemoryLimitBytes": 257698037760,
    "queryTimeoutSeconds": 600,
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
        "comparedCount": 99,
        "cpuTotalMs": 290894.198,
        "gpuTotalMs": 35246.234,
        "speedup": 8.253,
        "cpuPlanningTotalMs": 2276.72,
        "gpuPlanningTotalMs": 2812.596,
        "cpuPlanningShare": 0.00783,
        "gpuPlanningShare": 0.0798,
        "nativeQueryCount": 99,
        "parityMatchedCount": 99,
        "parityComparisonModeCounts": {
          "ordered_exact": 75,
          "ordered_float_tolerant": 15,
          "unordered_exact": 8,
          "unordered_float_tolerant": 1
        },
        "maxPeakGpuMemoryBytes": 41020898681
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 301.413,
          "cpuFailureCode": null,
          "gpuMs": 67.674,
          "speedup": 4.454,
          "cpuPlanningMs": 8.587,
          "gpuPlanningMs": 7.912,
          "cpuExecutionMs": 292.262,
          "gpuExecutionMs": 59.762,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 16,
          "peakGpuMemoryBytes": 1388058519
        },
        {
          "queryId": "Q02",
          "cpuMs": 864.464,
          "cpuFailureCode": null,
          "gpuMs": 221.107,
          "speedup": 3.91,
          "cpuPlanningMs": 24.744,
          "gpuPlanningMs": 13.399,
          "cpuExecutionMs": 839.72,
          "gpuExecutionMs": 207.788,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 119,
          "peakGpuMemoryBytes": 6840303345
        },
        {
          "queryId": "Q03",
          "cpuMs": 356.685,
          "cpuFailureCode": null,
          "gpuMs": 121.915,
          "speedup": 2.926,
          "cpuPlanningMs": 20.735,
          "gpuPlanningMs": 9.201,
          "cpuExecutionMs": 336.431,
          "gpuExecutionMs": 112.731,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8052647740
        },
        {
          "queryId": "Q04",
          "cpuMs": 9082.735,
          "cpuFailureCode": null,
          "gpuMs": 1239.56,
          "speedup": 7.327,
          "cpuPlanningMs": 46.929,
          "gpuPlanningMs": 37.031,
          "cpuExecutionMs": 9038.028,
          "gpuExecutionMs": 1202.54,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 227,
          "peakGpuMemoryBytes": 11141534604
        },
        {
          "queryId": "Q05",
          "cpuMs": 659.172,
          "cpuFailureCode": null,
          "gpuMs": 351.086,
          "speedup": 1.878,
          "cpuPlanningMs": 27.289,
          "gpuPlanningMs": 41.75,
          "cpuExecutionMs": 630.35,
          "gpuExecutionMs": 309.325,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 200,
          "peakGpuMemoryBytes": 8974513763
        },
        {
          "queryId": "Q06",
          "cpuMs": 670.234,
          "cpuFailureCode": null,
          "gpuMs": 139.026,
          "speedup": 4.821,
          "cpuPlanningMs": 23.672,
          "gpuPlanningMs": 9.588,
          "cpuExecutionMs": 646.702,
          "gpuExecutionMs": 129.576,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 7841126965
        },
        {
          "queryId": "Q07",
          "cpuMs": 738.375,
          "cpuFailureCode": null,
          "gpuMs": 271.434,
          "speedup": 2.72,
          "cpuPlanningMs": 21.481,
          "gpuPlanningMs": 13.966,
          "cpuExecutionMs": 717.111,
          "gpuExecutionMs": 256.149,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 108,
          "peakGpuMemoryBytes": 9084394912
        },
        {
          "queryId": "Q08",
          "cpuMs": 394.521,
          "cpuFailureCode": null,
          "gpuMs": 202.944,
          "speedup": 1.944,
          "cpuPlanningMs": 24.616,
          "gpuPlanningMs": 31.051,
          "cpuExecutionMs": 370.093,
          "gpuExecutionMs": 171.549,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 8678920815
        },
        {
          "queryId": "Q09",
          "cpuMs": 1832.145,
          "cpuFailureCode": null,
          "gpuMs": 473.113,
          "speedup": 3.873,
          "cpuPlanningMs": 30.147,
          "gpuPlanningMs": 23.114,
          "cpuExecutionMs": 1803.156,
          "gpuExecutionMs": 449.967,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 105,
          "peakGpuMemoryBytes": 41020898681
        },
        {
          "queryId": "Q10",
          "cpuMs": 369.358,
          "cpuFailureCode": null,
          "gpuMs": 196.004,
          "speedup": 1.884,
          "cpuPlanningMs": 26.783,
          "gpuPlanningMs": 60.47,
          "cpuExecutionMs": 342.467,
          "gpuExecutionMs": 135.519,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5230197820
        },
        {
          "queryId": "Q11",
          "cpuMs": 5696.693,
          "cpuFailureCode": null,
          "gpuMs": 651.389,
          "speedup": 8.745,
          "cpuPlanningMs": 32.09,
          "gpuPlanningMs": 21.721,
          "cpuExecutionMs": 5664.03,
          "gpuExecutionMs": 629.668,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 14162757295
        },
        {
          "queryId": "Q12",
          "cpuMs": 224.091,
          "cpuFailureCode": null,
          "gpuMs": 89.235,
          "speedup": 2.511,
          "cpuPlanningMs": 11.43,
          "gpuPlanningMs": 10.671,
          "cpuExecutionMs": 213.241,
          "gpuExecutionMs": 78.617,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 38,
          "peakGpuMemoryBytes": 2407052696
        },
        {
          "queryId": "Q13",
          "cpuMs": 1080.875,
          "cpuFailureCode": null,
          "gpuMs": 330.113,
          "speedup": 3.274,
          "cpuPlanningMs": 25.196,
          "gpuPlanningMs": 24.224,
          "cpuExecutionMs": 1055.679,
          "gpuExecutionMs": 305.827,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_float_tolerant",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 9303035371
        },
        {
          "queryId": "Q14",
          "cpuMs": 5541.425,
          "cpuFailureCode": null,
          "gpuMs": 659.157,
          "speedup": 8.407,
          "cpuPlanningMs": 49.307,
          "gpuPlanningMs": 78.799,
          "cpuExecutionMs": 5492.627,
          "gpuExecutionMs": 579.249,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 555,
          "peakGpuMemoryBytes": 10584699432
        },
        {
          "queryId": "Q15",
          "cpuMs": 138.508,
          "cpuFailureCode": null,
          "gpuMs": 46.451,
          "speedup": 2.982,
          "cpuPlanningMs": 17.203,
          "gpuPlanningMs": 9.948,
          "cpuExecutionMs": 120.813,
          "gpuExecutionMs": 36.504,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 7,
          "peakGpuMemoryBytes": 487781404
        },
        {
          "queryId": "Q16",
          "cpuMs": 316.868,
          "cpuFailureCode": null,
          "gpuMs": 209.998,
          "speedup": 1.509,
          "cpuPlanningMs": 20.497,
          "gpuPlanningMs": 54.789,
          "cpuExecutionMs": 292.963,
          "gpuExecutionMs": 154.668,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 99,
          "peakGpuMemoryBytes": 5529619564
        },
        {
          "queryId": "Q17",
          "cpuMs": 1449.368,
          "cpuFailureCode": null,
          "gpuMs": 260.685,
          "speedup": 5.56,
          "cpuPlanningMs": 24.862,
          "gpuPlanningMs": 37.616,
          "cpuExecutionMs": 1424.381,
          "gpuExecutionMs": 223.618,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 129,
          "peakGpuMemoryBytes": 15722174254
        },
        {
          "queryId": "Q18",
          "cpuMs": 366.494,
          "cpuFailureCode": null,
          "gpuMs": 236.39,
          "speedup": 1.55,
          "cpuPlanningMs": 21.033,
          "gpuPlanningMs": 80.13,
          "cpuExecutionMs": 345.58,
          "gpuExecutionMs": 155.242,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 22,
          "peakGpuMemoryBytes": 3385571475
        },
        {
          "queryId": "Q19",
          "cpuMs": 487.57,
          "cpuFailureCode": null,
          "gpuMs": 193.454,
          "speedup": 2.52,
          "cpuPlanningMs": 21.715,
          "gpuPlanningMs": 19.81,
          "cpuExecutionMs": 465.855,
          "gpuExecutionMs": 173.871,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 12035110530
        },
        {
          "queryId": "Q20",
          "cpuMs": 138.96,
          "cpuFailureCode": null,
          "gpuMs": 64.703,
          "speedup": 2.148,
          "cpuPlanningMs": 17.107,
          "gpuPlanningMs": 11.445,
          "cpuExecutionMs": 121.384,
          "gpuExecutionMs": 53.264,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 3,
          "peakGpuMemoryBytes": 98596056
        },
        {
          "queryId": "Q21",
          "cpuMs": 310.95,
          "cpuFailureCode": null,
          "gpuMs": 111.02,
          "speedup": 2.801,
          "cpuPlanningMs": 8.592,
          "gpuPlanningMs": 10.65,
          "cpuExecutionMs": 302.428,
          "gpuExecutionMs": 100.21,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 5,
          "peakGpuMemoryBytes": 2646601579
        },
        {
          "queryId": "Q22",
          "cpuMs": 1233.78,
          "cpuFailureCode": null,
          "gpuMs": 104.697,
          "speedup": 11.784,
          "cpuPlanningMs": 6.761,
          "gpuPlanningMs": 8.443,
          "cpuExecutionMs": 1227.039,
          "gpuExecutionMs": 96.255,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 5,
          "peakGpuMemoryBytes": 3722334916
        },
        {
          "queryId": "Q23",
          "cpuMs": 8319.242,
          "cpuFailureCode": null,
          "gpuMs": 1043.436,
          "speedup": 7.973,
          "cpuPlanningMs": 40.754,
          "gpuPlanningMs": 49.583,
          "cpuExecutionMs": 8278.183,
          "gpuExecutionMs": 993.737,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 356,
          "peakGpuMemoryBytes": 12888838954
        },
        {
          "queryId": "Q24",
          "cpuMs": 2490.815,
          "cpuFailureCode": null,
          "gpuMs": 686.632,
          "speedup": 3.628,
          "cpuPlanningMs": 28.659,
          "gpuPlanningMs": 18.653,
          "cpuExecutionMs": 2462.03,
          "gpuExecutionMs": 668.014,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 227,
          "peakGpuMemoryBytes": 12610087056
        },
        {
          "queryId": "Q25",
          "cpuMs": 1612.551,
          "cpuFailureCode": null,
          "gpuMs": 286.98,
          "speedup": 5.619,
          "cpuPlanningMs": 24.0,
          "gpuPlanningMs": 32.883,
          "cpuExecutionMs": 1588.551,
          "gpuExecutionMs": 254.057,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 128,
          "peakGpuMemoryBytes": 12461522815
        },
        {
          "queryId": "Q26",
          "cpuMs": 223.763,
          "cpuFailureCode": null,
          "gpuMs": 103.81,
          "speedup": 2.156,
          "cpuPlanningMs": 18.504,
          "gpuPlanningMs": 13.916,
          "cpuExecutionMs": 205.281,
          "gpuExecutionMs": 90.114,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 21,
          "peakGpuMemoryBytes": 4360978471
        },
        {
          "queryId": "Q27",
          "cpuMs": 1977.265,
          "cpuFailureCode": null,
          "gpuMs": 712.828,
          "speedup": 2.774,
          "cpuPlanningMs": 30.386,
          "gpuPlanningMs": 25.527,
          "cpuExecutionMs": 1946.879,
          "gpuExecutionMs": 687.301,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 214,
          "peakGpuMemoryBytes": 8172090442
        },
        {
          "queryId": "Q28",
          "cpuMs": 2404.99,
          "cpuFailureCode": null,
          "gpuMs": 947.961,
          "speedup": 2.537,
          "cpuPlanningMs": 26.51,
          "gpuPlanningMs": 15.69,
          "cpuExecutionMs": 2378.823,
          "gpuExecutionMs": 932.175,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 624,
          "peakGpuMemoryBytes": 10500118120
        },
        {
          "queryId": "Q29",
          "cpuMs": 1697.647,
          "cpuFailureCode": null,
          "gpuMs": 292.49,
          "speedup": 5.804,
          "cpuPlanningMs": 24.249,
          "gpuPlanningMs": 28.471,
          "cpuExecutionMs": 1673.782,
          "gpuExecutionMs": 263.988,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 168,
          "peakGpuMemoryBytes": 16815871437
        },
        {
          "queryId": "Q30",
          "cpuMs": 361.062,
          "cpuFailureCode": null,
          "gpuMs": 130.998,
          "speedup": 2.756,
          "cpuPlanningMs": 9.864,
          "gpuPlanningMs": 51.323,
          "cpuExecutionMs": 349.471,
          "gpuExecutionMs": 79.836,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 8,
          "peakGpuMemoryBytes": 571204695
        },
        {
          "queryId": "Q31",
          "cpuMs": 1376.064,
          "cpuFailureCode": null,
          "gpuMs": 209.186,
          "speedup": 6.578,
          "cpuPlanningMs": 31.413,
          "gpuPlanningMs": 21.726,
          "cpuExecutionMs": 1343.932,
          "gpuExecutionMs": 187.609,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 143,
          "peakGpuMemoryBytes": 9281696995
        },
        {
          "queryId": "Q32",
          "cpuMs": 140.119,
          "cpuFailureCode": null,
          "gpuMs": 56.624,
          "speedup": 2.475,
          "cpuPlanningMs": 19.636,
          "gpuPlanningMs": 23.851,
          "cpuExecutionMs": 120.495,
          "gpuExecutionMs": 33.106,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 8,
          "peakGpuMemoryBytes": 444161996
        },
        {
          "queryId": "Q33",
          "cpuMs": 436.053,
          "cpuFailureCode": null,
          "gpuMs": 216.434,
          "speedup": 2.015,
          "cpuPlanningMs": 25.823,
          "gpuPlanningMs": 31.406,
          "cpuExecutionMs": 410.058,
          "gpuExecutionMs": 185.028,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 11455197996
        },
        {
          "queryId": "Q34",
          "cpuMs": 485.555,
          "cpuFailureCode": null,
          "gpuMs": 324.985,
          "speedup": 1.494,
          "cpuPlanningMs": 21.907,
          "gpuPlanningMs": 22.419,
          "cpuExecutionMs": 462.942,
          "gpuExecutionMs": 302.63,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 12981818860
        },
        {
          "queryId": "Q35",
          "cpuMs": 547.846,
          "cpuFailureCode": null,
          "gpuMs": 152.275,
          "speedup": 3.598,
          "cpuPlanningMs": 26.136,
          "gpuPlanningMs": 14.27,
          "cpuExecutionMs": 521.694,
          "gpuExecutionMs": 137.922,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5395675764
        },
        {
          "queryId": "Q36",
          "cpuMs": 1685.422,
          "cpuFailureCode": null,
          "gpuMs": 328.393,
          "speedup": 5.132,
          "cpuPlanningMs": 29.012,
          "gpuPlanningMs": 23.403,
          "cpuExecutionMs": 1654.605,
          "gpuExecutionMs": 304.434,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 9807363132
        },
        {
          "queryId": "Q37",
          "cpuMs": 198.69,
          "cpuFailureCode": null,
          "gpuMs": 95.169,
          "speedup": 2.088,
          "cpuPlanningMs": 17.513,
          "gpuPlanningMs": 6.429,
          "cpuExecutionMs": 181.317,
          "gpuExecutionMs": 88.421,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 93,
          "peakGpuMemoryBytes": 2304357436
        },
        {
          "queryId": "Q38",
          "cpuMs": 728.576,
          "cpuFailureCode": null,
          "gpuMs": 282.209,
          "speedup": 2.582,
          "cpuPlanningMs": 22.261,
          "gpuPlanningMs": 23.551,
          "cpuExecutionMs": 706.636,
          "gpuExecutionMs": 258.658,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 160,
          "peakGpuMemoryBytes": 5739786802
        },
        {
          "queryId": "Q39",
          "cpuMs": 698.299,
          "cpuFailureCode": null,
          "gpuMs": 96.706,
          "speedup": 7.221,
          "cpuPlanningMs": 12.922,
          "gpuPlanningMs": 11.271,
          "cpuExecutionMs": 685.63,
          "gpuExecutionMs": 85.412,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 26,
          "peakGpuMemoryBytes": 1167255472
        },
        {
          "queryId": "Q40",
          "cpuMs": 186.419,
          "cpuFailureCode": null,
          "gpuMs": 89.25,
          "speedup": 2.089,
          "cpuPlanningMs": 18.822,
          "gpuPlanningMs": 12.466,
          "cpuExecutionMs": 167.079,
          "gpuExecutionMs": 76.113,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 14,
          "peakGpuMemoryBytes": 1113465042
        },
        {
          "queryId": "Q41",
          "cpuMs": 41.631,
          "cpuFailureCode": null,
          "gpuMs": 41.869,
          "speedup": 0.994,
          "cpuPlanningMs": 7.298,
          "gpuPlanningMs": 8.764,
          "cpuExecutionMs": 34.527,
          "gpuExecutionMs": 33.128,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2,
          "peakGpuMemoryBytes": 19484329
        },
        {
          "queryId": "Q42",
          "cpuMs": 280.175,
          "cpuFailureCode": null,
          "gpuMs": 118.885,
          "speedup": 2.357,
          "cpuPlanningMs": 19.816,
          "gpuPlanningMs": 9.48,
          "cpuExecutionMs": 260.371,
          "gpuExecutionMs": 109.535,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9559678384
        },
        {
          "queryId": "Q43",
          "cpuMs": 380.198,
          "cpuFailureCode": null,
          "gpuMs": 123.168,
          "speedup": 3.087,
          "cpuPlanningMs": 20.64,
          "gpuPlanningMs": 10.298,
          "cpuExecutionMs": 359.943,
          "gpuExecutionMs": 112.955,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8098774934
        },
        {
          "queryId": "Q44",
          "cpuMs": 674.579,
          "cpuFailureCode": null,
          "gpuMs": 232.44,
          "speedup": 2.902,
          "cpuPlanningMs": 24.438,
          "gpuPlanningMs": 12.845,
          "cpuExecutionMs": 649.827,
          "gpuExecutionMs": 219.586,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 209,
          "peakGpuMemoryBytes": 8507248693
        },
        {
          "queryId": "Q45",
          "cpuMs": 414.949,
          "cpuFailureCode": null,
          "gpuMs": 110.611,
          "speedup": 3.751,
          "cpuPlanningMs": 12.984,
          "gpuPlanningMs": 11.55,
          "cpuExecutionMs": 401.965,
          "gpuExecutionMs": 99.225,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 42,
          "peakGpuMemoryBytes": 2700733301
        },
        {
          "queryId": "Q46",
          "cpuMs": 866.608,
          "cpuFailureCode": null,
          "gpuMs": 421.352,
          "speedup": 2.057,
          "cpuPlanningMs": 22.454,
          "gpuPlanningMs": 17.363,
          "cpuExecutionMs": 844.07,
          "gpuExecutionMs": 404.396,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 10636258389
        },
        {
          "queryId": "Q47",
          "cpuMs": 4557.215,
          "cpuFailureCode": null,
          "gpuMs": 434.836,
          "speedup": 10.48,
          "cpuPlanningMs": 36.981,
          "gpuPlanningMs": 36.699,
          "cpuExecutionMs": 4519.918,
          "gpuExecutionMs": 398.13,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 11148507030
        },
        {
          "queryId": "Q48",
          "cpuMs": 900.234,
          "cpuFailureCode": null,
          "gpuMs": 227.973,
          "speedup": 3.949,
          "cpuPlanningMs": 22.453,
          "gpuPlanningMs": 16.977,
          "cpuExecutionMs": 877.78,
          "gpuExecutionMs": 210.053,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 108,
          "peakGpuMemoryBytes": 10399788340
        },
        {
          "queryId": "Q49",
          "cpuMs": 810.594,
          "cpuFailureCode": null,
          "gpuMs": 364.985,
          "speedup": 2.221,
          "cpuPlanningMs": 34.824,
          "gpuPlanningMs": 37.275,
          "cpuExecutionMs": 774.334,
          "gpuExecutionMs": 327.53,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 168,
          "peakGpuMemoryBytes": 10216742466
        },
        {
          "queryId": "Q50",
          "cpuMs": 1172.961,
          "cpuFailureCode": null,
          "gpuMs": 217.319,
          "speedup": 5.397,
          "cpuPlanningMs": 23.902,
          "gpuPlanningMs": 13.101,
          "cpuExecutionMs": 1148.791,
          "gpuExecutionMs": 204.309,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 118,
          "peakGpuMemoryBytes": 11586741189
        },
        {
          "queryId": "Q51",
          "cpuMs": 2664.907,
          "cpuFailureCode": null,
          "gpuMs": 585.003,
          "speedup": 4.555,
          "cpuPlanningMs": 22.265,
          "gpuPlanningMs": 18.74,
          "cpuExecutionMs": 2642.259,
          "gpuExecutionMs": 566.263,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 141,
          "peakGpuMemoryBytes": 8031936769
        },
        {
          "queryId": "Q52",
          "cpuMs": 276.881,
          "cpuFailureCode": null,
          "gpuMs": 118.692,
          "speedup": 2.333,
          "cpuPlanningMs": 19.895,
          "gpuPlanningMs": 10.049,
          "cpuExecutionMs": 256.417,
          "gpuExecutionMs": 108.643,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9559715632
        },
        {
          "queryId": "Q53",
          "cpuMs": 426.253,
          "cpuFailureCode": null,
          "gpuMs": 196.131,
          "speedup": 2.173,
          "cpuPlanningMs": 21.748,
          "gpuPlanningMs": 66.394,
          "cpuExecutionMs": 403.958,
          "gpuExecutionMs": 129.504,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10937139800
        },
        {
          "queryId": "Q54",
          "cpuMs": 739.965,
          "cpuFailureCode": null,
          "gpuMs": 205.787,
          "speedup": 3.596,
          "cpuPlanningMs": 27.146,
          "gpuPlanningMs": 32.707,
          "cpuExecutionMs": 711.108,
          "gpuExecutionMs": 173.003,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 226,
          "peakGpuMemoryBytes": 9815009087
        },
        {
          "queryId": "Q55",
          "cpuMs": 278.284,
          "cpuFailureCode": null,
          "gpuMs": 119.2,
          "speedup": 2.335,
          "cpuPlanningMs": 19.664,
          "gpuPlanningMs": 9.725,
          "cpuExecutionMs": 258.619,
          "gpuExecutionMs": 109.694,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 8599373353
        },
        {
          "queryId": "Q56",
          "cpuMs": 440.106,
          "cpuFailureCode": null,
          "gpuMs": 242.605,
          "speedup": 1.814,
          "cpuPlanningMs": 27.274,
          "gpuPlanningMs": 32.075,
          "cpuExecutionMs": 412.155,
          "gpuExecutionMs": 208.38,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 146,
          "peakGpuMemoryBytes": 11438073848
        },
        {
          "queryId": "Q57",
          "cpuMs": 1267.152,
          "cpuFailureCode": null,
          "gpuMs": 179.803,
          "speedup": 7.047,
          "cpuPlanningMs": 32.55,
          "gpuPlanningMs": 34.468,
          "cpuExecutionMs": 1231.601,
          "gpuExecutionMs": 145.386,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 23,
          "peakGpuMemoryBytes": 3102279037
        },
        {
          "queryId": "Q58",
          "cpuMs": 1307.411,
          "cpuFailureCode": null,
          "gpuMs": 219.429,
          "speedup": 5.958,
          "cpuPlanningMs": 27.869,
          "gpuPlanningMs": 18.187,
          "cpuExecutionMs": 1279.542,
          "gpuExecutionMs": 200.478,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 224,
          "peakGpuMemoryBytes": 9491975534
        },
        {
          "queryId": "Q59",
          "cpuMs": 1994.326,
          "cpuFailureCode": null,
          "gpuMs": 306.232,
          "speedup": 6.512,
          "cpuPlanningMs": 26.064,
          "gpuPlanningMs": 13.499,
          "cpuExecutionMs": 1968.405,
          "gpuExecutionMs": 291.191,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 11031911483
        },
        {
          "queryId": "Q60",
          "cpuMs": 451.32,
          "cpuFailureCode": null,
          "gpuMs": 243.728,
          "speedup": 1.852,
          "cpuPlanningMs": 26.907,
          "gpuPlanningMs": 31.292,
          "cpuExecutionMs": 424.74,
          "gpuExecutionMs": 212.278,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 146,
          "peakGpuMemoryBytes": 11498204568
        },
        {
          "queryId": "Q61",
          "cpuMs": 1068.49,
          "cpuFailureCode": null,
          "gpuMs": 385.089,
          "speedup": 2.775,
          "cpuPlanningMs": 26.321,
          "gpuPlanningMs": 42.739,
          "cpuExecutionMs": 1042.006,
          "gpuExecutionMs": 342.428,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 215,
          "peakGpuMemoryBytes": 12560333224
        },
        {
          "queryId": "Q62",
          "cpuMs": 292.54,
          "cpuFailureCode": null,
          "gpuMs": 114.331,
          "speedup": 2.559,
          "cpuPlanningMs": 12.052,
          "gpuPlanningMs": 12.658,
          "cpuExecutionMs": 280.389,
          "gpuExecutionMs": 101.65,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 40,
          "peakGpuMemoryBytes": 3011482823
        },
        {
          "queryId": "Q63",
          "cpuMs": 429.524,
          "cpuFailureCode": null,
          "gpuMs": 198.944,
          "speedup": 2.159,
          "cpuPlanningMs": 21.439,
          "gpuPlanningMs": 66.439,
          "cpuExecutionMs": 408.229,
          "gpuExecutionMs": 131.049,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10937139800
        },
        {
          "queryId": "Q64",
          "cpuMs": 6910.176,
          "cpuFailureCode": null,
          "gpuMs": 791.364,
          "speedup": 8.732,
          "cpuPlanningMs": 53.474,
          "gpuPlanningMs": 95.932,
          "cpuExecutionMs": 6853.815,
          "gpuExecutionMs": 695.456,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 214,
          "peakGpuMemoryBytes": 11043567800
        },
        {
          "queryId": "Q65",
          "cpuMs": 1587.86,
          "cpuFailureCode": null,
          "gpuMs": 250.395,
          "speedup": 6.341,
          "cpuPlanningMs": 23.284,
          "gpuPlanningMs": 13.709,
          "cpuExecutionMs": 1564.818,
          "gpuExecutionMs": 236.427,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10922762287
        },
        {
          "queryId": "Q66",
          "cpuMs": 656.838,
          "cpuFailureCode": null,
          "gpuMs": 257.945,
          "speedup": 2.546,
          "cpuPlanningMs": 35.81,
          "gpuPlanningMs": 57.678,
          "cpuExecutionMs": 621.028,
          "gpuExecutionMs": 200.268,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 57,
          "peakGpuMemoryBytes": 4513860077
        },
        {
          "queryId": "Q67",
          "cpuMs": 10107.768,
          "cpuFailureCode": null,
          "gpuMs": 1655.483,
          "speedup": 6.106,
          "cpuPlanningMs": 23.564,
          "gpuPlanningMs": 15.124,
          "cpuExecutionMs": 10084.475,
          "gpuExecutionMs": 1640.687,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 11938768047
        },
        {
          "queryId": "Q68",
          "cpuMs": 905.036,
          "cpuFailureCode": null,
          "gpuMs": 615.486,
          "speedup": 1.47,
          "cpuPlanningMs": 22.839,
          "gpuPlanningMs": 20.65,
          "cpuExecutionMs": 882.098,
          "gpuExecutionMs": 594.826,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 110,
          "peakGpuMemoryBytes": 9399182547
        },
        {
          "queryId": "Q69",
          "cpuMs": 361.452,
          "cpuFailureCode": null,
          "gpuMs": 282.333,
          "speedup": 1.28,
          "cpuPlanningMs": 24.492,
          "gpuPlanningMs": 144.498,
          "cpuExecutionMs": 331.389,
          "gpuExecutionMs": 135.23,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 225,
          "peakGpuMemoryBytes": 5205874028
        },
        {
          "queryId": "Q70",
          "cpuMs": 1878.645,
          "cpuFailureCode": null,
          "gpuMs": 274.174,
          "speedup": 6.852,
          "cpuPlanningMs": 24.414,
          "gpuPlanningMs": 12.412,
          "cpuExecutionMs": 1854.278,
          "gpuExecutionMs": 261.818,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 211,
          "peakGpuMemoryBytes": 9265251145
        },
        {
          "queryId": "Q71",
          "cpuMs": 428.767,
          "cpuFailureCode": null,
          "gpuMs": 223.882,
          "speedup": 1.915,
          "cpuPlanningMs": 22.309,
          "gpuPlanningMs": 31.401,
          "cpuExecutionMs": 405.37,
          "gpuExecutionMs": 192.481,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 147,
          "peakGpuMemoryBytes": 11345041349
        },
        {
          "queryId": "Q72",
          "cpuMs": 139975.162,
          "cpuFailureCode": null,
          "gpuMs": 4992.811,
          "speedup": 28.035,
          "cpuPlanningMs": 24.048,
          "gpuPlanningMs": 81.688,
          "cpuExecutionMs": 139951.114,
          "gpuExecutionMs": 4910.392,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 44,
          "peakGpuMemoryBytes": 17932374376
        },
        {
          "queryId": "Q73",
          "cpuMs": 491.767,
          "cpuFailureCode": null,
          "gpuMs": 606.259,
          "speedup": 0.811,
          "cpuPlanningMs": 21.624,
          "gpuPlanningMs": 18.557,
          "cpuExecutionMs": 470.143,
          "gpuExecutionMs": 587.664,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 11275881570
        },
        {
          "queryId": "Q74",
          "cpuMs": 3068.046,
          "cpuFailureCode": null,
          "gpuMs": 378.418,
          "speedup": 8.108,
          "cpuPlanningMs": 29.841,
          "gpuPlanningMs": 18.006,
          "cpuExecutionMs": 3037.161,
          "gpuExecutionMs": 360.353,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 145,
          "peakGpuMemoryBytes": 10249817239
        },
        {
          "queryId": "Q75",
          "cpuMs": 1865.733,
          "cpuFailureCode": null,
          "gpuMs": 709.185,
          "speedup": 2.631,
          "cpuPlanningMs": 38.421,
          "gpuPlanningMs": 64.417,
          "cpuExecutionMs": 1826.819,
          "gpuExecutionMs": 644.685,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 471,
          "peakGpuMemoryBytes": 15678751319
        },
        {
          "queryId": "Q76",
          "cpuMs": 519.806,
          "cpuFailureCode": null,
          "gpuMs": 258.74,
          "speedup": 2.009,
          "cpuPlanningMs": 22.271,
          "gpuPlanningMs": 11.266,
          "cpuExecutionMs": 495.845,
          "gpuExecutionMs": 247.468,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 222,
          "peakGpuMemoryBytes": 9848833725
        },
        {
          "queryId": "Q77",
          "cpuMs": 517.359,
          "cpuFailureCode": null,
          "gpuMs": 298.354,
          "speedup": 1.734,
          "cpuPlanningMs": 27.93,
          "gpuPlanningMs": 43.188,
          "cpuExecutionMs": 490.057,
          "gpuExecutionMs": 255.202,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 170,
          "peakGpuMemoryBytes": 9012566323
        },
        {
          "queryId": "Q78",
          "cpuMs": 28938.688,
          "cpuFailureCode": null,
          "gpuMs": 698.332,
          "speedup": 41.44,
          "cpuPlanningMs": 28.809,
          "gpuPlanningMs": 19.475,
          "cpuExecutionMs": 28905.962,
          "gpuExecutionMs": 678.955,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 245,
          "peakGpuMemoryBytes": 12563101480
        },
        {
          "queryId": "Q79",
          "cpuMs": 848.343,
          "cpuFailureCode": null,
          "gpuMs": 1601.796,
          "speedup": 0.53,
          "cpuPlanningMs": 21.492,
          "gpuPlanningMs": 15.966,
          "cpuExecutionMs": 826.975,
          "gpuExecutionMs": 1585.816,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 109,
          "peakGpuMemoryBytes": 10177302080
        },
        {
          "queryId": "Q80",
          "cpuMs": 2162.716,
          "cpuFailureCode": null,
          "gpuMs": 549.115,
          "speedup": 3.939,
          "cpuPlanningMs": 31.293,
          "gpuPlanningMs": 50.755,
          "cpuExecutionMs": 2131.826,
          "gpuExecutionMs": 497.981,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 173,
          "peakGpuMemoryBytes": 11797021404
        },
        {
          "queryId": "Q81",
          "cpuMs": 365.94,
          "cpuFailureCode": null,
          "gpuMs": 200.491,
          "speedup": 1.825,
          "cpuPlanningMs": 10.991,
          "gpuPlanningMs": 52.847,
          "cpuExecutionMs": 355.796,
          "gpuExecutionMs": 146.769,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 9,
          "peakGpuMemoryBytes": 556965105
        },
        {
          "queryId": "Q82",
          "cpuMs": 276.319,
          "cpuFailureCode": null,
          "gpuMs": 122.807,
          "speedup": 2.25,
          "cpuPlanningMs": 20.038,
          "gpuPlanningMs": 6.579,
          "cpuExecutionMs": 256.275,
          "gpuExecutionMs": 116.227,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 117,
          "peakGpuMemoryBytes": 4608760870
        },
        {
          "queryId": "Q83",
          "cpuMs": 213.282,
          "cpuFailureCode": null,
          "gpuMs": 103.864,
          "speedup": 2.053,
          "cpuPlanningMs": 11.609,
          "gpuPlanningMs": 13.456,
          "cpuExecutionMs": 201.862,
          "gpuExecutionMs": 90.408,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 28,
          "peakGpuMemoryBytes": 846862734
        },
        {
          "queryId": "Q84",
          "cpuMs": 102.336,
          "cpuFailureCode": null,
          "gpuMs": 111.653,
          "speedup": 0.917,
          "cpuPlanningMs": 6.338,
          "gpuPlanningMs": 38.96,
          "cpuExecutionMs": 96.183,
          "gpuExecutionMs": 72.54,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 18,
          "peakGpuMemoryBytes": 856131214
        },
        {
          "queryId": "Q85",
          "cpuMs": 420.847,
          "cpuFailureCode": null,
          "gpuMs": 151.888,
          "speedup": 2.771,
          "cpuPlanningMs": 16.767,
          "gpuPlanningMs": 23.874,
          "cpuExecutionMs": 404.487,
          "gpuExecutionMs": 127.923,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 46,
          "peakGpuMemoryBytes": 5958003151
        },
        {
          "queryId": "Q86",
          "cpuMs": 153.233,
          "cpuFailureCode": null,
          "gpuMs": 77.249,
          "speedup": 1.984,
          "cpuPlanningMs": 11.362,
          "gpuPlanningMs": 10.688,
          "cpuExecutionMs": 141.956,
          "gpuExecutionMs": 66.494,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 38,
          "peakGpuMemoryBytes": 2580708659
        },
        {
          "queryId": "Q87",
          "cpuMs": 746.86,
          "cpuFailureCode": null,
          "gpuMs": 280.649,
          "speedup": 2.661,
          "cpuPlanningMs": 22.366,
          "gpuPlanningMs": 23.326,
          "cpuExecutionMs": 724.703,
          "gpuExecutionMs": 257.503,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 160,
          "peakGpuMemoryBytes": 5739786802
        },
        {
          "queryId": "Q88",
          "cpuMs": 2015.162,
          "cpuFailureCode": null,
          "gpuMs": 273.732,
          "speedup": 7.362,
          "cpuPlanningMs": 39.545,
          "gpuPlanningMs": 43.446,
          "cpuExecutionMs": 1975.618,
          "gpuExecutionMs": 230.539,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 6744938582
        },
        {
          "queryId": "Q89",
          "cpuMs": 468.279,
          "cpuFailureCode": null,
          "gpuMs": 237.753,
          "speedup": 1.97,
          "cpuPlanningMs": 23.289,
          "gpuPlanningMs": 75.596,
          "cpuExecutionMs": 444.549,
          "gpuExecutionMs": 162.297,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 10933322599
        },
        {
          "queryId": "Q90",
          "cpuMs": 138.595,
          "cpuFailureCode": null,
          "gpuMs": 75.858,
          "speedup": 1.827,
          "cpuPlanningMs": 12.296,
          "gpuPlanningMs": 9.841,
          "cpuExecutionMs": 126.049,
          "gpuExecutionMs": 66.079,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 39,
          "peakGpuMemoryBytes": 1788178277
        },
        {
          "queryId": "Q91",
          "cpuMs": 110.294,
          "cpuFailureCode": null,
          "gpuMs": 69.932,
          "speedup": 1.577,
          "cpuPlanningMs": 7.408,
          "gpuPlanningMs": 14.346,
          "cpuExecutionMs": 102.765,
          "gpuExecutionMs": 55.922,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 9,
          "peakGpuMemoryBytes": 161664568
        },
        {
          "queryId": "Q92",
          "cpuMs": 175.227,
          "cpuFailureCode": null,
          "gpuMs": 99.7,
          "speedup": 1.758,
          "cpuPlanningMs": 12.885,
          "gpuPlanningMs": 22.746,
          "cpuExecutionMs": 162.276,
          "gpuExecutionMs": 76.856,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 74,
          "peakGpuMemoryBytes": 2414738850
        },
        {
          "queryId": "Q93",
          "cpuMs": 1238.757,
          "cpuFailureCode": null,
          "gpuMs": 165.265,
          "speedup": 7.496,
          "cpuPlanningMs": 19.906,
          "gpuPlanningMs": 6.035,
          "cpuExecutionMs": 1218.924,
          "gpuExecutionMs": 159.136,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 117,
          "peakGpuMemoryBytes": 11291540810
        },
        {
          "queryId": "Q94",
          "cpuMs": 207.432,
          "cpuFailureCode": null,
          "gpuMs": 191.346,
          "speedup": 1.084,
          "cpuPlanningMs": 13.528,
          "gpuPlanningMs": 51.921,
          "cpuExecutionMs": 194.229,
          "gpuExecutionMs": 138.361,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 79,
          "peakGpuMemoryBytes": 5039487121
        },
        {
          "queryId": "Q95",
          "cpuMs": 1303.706,
          "cpuFailureCode": null,
          "gpuMs": 210.449,
          "speedup": 6.195,
          "cpuPlanningMs": 15.514,
          "gpuPlanningMs": 53.365,
          "cpuExecutionMs": 1287.497,
          "gpuExecutionMs": 157.777,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 79,
          "peakGpuMemoryBytes": 4788040453
        },
        {
          "queryId": "Q96",
          "cpuMs": 320.151,
          "cpuFailureCode": null,
          "gpuMs": 229.658,
          "speedup": 1.394,
          "cpuPlanningMs": 19.994,
          "gpuPlanningMs": 11.457,
          "cpuExecutionMs": 300.56,
          "gpuExecutionMs": 217.934,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 107,
          "peakGpuMemoryBytes": 6606022018
        },
        {
          "queryId": "Q97",
          "cpuMs": 740.143,
          "cpuFailureCode": null,
          "gpuMs": 197.894,
          "speedup": 3.74,
          "cpuPlanningMs": 21.024,
          "gpuPlanningMs": 8.185,
          "cpuExecutionMs": 719.119,
          "gpuExecutionMs": 189.67,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 185,
          "peakGpuMemoryBytes": 8410254187
        },
        {
          "queryId": "Q98",
          "cpuMs": 647.289,
          "cpuFailureCode": null,
          "gpuMs": 162.196,
          "speedup": 3.991,
          "cpuPlanningMs": 20.93,
          "gpuPlanningMs": 11.753,
          "cpuExecutionMs": 626.806,
          "gpuExecutionMs": 150.442,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 106,
          "peakGpuMemoryBytes": 9494109352
        },
        {
          "queryId": "Q99",
          "cpuMs": 464.819,
          "cpuFailureCode": null,
          "gpuMs": 133.845,
          "speedup": 3.473,
          "cpuPlanningMs": 18.884,
          "gpuPlanningMs": 13.563,
          "cpuExecutionMs": 445.983,
          "gpuExecutionMs": 120.333,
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
          "gpuTotalMs": 35222.84,
          "maxPeakGpuMemoryBytes": 40960980008,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 68.244,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 221.363,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 124.036,
              "peakGpuMemoryBytes": 7863737274,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1242.576,
              "peakGpuMemoryBytes": 11141534604,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 352.289,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 141.276,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 269.166,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 206.34,
              "peakGpuMemoryBytes": 7725461827,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 476.176,
              "peakGpuMemoryBytes": 40960980008,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 195.258,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 659.753,
              "peakGpuMemoryBytes": 14162757295,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.262,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 342.017,
              "peakGpuMemoryBytes": 9303036147,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 656.807,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.209,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 206.242,
              "peakGpuMemoryBytes": 5529619564,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 258.109,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 228.106,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 194.652,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 64.445,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.535,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 100.178,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1027.675,
              "peakGpuMemoryBytes": 12888838954,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 677.559,
              "peakGpuMemoryBytes": 13206282834,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 286.998,
              "peakGpuMemoryBytes": 12909598619,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.212,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 708.668,
              "peakGpuMemoryBytes": 8170741706,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 945.719,
              "peakGpuMemoryBytes": 10225963159,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 292.365,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 128.936,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 207.731,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.197,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 214.984,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 319.662,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 152.87,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 327.26,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.219,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 281.416,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 92.446,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 87.837,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.839,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 118.247,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 122.911,
              "peakGpuMemoryBytes": 6790402645,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 231.231,
              "peakGpuMemoryBytes": 8507248693,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 112.138,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 424.074,
              "peakGpuMemoryBytes": 10593684543,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 439.884,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 224.294,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 367.301,
              "peakGpuMemoryBytes": 10307092809,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 212.963,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 582.894,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 121.65,
              "peakGpuMemoryBytes": 8599588136,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 197.894,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 206.468,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 118.18,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 242.362,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 179.911,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 220.339,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 306.245,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.536,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 386.219,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 117.409,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 197.628,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 785.296,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 249.226,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 250.641,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1655.934,
              "peakGpuMemoryBytes": 11938768047,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 614.78,
              "peakGpuMemoryBytes": 9389564928,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 280.291,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 274.378,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 223.934,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5038.545,
              "peakGpuMemoryBytes": 17932374376,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 577.464,
              "peakGpuMemoryBytes": 12208142626,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 381.164,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 708.78,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 259.457,
              "peakGpuMemoryBytes": 9848833725,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 296.382,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 693.691,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1602.879,
              "peakGpuMemoryBytes": 10176942820,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 548.296,
              "peakGpuMemoryBytes": 11797225532,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 199.33,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.657,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.522,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 110.136,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 151.033,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 74.697,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 285.221,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 274.474,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 238.554,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.446,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 64.557,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 101.338,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 165.614,
              "peakGpuMemoryBytes": 11291542490,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 189.953,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 211.274,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 230.375,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 197.048,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 162.248,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 143.815,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 99,
          "gpuTotalMs": 35485.976,
          "maxPeakGpuMemoryBytes": 48520153514,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.202,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 221.964,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.365,
              "peakGpuMemoryBytes": 8094348166,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1262.926,
              "peakGpuMemoryBytes": 12752497716,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 353.075,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 140.801,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 267.433,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 204.745,
              "peakGpuMemoryBytes": 8678920815,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 522.855,
              "peakGpuMemoryBytes": 48520153514,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 195.428,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 702.251,
              "peakGpuMemoryBytes": 10085438243,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 86.254,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 344.705,
              "peakGpuMemoryBytes": 9303036147,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 656.465,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 46.653,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 214.667,
              "peakGpuMemoryBytes": 5531025824,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 258.06,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 233.483,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 194.866,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 66.103,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 111.065,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 103.872,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1030.023,
              "peakGpuMemoryBytes": 12888838954,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 674.189,
              "peakGpuMemoryBytes": 12829691268,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 288.141,
              "peakGpuMemoryBytes": 12343153930,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.054,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 709.618,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 936.105,
              "peakGpuMemoryBytes": 8602693361,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 291.86,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 131.339,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 209.357,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 58.16,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 214.034,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 320.459,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 151.459,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 326.352,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.122,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 281.869,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 93.015,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 89.868,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 40.38,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 119.07,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 123.43,
              "peakGpuMemoryBytes": 8098774934,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 232.911,
              "peakGpuMemoryBytes": 8507248693,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 111.802,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 421.143,
              "peakGpuMemoryBytes": 10636259013,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 436.205,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 224.045,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 363.153,
              "peakGpuMemoryBytes": 10306973121,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 215.422,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 584.152,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 120.536,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 201.156,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 204.003,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 119.224,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 241.536,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 179.371,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 219.931,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 300.977,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.404,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 383.199,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 113.844,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 200.779,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 787.416,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 247.813,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 257.157,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1644.32,
              "peakGpuMemoryBytes": 11938768047,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 617.025,
              "peakGpuMemoryBytes": 9389564928,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 275.129,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 272.298,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 223.033,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5159.085,
              "peakGpuMemoryBytes": 17944853544,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 605.257,
              "peakGpuMemoryBytes": 12208937646,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 385.379,
              "peakGpuMemoryBytes": 10594293364,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 706.099,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 259.874,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 296.85,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 689.26,
              "peakGpuMemoryBytes": 13162877768,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1604.22,
              "peakGpuMemoryBytes": 10177302080,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 546.966,
              "peakGpuMemoryBytes": 12148090036,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 200.636,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.638,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.296,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 113.745,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 154.477,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.261,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 282.221,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 274.259,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 241.2,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 75.893,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 71.74,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 101.763,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 168.955,
              "peakGpuMemoryBytes": 11290848971,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 194.629,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 214.976,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 229.765,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.49,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 162.341,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 142.575,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 99,
          "gpuTotalMs": 35968.101,
          "maxPeakGpuMemoryBytes": 32348452426,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.614,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 221.477,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.182,
              "peakGpuMemoryBytes": 7863737274,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1450.998,
              "peakGpuMemoryBytes": 9589305372,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 352.609,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 138.835,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 269.969,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 206.106,
              "peakGpuMemoryBytes": 8678920815,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 497.514,
              "peakGpuMemoryBytes": 32348452426,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.141,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 783.103,
              "peakGpuMemoryBytes": 9832274334,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 87.134,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 342.362,
              "peakGpuMemoryBytes": 9303035371,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 659.258,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 46.851,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 232.758,
              "peakGpuMemoryBytes": 5534400848,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 259.76,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 235.654,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 194.673,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 66.258,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.338,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 105.544,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1029.605,
              "peakGpuMemoryBytes": 12888838954,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 675.276,
              "peakGpuMemoryBytes": 12610137653,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 287.327,
              "peakGpuMemoryBytes": 12343153930,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 104.646,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 711.947,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 982.094,
              "peakGpuMemoryBytes": 6382827527,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 291.823,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 128.742,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 208.052,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.445,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 216.685,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 318.622,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 151.87,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 327.358,
              "peakGpuMemoryBytes": 9386231492,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.152,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 284.23,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.663,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.796,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.72,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 119.62,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 122.96,
              "peakGpuMemoryBytes": 8098774934,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 244.76,
              "peakGpuMemoryBytes": 5961393537,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 111.929,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 422.532,
              "peakGpuMemoryBytes": 10636258981,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 437.869,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 223.767,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 366.009,
              "peakGpuMemoryBytes": 10216627789,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 214.605,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 585.618,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 121.368,
              "peakGpuMemoryBytes": 8599588136,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 198.099,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 207.187,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 119.281,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 245.143,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 181.275,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 216.111,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 302.632,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 241.235,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 385.866,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 113.28,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 198.992,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 797.775,
              "peakGpuMemoryBytes": 11043567800,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 257.425,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 257.38,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1671.796,
              "peakGpuMemoryBytes": 11938768047,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 618.766,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 281.391,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 272.328,
              "peakGpuMemoryBytes": 9265250901,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 222.251,
              "peakGpuMemoryBytes": 11280233684,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 5148.938,
              "peakGpuMemoryBytes": 17969811880,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 605.304,
              "peakGpuMemoryBytes": 11275881570,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 410.9,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 706.985,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 260.384,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 299.394,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 711.692,
              "peakGpuMemoryBytes": 12817000848,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1604.042,
              "peakGpuMemoryBytes": 10177302080,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 551.595,
              "peakGpuMemoryBytes": 11788730065,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 214.809,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.791,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 106.578,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 113.081,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 154.357,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 74.868,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 283.131,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 274.058,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 240.821,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.263,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 70.494,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 102.098,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 168.311,
              "peakGpuMemoryBytes": 11290848522,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 202.417,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 218.908,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 229.5,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.813,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 164.949,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 148.179,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 99,
          "gpuTotalMs": 36410.515,
          "maxPeakGpuMemoryBytes": 17993990268,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 68.142,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 223.555,
              "peakGpuMemoryBytes": 6840303345,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 121.164,
              "peakGpuMemoryBytes": 8094348166,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1661.948,
              "peakGpuMemoryBytes": 9589305784,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 351.553,
              "peakGpuMemoryBytes": 8974513763,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 138.513,
              "peakGpuMemoryBytes": 7841126965,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 270.457,
              "peakGpuMemoryBytes": 9084394912,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 204.654,
              "peakGpuMemoryBytes": 8678920815,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 492.436,
              "peakGpuMemoryBytes": 7600713131,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.327,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 901.47,
              "peakGpuMemoryBytes": 9832274334,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.449,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 339.48,
              "peakGpuMemoryBytes": 9293329970,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 657.736,
              "peakGpuMemoryBytes": 10584699432,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.715,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 239.977,
              "peakGpuMemoryBytes": 5537494620,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 259.139,
              "peakGpuMemoryBytes": 15722174254,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 233.006,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 192.537,
              "peakGpuMemoryBytes": 12035110530,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 66.146,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 111.93,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 102.922,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1038.143,
              "peakGpuMemoryBytes": 12888838954,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 682.232,
              "peakGpuMemoryBytes": 12610136374,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 286.943,
              "peakGpuMemoryBytes": 12909598619,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 105.879,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 706.989,
              "peakGpuMemoryBytes": 8172090442,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1063.962,
              "peakGpuMemoryBytes": 4683879433,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 289.276,
              "peakGpuMemoryBytes": 16815871437,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 130.237,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 207.719,
              "peakGpuMemoryBytes": 9281696995,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.036,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 217.463,
              "peakGpuMemoryBytes": 11455197996,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 323.932,
              "peakGpuMemoryBytes": 12981818860,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 153.744,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 329.676,
              "peakGpuMemoryBytes": 9807363132,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 94.145,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 289.975,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.435,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.715,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.282,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 118.664,
              "peakGpuMemoryBytes": 9559678384,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 123.871,
              "peakGpuMemoryBytes": 8098774934,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 244.831,
              "peakGpuMemoryBytes": 4422522625,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 111.295,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 425.074,
              "peakGpuMemoryBytes": 10636258389,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 433.991,
              "peakGpuMemoryBytes": 11148507030,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 225.27,
              "peakGpuMemoryBytes": 10399788340,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 365.614,
              "peakGpuMemoryBytes": 10307092809,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 212.882,
              "peakGpuMemoryBytes": 11586741189,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 582.659,
              "peakGpuMemoryBytes": 9336124674,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 120.318,
              "peakGpuMemoryBytes": 9559715632,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 197.792,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 204.684,
              "peakGpuMemoryBytes": 9815009087,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 118.778,
              "peakGpuMemoryBytes": 9558746721,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 243.897,
              "peakGpuMemoryBytes": 11438073848,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 180.894,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 217.811,
              "peakGpuMemoryBytes": 9491975534,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 300.047,
              "peakGpuMemoryBytes": 11031911483,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 242.54,
              "peakGpuMemoryBytes": 11498204568,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 384.941,
              "peakGpuMemoryBytes": 12560333224,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 116.36,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 199.683,
              "peakGpuMemoryBytes": 10937139800,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 792.906,
              "peakGpuMemoryBytes": 11043849052,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 248.374,
              "peakGpuMemoryBytes": 10922762287,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 258.456,
              "peakGpuMemoryBytes": 4513860077,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1963.475,
              "peakGpuMemoryBytes": 11938768047,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 618.192,
              "peakGpuMemoryBytes": 9399182547,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 275.272,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 269.907,
              "peakGpuMemoryBytes": 9265251145,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 224.482,
              "peakGpuMemoryBytes": 11345041349,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 4924.746,
              "peakGpuMemoryBytes": 17993990268,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 597.461,
              "peakGpuMemoryBytes": 12208937646,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 409.175,
              "peakGpuMemoryBytes": 10249817239,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 713.138,
              "peakGpuMemoryBytes": 15678751319,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 258.672,
              "peakGpuMemoryBytes": 9646927614,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 299.206,
              "peakGpuMemoryBytes": 9012566323,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 728.743,
              "peakGpuMemoryBytes": 12563101480,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1602.647,
              "peakGpuMemoryBytes": 10176942820,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 552.316,
              "peakGpuMemoryBytes": 12148090064,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 202.337,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.888,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 103.738,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.097,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 155.308,
              "peakGpuMemoryBytes": 5958003151,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 72.439,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 278.757,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 273.662,
              "peakGpuMemoryBytes": 6744938582,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 238.322,
              "peakGpuMemoryBytes": 10933322599,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.039,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 70.77,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 99.889,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 164.265,
              "peakGpuMemoryBytes": 11291540810,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 205.334,
              "peakGpuMemoryBytes": 5039487121,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 219.445,
              "peakGpuMemoryBytes": 4788040453,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 230.863,
              "peakGpuMemoryBytes": 6606022018,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 197.005,
              "peakGpuMemoryBytes": 8410254187,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 161.567,
              "peakGpuMemoryBytes": 9494109352,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 141.687,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 98,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 14178604386,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.562,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 224.765,
              "peakGpuMemoryBytes": 6811660561,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.21,
              "peakGpuMemoryBytes": 7918277822,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1857.374,
              "peakGpuMemoryBytes": 8678777712,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 359.26,
              "peakGpuMemoryBytes": 6001804519,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 141.176,
              "peakGpuMemoryBytes": 7618054271,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 266.418,
              "peakGpuMemoryBytes": 7434593744,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 212.777,
              "peakGpuMemoryBytes": 8345095679,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 509.69,
              "peakGpuMemoryBytes": 6755890314,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 197.988,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 1029.089,
              "peakGpuMemoryBytes": 7803082730,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.701,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 353.719,
              "peakGpuMemoryBytes": 6022333604,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 668.34,
              "peakGpuMemoryBytes": 9480105890,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.322,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 271.9,
              "peakGpuMemoryBytes": 5543963416,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 275.37,
              "peakGpuMemoryBytes": 13074246315,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 231.487,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 196.217,
              "peakGpuMemoryBytes": 9747673930,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.895,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.62,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 102.95,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1067.452,
              "peakGpuMemoryBytes": 11140375918,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 712.209,
              "peakGpuMemoryBytes": 10853757938,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 291.085,
              "peakGpuMemoryBytes": 10315092922,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 103.684,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 708.334,
              "peakGpuMemoryBytes": 6689050466,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1156.341,
              "peakGpuMemoryBytes": 3878246679,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 306.716,
              "peakGpuMemoryBytes": 14178604386,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 128.375,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 213.038,
              "peakGpuMemoryBytes": 8930172458,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.338,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 224.414,
              "peakGpuMemoryBytes": 9479040699,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 334.812,
              "peakGpuMemoryBytes": 12482315752,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 153.686,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 322.503,
              "peakGpuMemoryBytes": 7790442104,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.151,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 281.958,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 96.85,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 87.924,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 40.239,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 124.87,
              "peakGpuMemoryBytes": 9375854925,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 130.874,
              "peakGpuMemoryBytes": 7787268626,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 259.726,
              "peakGpuMemoryBytes": 2951843318,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 110.321,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 425.764,
              "peakGpuMemoryBytes": 8516636335,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 443.255,
              "peakGpuMemoryBytes": 9221244542,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 232.21,
              "peakGpuMemoryBytes": 6967101614,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 375.226,
              "peakGpuMemoryBytes": 6753915340,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 229.029,
              "peakGpuMemoryBytes": 11170640124,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 584.996,
              "peakGpuMemoryBytes": 9162015827,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 128.408,
              "peakGpuMemoryBytes": 9375892173,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 208.035,
              "peakGpuMemoryBytes": 9043992544,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 208.761,
              "peakGpuMemoryBytes": 8968815615,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 124.788,
              "peakGpuMemoryBytes": 9374938158,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 250.432,
              "peakGpuMemoryBytes": 8969831763,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 182.477,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 225.638,
              "peakGpuMemoryBytes": 9309792295,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 303.551,
              "peakGpuMemoryBytes": 10474049072,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 247.881,
              "peakGpuMemoryBytes": 9512864839,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 388.782,
              "peakGpuMemoryBytes": 9880998352,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 111.095,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 207.983,
              "peakGpuMemoryBytes": 9043992544,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 802.195,
              "peakGpuMemoryBytes": 10104577584,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 252.646,
              "peakGpuMemoryBytes": 9032200567,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 277.541,
              "peakGpuMemoryBytes": 4015814270,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 1722.818,
              "peakGpuMemoryBytes": 9655724437,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 640.725,
              "peakGpuMemoryBytes": 7535465742,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 282.499,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 279.168,
              "peakGpuMemoryBytes": 8908885317,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 233.784,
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
              "gpuMs": 615.113,
              "peakGpuMemoryBytes": 11739325586,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 481.743,
              "peakGpuMemoryBytes": 9858881727,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 735.663,
              "peakGpuMemoryBytes": 13247443008,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 266.056,
              "peakGpuMemoryBytes": 6819513327,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 295.304,
              "peakGpuMemoryBytes": 7115516632,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 798.089,
              "peakGpuMemoryBytes": 10615996268,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1606.633,
              "peakGpuMemoryBytes": 7919964915,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 565.474,
              "peakGpuMemoryBytes": 9458936333,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 201.385,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.508,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.14,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 111.03,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 154.386,
              "peakGpuMemoryBytes": 5374004359,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 75.225,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 279.606,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 283.169,
              "peakGpuMemoryBytes": 6491176302,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 248.629,
              "peakGpuMemoryBytes": 9041602255,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.369,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 69.161,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 100.667,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 165.657,
              "peakGpuMemoryBytes": 9145550246,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 215.747,
              "peakGpuMemoryBytes": 4224838325,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 229.58,
              "peakGpuMemoryBytes": 4294221796,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 231.248,
              "peakGpuMemoryBytes": 6352259738,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 196.565,
              "peakGpuMemoryBytes": 8187181365,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 169.961,
              "peakGpuMemoryBytes": 9311790409,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 142.761,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 12884901888,
          "completedCount": 98,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 11078971649,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 65.393,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 225.714,
              "peakGpuMemoryBytes": 6525105552,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 123.399,
              "peakGpuMemoryBytes": 5899901843,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 2286.719,
              "peakGpuMemoryBytes": 7615929564,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 361.317,
              "peakGpuMemoryBytes": 4561363575,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 132.043,
              "peakGpuMemoryBytes": 6750977656,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 269.273,
              "peakGpuMemoryBytes": 5371710040,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 215.855,
              "peakGpuMemoryBytes": 6342267475,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 532.364,
              "peakGpuMemoryBytes": 3800801350,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 196.573,
              "peakGpuMemoryBytes": 5230197820,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 1327.238,
              "peakGpuMemoryBytes": 5773835441,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 88.79,
              "peakGpuMemoryBytes": 2407052696,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 362.521,
              "peakGpuMemoryBytes": 4386101133,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 665.571,
              "peakGpuMemoryBytes": 7209945158,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 45.957,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 294.921,
              "peakGpuMemoryBytes": 5550432212,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 283.983,
              "peakGpuMemoryBytes": 9838693090,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 228.851,
              "peakGpuMemoryBytes": 3385571475,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 195.598,
              "peakGpuMemoryBytes": 6847597362,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.376,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.323,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 103.129,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1070.073,
              "peakGpuMemoryBytes": 9447857910,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 744.274,
              "peakGpuMemoryBytes": 7929524905,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 298.346,
              "peakGpuMemoryBytes": 7866033365,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 105.262,
              "peakGpuMemoryBytes": 4360978471,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 727.74,
              "peakGpuMemoryBytes": 4839245202,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1257.154,
              "peakGpuMemoryBytes": 3233959349,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 314.868,
              "peakGpuMemoryBytes": 10955545753,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 129.656,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 214.862,
              "peakGpuMemoryBytes": 6820759140,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.88,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 226.878,
              "peakGpuMemoryBytes": 7063912193,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 345.383,
              "peakGpuMemoryBytes": 9236877465,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 153.461,
              "peakGpuMemoryBytes": 5395675764,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 336.865,
              "peakGpuMemoryBytes": 5875770809,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 93.726,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 282.552,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 97.409,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 88.424,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 39.441,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 129.374,
              "peakGpuMemoryBytes": 6985967981,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 123.491,
              "peakGpuMemoryBytes": 5918006586,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 272.661,
              "peakGpuMemoryBytes": 2216566504,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 107.692,
              "peakGpuMemoryBytes": 2700733301,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 437.708,
              "peakGpuMemoryBytes": 6371198163,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 465.745,
              "peakGpuMemoryBytes": 6865422758,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 240.343,
              "peakGpuMemoryBytes": 5024066052,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 386.549,
              "peakGpuMemoryBytes": 4977385338,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 224.463,
              "peakGpuMemoryBytes": 8493818327,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 587.259,
              "peakGpuMemoryBytes": 6897384954,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 129.317,
              "peakGpuMemoryBytes": 6946419180,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 204.667,
              "peakGpuMemoryBytes": 6730506552,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 208.842,
              "peakGpuMemoryBytes": 6916083477,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 129.145,
              "peakGpuMemoryBytes": 6985244042,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 252.306,
              "peakGpuMemoryBytes": 7048457741,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 179.535,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 227.683,
              "peakGpuMemoryBytes": 6941056335,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 297.232,
              "peakGpuMemoryBytes": 8580975590,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 251.907,
              "peakGpuMemoryBytes": 7086438461,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 387.379,
              "peakGpuMemoryBytes": 7499049492,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 114.523,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 203.775,
              "peakGpuMemoryBytes": 6730506552,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 898.551,
              "peakGpuMemoryBytes": 8876848640,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 254.643,
              "peakGpuMemoryBytes": 7635810456,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 286.683,
              "peakGpuMemoryBytes": 4513859400,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 2155.012,
              "peakGpuMemoryBytes": 8332031129,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 661.645,
              "peakGpuMemoryBytes": 5667538783,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 279.676,
              "peakGpuMemoryBytes": 5205874028,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 277.009,
              "peakGpuMemoryBytes": 6770441021,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 233.409,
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
              "gpuMs": 615.619,
              "peakGpuMemoryBytes": 8687215583,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 509.836,
              "peakGpuMemoryBytes": 7513967338,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 772.391,
              "peakGpuMemoryBytes": 11078971649,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 266.152,
              "peakGpuMemoryBytes": 5489696840,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 309.09,
              "peakGpuMemoryBytes": 5312056298,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 968.719,
              "peakGpuMemoryBytes": 9375679250,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1651.319,
              "peakGpuMemoryBytes": 6079679449,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 584.348,
              "peakGpuMemoryBytes": 7460832172,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 205.193,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 123.978,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 104.667,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.509,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 156.822,
              "peakGpuMemoryBytes": 5958001974,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 76.315,
              "peakGpuMemoryBytes": 2580708659,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 285.232,
              "peakGpuMemoryBytes": 5739786802,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 281.5,
              "peakGpuMemoryBytes": 4905346786,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 251.684,
              "peakGpuMemoryBytes": 6729222119,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.828,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 71.473,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 100.508,
              "peakGpuMemoryBytes": 2414738850,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 173.359,
              "peakGpuMemoryBytes": 6736487958,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 225.768,
              "peakGpuMemoryBytes": 4892766940,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 235.609,
              "peakGpuMemoryBytes": 4537219243,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 226.558,
              "peakGpuMemoryBytes": 4766430222,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 192.405,
              "peakGpuMemoryBytes": 6857736551,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 173.261,
              "peakGpuMemoryBytes": 6941083457,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 134.39,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 8589934592,
          "completedCount": 98,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 8296298457,
          "pageCache": {
            "totalBytes": 31474542337,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 67.191,
              "peakGpuMemoryBytes": 1388058519,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 221.972,
              "peakGpuMemoryBytes": 6179989803,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 129.14,
              "peakGpuMemoryBytes": 3882213595,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 3266.135,
              "peakGpuMemoryBytes": 6028534574,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 381.67,
              "peakGpuMemoryBytes": 3588014640,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 139.345,
              "peakGpuMemoryBytes": 7542300936,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 282.452,
              "peakGpuMemoryBytes": 3721255464,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 223.811,
              "peakGpuMemoryBytes": 4172757615,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 570.764,
              "peakGpuMemoryBytes": 2973499257,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 193.886,
              "peakGpuMemoryBytes": 3803630785,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 1922.899,
              "peakGpuMemoryBytes": 4335017236,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 90.044,
              "peakGpuMemoryBytes": 2340972130,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 402.715,
              "peakGpuMemoryBytes": 2754262944,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 680.629,
              "peakGpuMemoryBytes": 5607123964,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 47.364,
              "peakGpuMemoryBytes": 487781404,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 351.571,
              "peakGpuMemoryBytes": 5563369804,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 286.973,
              "peakGpuMemoryBytes": 6822228898,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 236.868,
              "peakGpuMemoryBytes": 3310369562,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 205.445,
              "peakGpuMemoryBytes": 4918863835,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 65.428,
              "peakGpuMemoryBytes": 98596056,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 110.248,
              "peakGpuMemoryBytes": 2646601579,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 104.466,
              "peakGpuMemoryBytes": 3722334916,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 1078.267,
              "peakGpuMemoryBytes": 7577850738,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 817.196,
              "peakGpuMemoryBytes": 5853582374,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 317.281,
              "peakGpuMemoryBytes": 5699943891,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 103.286,
              "peakGpuMemoryBytes": 3833099405,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 763.213,
              "peakGpuMemoryBytes": 3356164018,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 1461.281,
              "peakGpuMemoryBytes": 1300133992,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 320.244,
              "peakGpuMemoryBytes": 7732033748,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 131.427,
              "peakGpuMemoryBytes": 571204695,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 224.663,
              "peakGpuMemoryBytes": 4949960510,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 57.764,
              "peakGpuMemoryBytes": 444161996,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 236.885,
              "peakGpuMemoryBytes": 4656086629,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 353.656,
              "peakGpuMemoryBytes": 6241409210,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 150.639,
              "peakGpuMemoryBytes": 4147218576,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 345.967,
              "peakGpuMemoryBytes": 3957383896,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 95.513,
              "peakGpuMemoryBytes": 2304357436,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 290.203,
              "peakGpuMemoryBytes": 4346655990,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 98.116,
              "peakGpuMemoryBytes": 1167255472,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 89.267,
              "peakGpuMemoryBytes": 1113465042,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 41.701,
              "peakGpuMemoryBytes": 19484329,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 134.478,
              "peakGpuMemoryBytes": 4596354844,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 128.165,
              "peakGpuMemoryBytes": 3893644666,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 300.839,
              "peakGpuMemoryBytes": 1492827005,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 120.163,
              "peakGpuMemoryBytes": 2279010289,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 471.498,
              "peakGpuMemoryBytes": 4259326215,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 431.712,
              "peakGpuMemoryBytes": 5475913229,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 254.727,
              "peakGpuMemoryBytes": 3282056610,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 428.803,
              "peakGpuMemoryBytes": 3414902996,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 254.356,
              "peakGpuMemoryBytes": 5579598247,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 593.785,
              "peakGpuMemoryBytes": 5600275008,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 137.033,
              "peakGpuMemoryBytes": 4597678319,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 208.874,
              "peakGpuMemoryBytes": 4439114756,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 213.616,
              "peakGpuMemoryBytes": 4812607268,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 136.387,
              "peakGpuMemoryBytes": 4597018676,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 262.343,
              "peakGpuMemoryBytes": 4640644161,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 178.763,
              "peakGpuMemoryBytes": 3102279037,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 235.474,
              "peakGpuMemoryBytes": 4572542014,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 302.069,
              "peakGpuMemoryBytes": 6606363825,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 261.181,
              "peakGpuMemoryBytes": 4676976833,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 406.137,
              "peakGpuMemoryBytes": 4862041092,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 111.127,
              "peakGpuMemoryBytes": 3011482823,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 211.29,
              "peakGpuMemoryBytes": 4439114756,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 1068.609,
              "peakGpuMemoryBytes": 7379027162,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 263.657,
              "peakGpuMemoryBytes": 7635809944,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 310.302,
              "peakGpuMemoryBytes": 4012578673,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 2270.435,
              "peakGpuMemoryBytes": 8112308720,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 705.925,
              "peakGpuMemoryBytes": 3799391346,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 273.753,
              "peakGpuMemoryBytes": 4094311768,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 290.063,
              "peakGpuMemoryBytes": 5102076770,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 244.109,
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
              "gpuMs": 637.086,
              "peakGpuMemoryBytes": 5873055536,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 599.375,
              "peakGpuMemoryBytes": 4973460746,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 794.244,
              "peakGpuMemoryBytes": 8296298457,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 289.418,
              "peakGpuMemoryBytes": 3974723811,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 307.417,
              "peakGpuMemoryBytes": 3558038162,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 1060.4,
              "peakGpuMemoryBytes": 7548608944,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 1742.578,
              "peakGpuMemoryBytes": 4239057615,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 635.431,
              "peakGpuMemoryBytes": 5301992098,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 205.077,
              "peakGpuMemoryBytes": 556965105,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 124.957,
              "peakGpuMemoryBytes": 4608760870,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 105.873,
              "peakGpuMemoryBytes": 846862734,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 112.038,
              "peakGpuMemoryBytes": 856131214,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 167.863,
              "peakGpuMemoryBytes": 4159213998,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 76.297,
              "peakGpuMemoryBytes": 2519034825,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 280.062,
              "peakGpuMemoryBytes": 4346655990,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 289.679,
              "peakGpuMemoryBytes": 6485555568,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 257.57,
              "peakGpuMemoryBytes": 4416500455,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 76.696,
              "peakGpuMemoryBytes": 1788178277,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 70.098,
              "peakGpuMemoryBytes": 161664568,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 103.084,
              "peakGpuMemoryBytes": 2349099336,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 182.65,
              "peakGpuMemoryBytes": 4592853813,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 257.843,
              "peakGpuMemoryBytes": 4222449854,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 262.389,
              "peakGpuMemoryBytes": 4292745094,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 233.305,
              "peakGpuMemoryBytes": 6351923036,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 199.908,
              "peakGpuMemoryBytes": 8086758298,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 180.069,
              "peakGpuMemoryBytes": 4600885099,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 146.269,
              "peakGpuMemoryBytes": 4639120520,
              "failureCode": null
            }
          ]
        }
      ]
    },
    {
      "id": "sf1000",
      "label": "SF1000",
      "scaleFactor": "sf1000",
      "generationCommand": "python3 fixture/tpc-ds/generate.py --scale 1000 --variant raw --row-group-bytes 134217728 --out /mnt/algeon-nvme/algeon/fixture/tpcds/sf1000-tpchgen/parquet",
      "layout": {
        "generation": {
          "layout": "single_file_per_table_unsorted",
          "scale_factor": 1000,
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
            "bytes": 16620,
            "rows": 42,
            "columns": 31,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 42,
              "median": 42,
              "max": 42
            },
            "rowGroupUncompressedBytes": {
              "min": 9447,
              "median": 9447,
              "max": 9447
            },
            "dataPages": 31,
            "rowsPerPage": {
              "median": 42,
              "max": 42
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
            "bytes": 1913812,
            "rows": 30000,
            "columns": 9,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 30000,
              "median": 30000,
              "max": 30000
            },
            "rowGroupUncompressedBytes": {
              "min": 3236426,
              "median": 3236426,
              "max": 3236426
            },
            "dataPages": 19,
            "rowsPerPage": {
              "median": 13486,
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
            "bytes": 9704568167,
            "rows": 143996756,
            "columns": 27,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 79,
            "rowGroupRows": {
              "min": 1819365,
              "median": 1822793,
              "max": 1825940
            },
            "rowGroupUncompressedBytes": {
              "min": 134485896,
              "median": 134819014,
              "max": 135176781
            },
            "dataPages": 190442,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 2133,
            "columnChunks": 2133,
            "nonOverlappingColumns": [
              "cr_order_number"
            ]
          },
          "catalog_sales": {
            "file": "catalog_sales.parquet",
            "bytes": 101583953725,
            "rows": 1439980416,
            "columns": 34,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 799,
            "rowGroupRows": {
              "min": 1795578,
              "median": 1802258,
              "max": 1806669
            },
            "rowGroupUncompressedBytes": {
              "min": 134692422,
              "median": 135383086,
              "max": 135746462
            },
            "dataPages": 2397306,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 27166,
            "columnChunks": 27166,
            "nonOverlappingColumns": [
              "cs_sold_date_sk",
              "cs_order_number"
            ]
          },
          "customer": {
            "file": "customer.parquet",
            "bytes": 652346557,
            "rows": 12000000,
            "columns": 18,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 7,
            "rowGroupRows": {
              "min": 1714284,
              "median": 1714286,
              "max": 1714286
            },
            "rowGroupUncompressedBytes": {
              "min": 131718922,
              "median": 131736747,
              "max": 131748092
            },
            "dataPages": 10514,
            "rowsPerPage": {
              "median": 20928,
              "max": 24000
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 126,
            "columnChunks": 126,
            "nonOverlappingColumns": [
              "c_customer_sk"
            ]
          },
          "customer_address": {
            "file": "customer_address.parquet",
            "bytes": 118785074,
            "rows": 6000000,
            "columns": 13,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 2,
            "rowGroupRows": {
              "min": 3000000,
              "median": 3000000,
              "max": 3000000
            },
            "rowGroupUncompressedBytes": {
              "min": 105261297,
              "median": 105261297,
              "max": 105262680
            },
            "dataPages": 3800,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 26,
            "columnChunks": 26,
            "nonOverlappingColumns": [
              "ca_address_sk"
            ]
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
            "bytes": 2788135492,
            "rows": 783000000,
            "columns": 4,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 21,
            "rowGroupRows": {
              "min": 37285700,
              "median": 37285715,
              "max": 37285715
            },
            "rowGroupUncompressedBytes": {
              "min": 133438825,
              "median": 133443046,
              "max": 133642614
            },
            "dataPages": 152292,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 84,
            "columnChunks": 84,
            "nonOverlappingColumns": [
              "inv_date_sk"
            ]
          },
          "item": {
            "file": "item.parquet",
            "bytes": 29382045,
            "rows": 300000,
            "columns": 22,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 300000,
              "median": 300000,
              "max": 300000
            },
            "rowGroupUncompressedBytes": {
              "min": 57321525,
              "median": 57321525,
              "max": 57321525
            },
            "dataPages": 345,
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
            "bytes": 86972,
            "rows": 1500,
            "columns": 19,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 1500,
              "median": 1500,
              "max": 1500
            },
            "rowGroupUncompressedBytes": {
              "min": 127574,
              "median": 127574,
              "max": 127574
            },
            "dataPages": 19,
            "rowsPerPage": {
              "median": 1500,
              "max": 1500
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
            "bytes": 2593,
            "rows": 65,
            "columns": 3,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 65,
              "median": 65,
              "max": 65
            },
            "rowGroupUncompressedBytes": {
              "min": 2958,
              "median": 2958,
              "max": 2958
            },
            "dataPages": 3,
            "rowsPerPage": {
              "median": 65,
              "max": 65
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
            "bytes": 94190,
            "rows": 1002,
            "columns": 29,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 1002,
              "median": 1002,
              "max": 1002
            },
            "rowGroupUncompressedBytes": {
              "min": 127758,
              "median": 127758,
              "max": 127758
            },
            "dataPages": 29,
            "rowsPerPage": {
              "median": 1002,
              "max": 1002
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
            "bytes": 14829826682,
            "rows": 287999764,
            "columns": 20,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 119,
            "rowGroupRows": {
              "min": 2416528,
              "median": 2420298,
              "max": 2423225
            },
            "rowGroupUncompressedBytes": {
              "min": 137453015,
              "median": 137689729,
              "max": 137863384
            },
            "dataPages": 281582,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 2380,
            "columnChunks": 2380,
            "nonOverlappingColumns": [
              "sr_ticket_number"
            ]
          },
          "store_sales": {
            "file": "store_sales.parquet",
            "bytes": 128334270991,
            "rows": 2879987999,
            "columns": 23,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1037,
            "rowGroupRows": {
              "min": 2773275,
              "median": 2777172,
              "max": 2781473
            },
            "rowGroupUncompressedBytes": {
              "min": 138356472,
              "median": 138532838,
              "max": 138743262
            },
            "dataPages": 3236842,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 23851,
            "columnChunks": 23851,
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
            "bytes": 6224,
            "rows": 20,
            "columns": 14,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 20,
              "median": 20,
              "max": 20
            },
            "rowGroupUncompressedBytes": {
              "min": 3056,
              "median": 3056,
              "max": 3056
            },
            "dataPages": 14,
            "rowsPerPage": {
              "median": 20,
              "max": 20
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
            "bytes": 63081,
            "rows": 3000,
            "columns": 14,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 3000,
              "median": 3000,
              "max": 3000
            },
            "rowGroupUncompressedBytes": {
              "min": 82719,
              "median": 82719,
              "max": 82719
            },
            "dataPages": 14,
            "rowsPerPage": {
              "median": 3000,
              "max": 3000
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
            "bytes": 4913212700,
            "rows": 71997522,
            "columns": 24,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 39,
            "rowGroupRows": {
              "min": 1843665,
              "median": 1845957,
              "max": 1848612
            },
            "rowGroupUncompressedBytes": {
              "min": 135667435,
              "median": 135823063,
              "max": 136021068
            },
            "dataPages": 84612,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 936,
            "columnChunks": 936,
            "nonOverlappingColumns": [
              "wr_order_number"
            ]
          },
          "web_sales": {
            "file": "web_sales.parquet",
            "bytes": 47373169201,
            "rows": 720000376,
            "columns": 34,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 358,
            "rowGroupRows": {
              "min": 2008634,
              "median": 2011146,
              "max": 2014147
            },
            "rowGroupUncompressedBytes": {
              "min": 137305888,
              "median": 137470547,
              "max": 137659494
            },
            "dataPages": 1196143,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 12172,
            "columnChunks": 12172,
            "nonOverlappingColumns": [
              "ws_order_number"
            ]
          },
          "web_site": {
            "file": "web_site.parquet",
            "bytes": 16529,
            "rows": 54,
            "columns": 26,
            "createdBy": "parquet-rs version 60.2.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 54,
              "median": 54,
              "max": 54
            },
            "rowGroupUncompressedBytes": {
              "min": 11241,
              "median": 11241,
              "max": 11241
            },
            "dataPages": 26,
            "rowsPerPage": {
              "median": 54,
              "max": 54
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
        "totalBytes": 310342417981,
        "residentFractionBefore": 0.4725,
        "residentFractionAfter": 0.0023
      },
      "summary": {
        "queryCount": 99,
        "comparedCount": 97,
        "cpuTotalMs": 1694147.852,
        "gpuTotalMs": 234150.943,
        "speedup": 7.235,
        "cpuPlanningTotalMs": 18764.399,
        "gpuPlanningTotalMs": 4540.954,
        "cpuPlanningShare": 0.01108,
        "gpuPlanningShare": 0.01939,
        "nativeQueryCount": 99,
        "parityMatchedCount": 99,
        "parityComparisonModeCounts": {
          "ordered_exact": 74,
          "ordered_float_tolerant": 14,
          "unordered_exact": 8,
          "unordered_float_tolerant": 1,
          "duckdb": 2
        },
        "maxPeakGpuMemoryBytes": 67062715562
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 1645.881,
          "cpuFailureCode": null,
          "gpuMs": 228.313,
          "speedup": 7.209,
          "cpuPlanningMs": 22.196,
          "gpuPlanningMs": 15.471,
          "cpuExecutionMs": 1624.239,
          "gpuExecutionMs": 213.138,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 128,
          "peakGpuMemoryBytes": 13489834294
        },
        {
          "queryId": "Q02",
          "cpuMs": 8634.322,
          "cpuFailureCode": null,
          "gpuMs": 1659.887,
          "speedup": 5.202,
          "cpuPlanningMs": 191.629,
          "gpuPlanningMs": 31.521,
          "cpuExecutionMs": 8444.446,
          "gpuExecutionMs": 1629.528,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1160,
          "peakGpuMemoryBytes": 13171267660
        },
        {
          "queryId": "Q03",
          "cpuMs": 3324.909,
          "cpuFailureCode": null,
          "gpuMs": 835.047,
          "speedup": 3.982,
          "cpuPlanningMs": 214.482,
          "gpuPlanningMs": 24.102,
          "cpuExecutionMs": 3110.427,
          "gpuExecutionMs": 809.058,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 10639949932
        },
        {
          "queryId": "Q04",
          "cpuMs": 86297.333,
          "cpuFailureCode": null,
          "gpuMs": 12432.029,
          "speedup": 6.942,
          "cpuPlanningMs": 247.07,
          "gpuPlanningMs": 67.136,
          "cpuExecutionMs": 86051.977,
          "gpuExecutionMs": 12364.893,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2216,
          "peakGpuMemoryBytes": 24494918101
        },
        {
          "queryId": "Q05",
          "cpuMs": 6567.127,
          "cpuFailureCode": null,
          "gpuMs": 1879.411,
          "speedup": 3.494,
          "cpuPlanningMs": 220.39,
          "gpuPlanningMs": 85.826,
          "cpuExecutionMs": 6347.807,
          "gpuExecutionMs": 1789.717,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1935,
          "peakGpuMemoryBytes": 16931808689
        },
        {
          "queryId": "Q06",
          "cpuMs": 7100.251,
          "cpuFailureCode": null,
          "gpuMs": 847.648,
          "speedup": 8.376,
          "cpuPlanningMs": 221.848,
          "gpuPlanningMs": 18.522,
          "cpuExecutionMs": 6878.402,
          "gpuExecutionMs": 829.245,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1049,
          "peakGpuMemoryBytes": 21333971509
        },
        {
          "queryId": "Q07",
          "cpuMs": 6663.502,
          "cpuFailureCode": null,
          "gpuMs": 1897.356,
          "speedup": 3.512,
          "cpuPlanningMs": 217.143,
          "gpuPlanningMs": 36.065,
          "cpuExecutionMs": 6447.129,
          "gpuExecutionMs": 1861.351,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 1041,
          "peakGpuMemoryBytes": 9489895700
        },
        {
          "queryId": "Q08",
          "cpuMs": 3336.604,
          "cpuFailureCode": null,
          "gpuMs": 944.888,
          "speedup": 3.531,
          "cpuPlanningMs": 219.295,
          "gpuPlanningMs": 46.882,
          "cpuExecutionMs": 3118.616,
          "gpuExecutionMs": 897.99,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1048,
          "peakGpuMemoryBytes": 11397473513
        },
        {
          "queryId": "Q09",
          "cpuMs": 23412.071,
          "cpuFailureCode": null,
          "gpuMs": 4554.08,
          "speedup": 5.141,
          "cpuPlanningMs": 227.018,
          "gpuPlanningMs": 66.857,
          "cpuExecutionMs": 23185.053,
          "gpuExecutionMs": 4487.685,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1038,
          "peakGpuMemoryBytes": 67062715562
        },
        {
          "queryId": "Q10",
          "cpuMs": 3610.097,
          "cpuFailureCode": null,
          "gpuMs": 699.433,
          "speedup": 5.161,
          "cpuPlanningMs": 223.21,
          "gpuPlanningMs": 37.453,
          "cpuExecutionMs": 3384.55,
          "gpuExecutionMs": 658.312,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2205,
          "peakGpuMemoryBytes": 19077040613
        },
        {
          "queryId": "Q11",
          "cpuMs": 59143.615,
          "cpuFailureCode": null,
          "gpuMs": 5748.738,
          "speedup": 10.288,
          "cpuPlanningMs": 238.739,
          "gpuPlanningMs": 38.447,
          "cpuExecutionMs": 58904.876,
          "gpuExecutionMs": 5710.291,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1410,
          "peakGpuMemoryBytes": 25179150916
        },
        {
          "queryId": "Q12",
          "cpuMs": 1582.212,
          "cpuFailureCode": null,
          "gpuMs": 306.233,
          "speedup": 5.167,
          "cpuPlanningMs": 71.963,
          "gpuPlanningMs": 18.362,
          "cpuExecutionMs": 1511.793,
          "gpuExecutionMs": 288.111,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 360,
          "peakGpuMemoryBytes": 12610201284
        },
        {
          "queryId": "Q13",
          "cpuMs": 9575.67,
          "cpuFailureCode": null,
          "gpuMs": 2290.282,
          "speedup": 4.181,
          "cpuPlanningMs": 222.502,
          "gpuPlanningMs": 52.891,
          "cpuExecutionMs": 9353.613,
          "gpuExecutionMs": 2237.097,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_float_tolerant",
          "rowGroupsSelected": 1043,
          "peakGpuMemoryBytes": 9344270394
        },
        {
          "queryId": "Q14",
          "cpuMs": 68463.015,
          "cpuFailureCode": null,
          "gpuMs": 4695.924,
          "speedup": 14.579,
          "cpuPlanningMs": 249.252,
          "gpuPlanningMs": 164.38,
          "cpuExecutionMs": 68217.416,
          "gpuExecutionMs": 4531.665,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 5492,
          "peakGpuMemoryBytes": 34016885063
        },
        {
          "queryId": "Q15",
          "cpuMs": 1563.606,
          "cpuFailureCode": null,
          "gpuMs": 153.498,
          "speedup": 10.186,
          "cpuPlanningMs": 180.77,
          "gpuPlanningMs": 25.965,
          "cpuExecutionMs": 1382.836,
          "gpuExecutionMs": 126.678,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 34,
          "peakGpuMemoryBytes": 3499630304
        },
        {
          "queryId": "Q16",
          "cpuMs": 3447.982,
          "cpuFailureCode": null,
          "gpuMs": 1073.805,
          "speedup": 3.211,
          "cpuPlanningMs": 202.151,
          "gpuPlanningMs": 43.757,
          "cpuExecutionMs": 3241.931,
          "gpuExecutionMs": 1029.405,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 957,
          "peakGpuMemoryBytes": 55717644356
        },
        {
          "queryId": "Q17",
          "cpuMs": 14733.228,
          "cpuFailureCode": null,
          "gpuMs": 1567.789,
          "speedup": 9.397,
          "cpuPlanningMs": 218.606,
          "gpuPlanningMs": 71.419,
          "cpuExecutionMs": 14512.587,
          "gpuExecutionMs": 1496.547,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 1249,
          "peakGpuMemoryBytes": 24809247125
        },
        {
          "queryId": "Q18",
          "cpuMs": 2825.068,
          "cpuFailureCode": null,
          "gpuMs": 842.136,
          "speedup": 3.355,
          "cpuPlanningMs": 185.62,
          "gpuPlanningMs": 34.437,
          "cpuExecutionMs": 2638.355,
          "gpuExecutionMs": 807.699,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 171,
          "peakGpuMemoryBytes": 10183405867
        },
        {
          "queryId": "Q19",
          "cpuMs": 4170.471,
          "cpuFailureCode": null,
          "gpuMs": 1405.959,
          "speedup": 2.966,
          "cpuPlanningMs": 220.982,
          "gpuPlanningMs": 44.492,
          "cpuExecutionMs": 3949.566,
          "gpuExecutionMs": 1361.639,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1049,
          "peakGpuMemoryBytes": 12300864976
        },
        {
          "queryId": "Q20",
          "cpuMs": 890.882,
          "cpuFailureCode": null,
          "gpuMs": 96.506,
          "speedup": 9.231,
          "cpuPlanningMs": 181.008,
          "gpuPlanningMs": 26.941,
          "cpuExecutionMs": 709.91,
          "gpuExecutionMs": 68.915,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 10,
          "peakGpuMemoryBytes": 898988976
        },
        {
          "queryId": "Q21",
          "cpuMs": 435.564,
          "cpuFailureCode": null,
          "gpuMs": 118.042,
          "speedup": 3.69,
          "cpuPlanningMs": 11.441,
          "gpuPlanningMs": 11.385,
          "cpuExecutionMs": 424.477,
          "gpuExecutionMs": 106.302,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 5,
          "peakGpuMemoryBytes": 2717576175
        },
        {
          "queryId": "Q22",
          "cpuMs": 2081.737,
          "cpuFailureCode": null,
          "gpuMs": 142.658,
          "speedup": 14.593,
          "cpuPlanningMs": 9.207,
          "gpuPlanningMs": 8.912,
          "cpuExecutionMs": 2072.596,
          "gpuExecutionMs": 133.833,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 7,
          "peakGpuMemoryBytes": 6640979252
        },
        {
          "queryId": "Q23",
          "cpuMs": 181237.061,
          "cpuFailureCode": null,
          "gpuMs": 15342.064,
          "speedup": 11.813,
          "cpuPlanningMs": 282.897,
          "gpuPlanningMs": 110.376,
          "cpuExecutionMs": 180950.328,
          "gpuExecutionMs": 15231.622,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 3489,
          "peakGpuMemoryBytes": 38990900944
        },
        {
          "queryId": "Q24",
          "cpuMs": 22895.255,
          "cpuFailureCode": null,
          "gpuMs": 8166.596,
          "speedup": 2.804,
          "cpuPlanningMs": 219.595,
          "gpuPlanningMs": 37.995,
          "cpuExecutionMs": 22676.592,
          "gpuExecutionMs": 8128.601,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2206,
          "peakGpuMemoryBytes": 23988673701
        },
        {
          "queryId": "Q25",
          "cpuMs": 16441.524,
          "cpuFailureCode": null,
          "gpuMs": 1744.967,
          "speedup": 9.422,
          "cpuPlanningMs": 218.577,
          "gpuPlanningMs": 66.926,
          "cpuExecutionMs": 16212.598,
          "gpuExecutionMs": 1677.753,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1243,
          "peakGpuMemoryBytes": 22149886137
        },
        {
          "queryId": "Q26",
          "cpuMs": 1967.22,
          "cpuFailureCode": null,
          "gpuMs": 400.537,
          "speedup": 4.911,
          "cpuPlanningMs": 182.299,
          "gpuPlanningMs": 38.385,
          "cpuExecutionMs": 1787.094,
          "gpuExecutionMs": 362.283,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 165,
          "peakGpuMemoryBytes": 13202985124
        },
        {
          "queryId": "Q27",
          "cpuMs": 19111.962,
          "cpuFailureCode": null,
          "gpuMs": 5283.386,
          "speedup": 3.617,
          "cpuPlanningMs": 243.545,
          "gpuPlanningMs": 41.356,
          "cpuExecutionMs": 18873.001,
          "gpuExecutionMs": 5241.042,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 2080,
          "peakGpuMemoryBytes": 8504117844
        },
        {
          "queryId": "Q28",
          "cpuMs": 25341.431,
          "cpuFailureCode": null,
          "gpuMs": 8232.872,
          "speedup": 3.078,
          "cpuPlanningMs": 249.656,
          "gpuPlanningMs": 42.838,
          "cpuExecutionMs": 25084.232,
          "gpuExecutionMs": 8190.018,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 6222,
          "peakGpuMemoryBytes": 12354389966
        },
        {
          "queryId": "Q29",
          "cpuMs": 18620.596,
          "cpuFailureCode": null,
          "gpuMs": 2000.137,
          "speedup": 9.31,
          "cpuPlanningMs": 229.222,
          "gpuPlanningMs": 62.544,
          "cpuExecutionMs": 18364.932,
          "gpuExecutionMs": 1937.696,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1638,
          "peakGpuMemoryBytes": 43592707203
        },
        {
          "queryId": "Q30",
          "cpuMs": 1190.085,
          "cpuFailureCode": null,
          "gpuMs": 183.659,
          "speedup": 6.48,
          "cpuPlanningMs": 14.508,
          "gpuPlanningMs": 15.076,
          "cpuExecutionMs": 1175.47,
          "gpuExecutionMs": 168.495,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 49,
          "peakGpuMemoryBytes": 4008611575
        },
        {
          "queryId": "Q31",
          "cpuMs": 12681.153,
          "cpuFailureCode": null,
          "gpuMs": 1196.527,
          "speedup": 10.598,
          "cpuPlanningMs": 245.3,
          "gpuPlanningMs": 41.494,
          "cpuExecutionMs": 12438.034,
          "gpuExecutionMs": 1155.033,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 1399,
          "peakGpuMemoryBytes": 12200109086
        },
        {
          "queryId": "Q32",
          "cpuMs": 2025.173,
          "cpuFailureCode": null,
          "gpuMs": 195.056,
          "speedup": 10.383,
          "cpuPlanningMs": 192.129,
          "gpuPlanningMs": 58.634,
          "cpuExecutionMs": 1829.845,
          "gpuExecutionMs": 136.422,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 50,
          "peakGpuMemoryBytes": 2281780900
        },
        {
          "queryId": "Q33",
          "cpuMs": 4194.378,
          "cpuFailureCode": null,
          "gpuMs": 1467.664,
          "speedup": 2.858,
          "cpuPlanningMs": 224.105,
          "gpuPlanningMs": 71.419,
          "cpuExecutionMs": 3965.839,
          "gpuExecutionMs": 1396.364,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1408,
          "peakGpuMemoryBytes": 13035082763
        },
        {
          "queryId": "Q34",
          "cpuMs": 4324.466,
          "cpuFailureCode": null,
          "gpuMs": 2144.257,
          "speedup": 2.017,
          "cpuPlanningMs": 219.603,
          "gpuPlanningMs": 50.209,
          "cpuExecutionMs": 4105.188,
          "gpuExecutionMs": 2094.048,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1047,
          "peakGpuMemoryBytes": 15303324720
        },
        {
          "queryId": "Q35",
          "cpuMs": 4753.635,
          "cpuFailureCode": null,
          "gpuMs": 769.899,
          "speedup": 6.174,
          "cpuPlanningMs": 226.628,
          "gpuPlanningMs": 36.967,
          "cpuExecutionMs": 4532.216,
          "gpuExecutionMs": 733.07,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 2205,
          "peakGpuMemoryBytes": 20135027581
        },
        {
          "queryId": "Q36",
          "cpuMs": 16252.178,
          "cpuFailureCode": null,
          "gpuMs": 2262.661,
          "speedup": 7.183,
          "cpuPlanningMs": 240.509,
          "gpuPlanningMs": 49.513,
          "cpuExecutionMs": 16012.977,
          "gpuExecutionMs": 2212.131,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 10395309820
        },
        {
          "queryId": "Q37",
          "cpuMs": 1334.965,
          "cpuFailureCode": null,
          "gpuMs": 311.49,
          "speedup": 4.286,
          "cpuPlanningMs": 178.242,
          "gpuPlanningMs": 16.143,
          "cpuExecutionMs": 1156.321,
          "gpuExecutionMs": 295.347,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 822,
          "peakGpuMemoryBytes": 23042674419
        },
        {
          "queryId": "Q38",
          "cpuMs": 7413.272,
          "cpuFailureCode": null,
          "gpuMs": 1947.571,
          "speedup": 3.806,
          "cpuPlanningMs": 221.266,
          "gpuPlanningMs": 64.772,
          "cpuExecutionMs": 7192.006,
          "gpuExecutionMs": 1882.461,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1564,
          "peakGpuMemoryBytes": 20700589122
        },
        {
          "queryId": "Q39",
          "cpuMs": 1250.481,
          "cpuFailureCode": null,
          "gpuMs": 117.457,
          "speedup": 10.646,
          "cpuPlanningMs": 15.139,
          "gpuPlanningMs": 11.614,
          "cpuExecutionMs": 1235.277,
          "gpuExecutionMs": 105.65,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 46,
          "peakGpuMemoryBytes": 2395301129
        },
        {
          "queryId": "Q40",
          "cpuMs": 2254.581,
          "cpuFailureCode": null,
          "gpuMs": 283.679,
          "speedup": 7.948,
          "cpuPlanningMs": 180.686,
          "gpuPlanningMs": 30.712,
          "cpuExecutionMs": 2073.799,
          "gpuExecutionMs": 252.964,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 99,
          "peakGpuMemoryBytes": 10934168184
        },
        {
          "queryId": "Q41",
          "cpuMs": 56.569,
          "cpuFailureCode": null,
          "gpuMs": 42.359,
          "speedup": 1.335,
          "cpuPlanningMs": 7.489,
          "gpuPlanningMs": 9.049,
          "cpuExecutionMs": 49.11,
          "gpuExecutionMs": 33.471,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2,
          "peakGpuMemoryBytes": 28628992
        },
        {
          "queryId": "Q42",
          "cpuMs": 2732.779,
          "cpuFailureCode": null,
          "gpuMs": 917.631,
          "speedup": 2.978,
          "cpuPlanningMs": 218.791,
          "gpuPlanningMs": 24.983,
          "cpuExecutionMs": 2513.988,
          "gpuExecutionMs": 892.868,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 13538940458
        },
        {
          "queryId": "Q43",
          "cpuMs": 3822.144,
          "cpuFailureCode": null,
          "gpuMs": 841.285,
          "speedup": 4.543,
          "cpuPlanningMs": 219.516,
          "gpuPlanningMs": 25.779,
          "cpuExecutionMs": 3606.074,
          "gpuExecutionMs": 815.513,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 9900011786
        },
        {
          "queryId": "Q44",
          "cpuMs": 6818.544,
          "cpuFailureCode": null,
          "gpuMs": 1886.401,
          "speedup": 3.615,
          "cpuPlanningMs": 221.67,
          "gpuPlanningMs": 28.468,
          "cpuExecutionMs": 6596.343,
          "gpuExecutionMs": 1858.145,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2075,
          "peakGpuMemoryBytes": 14250963840
        },
        {
          "queryId": "Q45",
          "cpuMs": 4104.591,
          "cpuFailureCode": null,
          "gpuMs": 395.336,
          "speedup": 10.383,
          "cpuPlanningMs": 74.264,
          "gpuPlanningMs": 19.479,
          "cpuExecutionMs": 4030.472,
          "gpuExecutionMs": 375.738,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 370,
          "peakGpuMemoryBytes": 11833228208
        },
        {
          "queryId": "Q46",
          "cpuMs": 7207.724,
          "cpuFailureCode": null,
          "gpuMs": 2845.743,
          "speedup": 2.533,
          "cpuPlanningMs": 222.887,
          "gpuPlanningMs": 45.029,
          "cpuExecutionMs": 6987.269,
          "gpuExecutionMs": 2800.398,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1049,
          "peakGpuMemoryBytes": 10081568530
        },
        {
          "queryId": "Q47",
          "cpuMs": 46155.141,
          "cpuFailureCode": null,
          "gpuMs": 2965.781,
          "speedup": 15.563,
          "cpuPlanningMs": 255.529,
          "gpuPlanningMs": 56.148,
          "cpuExecutionMs": 45894.12,
          "gpuExecutionMs": 2909.633,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 13302340984
        },
        {
          "queryId": "Q48",
          "cpuMs": 8252.764,
          "cpuFailureCode": null,
          "gpuMs": 1588.219,
          "speedup": 5.196,
          "cpuPlanningMs": 222.373,
          "gpuPlanningMs": 44.697,
          "cpuExecutionMs": 8030.727,
          "gpuExecutionMs": 1543.301,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1042,
          "peakGpuMemoryBytes": 10714284988
        },
        {
          "queryId": "Q49",
          "cpuMs": 7730.242,
          "cpuFailureCode": null,
          "gpuMs": 2335.537,
          "speedup": 3.31,
          "cpuPlanningMs": 234.741,
          "gpuPlanningMs": 83.912,
          "cpuExecutionMs": 7490.858,
          "gpuExecutionMs": 2251.52,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1661,
          "peakGpuMemoryBytes": 13058503414
        },
        {
          "queryId": "Q50",
          "cpuMs": 12132.0,
          "cpuFailureCode": null,
          "gpuMs": 1307.525,
          "speedup": 9.279,
          "cpuPlanningMs": 217.925,
          "gpuPlanningMs": 23.075,
          "cpuExecutionMs": 11912.091,
          "gpuExecutionMs": 1284.45,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1158,
          "peakGpuMemoryBytes": 15348541839
        },
        {
          "queryId": "Q51",
          "cpuMs": 11067.4,
          "cpuFailureCode": null,
          "gpuMs": 2577.498,
          "speedup": 4.294,
          "cpuPlanningMs": 218.7,
          "gpuPlanningMs": 40.818,
          "cpuExecutionMs": 10849.358,
          "gpuExecutionMs": 2536.686,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1396,
          "peakGpuMemoryBytes": 16181836363
        },
        {
          "queryId": "Q52",
          "cpuMs": 2738.513,
          "cpuFailureCode": null,
          "gpuMs": 942.545,
          "speedup": 2.905,
          "cpuPlanningMs": 219.299,
          "gpuPlanningMs": 25.21,
          "cpuExecutionMs": 2520.004,
          "gpuExecutionMs": 917.121,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 13539021896
        },
        {
          "queryId": "Q53",
          "cpuMs": 3781.383,
          "cpuFailureCode": null,
          "gpuMs": 1141.656,
          "speedup": 3.312,
          "cpuPlanningMs": 220.64,
          "gpuPlanningMs": 109.876,
          "cpuExecutionMs": 3562.741,
          "gpuExecutionMs": 1031.513,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 12415525228
        },
        {
          "queryId": "Q54",
          "cpuMs": 9402.616,
          "cpuFailureCode": null,
          "gpuMs": 1099.023,
          "speedup": 8.555,
          "cpuPlanningMs": 222.344,
          "gpuPlanningMs": 56.449,
          "cpuExecutionMs": 9180.272,
          "gpuExecutionMs": 1042.341,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2206,
          "peakGpuMemoryBytes": 20605459884
        },
        {
          "queryId": "Q55",
          "cpuMs": 2704.293,
          "cpuFailureCode": null,
          "gpuMs": 896.513,
          "speedup": 3.016,
          "cpuPlanningMs": 216.584,
          "gpuPlanningMs": 25.033,
          "cpuExecutionMs": 2489.569,
          "gpuExecutionMs": 871.649,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 13417332019
        },
        {
          "queryId": "Q56",
          "cpuMs": 4109.437,
          "cpuFailureCode": null,
          "gpuMs": 1436.839,
          "speedup": 2.86,
          "cpuPlanningMs": 222.23,
          "gpuPlanningMs": 74.25,
          "cpuExecutionMs": 3886.802,
          "gpuExecutionMs": 1364.547,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1408,
          "peakGpuMemoryBytes": 12921898177
        },
        {
          "queryId": "Q57",
          "cpuMs": 12704.718,
          "cpuFailureCode": null,
          "gpuMs": 830.211,
          "speedup": 15.303,
          "cpuPlanningMs": 214.633,
          "gpuPlanningMs": 56.231,
          "cpuExecutionMs": 12490.085,
          "gpuExecutionMs": 773.98,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 198,
          "peakGpuMemoryBytes": 11515701927
        },
        {
          "queryId": "Q58",
          "cpuMs": 12591.653,
          "cpuFailureCode": null,
          "gpuMs": 1240.704,
          "speedup": 10.149,
          "cpuPlanningMs": 227.061,
          "gpuPlanningMs": 41.379,
          "cpuExecutionMs": 12364.592,
          "gpuExecutionMs": 1199.226,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2198,
          "peakGpuMemoryBytes": 12883131138
        },
        {
          "queryId": "Q59",
          "cpuMs": 20114.019,
          "cpuFailureCode": null,
          "gpuMs": 2376.278,
          "speedup": 8.465,
          "cpuPlanningMs": 234.245,
          "gpuPlanningMs": 24.2,
          "cpuExecutionMs": 19878.803,
          "gpuExecutionMs": 2351.972,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1042,
          "peakGpuMemoryBytes": 13418521637
        },
        {
          "queryId": "Q60",
          "cpuMs": 4372.643,
          "cpuFailureCode": null,
          "gpuMs": 1479.544,
          "speedup": 2.955,
          "cpuPlanningMs": 221.444,
          "gpuPlanningMs": 74.475,
          "cpuExecutionMs": 4151.548,
          "gpuExecutionMs": 1403.978,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1419,
          "peakGpuMemoryBytes": 13136041854
        },
        {
          "queryId": "Q61",
          "cpuMs": 10569.337,
          "cpuFailureCode": null,
          "gpuMs": 2690.318,
          "speedup": 3.929,
          "cpuPlanningMs": 233.241,
          "gpuPlanningMs": 92.7,
          "cpuExecutionMs": 10339.602,
          "gpuExecutionMs": 2597.618,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2087,
          "peakGpuMemoryBytes": 13815673442
        },
        {
          "queryId": "Q62",
          "cpuMs": 2387.972,
          "cpuFailureCode": null,
          "gpuMs": 639.335,
          "speedup": 3.735,
          "cpuPlanningMs": 71.588,
          "gpuPlanningMs": 20.685,
          "cpuExecutionMs": 2316.054,
          "gpuExecutionMs": 618.789,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 362,
          "peakGpuMemoryBytes": 17536134825
        },
        {
          "queryId": "Q63",
          "cpuMs": 3769.72,
          "cpuFailureCode": null,
          "gpuMs": 1062.304,
          "speedup": 3.549,
          "cpuPlanningMs": 219.354,
          "gpuPlanningMs": 109.834,
          "cpuExecutionMs": 3550.365,
          "gpuExecutionMs": 952.249,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 12301759071
        },
        {
          "queryId": "Q64",
          "cpuMs": 63757.697,
          "cpuFailureCode": null,
          "gpuMs": 5804.407,
          "speedup": 10.984,
          "cpuPlanningMs": 276.086,
          "gpuPlanningMs": 127.647,
          "cpuExecutionMs": 63487.687,
          "gpuExecutionMs": 5668.604,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2050,
          "peakGpuMemoryBytes": 28556800631
        },
        {
          "queryId": "Q65",
          "cpuMs": 14130.894,
          "cpuFailureCode": null,
          "gpuMs": 1699.699,
          "speedup": 8.314,
          "cpuPlanningMs": 231.891,
          "gpuPlanningMs": 31.038,
          "cpuExecutionMs": 13878.799,
          "gpuExecutionMs": 1668.752,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 30518826814
        },
        {
          "queryId": "Q66",
          "cpuMs": 6412.155,
          "cpuFailureCode": null,
          "gpuMs": 1147.894,
          "speedup": 5.586,
          "cpuPlanningMs": 200.263,
          "gpuPlanningMs": 93.603,
          "cpuExecutionMs": 6211.892,
          "gpuExecutionMs": 1054.312,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 522,
          "peakGpuMemoryBytes": 10125302568
        },
        {
          "queryId": "Q67",
          "cpuMs": 411912.773,
          "cpuFailureCode": null,
          "gpuMs": 16118.407,
          "speedup": 25.555,
          "cpuPlanningMs": 229.368,
          "gpuPlanningMs": 30.462,
          "cpuExecutionMs": 411691.551,
          "gpuExecutionMs": 16087.748,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 52412680781
        },
        {
          "queryId": "Q68",
          "cpuMs": 7507.4,
          "cpuFailureCode": null,
          "gpuMs": 4908.419,
          "speedup": 1.529,
          "cpuPlanningMs": 222.988,
          "gpuPlanningMs": 48.666,
          "cpuExecutionMs": 7258.187,
          "gpuExecutionMs": 4859.497,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1049,
          "peakGpuMemoryBytes": 9449500114
        },
        {
          "queryId": "Q69",
          "cpuMs": 3823.453,
          "cpuFailureCode": null,
          "gpuMs": 700.676,
          "speedup": 5.457,
          "cpuPlanningMs": 221.583,
          "gpuPlanningMs": 35.619,
          "cpuExecutionMs": 3601.87,
          "gpuExecutionMs": 664.74,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2205,
          "peakGpuMemoryBytes": 18933347933
        },
        {
          "queryId": "Q70",
          "cpuMs": 14655.963,
          "cpuFailureCode": null,
          "gpuMs": 1817.173,
          "speedup": 8.065,
          "cpuPlanningMs": 228.777,
          "gpuPlanningMs": 23.229,
          "cpuExecutionMs": 14426.47,
          "gpuExecutionMs": 1793.833,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2077,
          "peakGpuMemoryBytes": 11317425305
        },
        {
          "queryId": "Q71",
          "cpuMs": 4113.681,
          "cpuFailureCode": null,
          "gpuMs": 1496.52,
          "speedup": 2.749,
          "cpuPlanningMs": 221.61,
          "gpuPlanningMs": 89.915,
          "cpuExecutionMs": 3897.53,
          "gpuExecutionMs": 1407.758,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1425,
          "peakGpuMemoryBytes": 12659545352
        },
        {
          "queryId": "Q72",
          "cpuMs": null,
          "cpuFailureCode": "query_timeout",
          "gpuMs": 62556.413,
          "speedup": null,
          "cpuPlanningMs": null,
          "gpuPlanningMs": 291.373,
          "cpuExecutionMs": null,
          "gpuExecutionMs": 62261.131,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "duckdb",
          "rowGroupsSelected": 268,
          "peakGpuMemoryBytes": 40965501094
        },
        {
          "queryId": "Q73",
          "cpuMs": 24263.704,
          "cpuFailureCode": null,
          "gpuMs": 5565.944,
          "speedup": 4.359,
          "cpuPlanningMs": 303.113,
          "gpuPlanningMs": 45.779,
          "cpuExecutionMs": 23961.368,
          "gpuExecutionMs": 5520.203,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1047,
          "peakGpuMemoryBytes": 14902411502
        },
        {
          "queryId": "Q74",
          "cpuMs": 66218.796,
          "cpuFailureCode": null,
          "gpuMs": 2790.343,
          "speedup": 23.731,
          "cpuPlanningMs": 301.983,
          "gpuPlanningMs": 34.242,
          "cpuExecutionMs": 65895.81,
          "gpuExecutionMs": 2756.45,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1410,
          "peakGpuMemoryBytes": 19615900668
        },
        {
          "queryId": "Q75",
          "cpuMs": 26403.726,
          "cpuFailureCode": null,
          "gpuMs": 4831.505,
          "speedup": 5.465,
          "cpuPlanningMs": 294.803,
          "gpuPlanningMs": 128.042,
          "cpuExecutionMs": 26116.435,
          "gpuExecutionMs": 4697.652,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 4632,
          "peakGpuMemoryBytes": 51199901879
        },
        {
          "queryId": "Q76",
          "cpuMs": 7504.595,
          "cpuFailureCode": null,
          "gpuMs": 1841.914,
          "speedup": 4.074,
          "cpuPlanningMs": 239.171,
          "gpuPlanningMs": 34.564,
          "cpuExecutionMs": 7269.722,
          "gpuExecutionMs": 1807.196,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 2196,
          "peakGpuMemoryBytes": 11354131190
        },
        {
          "queryId": "Q77",
          "cpuMs": 6427.94,
          "cpuFailureCode": null,
          "gpuMs": 1694.922,
          "speedup": 3.792,
          "cpuPlanningMs": 246.203,
          "gpuPlanningMs": 89.93,
          "cpuExecutionMs": 6174.441,
          "gpuExecutionMs": 1605.056,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1587,
          "peakGpuMemoryBytes": 10054864475
        },
        {
          "queryId": "Q78",
          "cpuMs": null,
          "cpuFailureCode": "resources_exhausted",
          "gpuMs": 8461.632,
          "speedup": null,
          "cpuPlanningMs": null,
          "gpuPlanningMs": 45.707,
          "cpuExecutionMs": null,
          "gpuExecutionMs": 8415.925,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "duckdb",
          "rowGroupsSelected": 2432,
          "peakGpuMemoryBytes": 60037263484
        },
        {
          "queryId": "Q79",
          "cpuMs": 10060.671,
          "cpuFailureCode": null,
          "gpuMs": 28988.192,
          "speedup": 0.347,
          "cpuPlanningMs": 254.682,
          "gpuPlanningMs": 38.107,
          "cpuExecutionMs": 9802.423,
          "gpuExecutionMs": 28949.966,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1047,
          "peakGpuMemoryBytes": 10668185769
        },
        {
          "queryId": "Q80",
          "cpuMs": 33068.789,
          "cpuFailureCode": null,
          "gpuMs": 3070.994,
          "speedup": 10.768,
          "cpuPlanningMs": 263.166,
          "gpuPlanningMs": 110.303,
          "cpuExecutionMs": 32809.041,
          "gpuExecutionMs": 2961.705,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1657,
          "peakGpuMemoryBytes": 31935203331
        },
        {
          "queryId": "Q81",
          "cpuMs": 2011.278,
          "cpuFailureCode": null,
          "gpuMs": 240.031,
          "speedup": 8.379,
          "cpuPlanningMs": 24.646,
          "gpuPlanningMs": 15.989,
          "cpuExecutionMs": 1983.758,
          "gpuExecutionMs": 224.041,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 41,
          "peakGpuMemoryBytes": 5235378674
        },
        {
          "queryId": "Q82",
          "cpuMs": 2683.33,
          "cpuFailureCode": null,
          "gpuMs": 578.566,
          "speedup": 4.638,
          "cpuPlanningMs": 233.348,
          "gpuPlanningMs": 15.231,
          "cpuExecutionMs": 2449.982,
          "gpuExecutionMs": 563.251,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1060,
          "peakGpuMemoryBytes": 45826849833
        },
        {
          "queryId": "Q83",
          "cpuMs": 1481.529,
          "cpuFailureCode": null,
          "gpuMs": 277.636,
          "speedup": 5.336,
          "cpuPlanningMs": 27.972,
          "gpuPlanningMs": 16.575,
          "cpuExecutionMs": 1452.464,
          "gpuExecutionMs": 261.431,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 241,
          "peakGpuMemoryBytes": 9229498684
        },
        {
          "queryId": "Q84",
          "cpuMs": 521.572,
          "cpuFailureCode": null,
          "gpuMs": 235.166,
          "speedup": 2.218,
          "cpuPlanningMs": 21.112,
          "gpuPlanningMs": 7.694,
          "cpuExecutionMs": 500.46,
          "gpuExecutionMs": 227.582,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 131,
          "peakGpuMemoryBytes": 7451804512
        },
        {
          "queryId": "Q85",
          "cpuMs": 2948.212,
          "cpuFailureCode": null,
          "gpuMs": 677.546,
          "speedup": 4.351,
          "cpuPlanningMs": 84.952,
          "gpuPlanningMs": 38.194,
          "cpuExecutionMs": 2858.069,
          "gpuExecutionMs": 639.392,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 404,
          "peakGpuMemoryBytes": 17231944612
        },
        {
          "queryId": "Q86",
          "cpuMs": 1725.73,
          "cpuFailureCode": null,
          "gpuMs": 308.75,
          "speedup": 5.589,
          "cpuPlanningMs": 78.206,
          "gpuPlanningMs": 18.497,
          "cpuExecutionMs": 1648.691,
          "gpuExecutionMs": 290.148,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 360,
          "peakGpuMemoryBytes": 13491642771
        },
        {
          "queryId": "Q87",
          "cpuMs": 10040.265,
          "cpuFailureCode": null,
          "gpuMs": 1953.162,
          "speedup": 5.141,
          "cpuPlanningMs": 245.48,
          "gpuPlanningMs": 63.43,
          "cpuExecutionMs": 9796.257,
          "gpuExecutionMs": 1889.732,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1564,
          "peakGpuMemoryBytes": 20700589122
        },
        {
          "queryId": "Q88",
          "cpuMs": 29030.347,
          "cpuFailureCode": null,
          "gpuMs": 3776.865,
          "speedup": 7.686,
          "cpuPlanningMs": 320.934,
          "gpuPlanningMs": 74.72,
          "cpuExecutionMs": 28709.413,
          "gpuExecutionMs": 3702.37,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 16245606134
        },
        {
          "queryId": "Q89",
          "cpuMs": 5719.135,
          "cpuFailureCode": null,
          "gpuMs": 1172.942,
          "speedup": 4.876,
          "cpuPlanningMs": 255.815,
          "gpuPlanningMs": 127.539,
          "cpuExecutionMs": 5463.321,
          "gpuExecutionMs": 1045.523,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 12511733730
        },
        {
          "queryId": "Q90",
          "cpuMs": 1734.356,
          "cpuFailureCode": null,
          "gpuMs": 615.069,
          "speedup": 2.82,
          "cpuPlanningMs": 81.137,
          "gpuPlanningMs": 19.26,
          "cpuExecutionMs": 1643.753,
          "gpuExecutionMs": 596.157,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 361,
          "peakGpuMemoryBytes": 17379461868
        },
        {
          "queryId": "Q91",
          "cpuMs": 343.255,
          "cpuFailureCode": null,
          "gpuMs": 95.915,
          "speedup": 3.579,
          "cpuPlanningMs": 18.351,
          "gpuPlanningMs": 15.648,
          "cpuExecutionMs": 323.726,
          "gpuExecutionMs": 80.266,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 26,
          "peakGpuMemoryBytes": 1062381010
        },
        {
          "queryId": "Q92",
          "cpuMs": 1669.192,
          "cpuFailureCode": null,
          "gpuMs": 532.425,
          "speedup": 3.135,
          "cpuPlanningMs": 94.266,
          "gpuPlanningMs": 40.193,
          "cpuExecutionMs": 1572.83,
          "gpuExecutionMs": 492.089,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 718,
          "peakGpuMemoryBytes": 12840775149
        },
        {
          "queryId": "Q93",
          "cpuMs": 16387.16,
          "cpuFailureCode": null,
          "gpuMs": 1605.633,
          "speedup": 10.206,
          "cpuPlanningMs": 231.526,
          "gpuPlanningMs": 15.457,
          "cpuExecutionMs": 16144.879,
          "gpuExecutionMs": 1590.248,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1157,
          "peakGpuMemoryBytes": 15636913240
        },
        {
          "queryId": "Q94",
          "cpuMs": 2496.233,
          "cpuFailureCode": null,
          "gpuMs": 961.177,
          "speedup": 2.597,
          "cpuPlanningMs": 82.792,
          "gpuPlanningMs": 26.754,
          "cpuExecutionMs": 2399.955,
          "gpuExecutionMs": 934.187,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 759,
          "peakGpuMemoryBytes": 27583042528
        },
        {
          "queryId": "Q95",
          "cpuMs": 21548.575,
          "cpuFailureCode": null,
          "gpuMs": 1185.421,
          "speedup": 18.178,
          "cpuPlanningMs": 103.757,
          "gpuPlanningMs": 30.83,
          "cpuExecutionMs": 21445.89,
          "gpuExecutionMs": 1154.496,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 759,
          "peakGpuMemoryBytes": 34955487564
        },
        {
          "queryId": "Q96",
          "cpuMs": 4324.655,
          "cpuFailureCode": null,
          "gpuMs": 3684.644,
          "speedup": 1.174,
          "cpuPlanningMs": 229.637,
          "gpuPlanningMs": 38.694,
          "cpuExecutionMs": 4097.11,
          "gpuExecutionMs": 3646.17,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 1040,
          "peakGpuMemoryBytes": 15915677694
        },
        {
          "queryId": "Q97",
          "cpuMs": 15422.45,
          "cpuFailureCode": null,
          "gpuMs": 1809.102,
          "speedup": 8.525,
          "cpuPlanningMs": 235.742,
          "gpuPlanningMs": 26.577,
          "cpuExecutionMs": 15188.236,
          "gpuExecutionMs": 1782.431,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "unordered_exact",
          "rowGroupsSelected": 1837,
          "peakGpuMemoryBytes": 22403408015
        },
        {
          "queryId": "Q98",
          "cpuMs": 7102.977,
          "cpuFailureCode": null,
          "gpuMs": 988.775,
          "speedup": 7.184,
          "cpuPlanningMs": 231.919,
          "gpuPlanningMs": 27.182,
          "cpuExecutionMs": 6878.79,
          "gpuExecutionMs": 959.644,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_float_tolerant",
          "rowGroupsSelected": 1039,
          "peakGpuMemoryBytes": 12784752048
        },
        {
          "queryId": "Q99",
          "cpuMs": 4574.599,
          "cpuFailureCode": null,
          "gpuMs": 966.383,
          "speedup": 4.734,
          "cpuPlanningMs": 210.144,
          "gpuPlanningMs": 31.389,
          "cpuExecutionMs": 4358.971,
          "gpuExecutionMs": 934.995,
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "comparisonMode": "ordered_exact",
          "rowGroupsSelected": 232,
          "peakGpuMemoryBytes": 20709190395
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 99,
          "gpuTotalMs": 305891.031,
          "maxPeakGpuMemoryBytes": 67055777500,
          "pageCache": {
            "totalBytes": 310342417981,
            "residentFractionBefore": 0.805,
            "residentFractionAfter": 0.824
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 229.982,
              "peakGpuMemoryBytes": 13969566455,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 1670.308,
              "peakGpuMemoryBytes": 13865262688,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 830.384,
              "peakGpuMemoryBytes": 10631564877,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 12468.205,
              "peakGpuMemoryBytes": 24494917821,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 1874.711,
              "peakGpuMemoryBytes": 16931808689,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 843.644,
              "peakGpuMemoryBytes": 21420825454,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 1897.247,
              "peakGpuMemoryBytes": 9469988992,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 969.975,
              "peakGpuMemoryBytes": 10889131181,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4536.887,
              "peakGpuMemoryBytes": 67055777500,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 698.345,
              "peakGpuMemoryBytes": 19077040613,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 5751.492,
              "peakGpuMemoryBytes": 25179150916,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 307.982,
              "peakGpuMemoryBytes": 11983242992,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 2345.851,
              "peakGpuMemoryBytes": 9542006367,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 4823.947,
              "peakGpuMemoryBytes": 34016885063,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 148.581,
              "peakGpuMemoryBytes": 3499630304,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 1069.066,
              "peakGpuMemoryBytes": 55717644356,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 1590.686,
              "peakGpuMemoryBytes": 24809247125,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 849.913,
              "peakGpuMemoryBytes": 10183405867,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 1462.288,
              "peakGpuMemoryBytes": 12904794244,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 95.949,
              "peakGpuMemoryBytes": 898988976,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 119.33,
              "peakGpuMemoryBytes": 2717576175,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 142.502,
              "peakGpuMemoryBytes": 6640979252,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 15381.55,
              "peakGpuMemoryBytes": 38702023485,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 8277.458,
              "peakGpuMemoryBytes": 23988673701,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 1783.981,
              "peakGpuMemoryBytes": 22150257478,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 404.948,
              "peakGpuMemoryBytes": 13202985124,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 5311.925,
              "peakGpuMemoryBytes": 8502304454,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 8203.043,
              "peakGpuMemoryBytes": 12345591462,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 2035.283,
              "peakGpuMemoryBytes": 43595989259,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 185.272,
              "peakGpuMemoryBytes": 4008611575,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 1187.436,
              "peakGpuMemoryBytes": 12200109086,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 198.409,
              "peakGpuMemoryBytes": 2281780900,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 1409.416,
              "peakGpuMemoryBytes": 12932358299,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 2136.39,
              "peakGpuMemoryBytes": 15303324720,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 767.476,
              "peakGpuMemoryBytes": 20135027581,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 2313.332,
              "peakGpuMemoryBytes": 10677282148,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 307.226,
              "peakGpuMemoryBytes": 23042674419,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 1946.445,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 121.309,
              "peakGpuMemoryBytes": 2395301129,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 280.896,
              "peakGpuMemoryBytes": 10934168184,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 42.177,
              "peakGpuMemoryBytes": 28628992,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 896.998,
              "peakGpuMemoryBytes": 13011526451,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 838.5,
              "peakGpuMemoryBytes": 9900011786,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 1890.978,
              "peakGpuMemoryBytes": 14250963840,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 394.313,
              "peakGpuMemoryBytes": 11833228208,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 2840.22,
              "peakGpuMemoryBytes": 10126253530,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 2966.64,
              "peakGpuMemoryBytes": 12959618485,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 1608.095,
              "peakGpuMemoryBytes": 10714284988,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 2306.845,
              "peakGpuMemoryBytes": 13058503414,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 1308.031,
              "peakGpuMemoryBytes": 15348541839,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 2584.61,
              "peakGpuMemoryBytes": 15114988639,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 928.327,
              "peakGpuMemoryBytes": 13539021896,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 1123.408,
              "peakGpuMemoryBytes": 12301759071,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 1080.825,
              "peakGpuMemoryBytes": 20605459884,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 912.868,
              "peakGpuMemoryBytes": 13351997718,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 1455.341,
              "peakGpuMemoryBytes": 12995660875,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 839.139,
              "peakGpuMemoryBytes": 11515701927,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 1298.202,
              "peakGpuMemoryBytes": 12883131138,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 2383.148,
              "peakGpuMemoryBytes": 13323903775,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 1442.385,
              "peakGpuMemoryBytes": 13270584075,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 2573.055,
              "peakGpuMemoryBytes": 13808577948,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 636.631,
              "peakGpuMemoryBytes": 17536134825,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 1117.595,
              "peakGpuMemoryBytes": 12588854354,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 5816.071,
              "peakGpuMemoryBytes": 29404377577,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 1682.742,
              "peakGpuMemoryBytes": 30518826814,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 1162.198,
              "peakGpuMemoryBytes": 10125302568,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 15873.642,
              "peakGpuMemoryBytes": 52412681347,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 4981.072,
              "peakGpuMemoryBytes": 9451821622,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 729.93,
              "peakGpuMemoryBytes": 18933347933,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 1808.389,
              "peakGpuMemoryBytes": 11318010509,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 1539.034,
              "peakGpuMemoryBytes": 12672626924,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 62928.777,
              "peakGpuMemoryBytes": 40965493302,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 5570.805,
              "peakGpuMemoryBytes": 14902411502,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 2793.444,
              "peakGpuMemoryBytes": 19615900668,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 4846.77,
              "peakGpuMemoryBytes": 50520814161,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 1801.949,
              "peakGpuMemoryBytes": 11802366257,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 1711.927,
              "peakGpuMemoryBytes": 10054864475,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": 8451.539,
              "peakGpuMemoryBytes": 60037263484,
              "failureCode": null
            },
            {
              "queryId": "Q79",
              "gpuMs": 29009.529,
              "peakGpuMemoryBytes": 10668185769,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 3102.249,
              "peakGpuMemoryBytes": 31912262412,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 238.206,
              "peakGpuMemoryBytes": 5235378674,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 574.678,
              "peakGpuMemoryBytes": 45826849833,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 276.437,
              "peakGpuMemoryBytes": 9229498684,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 235.606,
              "peakGpuMemoryBytes": 7451804512,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 697.252,
              "peakGpuMemoryBytes": 18082360680,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 305.11,
              "peakGpuMemoryBytes": 13491642771,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 1961.224,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 3773.402,
              "peakGpuMemoryBytes": 16245606134,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 1203.723,
              "peakGpuMemoryBytes": 12511733730,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 613.358,
              "peakGpuMemoryBytes": 17379461868,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 93.989,
              "peakGpuMemoryBytes": 1062381010,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 526.274,
              "peakGpuMemoryBytes": 12840813809,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 1600.792,
              "peakGpuMemoryBytes": 15449575960,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 968.769,
              "peakGpuMemoryBytes": 27583042528,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 1186.012,
              "peakGpuMemoryBytes": 34955487564,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 3682.317,
              "peakGpuMemoryBytes": 15915677694,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 1826.938,
              "peakGpuMemoryBytes": 23438982738,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 908.533,
              "peakGpuMemoryBytes": 12939693656,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 960.943,
              "peakGpuMemoryBytes": 20709190395,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 97,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 51515322344,
          "pageCache": {
            "totalBytes": 310342417981,
            "residentFractionBefore": 0.8278,
            "residentFractionAfter": 0.8204
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 230.653,
              "peakGpuMemoryBytes": 13969566455,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 1641.698,
              "peakGpuMemoryBytes": 13388934102,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 826.559,
              "peakGpuMemoryBytes": 10630013919,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 12747.512,
              "peakGpuMemoryBytes": 23616677987,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 1888.89,
              "peakGpuMemoryBytes": 16930228657,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 832.35,
              "peakGpuMemoryBytes": 21420825454,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 1883.845,
              "peakGpuMemoryBytes": 9469988992,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 965.867,
              "peakGpuMemoryBytes": 11172776262,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4657.63,
              "peakGpuMemoryBytes": 50299371224,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 704.804,
              "peakGpuMemoryBytes": 19077040613,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 9302.588,
              "peakGpuMemoryBytes": 19412736476,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 305.709,
              "peakGpuMemoryBytes": 11983059024,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 2331.347,
              "peakGpuMemoryBytes": 9488673577,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 4854.438,
              "peakGpuMemoryBytes": 34016884895,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 162.841,
              "peakGpuMemoryBytes": 3499630304,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q17",
              "gpuMs": 1587.443,
              "peakGpuMemoryBytes": 24809247125,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 846.378,
              "peakGpuMemoryBytes": 10183405867,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 1430.997,
              "peakGpuMemoryBytes": 12300864976,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 98.046,
              "peakGpuMemoryBytes": 898988976,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 120.312,
              "peakGpuMemoryBytes": 2717576175,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 144.024,
              "peakGpuMemoryBytes": 6640979252,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 15885.448,
              "peakGpuMemoryBytes": 39320361804,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 8202.836,
              "peakGpuMemoryBytes": 23988399779,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 1765.581,
              "peakGpuMemoryBytes": 22150257626,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 403.381,
              "peakGpuMemoryBytes": 12950200480,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 5376.424,
              "peakGpuMemoryBytes": 8518905660,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 8480.219,
              "peakGpuMemoryBytes": 9922931428,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 2016.959,
              "peakGpuMemoryBytes": 37242199777,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 181.479,
              "peakGpuMemoryBytes": 4008611575,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 1190.149,
              "peakGpuMemoryBytes": 12200109086,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 194.49,
              "peakGpuMemoryBytes": 2281780900,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 1494.949,
              "peakGpuMemoryBytes": 13035082763,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 2146.608,
              "peakGpuMemoryBytes": 15303324720,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 770.293,
              "peakGpuMemoryBytes": 20135027581,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 2286.648,
              "peakGpuMemoryBytes": 10536939353,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 311.357,
              "peakGpuMemoryBytes": 23042674419,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 1952.55,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 121.725,
              "peakGpuMemoryBytes": 2395301129,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 284.112,
              "peakGpuMemoryBytes": 10934168184,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 42.024,
              "peakGpuMemoryBytes": 28628992,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 877.499,
              "peakGpuMemoryBytes": 13274058952,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 838.335,
              "peakGpuMemoryBytes": 9900011786,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 1916.295,
              "peakGpuMemoryBytes": 14190418452,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 403.317,
              "peakGpuMemoryBytes": 11833228208,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 2834.844,
              "peakGpuMemoryBytes": 10113125510,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 3003.248,
              "peakGpuMemoryBytes": 13112381379,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 1624.331,
              "peakGpuMemoryBytes": 11179934532,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 2348.385,
              "peakGpuMemoryBytes": 13058503414,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 1312.841,
              "peakGpuMemoryBytes": 15348541839,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 2588.046,
              "peakGpuMemoryBytes": 15038969777,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 879.569,
              "peakGpuMemoryBytes": 13604900693,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 1101.44,
              "peakGpuMemoryBytes": 12301759071,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 1094.035,
              "peakGpuMemoryBytes": 20605459884,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 910.688,
              "peakGpuMemoryBytes": 12917693311,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 1429.237,
              "peakGpuMemoryBytes": 13004767857,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 841.466,
              "peakGpuMemoryBytes": 11496812567,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 1223.843,
              "peakGpuMemoryBytes": 12589971187,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 2381.309,
              "peakGpuMemoryBytes": 13355263119,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 1463.744,
              "peakGpuMemoryBytes": 13181116491,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 2634.154,
              "peakGpuMemoryBytes": 13830617687,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 644.284,
              "peakGpuMemoryBytes": 17536134825,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 1089.445,
              "peakGpuMemoryBytes": 12301759071,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 5890.238,
              "peakGpuMemoryBytes": 28414434398,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 1691.691,
              "peakGpuMemoryBytes": 30518826814,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 1157.572,
              "peakGpuMemoryBytes": 10125302568,
              "failureCode": null
            },
            {
              "queryId": "Q67",
              "gpuMs": 18984.525,
              "peakGpuMemoryBytes": 51515322344,
              "failureCode": null
            },
            {
              "queryId": "Q68",
              "gpuMs": 4985.787,
              "peakGpuMemoryBytes": 9449500114,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 705.102,
              "peakGpuMemoryBytes": 18933347933,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 1805.792,
              "peakGpuMemoryBytes": 11317425305,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 1531.504,
              "peakGpuMemoryBytes": 12659545352,
              "failureCode": null
            },
            {
              "queryId": "Q72",
              "gpuMs": 61749.116,
              "peakGpuMemoryBytes": 36642048793,
              "failureCode": null
            },
            {
              "queryId": "Q73",
              "gpuMs": 5572.137,
              "peakGpuMemoryBytes": 14902411502,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 2800.129,
              "peakGpuMemoryBytes": 20892148452,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": 5035.683,
              "peakGpuMemoryBytes": 51131663262,
              "failureCode": null
            },
            {
              "queryId": "Q76",
              "gpuMs": 1804.522,
              "peakGpuMemoryBytes": 11802366834,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 1705.355,
              "peakGpuMemoryBytes": 10054864475,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q79",
              "gpuMs": 29530.534,
              "peakGpuMemoryBytes": 10668185769,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 3136.204,
              "peakGpuMemoryBytes": 31798120259,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 238.606,
              "peakGpuMemoryBytes": 5235378674,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": 565.69,
              "peakGpuMemoryBytes": 45826849833,
              "failureCode": null
            },
            {
              "queryId": "Q83",
              "gpuMs": 276.131,
              "peakGpuMemoryBytes": 9229498684,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 231.702,
              "peakGpuMemoryBytes": 7451804512,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 697.418,
              "peakGpuMemoryBytes": 18101280656,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 306.638,
              "peakGpuMemoryBytes": 13491642771,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 1958.267,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 3777.305,
              "peakGpuMemoryBytes": 16245606354,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 1197.569,
              "peakGpuMemoryBytes": 13052546228,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 612.496,
              "peakGpuMemoryBytes": 17379461868,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 95.282,
              "peakGpuMemoryBytes": 1062381010,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 529.701,
              "peakGpuMemoryBytes": 12840813809,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 1619.874,
              "peakGpuMemoryBytes": 15578077408,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 994.364,
              "peakGpuMemoryBytes": 27623824068,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": 1212.126,
              "peakGpuMemoryBytes": 34996269104,
              "failureCode": null
            },
            {
              "queryId": "Q96",
              "gpuMs": 3683.925,
              "peakGpuMemoryBytes": 15915677694,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 1836.016,
              "peakGpuMemoryBytes": 23438982738,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 966.125,
              "peakGpuMemoryBytes": 12784752048,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 966.459,
              "peakGpuMemoryBytes": 20709190395,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 92,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 34309206595,
          "pageCache": {
            "totalBytes": 310342417981,
            "residentFractionBefore": 0.8259,
            "residentFractionAfter": 0.8203
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 229.793,
              "peakGpuMemoryBytes": 13969566455,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 1670.872,
              "peakGpuMemoryBytes": 13634925110,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 875.177,
              "peakGpuMemoryBytes": 10637391438,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 19589.869,
              "peakGpuMemoryBytes": 22074785113,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 1869.499,
              "peakGpuMemoryBytes": 13382823587,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 846.036,
              "peakGpuMemoryBytes": 21420825454,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 1915.298,
              "peakGpuMemoryBytes": 9469988992,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 971.033,
              "peakGpuMemoryBytes": 11397473513,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4758.416,
              "peakGpuMemoryBytes": 33530570914,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 707.135,
              "peakGpuMemoryBytes": 19077040613,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 11271.406,
              "peakGpuMemoryBytes": 18178204405,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 309.408,
              "peakGpuMemoryBytes": 11983242992,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 2332.947,
              "peakGpuMemoryBytes": 9458704877,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 4767.226,
              "peakGpuMemoryBytes": 34016884895,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 170.284,
              "peakGpuMemoryBytes": 3499630304,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q17",
              "gpuMs": 1591.808,
              "peakGpuMemoryBytes": 20481964636,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 852.521,
              "peakGpuMemoryBytes": 10183405867,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 1425.098,
              "peakGpuMemoryBytes": 12904794244,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 98.495,
              "peakGpuMemoryBytes": 898988976,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 112.618,
              "peakGpuMemoryBytes": 2717576175,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 142.917,
              "peakGpuMemoryBytes": 6640979252,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 16992.551,
              "peakGpuMemoryBytes": 33639083137,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 8283.708,
              "peakGpuMemoryBytes": 23988200102,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 1771.605,
              "peakGpuMemoryBytes": 22150257774,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 404.255,
              "peakGpuMemoryBytes": 13202985124,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 5281.277,
              "peakGpuMemoryBytes": 8504117844,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 9249.272,
              "peakGpuMemoryBytes": 7090214817,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 2133.93,
              "peakGpuMemoryBytes": 34309206595,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 176.339,
              "peakGpuMemoryBytes": 4008611575,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 1144.146,
              "peakGpuMemoryBytes": 12200109086,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 198.119,
              "peakGpuMemoryBytes": 2281780900,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 1399.081,
              "peakGpuMemoryBytes": 12994333107,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 2140.951,
              "peakGpuMemoryBytes": 15303324720,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 769.278,
              "peakGpuMemoryBytes": 20135027581,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 2308.584,
              "peakGpuMemoryBytes": 10747967279,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 309.443,
              "peakGpuMemoryBytes": 23042674419,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 1945.195,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 120.347,
              "peakGpuMemoryBytes": 2395301129,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 280.677,
              "peakGpuMemoryBytes": 10730036368,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 40.815,
              "peakGpuMemoryBytes": 28628992,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 942.454,
              "peakGpuMemoryBytes": 13538940458,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 831.294,
              "peakGpuMemoryBytes": 9900011786,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 2000.791,
              "peakGpuMemoryBytes": 8291193657,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 397.222,
              "peakGpuMemoryBytes": 11833228208,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 2834.799,
              "peakGpuMemoryBytes": 10026709010,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 2946.244,
              "peakGpuMemoryBytes": 13081629184,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 1604.296,
              "peakGpuMemoryBytes": 10947082584,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 2338.254,
              "peakGpuMemoryBytes": 13058503414,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 1319.324,
              "peakGpuMemoryBytes": 14753700575,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 2587.775,
              "peakGpuMemoryBytes": 16423105169,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 938.648,
              "peakGpuMemoryBytes": 13604900693,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 1118.037,
              "peakGpuMemoryBytes": 12647005899,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 1090.309,
              "peakGpuMemoryBytes": 20605459884,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 875.762,
              "peakGpuMemoryBytes": 13351997962,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 1463.541,
              "peakGpuMemoryBytes": 12959018015,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 835.413,
              "peakGpuMemoryBytes": 11626655757,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 1253.367,
              "peakGpuMemoryBytes": 12883131138,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 2372.356,
              "peakGpuMemoryBytes": 13355263119,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 1502.075,
              "peakGpuMemoryBytes": 13225769953,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 2618.708,
              "peakGpuMemoryBytes": 13845773631,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 639.357,
              "peakGpuMemoryBytes": 17536134429,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 1112.105,
              "peakGpuMemoryBytes": 12472992694,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 5823.023,
              "peakGpuMemoryBytes": 28370274469,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": 1673.431,
              "peakGpuMemoryBytes": 30518826814,
              "failureCode": null
            },
            {
              "queryId": "Q66",
              "gpuMs": 1164.57,
              "peakGpuMemoryBytes": 10125302568,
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
              "gpuMs": 5006.903,
              "peakGpuMemoryBytes": 9449417818,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 699.969,
              "peakGpuMemoryBytes": 18933347933,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 1793.763,
              "peakGpuMemoryBytes": 11317425305,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 1539.147,
              "peakGpuMemoryBytes": 12702084096,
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
              "gpuMs": 5585.958,
              "peakGpuMemoryBytes": 14902411502,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 3464.776,
              "peakGpuMemoryBytes": 14950178412,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q76",
              "gpuMs": 1793.158,
              "peakGpuMemoryBytes": 11802366834,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 1737.695,
              "peakGpuMemoryBytes": 10054864475,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q79",
              "gpuMs": 29019.833,
              "peakGpuMemoryBytes": 10667689137,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 3075.91,
              "peakGpuMemoryBytes": 31941379896,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 240.049,
              "peakGpuMemoryBytes": 5235378674,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q83",
              "gpuMs": 278.772,
              "peakGpuMemoryBytes": 9229498684,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 206.704,
              "peakGpuMemoryBytes": 7451804724,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 687.551,
              "peakGpuMemoryBytes": 17296552552,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 309.605,
              "peakGpuMemoryBytes": 13491642771,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 1961.876,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 3779.357,
              "peakGpuMemoryBytes": 16245606354,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 1212.576,
              "peakGpuMemoryBytes": 12511733730,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 612.065,
              "peakGpuMemoryBytes": 17379461868,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 95.314,
              "peakGpuMemoryBytes": 1062381010,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 532.111,
              "peakGpuMemoryBytes": 12840813809,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 1604.132,
              "peakGpuMemoryBytes": 15449575960,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": 1046.448,
              "peakGpuMemoryBytes": 27703980888,
              "failureCode": null
            },
            {
              "queryId": "Q95",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q96",
              "gpuMs": 3687.199,
              "peakGpuMemoryBytes": 15915677694,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 1824.455,
              "peakGpuMemoryBytes": 23438982738,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 984.322,
              "peakGpuMemoryBytes": 13016934428,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 959.461,
              "peakGpuMemoryBytes": 20709190395,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 89,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 25768458755,
          "pageCache": {
            "totalBytes": 310342417981,
            "residentFractionBefore": 0.8263,
            "residentFractionAfter": 0.8148
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 229.581,
              "peakGpuMemoryBytes": 13969566455,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 1644.362,
              "peakGpuMemoryBytes": 13863341716,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 844.507,
              "peakGpuMemoryBytes": 10640923660,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 25900.269,
              "peakGpuMemoryBytes": 22875541124,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 1876.82,
              "peakGpuMemoryBytes": 16931802349,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 820.48,
              "peakGpuMemoryBytes": 21420825454,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 1976.407,
              "peakGpuMemoryBytes": 9469988992,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 964.348,
              "peakGpuMemoryBytes": 11113329929,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4574.705,
              "peakGpuMemoryBytes": 7623342318,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 709.543,
              "peakGpuMemoryBytes": 19077040613,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 13452.283,
              "peakGpuMemoryBytes": 18128429127,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 299.583,
              "peakGpuMemoryBytes": 11983242984,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 2362.028,
              "peakGpuMemoryBytes": 9353645248,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q15",
              "gpuMs": 183.934,
              "peakGpuMemoryBytes": 3499630304,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q17",
              "gpuMs": 1597.798,
              "peakGpuMemoryBytes": 20481964828,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 837.617,
              "peakGpuMemoryBytes": 10183405867,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 1412.052,
              "peakGpuMemoryBytes": 12904794244,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 97.167,
              "peakGpuMemoryBytes": 898988976,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 117.829,
              "peakGpuMemoryBytes": 2717576175,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 141.466,
              "peakGpuMemoryBytes": 6640979252,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 18450.334,
              "peakGpuMemoryBytes": 25338429240,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 8372.182,
              "peakGpuMemoryBytes": 22849531508,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 1805.942,
              "peakGpuMemoryBytes": 22149770361,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 403.455,
              "peakGpuMemoryBytes": 13202985124,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 5289.034,
              "peakGpuMemoryBytes": 8502304454,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 10468.402,
              "peakGpuMemoryBytes": 5997663844,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 3237.399,
              "peakGpuMemoryBytes": 25500436188,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 180.448,
              "peakGpuMemoryBytes": 4008611575,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 1159.433,
              "peakGpuMemoryBytes": 12200109086,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 195.023,
              "peakGpuMemoryBytes": 2281780900,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 1409.848,
              "peakGpuMemoryBytes": 12932358299,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 2131.021,
              "peakGpuMemoryBytes": 15303324720,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 785.835,
              "peakGpuMemoryBytes": 20135027581,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 2305.218,
              "peakGpuMemoryBytes": 10395309820,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": 308.479,
              "peakGpuMemoryBytes": 23042674419,
              "failureCode": null
            },
            {
              "queryId": "Q38",
              "gpuMs": 1948.199,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 119.943,
              "peakGpuMemoryBytes": 2395301129,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 282.603,
              "peakGpuMemoryBytes": 10627545488,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 42.111,
              "peakGpuMemoryBytes": 28628992,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 922.8,
              "peakGpuMemoryBytes": 13604845615,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 842.255,
              "peakGpuMemoryBytes": 9900011786,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 2072.935,
              "peakGpuMemoryBytes": 5341602329,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 400.423,
              "peakGpuMemoryBytes": 11833228208,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 2841.473,
              "peakGpuMemoryBytes": 10156984400,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 2967.389,
              "peakGpuMemoryBytes": 12468378568,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 1620.663,
              "peakGpuMemoryBytes": 13735910114,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 2298.144,
              "peakGpuMemoryBytes": 13058503414,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 1329.449,
              "peakGpuMemoryBytes": 15348541839,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 2598.621,
              "peakGpuMemoryBytes": 14873886839,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 895.78,
              "peakGpuMemoryBytes": 13340115747,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 1111.408,
              "peakGpuMemoryBytes": 12703208993,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 1095.691,
              "peakGpuMemoryBytes": 20605459884,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 888.431,
              "peakGpuMemoryBytes": 13417332019,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 1475.32,
              "peakGpuMemoryBytes": 12995660875,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 840.557,
              "peakGpuMemoryBytes": 12113965791,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 1294.693,
              "peakGpuMemoryBytes": 12883131138,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 2367.933,
              "peakGpuMemoryBytes": 13050068163,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 1448.361,
              "peakGpuMemoryBytes": 13136041854,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 2536.635,
              "peakGpuMemoryBytes": 13803658665,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 639.373,
              "peakGpuMemoryBytes": 17536134825,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 1096.24,
              "peakGpuMemoryBytes": 12588854354,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": 5879.264,
              "peakGpuMemoryBytes": 22840639719,
              "failureCode": null
            },
            {
              "queryId": "Q65",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q66",
              "gpuMs": 1180.081,
              "peakGpuMemoryBytes": 10125302568,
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
              "gpuMs": 5012.13,
              "peakGpuMemoryBytes": 9449500114,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 696.804,
              "peakGpuMemoryBytes": 18933347933,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 1792.911,
              "peakGpuMemoryBytes": 11317425305,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 1536.336,
              "peakGpuMemoryBytes": 12687691572,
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
              "gpuMs": 5570.499,
              "peakGpuMemoryBytes": 14902411502,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 3852.269,
              "peakGpuMemoryBytes": 14950178412,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q76",
              "gpuMs": 1804.092,
              "peakGpuMemoryBytes": 11802368117,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 1716.451,
              "peakGpuMemoryBytes": 9891825740,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q79",
              "gpuMs": 29019.344,
              "peakGpuMemoryBytes": 10668185769,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": 3995.416,
              "peakGpuMemoryBytes": 25768458755,
              "failureCode": null
            },
            {
              "queryId": "Q81",
              "gpuMs": 237.703,
              "peakGpuMemoryBytes": 5897508271,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q83",
              "gpuMs": 275.318,
              "peakGpuMemoryBytes": 9229498684,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 188.463,
              "peakGpuMemoryBytes": 7451804936,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 656.422,
              "peakGpuMemoryBytes": 15187210265,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 302.839,
              "peakGpuMemoryBytes": 13491642771,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 1946.831,
              "peakGpuMemoryBytes": 20700589122,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 3778.372,
              "peakGpuMemoryBytes": 16245606354,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 1215.751,
              "peakGpuMemoryBytes": 12239902848,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 614.432,
              "peakGpuMemoryBytes": 17379461868,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 94.931,
              "peakGpuMemoryBytes": 1062381010,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 531.685,
              "peakGpuMemoryBytes": 12840813809,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 1602.231,
              "peakGpuMemoryBytes": 15449575960,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q95",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q96",
              "gpuMs": 3685.446,
              "peakGpuMemoryBytes": 15915677694,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": 1837.586,
              "peakGpuMemoryBytes": 22331659807,
              "failureCode": null
            },
            {
              "queryId": "Q98",
              "gpuMs": 903.342,
              "peakGpuMemoryBytes": 12939693656,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 958.659,
              "peakGpuMemoryBytes": 20709190395,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 85,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 17175884182,
          "pageCache": {
            "totalBytes": 310342417981,
            "residentFractionBefore": 0.8257,
            "residentFractionAfter": 0.8201
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 228.833,
              "peakGpuMemoryBytes": 11504126843,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 1606.613,
              "peakGpuMemoryBytes": 10186230543,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 857.984,
              "peakGpuMemoryBytes": 8618659059,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 36796.552,
              "peakGpuMemoryBytes": 17160195096,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2012.314,
              "peakGpuMemoryBytes": 13585257284,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 821.015,
              "peakGpuMemoryBytes": 16943020263,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2076.456,
              "peakGpuMemoryBytes": 7321222490,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 1001.317,
              "peakGpuMemoryBytes": 8867716594,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4854.859,
              "peakGpuMemoryBytes": 6140409557,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 717.988,
              "peakGpuMemoryBytes": 15351544713,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 20660.386,
              "peakGpuMemoryBytes": 16430467265,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 310.416,
              "peakGpuMemoryBytes": 9535584707,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 2553.187,
              "peakGpuMemoryBytes": 6251888304,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q15",
              "gpuMs": 211.806,
              "peakGpuMemoryBytes": 3499630304,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q17",
              "gpuMs": 1759.855,
              "peakGpuMemoryBytes": 17105161408,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 899.674,
              "peakGpuMemoryBytes": 8153362242,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 1487.878,
              "peakGpuMemoryBytes": 10467028877,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 97.549,
              "peakGpuMemoryBytes": 898988976,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 121.011,
              "peakGpuMemoryBytes": 2717576175,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 143.741,
              "peakGpuMemoryBytes": 6640979252,
              "failureCode": null
            },
            {
              "queryId": "Q23",
              "gpuMs": 21279.502,
              "peakGpuMemoryBytes": 17163384217,
              "failureCode": null
            },
            {
              "queryId": "Q24",
              "gpuMs": 12218.228,
              "peakGpuMemoryBytes": 17160097031,
              "failureCode": null
            },
            {
              "queryId": "Q25",
              "gpuMs": 1921.023,
              "peakGpuMemoryBytes": 16923152534,
              "failureCode": null
            },
            {
              "queryId": "Q26",
              "gpuMs": 417.683,
              "peakGpuMemoryBytes": 10286792227,
              "failureCode": null
            },
            {
              "queryId": "Q27",
              "gpuMs": 5528.346,
              "peakGpuMemoryBytes": 6577039025,
              "failureCode": null
            },
            {
              "queryId": "Q28",
              "gpuMs": 11567.114,
              "peakGpuMemoryBytes": 4708032047,
              "failureCode": null
            },
            {
              "queryId": "Q29",
              "gpuMs": 9440.151,
              "peakGpuMemoryBytes": 17175884182,
              "failureCode": null
            },
            {
              "queryId": "Q30",
              "gpuMs": 181.245,
              "peakGpuMemoryBytes": 4008611575,
              "failureCode": null
            },
            {
              "queryId": "Q31",
              "gpuMs": 1202.308,
              "peakGpuMemoryBytes": 9950337090,
              "failureCode": null
            },
            {
              "queryId": "Q32",
              "gpuMs": 197.772,
              "peakGpuMemoryBytes": 2281780900,
              "failureCode": null
            },
            {
              "queryId": "Q33",
              "gpuMs": 1427.86,
              "peakGpuMemoryBytes": 10444986796,
              "failureCode": null
            },
            {
              "queryId": "Q34",
              "gpuMs": 2172.182,
              "peakGpuMemoryBytes": 12156298143,
              "failureCode": null
            },
            {
              "queryId": "Q35",
              "gpuMs": 791.863,
              "peakGpuMemoryBytes": 16465596289,
              "failureCode": null
            },
            {
              "queryId": "Q36",
              "gpuMs": 2355.78,
              "peakGpuMemoryBytes": 8256924125,
              "failureCode": null
            },
            {
              "queryId": "Q37",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q38",
              "gpuMs": 2132.902,
              "peakGpuMemoryBytes": 16610345173,
              "failureCode": null
            },
            {
              "queryId": "Q39",
              "gpuMs": 120.952,
              "peakGpuMemoryBytes": 2395301129,
              "failureCode": null
            },
            {
              "queryId": "Q40",
              "gpuMs": 284.616,
              "peakGpuMemoryBytes": 11547386360,
              "failureCode": null
            },
            {
              "queryId": "Q41",
              "gpuMs": 42.594,
              "peakGpuMemoryBytes": 28628992,
              "failureCode": null
            },
            {
              "queryId": "Q42",
              "gpuMs": 929.165,
              "peakGpuMemoryBytes": 10959332063,
              "failureCode": null
            },
            {
              "queryId": "Q43",
              "gpuMs": 841.006,
              "peakGpuMemoryBytes": 7856890663,
              "failureCode": null
            },
            {
              "queryId": "Q44",
              "gpuMs": 2218.839,
              "peakGpuMemoryBytes": 3191883758,
              "failureCode": null
            },
            {
              "queryId": "Q45",
              "gpuMs": 407.287,
              "peakGpuMemoryBytes": 9519558508,
              "failureCode": null
            },
            {
              "queryId": "Q46",
              "gpuMs": 2927.472,
              "peakGpuMemoryBytes": 8134539559,
              "failureCode": null
            },
            {
              "queryId": "Q47",
              "gpuMs": 3035.348,
              "peakGpuMemoryBytes": 11251259836,
              "failureCode": null
            },
            {
              "queryId": "Q48",
              "gpuMs": 1758.226,
              "peakGpuMemoryBytes": 9141360361,
              "failureCode": null
            },
            {
              "queryId": "Q49",
              "gpuMs": 2523.34,
              "peakGpuMemoryBytes": 8547333079,
              "failureCode": null
            },
            {
              "queryId": "Q50",
              "gpuMs": 1360.715,
              "peakGpuMemoryBytes": 15567802212,
              "failureCode": null
            },
            {
              "queryId": "Q51",
              "gpuMs": 2586.727,
              "peakGpuMemoryBytes": 12586207959,
              "failureCode": null
            },
            {
              "queryId": "Q52",
              "gpuMs": 919.773,
              "peakGpuMemoryBytes": 11227003835,
              "failureCode": null
            },
            {
              "queryId": "Q53",
              "gpuMs": 1121.83,
              "peakGpuMemoryBytes": 9978117519,
              "failureCode": null
            },
            {
              "queryId": "Q54",
              "gpuMs": 1113.66,
              "peakGpuMemoryBytes": 13773742789,
              "failureCode": null
            },
            {
              "queryId": "Q55",
              "gpuMs": 938.909,
              "peakGpuMemoryBytes": 10807699799,
              "failureCode": null
            },
            {
              "queryId": "Q56",
              "gpuMs": 1480.162,
              "peakGpuMemoryBytes": 10333139773,
              "failureCode": null
            },
            {
              "queryId": "Q57",
              "gpuMs": 831.444,
              "peakGpuMemoryBytes": 9544296133,
              "failureCode": null
            },
            {
              "queryId": "Q58",
              "gpuMs": 1228.771,
              "peakGpuMemoryBytes": 10102223130,
              "failureCode": null
            },
            {
              "queryId": "Q59",
              "gpuMs": 2415.798,
              "peakGpuMemoryBytes": 11215407832,
              "failureCode": null
            },
            {
              "queryId": "Q60",
              "gpuMs": 1482.888,
              "peakGpuMemoryBytes": 10560848762,
              "failureCode": null
            },
            {
              "queryId": "Q61",
              "gpuMs": 2690.419,
              "peakGpuMemoryBytes": 10972131858,
              "failureCode": null
            },
            {
              "queryId": "Q62",
              "gpuMs": 633.657,
              "peakGpuMemoryBytes": 13960600323,
              "failureCode": null
            },
            {
              "queryId": "Q63",
              "gpuMs": 1138.996,
              "peakGpuMemoryBytes": 9796040128,
              "failureCode": null
            },
            {
              "queryId": "Q64",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q65",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q66",
              "gpuMs": 1278.432,
              "peakGpuMemoryBytes": 8100452971,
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
              "gpuMs": 5150.882,
              "peakGpuMemoryBytes": 7576122399,
              "failureCode": null
            },
            {
              "queryId": "Q69",
              "gpuMs": 708.279,
              "peakGpuMemoryBytes": 15199722937,
              "failureCode": null
            },
            {
              "queryId": "Q70",
              "gpuMs": 1888.704,
              "peakGpuMemoryBytes": 8982841269,
              "failureCode": null
            },
            {
              "queryId": "Q71",
              "gpuMs": 1528.975,
              "peakGpuMemoryBytes": 10100238443,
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
              "gpuMs": 5614.623,
              "peakGpuMemoryBytes": 11834454101,
              "failureCode": null
            },
            {
              "queryId": "Q74",
              "gpuMs": 5598.18,
              "peakGpuMemoryBytes": 11951867890,
              "failureCode": null
            },
            {
              "queryId": "Q75",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q76",
              "gpuMs": 1896.864,
              "peakGpuMemoryBytes": 7424650874,
              "failureCode": null
            },
            {
              "queryId": "Q77",
              "gpuMs": 1789.006,
              "peakGpuMemoryBytes": 8196391927,
              "failureCode": null
            },
            {
              "queryId": "Q78",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q79",
              "gpuMs": 29625.896,
              "peakGpuMemoryBytes": 8720829923,
              "failureCode": null
            },
            {
              "queryId": "Q80",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q81",
              "gpuMs": 303.368,
              "peakGpuMemoryBytes": 3267003914,
              "failureCode": null
            },
            {
              "queryId": "Q82",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q83",
              "gpuMs": 279.545,
              "peakGpuMemoryBytes": 8921060021,
              "failureCode": null
            },
            {
              "queryId": "Q84",
              "gpuMs": 187.645,
              "peakGpuMemoryBytes": 6245770816,
              "failureCode": null
            },
            {
              "queryId": "Q85",
              "gpuMs": 718.846,
              "peakGpuMemoryBytes": 12311478316,
              "failureCode": null
            },
            {
              "queryId": "Q86",
              "gpuMs": 309.699,
              "peakGpuMemoryBytes": 10734748657,
              "failureCode": null
            },
            {
              "queryId": "Q87",
              "gpuMs": 2151.068,
              "peakGpuMemoryBytes": 16610345173,
              "failureCode": null
            },
            {
              "queryId": "Q88",
              "gpuMs": 3796.141,
              "peakGpuMemoryBytes": 12970187490,
              "failureCode": null
            },
            {
              "queryId": "Q89",
              "gpuMs": 1252.955,
              "peakGpuMemoryBytes": 10394981565,
              "failureCode": null
            },
            {
              "queryId": "Q90",
              "gpuMs": 618.347,
              "peakGpuMemoryBytes": 13944300772,
              "failureCode": null
            },
            {
              "queryId": "Q91",
              "gpuMs": 95.044,
              "peakGpuMemoryBytes": 1062381010,
              "failureCode": null
            },
            {
              "queryId": "Q92",
              "gpuMs": 535.367,
              "peakGpuMemoryBytes": 10214367904,
              "failureCode": null
            },
            {
              "queryId": "Q93",
              "gpuMs": 1687.7,
              "peakGpuMemoryBytes": 13498136738,
              "failureCode": null
            },
            {
              "queryId": "Q94",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q95",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q96",
              "gpuMs": 3693.362,
              "peakGpuMemoryBytes": 12706658585,
              "failureCode": null
            },
            {
              "queryId": "Q97",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q98",
              "gpuMs": 938.9,
              "peakGpuMemoryBytes": 10101475508,
              "failureCode": null
            },
            {
              "queryId": "Q99",
              "gpuMs": 1059.652,
              "peakGpuMemoryBytes": 16667914253,
              "failureCode": null
            }
          ]
        }
      ]
    }
  ]
} as const satisfies { datasets: readonly { rows: readonly TpcdsBenchmarkRow[]; memoryLimits: readonly TpchMemoryLimit[]; [key: string]: unknown }[]; [key: string]: unknown };
