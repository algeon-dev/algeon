// Generated from limits-109704777/tpch/*/q*.tsv, tpch-memory/*/*/q*.tsv, layout.json and page-cache.json.
// Do not hand-edit benchmark values; regenerate from the run directory.

export type TpchBenchmarkRow = {
  queryId: string;
  cpuMs: number;
  gpuMs: number;
  speedup: number;
  cpuPlanningMs: number;
  gpuPlanningMs: number;
  cpuExecutionMs: number;
  gpuExecutionMs: number;
  planningOutcome: string;
  runtimeOutcome: string;
  parityStatus: string;
  rowGroupsSelected: number;
  parquetFiles: number;
  peakGpuMemoryBytes: number;
  sourcePredicatePushdownStatus: string;
  partitionedJoinCount: number;
  joinPartitioningStatus: string;
  aggregateMergeStatus: string;
  parquetReadTimeMs: number | null;
  sourceReadTimeMs: number | null;
  operatorTimeMs: number | null;
  materializationTimeMs: number | null;
};

/** The GPU path under one per-attempt memory limit. */
export type TpchMemoryLimit = {
  limitBytes: number;
  completedCount: number;
  /** Null when a query exceeded the limit. */
  gpuTotalMs: number | null;
  maxPeakGpuMemoryBytes: number;
  rows: readonly {
    queryId: string;
    gpuMs: number | null;
    peakGpuMemoryBytes: number | null;
    failureCode: string | null;
  }[];
};

export const tpchBenchmark = {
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
    "dataFusionVersion": "56.0.0",
    "cpuTargetPartitions": 32,
    "cpuBatchSize": 32768,
    "nativeProfile": "sf100_gpu_throughput",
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
    "sourceRevision": "1097047772151a4dad41fbccc2d22c7545ee8802",
    "cudfRevision": "7296622515aa0800bd5f8232364ca9915e8d2746",
    "treeHash": "2ce0c5d4095bf4eaf39f56ee41bb91cbe1d085fb",
    "measuredAtUtcDate": "2026-12-27",
    "worktreeChanges": false,
    "binarySha256": {
      "native_tpch_benchmark": "49965044ca3714ef07a371ba37475c434ed8f0ed6f834543bf81ce65e4dbbca5",
      "tpcds_gpu_cpu_bench": "9ccbf6b920e1dfa379b6059cab3051d2caf32046b254ecfc583629637684698f",
      "native_tpcds_parity_report": "3ee4ab636a76b2b21f9544582b1a366a933ac616d20dce90dc09836ed9a751a7",
      "algeon_server": "b6da6bd7c1fa2b2ef4ae5619b5dcefdfc13e84ea5ff237cce87fe7cf370a4fff",
      "algeon_tools": "f3c98c7b850aa9d970df25c5edf94c2335745a69ef3640c8636e3cae1ee84faa"
    },
    "nativeLibSha256": {
      "libcudf_rust.so": "89f0d679ba46b91b2a3a3193e7939982b5544ba9546ae6df44b17d41ed53789d",
      "libcudf.so": "d8a0f84f84b0058fea4ca95813f63271367f9b7ac6ae77ba80de414d00d7f9dc"
    }
  },
  "config": {
    "queryIds": [
      "q01",
      "q02",
      "q03",
      "q04",
      "q05",
      "q06",
      "q07",
      "q08",
      "q09",
      "q10",
      "q11",
      "q12",
      "q13",
      "q14",
      "q15",
      "q16",
      "q17",
      "q18",
      "q19",
      "q20",
      "q21",
      "q22"
    ],
    "warmups": 1,
    "iterations": 5,
    "wallTimeFields": "per_measured_iteration_median",
    "wallTimeBoundary": "sql_planning_and_collect",
    "parquetPushdownFilters": "session_default",
    "relationalExecution": "native_no_datafusion_cpu",
    "nativeMemoryPolicy": "bounded",
    "nativeProfileName": "custom",
    "nativeProfileSource": "custom_overrides",
    "nativeDeviceBudgetPolicy": "explicit",
    "nativeDeviceBudgetBytes": 68719476736,
    "nativeMaxSourceChunkBytes": null,
    "nativeMaxRowGroupsPerChunk": 1024,
    "nativeMaxRetryAttempts": 4,
    "nativeMinRetryChunkRowGroups": 1,
    "nativeSourceChunkPlanningMode": "parquet_throughput",
    "nativeMaxSourceReadsInFlight": 2,
    "nativeRuntimePolicy": "shared_per_benchmark_run",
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
      "generationCommand": "python3 fixture/tpc-h/generate.py --scale 100 --variant raw --row-group-bytes 134217728 --out /mnt/algeon-nvme/algeon/fixture/tpch/sf100-tpchgen/parquet",
      "layout": {
        "generation": {
          "layout": "single_file_per_table_unsorted",
          "scale_factor": 100,
          "writer": "tpchgen-rs",
          "parquet_rs_version": "59.3.0",
          "row_group_bytes": 134217728,
          "compression": "SNAPPY",
          "parquet_sorting_columns_metadata": false,
          "tables": [
            {
              "name": "customer",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "lineitem",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "nation",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "orders",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "part",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "partsupp",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "region",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "supplier",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            }
          ]
        },
        "partitioning": {
          "kind": "single_file_per_table",
          "fileCount": 8,
          "hiveKeys": []
        },
        "tables": {
          "customer": {
            "file": "customer.parquet",
            "bytes": 1254371126,
            "rows": 15000000,
            "columns": 8,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 19,
            "rowGroupRows": {
              "min": 789473,
              "median": 789473,
              "max": 789486
            },
            "rowGroupUncompressedBytes": {
              "min": 129821928,
              "median": 129870097,
              "max": 129903963
            },
            "dataPages": 6308,
            "rowsPerPage": {
              "median": 20096,
              "max": 21019
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 152,
            "columnChunks": 152,
            "nonOverlappingColumns": [
              "c_custkey",
              "c_name"
            ]
          },
          "lineitem": {
            "file": "lineitem.parquet",
            "bytes": 22968581736,
            "rows": 600037902,
            "columns": 16,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 287,
            "rowGroupRows": {
              "min": 2086499,
              "median": 2090712,
              "max": 2094374
            },
            "rowGroupUncompressedBytes": {
              "min": 145206494,
              "median": 145480138,
              "max": 145718134
            },
            "dataPages": 469198,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 4592,
            "columnChunks": 4592,
            "nonOverlappingColumns": [
              "l_orderkey"
            ]
          },
          "nation": {
            "file": "nation.parquet",
            "bytes": 3074,
            "rows": 25,
            "columns": 4,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 25,
              "median": 25,
              "max": 25
            },
            "rowGroupUncompressedBytes": {
              "min": 2684,
              "median": 2684,
              "max": 2684
            },
            "dataPages": 4,
            "rowsPerPage": {
              "median": 25,
              "max": 25
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 4,
            "columnChunks": 4,
            "nonOverlappingColumns": []
          },
          "orders": {
            "file": "orders.parquet",
            "bytes": 6566649828,
            "rows": 150000000,
            "columns": 9,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 84,
            "rowGroupRows": {
              "min": 1785714,
              "median": 1785714,
              "max": 1785738
            },
            "rowGroupUncompressedBytes": {
              "min": 174822493,
              "median": 174892953,
              "max": 174940869
            },
            "dataPages": 66082,
            "rowsPerPage": {
              "median": 20928,
              "max": 21021
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 756,
            "columnChunks": 756,
            "nonOverlappingColumns": [
              "o_orderkey"
            ]
          },
          "part": {
            "file": "part.parquet",
            "bytes": 631100932,
            "rows": 20000000,
            "columns": 9,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 11,
            "rowGroupRows": {
              "min": 1818181,
              "median": 1818181,
              "max": 1818190
            },
            "rowGroupUncompressedBytes": {
              "min": 123436462,
              "median": 123448648,
              "max": 123466002
            },
            "dataPages": 8833,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 99,
            "columnChunks": 99,
            "nonOverlappingColumns": [
              "p_partkey"
            ]
          },
          "partsupp": {
            "file": "partsupp.parquet",
            "bytes": 4289296073,
            "rows": 80000000,
            "columns": 5,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 85,
            "rowGroupRows": {
              "min": 941176,
              "median": 941176,
              "max": 941216
            },
            "rowGroupUncompressedBytes": {
              "min": 137635963,
              "median": 137731185,
              "max": 137836976
            },
            "dataPages": 24735,
            "rowsPerPage": {
              "median": 20096,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 425,
            "columnChunks": 425,
            "nonOverlappingColumns": [
              "ps_partkey"
            ]
          },
          "region": {
            "file": "region.parquet",
            "bytes": 1559,
            "rows": 5,
            "columns": 3,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 5,
              "median": 5,
              "max": 5
            },
            "rowGroupUncompressedBytes": {
              "min": 554,
              "median": 554,
              "max": 554
            },
            "dataPages": 3,
            "rowsPerPage": {
              "median": 5,
              "max": 5
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 3,
            "columnChunks": 3,
            "nonOverlappingColumns": []
          },
          "supplier": {
            "file": "supplier.parquet",
            "bytes": 80805054,
            "rows": 1000000,
            "columns": 7,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 2,
            "rowGroupRows": {
              "min": 500000,
              "median": 500000,
              "max": 500000
            },
            "rowGroupUncompressedBytes": {
              "min": 77344973,
              "median": 77344973,
              "max": 77360125
            },
            "dataPages": 364,
            "rowsPerPage": {
              "median": 20096,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 14,
            "columnChunks": 14,
            "nonOverlappingColumns": [
              "s_suppkey",
              "s_name"
            ]
          }
        }
      },
      "pageCache": {
        "totalBytes": 35790809382,
        "residentFractionBefore": 1.0,
        "residentFractionAfter": 1.0
      },
      "summary": {
        "queryCount": 22,
        "cpuTotalMs": 45724.258,
        "gpuTotalMs": 9870.187,
        "speedup": 4.633,
        "cpuPlanningTotalMs": 96.764,
        "gpuPlanningTotalMs": 248.322,
        "cpuPlanningShare": 0.00212,
        "gpuPlanningShare": 0.02516,
        "nativeQueryCount": 22,
        "parityMatchedCount": 22,
        "allPlanningAccepted": true,
        "allRuntimeSucceeded": true,
        "allParityMatched": true,
        "maxPeakGpuMemoryBytes": 44731384059,
        "parquetFilesSummedAcrossQueries": 400,
        "rowGroupsSelectedSummedAcrossQueries": 37345,
        "fastestSpeedupQuery": "Q21",
        "slowestSpeedupQuery": "Q12"
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 2308.709,
          "gpuMs": 641.551,
          "speedup": 3.599,
          "cpuPlanningMs": 3.612,
          "gpuPlanningMs": 9.466,
          "cpuExecutionMs": 2305.098,
          "gpuExecutionMs": 632.199,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1435,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 24775284849,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 621.168,
          "sourceReadTimeMs": 628.563,
          "operatorTimeMs": 503.759,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q02",
          "cpuMs": 741.124,
          "gpuMs": 143.143,
          "speedup": 5.177,
          "cpuPlanningMs": 6.48,
          "gpuPlanningMs": 9.932,
          "cpuExecutionMs": 735.004,
          "gpuExecutionMs": 132.956,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 515,
          "parquetFiles": 35,
          "peakGpuMemoryBytes": 4067219087,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 121.388,
          "sourceReadTimeMs": 121.491,
          "operatorTimeMs": 104.107,
          "materializationTimeMs": 0.141
        },
        {
          "queryId": "Q03",
          "cpuMs": 1427.668,
          "gpuMs": 483.356,
          "speedup": 2.954,
          "cpuPlanningMs": 4.02,
          "gpuPlanningMs": 13.484,
          "cpuExecutionMs": 1423.525,
          "gpuExecutionMs": 469.872,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1950,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 30492619703,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 568.71,
          "sourceReadTimeMs": 576.106,
          "operatorTimeMs": 80.262,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q04",
          "cpuMs": 719.402,
          "gpuMs": 272.423,
          "speedup": 2.641,
          "cpuPlanningMs": 3.357,
          "gpuPlanningMs": 9.716,
          "cpuExecutionMs": 716.21,
          "gpuExecutionMs": 262.707,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1855,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 18884939996,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 234.632,
          "sourceReadTimeMs": 234.642,
          "operatorTimeMs": 38.52,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q05",
          "cpuMs": 2214.99,
          "gpuMs": 625.978,
          "speedup": 3.538,
          "cpuPlanningMs": 4.783,
          "gpuPlanningMs": 13.858,
          "cpuExecutionMs": 2210.19,
          "gpuExecutionMs": 611.774,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1970,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 44731384059,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 719.159,
          "sourceReadTimeMs": 720.825,
          "operatorTimeMs": 117.756,
          "materializationTimeMs": 0.025
        },
        {
          "queryId": "Q06",
          "cpuMs": 557.267,
          "gpuMs": 293.372,
          "speedup": 1.9,
          "cpuPlanningMs": 2.484,
          "gpuPlanningMs": 7.894,
          "cpuExecutionMs": 554.99,
          "gpuExecutionMs": 285.713,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1435,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 12764529679,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 443.489,
          "sourceReadTimeMs": 448.002,
          "operatorTimeMs": 101.584,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q07",
          "cpuMs": 4081.766,
          "gpuMs": 579.353,
          "speedup": 7.045,
          "cpuPlanningMs": 5.526,
          "gpuPlanningMs": 16.73,
          "cpuExecutionMs": 4076.677,
          "gpuExecutionMs": 562.934,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1970,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 35627863781,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 661.433,
          "sourceReadTimeMs": 668.274,
          "operatorTimeMs": 118.26,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q08",
          "cpuMs": 2345.104,
          "gpuMs": 605.429,
          "speedup": 3.873,
          "cpuPlanningMs": 6.202,
          "gpuPlanningMs": 16.891,
          "cpuExecutionMs": 2339.092,
          "gpuExecutionMs": 589.599,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2030,
          "parquetFiles": 40,
          "peakGpuMemoryBytes": 35916626981,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 799.028,
          "sourceReadTimeMs": 799.318,
          "operatorTimeMs": 65.277,
          "materializationTimeMs": 0.025
        },
        {
          "queryId": "Q09",
          "cpuMs": 4584.266,
          "gpuMs": 840.051,
          "speedup": 5.457,
          "cpuPlanningMs": 5.391,
          "gpuPlanningMs": 13.161,
          "cpuExecutionMs": 4578.875,
          "gpuExecutionMs": 826.117,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2350,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 42402109735,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 862.328,
          "sourceReadTimeMs": 864.059,
          "operatorTimeMs": 286.255,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q10",
          "cpuMs": 1714.233,
          "gpuMs": 609.182,
          "speedup": 2.814,
          "cpuPlanningMs": 4.807,
          "gpuPlanningMs": 14.978,
          "cpuExecutionMs": 1709.404,
          "gpuExecutionMs": 594.296,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1955,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 28892437372,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 573.874,
          "sourceReadTimeMs": 583.014,
          "operatorTimeMs": 142.394,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q11",
          "cpuMs": 478.823,
          "gpuMs": 94.84,
          "speedup": 5.049,
          "cpuPlanningMs": 4.601,
          "gpuPlanningMs": 7.596,
          "cpuExecutionMs": 474.222,
          "gpuExecutionMs": 87.373,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 440,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 6720312716,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 58.125,
          "sourceReadTimeMs": 58.184,
          "operatorTimeMs": 7.934,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q12",
          "cpuMs": 705.332,
          "gpuMs": 411.849,
          "speedup": 1.713,
          "cpuPlanningMs": 3.639,
          "gpuPlanningMs": 11.766,
          "cpuExecutionMs": 701.692,
          "gpuExecutionMs": 400.084,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1855,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 26665375655,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 492.129,
          "sourceReadTimeMs": 492.148,
          "operatorTimeMs": 54.693,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q13",
          "cpuMs": 1769.027,
          "gpuMs": 305.198,
          "speedup": 5.796,
          "cpuPlanningMs": 3.042,
          "gpuPlanningMs": 5.249,
          "cpuExecutionMs": 1766.512,
          "gpuExecutionMs": 300.137,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 515,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 23322808630,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 344.745,
          "sourceReadTimeMs": 344.754,
          "operatorTimeMs": 117.122,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q14",
          "cpuMs": 794.157,
          "gpuMs": 380.464,
          "speedup": 2.087,
          "cpuPlanningMs": 3.621,
          "gpuPlanningMs": 10.945,
          "cpuExecutionMs": 790.457,
          "gpuExecutionMs": 369.724,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1490,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 31361728791,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 536.144,
          "sourceReadTimeMs": 540.175,
          "operatorTimeMs": 78.494,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q15",
          "cpuMs": 1585.926,
          "gpuMs": 359.928,
          "speedup": 4.406,
          "cpuPlanningMs": 5.307,
          "gpuPlanningMs": 11.207,
          "cpuExecutionMs": 1580.732,
          "gpuExecutionMs": 348.777,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1445,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 12317434817,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 556.663,
          "sourceReadTimeMs": 557.502,
          "operatorTimeMs": 61.753,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q16",
          "cpuMs": 446.15,
          "gpuMs": 124.159,
          "speedup": 3.593,
          "cpuPlanningMs": 3.763,
          "gpuPlanningMs": 5.638,
          "cpuExecutionMs": 442.714,
          "gpuExecutionMs": 118.521,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 490,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 3344714821,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 77.792,
          "sourceReadTimeMs": 77.802,
          "operatorTimeMs": 31.631,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q17",
          "cpuMs": 4018.708,
          "gpuMs": 753.275,
          "speedup": 5.335,
          "cpuPlanningMs": 3.843,
          "gpuPlanningMs": 10.539,
          "cpuExecutionMs": 4014.865,
          "gpuExecutionMs": 742.501,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2925,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 29970080491,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 722.714,
          "sourceReadTimeMs": 738.314,
          "operatorTimeMs": 267.297,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q18",
          "cpuMs": 5020.764,
          "gpuMs": 583.214,
          "speedup": 8.609,
          "cpuPlanningMs": 4.051,
          "gpuPlanningMs": 11.887,
          "cpuExecutionMs": 5016.957,
          "gpuExecutionMs": 571.229,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3385,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 23537136715,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 531.982,
          "sourceReadTimeMs": 535.148,
          "operatorTimeMs": 110.528,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q19",
          "cpuMs": 1282.301,
          "gpuMs": 460.246,
          "speedup": 2.786,
          "cpuPlanningMs": 3.867,
          "gpuPlanningMs": 10.501,
          "cpuExecutionMs": 1278.434,
          "gpuExecutionMs": 449.746,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1490,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 22978379883,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 637.482,
          "sourceReadTimeMs": 649.273,
          "operatorTimeMs": 99.133,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q20",
          "cpuMs": 1746.597,
          "gpuMs": 517.367,
          "speedup": 3.376,
          "cpuPlanningMs": 4.783,
          "gpuPlanningMs": 11.839,
          "cpuExecutionMs": 1741.814,
          "gpuExecutionMs": 505.763,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1930,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 16183292290,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 625.521,
          "sourceReadTimeMs": 625.851,
          "operatorTimeMs": 134.865,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q21",
          "cpuMs": 6841.082,
          "gpuMs": 657.702,
          "speedup": 10.401,
          "cpuPlanningMs": 5.211,
          "gpuPlanningMs": 17.971,
          "cpuExecutionMs": 6836.439,
          "gpuExecutionMs": 638.97,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3305,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 29278575906,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 646.49,
          "sourceReadTimeMs": 646.517,
          "operatorTimeMs": 123.9,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q22",
          "cpuMs": 340.862,
          "gpuMs": 128.107,
          "speedup": 2.661,
          "cpuPlanningMs": 4.374,
          "gpuPlanningMs": 7.074,
          "cpuExecutionMs": 336.23,
          "gpuExecutionMs": 121.195,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 610,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 3852976923,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 99.575,
          "sourceReadTimeMs": 99.664,
          "operatorTimeMs": 18.203,
          "materializationTimeMs": 0.0
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 22,
          "gpuTotalMs": 9870.187,
          "maxPeakGpuMemoryBytes": 44731384059,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 641.551,
              "peakGpuMemoryBytes": 24775284849,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 143.143,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 483.356,
              "peakGpuMemoryBytes": 30492619703,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 272.423,
              "peakGpuMemoryBytes": 18884939996,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 625.978,
              "peakGpuMemoryBytes": 44731384059,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 293.372,
              "peakGpuMemoryBytes": 12764529679,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 579.353,
              "peakGpuMemoryBytes": 35627863781,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 605.429,
              "peakGpuMemoryBytes": 35916626981,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 840.051,
              "peakGpuMemoryBytes": 42402109735,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 609.182,
              "peakGpuMemoryBytes": 28892437372,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 94.84,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 411.849,
              "peakGpuMemoryBytes": 26665375655,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 305.198,
              "peakGpuMemoryBytes": 23322808630,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 380.464,
              "peakGpuMemoryBytes": 31361728791,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 359.928,
              "peakGpuMemoryBytes": 12317434817,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 124.159,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 753.275,
              "peakGpuMemoryBytes": 29970080491,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 583.214,
              "peakGpuMemoryBytes": 23537136715,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 460.246,
              "peakGpuMemoryBytes": 22978379883,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 517.367,
              "peakGpuMemoryBytes": 16183292290,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 657.702,
              "peakGpuMemoryBytes": 29278575906,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 128.107,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 22,
          "gpuTotalMs": 9858.506,
          "maxPeakGpuMemoryBytes": 37554788867,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 659.346,
              "peakGpuMemoryBytes": 16251313145,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 144.014,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 473.612,
              "peakGpuMemoryBytes": 24946710887,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 289.743,
              "peakGpuMemoryBytes": 17905155505,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 600.541,
              "peakGpuMemoryBytes": 33641617843,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 299.073,
              "peakGpuMemoryBytes": 9503082823,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 569.102,
              "peakGpuMemoryBytes": 27412228069,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 597.143,
              "peakGpuMemoryBytes": 33350640544,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 827.246,
              "peakGpuMemoryBytes": 37554788867,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 596.485,
              "peakGpuMemoryBytes": 21873395814,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 93.571,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 408.884,
              "peakGpuMemoryBytes": 28050120088,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 314.691,
              "peakGpuMemoryBytes": 17245884333,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 385.752,
              "peakGpuMemoryBytes": 23684050488,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 366.628,
              "peakGpuMemoryBytes": 9448552884,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 124.144,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 793.79,
              "peakGpuMemoryBytes": 25169020099,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 572.067,
              "peakGpuMemoryBytes": 22929519427,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 455.022,
              "peakGpuMemoryBytes": 17286017860,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 526.227,
              "peakGpuMemoryBytes": 12746020986,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 633.729,
              "peakGpuMemoryBytes": 29278575906,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.696,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 22,
          "gpuTotalMs": 10136.774,
          "maxPeakGpuMemoryBytes": 25439357301,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 718.531,
              "peakGpuMemoryBytes": 9766155204,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 143.894,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 458.504,
              "peakGpuMemoryBytes": 16708878761,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 273.56,
              "peakGpuMemoryBytes": 15218887106,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 573.158,
              "peakGpuMemoryBytes": 24901828855,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 345.313,
              "peakGpuMemoryBytes": 5381834607,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 576.53,
              "peakGpuMemoryBytes": 22502655676,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 578.82,
              "peakGpuMemoryBytes": 17928751667,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 780.015,
              "peakGpuMemoryBytes": 23209345593,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 601.245,
              "peakGpuMemoryBytes": 15731802927,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 94.127,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 414.641,
              "peakGpuMemoryBytes": 17206145242,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 302.648,
              "peakGpuMemoryBytes": 12014624057,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 389.261,
              "peakGpuMemoryBytes": 16006784623,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 387.028,
              "peakGpuMemoryBytes": 6411419999,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 123.675,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 794.627,
              "peakGpuMemoryBytes": 20801920256,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 564.378,
              "peakGpuMemoryBytes": 18885276670,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 465.066,
              "peakGpuMemoryBytes": 11849456902,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 543.091,
              "peakGpuMemoryBytes": 9135040284,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 879.248,
              "peakGpuMemoryBytes": 25439357301,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 129.414,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 22,
          "gpuTotalMs": 10677.032,
          "maxPeakGpuMemoryBytes": 25511171299,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 836.309,
              "peakGpuMemoryBytes": 10142012603,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 144.398,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 459.235,
              "peakGpuMemoryBytes": 12456200295,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 271.275,
              "peakGpuMemoryBytes": 16825714611,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 574.004,
              "peakGpuMemoryBytes": 19195776094,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 385.507,
              "peakGpuMemoryBytes": 7025177988,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 564.352,
              "peakGpuMemoryBytes": 18165848187,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 596.344,
              "peakGpuMemoryBytes": 16806292737,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 867.078,
              "peakGpuMemoryBytes": 25511171299,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 607.066,
              "peakGpuMemoryBytes": 11345585557,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 94.482,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 410.466,
              "peakGpuMemoryBytes": 13793228687,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 337.824,
              "peakGpuMemoryBytes": 9342621756,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 397.152,
              "peakGpuMemoryBytes": 11593940652,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 474.318,
              "peakGpuMemoryBytes": 5363141545,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 126.077,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 834.548,
              "peakGpuMemoryBytes": 18634658970,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 609.224,
              "peakGpuMemoryBytes": 13649794547,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 485.268,
              "peakGpuMemoryBytes": 9023324134,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 590.873,
              "peakGpuMemoryBytes": 8604925594,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 884.205,
              "peakGpuMemoryBytes": 18890093600,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.027,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 22,
          "gpuTotalMs": 11403.616,
          "maxPeakGpuMemoryBytes": 16927615026,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 954.584,
              "peakGpuMemoryBytes": 5258308367,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 143.79,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 472.413,
              "peakGpuMemoryBytes": 8841763903,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 298.61,
              "peakGpuMemoryBytes": 11244980186,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 589.7,
              "peakGpuMemoryBytes": 12921039568,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 454.816,
              "peakGpuMemoryBytes": 2885418888,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 588.552,
              "peakGpuMemoryBytes": 13433107537,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 618.303,
              "peakGpuMemoryBytes": 10098039065,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 921.14,
              "peakGpuMemoryBytes": 16927615026,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 691.886,
              "peakGpuMemoryBytes": 9821983424,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 93.041,
              "peakGpuMemoryBytes": 6720468976,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 484.147,
              "peakGpuMemoryBytes": 11437803267,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 341.98,
              "peakGpuMemoryBytes": 6660908121,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 399.91,
              "peakGpuMemoryBytes": 8341331714,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 502.02,
              "peakGpuMemoryBytes": 3803884948,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 140.566,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 897.875,
              "peakGpuMemoryBytes": 12228166488,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 598.091,
              "peakGpuMemoryBytes": 10238431268,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 548.313,
              "peakGpuMemoryBytes": 6110738978,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 632.589,
              "peakGpuMemoryBytes": 6798172790,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 901.103,
              "peakGpuMemoryBytes": 16603606629,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 130.187,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 12884901888,
          "completedCount": 22,
          "gpuTotalMs": 12426.105,
          "maxPeakGpuMemoryBytes": 12843285448,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 1024.873,
              "peakGpuMemoryBytes": 6385999464,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 144.175,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 497.299,
              "peakGpuMemoryBytes": 6288536219,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 299.065,
              "peakGpuMemoryBytes": 8520156252,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 608.371,
              "peakGpuMemoryBytes": 9389755842,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 513.187,
              "peakGpuMemoryBytes": 2007728304,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 627.533,
              "peakGpuMemoryBytes": 10784729708,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 614.584,
              "peakGpuMemoryBytes": 7754394427,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 1189.118,
              "peakGpuMemoryBytes": 12843285448,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 806.321,
              "peakGpuMemoryBytes": 8785809168,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 108.696,
              "peakGpuMemoryBytes": 6009026644,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 533.865,
              "peakGpuMemoryBytes": 9802963647,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 376.21,
              "peakGpuMemoryBytes": 5003844177,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 410.719,
              "peakGpuMemoryBytes": 6480955655,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 553.252,
              "peakGpuMemoryBytes": 2947249003,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 148.181,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 1028.932,
              "peakGpuMemoryBytes": 11240881456,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 662.894,
              "peakGpuMemoryBytes": 8745799492,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 577.613,
              "peakGpuMemoryBytes": 4233922422,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 678.939,
              "peakGpuMemoryBytes": 5894613906,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 894.785,
              "peakGpuMemoryBytes": 12624606828,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.493,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 8589934592,
          "completedCount": 21,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 8562123531,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 1287.517,
              "peakGpuMemoryBytes": 4131496369,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 160.347,
              "peakGpuMemoryBytes": 5163207564,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 567.346,
              "peakGpuMemoryBytes": 5617372785,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 310.056,
              "peakGpuMemoryBytes": 5665294530,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 660.52,
              "peakGpuMemoryBytes": 6646808180,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 600.951,
              "peakGpuMemoryBytes": 1505131020,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 719.117,
              "peakGpuMemoryBytes": 7362229534,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 656.321,
              "peakGpuMemoryBytes": 5863333851,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q10",
              "gpuMs": 931.802,
              "peakGpuMemoryBytes": 8250303069,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 113.735,
              "peakGpuMemoryBytes": 6268233716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 905.9,
              "peakGpuMemoryBytes": 8562123531,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 442.844,
              "peakGpuMemoryBytes": 3800018353,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 473.283,
              "peakGpuMemoryBytes": 4139239909,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 631.759,
              "peakGpuMemoryBytes": 2234414937,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 144.888,
              "peakGpuMemoryBytes": 3344871089,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 1134.308,
              "peakGpuMemoryBytes": 7376406080,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 717.302,
              "peakGpuMemoryBytes": 6947772232,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 681.611,
              "peakGpuMemoryBytes": 2800557716,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 765.676,
              "peakGpuMemoryBytes": 4475165883,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 977.329,
              "peakGpuMemoryBytes": 6792692701,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 126.296,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        }
      ]
    },
    {
      "id": "sf500",
      "label": "SF500",
      "scaleFactor": "sf500",
      "generationCommand": "python3 fixture/tpc-h/generate.py --scale 500 --variant raw --row-group-bytes 134217728 --out /mnt/algeon-nvme/algeon/fixture/tpch/sf500-tpchgen/parquet",
      "layout": {
        "generation": {
          "layout": "single_file_per_table_unsorted",
          "scale_factor": 500,
          "writer": "tpchgen-rs",
          "parquet_rs_version": "59.3.0",
          "row_group_bytes": 134217728,
          "compression": "SNAPPY",
          "parquet_sorting_columns_metadata": false,
          "tables": [
            {
              "name": "customer",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "lineitem",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "nation",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "orders",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "part",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "partsupp",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "region",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            },
            {
              "name": "supplier",
              "sort_keys": [],
              "field_renames": [],
              "field_casts": []
            }
          ]
        },
        "partitioning": {
          "kind": "single_file_per_table",
          "fileCount": 8,
          "hiveKeys": []
        },
        "tables": {
          "customer": {
            "file": "customer.parquet",
            "bytes": 6271095417,
            "rows": 75000000,
            "columns": 8,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 94,
            "rowGroupRows": {
              "min": 797872,
              "median": 797872,
              "max": 797904
            },
            "rowGroupUncompressedBytes": {
              "min": 131185843,
              "median": 131251640,
              "max": 131295407
            },
            "dataPages": 31396,
            "rowsPerPage": {
              "median": 20096,
              "max": 21019
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 752,
            "columnChunks": 752,
            "nonOverlappingColumns": [
              "c_custkey",
              "c_name"
            ]
          },
          "lineitem": {
            "file": "lineitem.parquet",
            "bytes": 116421506294,
            "rows": 3000028242,
            "columns": 16,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 1431,
            "rowGroupRows": {
              "min": 2091555,
              "median": 2096477,
              "max": 2101736
            },
            "rowGroupUncompressedBytes": {
              "min": 145612482,
              "median": 145929482,
              "max": 146309758
            },
            "dataPages": 2344668,
            "rowsPerPage": {
              "median": 20928,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 22896,
            "columnChunks": 22896,
            "nonOverlappingColumns": [
              "l_orderkey"
            ]
          },
          "nation": {
            "file": "nation.parquet",
            "bytes": 3074,
            "rows": 25,
            "columns": 4,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 25,
              "median": 25,
              "max": 25
            },
            "rowGroupUncompressedBytes": {
              "min": 2684,
              "median": 2684,
              "max": 2684
            },
            "dataPages": 4,
            "rowsPerPage": {
              "median": 25,
              "max": 25
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 4,
            "columnChunks": 4,
            "nonOverlappingColumns": []
          },
          "orders": {
            "file": "orders.parquet",
            "bytes": 33685154563,
            "rows": 750000000,
            "columns": 9,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 420,
            "rowGroupRows": {
              "min": 1785714,
              "median": 1785714,
              "max": 1785834
            },
            "rowGroupUncompressedBytes": {
              "min": 175201879,
              "median": 175266285,
              "max": 175343242
            },
            "dataPages": 330390,
            "rowsPerPage": {
              "median": 20928,
              "max": 21023
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 3780,
            "columnChunks": 3780,
            "nonOverlappingColumns": [
              "o_orderkey"
            ]
          },
          "part": {
            "file": "part.parquet",
            "bytes": 3154637017,
            "rows": 100000000,
            "columns": 9,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 53,
            "rowGroupRows": {
              "min": 1886792,
              "median": 1886792,
              "max": 1886816
            },
            "rowGroupUncompressedBytes": {
              "min": 128053014,
              "median": 128097933,
              "max": 128123378
            },
            "dataPages": 44043,
            "rowsPerPage": {
              "median": 20928,
              "max": 21020
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 477,
            "columnChunks": 477,
            "nonOverlappingColumns": [
              "p_partkey"
            ]
          },
          "partsupp": {
            "file": "partsupp.parquet",
            "bytes": 21441003841,
            "rows": 400000000,
            "columns": 5,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 421,
            "rowGroupRows": {
              "min": 950116,
              "median": 950116,
              "max": 951280
            },
            "rowGroupUncompressedBytes": {
              "min": 138925440,
              "median": 139053174,
              "max": 139231655
            },
            "dataPages": 123774,
            "rowsPerPage": {
              "median": 20096,
              "max": 20928
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 2105,
            "columnChunks": 2105,
            "nonOverlappingColumns": [
              "ps_partkey"
            ]
          },
          "region": {
            "file": "region.parquet",
            "bytes": 1559,
            "rows": 5,
            "columns": 3,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 1,
            "rowGroupRows": {
              "min": 5,
              "median": 5,
              "max": 5
            },
            "rowGroupUncompressedBytes": {
              "min": 554,
              "median": 554,
              "max": 554
            },
            "dataPages": 3,
            "rowsPerPage": {
              "median": 5,
              "max": 5
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 3,
            "columnChunks": 3,
            "nonOverlappingColumns": []
          },
          "supplier": {
            "file": "supplier.parquet",
            "bytes": 401642299,
            "rows": 5000000,
            "columns": 7,
            "createdBy": "parquet-rs version 59.3.0",
            "rowGroups": 7,
            "rowGroupRows": {
              "min": 714285,
              "median": 714285,
              "max": 714290
            },
            "rowGroupUncompressedBytes": {
              "min": 110141151,
              "median": 110167007,
              "max": 110203708
            },
            "dataPages": 1806,
            "rowsPerPage": {
              "median": 20096,
              "max": 20957
            },
            "pageSource": "offset_index",
            "codecs": [
              "SNAPPY"
            ],
            "dictionaryChunks": 49,
            "columnChunks": 49,
            "nonOverlappingColumns": [
              "s_suppkey",
              "s_name"
            ]
          }
        }
      },
      "pageCache": {
        "totalBytes": 181375044064,
        "residentFractionBefore": 0.8273,
        "residentFractionAfter": 0.3288
      },
      "summary": {
        "queryCount": 22,
        "cpuTotalMs": 239781.205,
        "gpuTotalMs": 47422.656,
        "speedup": 5.056,
        "cpuPlanningTotalMs": 116.496,
        "gpuPlanningTotalMs": 696.704,
        "cpuPlanningShare": 0.00049,
        "gpuPlanningShare": 0.01469,
        "nativeQueryCount": 22,
        "parityMatchedCount": 22,
        "allPlanningAccepted": true,
        "allRuntimeSucceeded": true,
        "allParityMatched": true,
        "maxPeakGpuMemoryBytes": 68666858309,
        "parquetFilesSummedAcrossQueries": 405,
        "rowGroupsSelectedSummedAcrossQueries": 192790,
        "fastestSpeedupQuery": "Q18",
        "slowestSpeedupQuery": "Q12"
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 10805.389,
          "gpuMs": 3046.694,
          "speedup": 3.547,
          "cpuPlanningMs": 4.631,
          "gpuPlanningMs": 28.892,
          "cpuExecutionMs": 10801.228,
          "gpuExecutionMs": 3017.502,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7155,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 18439806890,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3245.779,
          "sourceReadTimeMs": 3286.485,
          "operatorTimeMs": 2265.784,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q02",
          "cpuMs": 3106.965,
          "gpuMs": 345.48,
          "speedup": 8.993,
          "cpuPlanningMs": 6.451,
          "gpuPlanningMs": 12.965,
          "cpuExecutionMs": 3100.514,
          "gpuExecutionMs": 331.771,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2455,
          "parquetFiles": 35,
          "peakGpuMemoryBytes": 20311008552,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 256.243,
          "sourceReadTimeMs": 256.362,
          "operatorTimeMs": 248.422,
          "materializationTimeMs": 0.305
        },
        {
          "queryId": "Q03",
          "cpuMs": 7129.169,
          "gpuMs": 2108.729,
          "speedup": 3.381,
          "cpuPlanningMs": 4.917,
          "gpuPlanningMs": 43.906,
          "cpuExecutionMs": 7124.298,
          "gpuExecutionMs": 2064.931,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9725,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 34210009001,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2442.644,
          "sourceReadTimeMs": 2456.66,
          "operatorTimeMs": 708.637,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q04",
          "cpuMs": 3915.6,
          "gpuMs": 1257.191,
          "speedup": 3.115,
          "cpuPlanningMs": 4.314,
          "gpuPlanningMs": 32.552,
          "cpuExecutionMs": 3911.446,
          "gpuExecutionMs": 1225.218,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9255,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 45336780652,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 1740.406,
          "sourceReadTimeMs": 1740.443,
          "operatorTimeMs": 249.342,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q05",
          "cpuMs": 11922.471,
          "gpuMs": 2634.69,
          "speedup": 4.525,
          "cpuPlanningMs": 6.001,
          "gpuPlanningMs": 39.297,
          "cpuExecutionMs": 11915.186,
          "gpuExecutionMs": 2595.607,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9770,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 51113674936,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2618.394,
          "sourceReadTimeMs": 2623.362,
          "operatorTimeMs": 1224.045,
          "materializationTimeMs": 0.031
        },
        {
          "queryId": "Q06",
          "cpuMs": 2615.561,
          "gpuMs": 1372.099,
          "speedup": 1.906,
          "cpuPlanningMs": 3.342,
          "gpuPlanningMs": 26.63,
          "cpuExecutionMs": 2612.428,
          "gpuExecutionMs": 1345.505,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7155,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 10661500039,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2177.521,
          "sourceReadTimeMs": 2196.954,
          "operatorTimeMs": 398.876,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q07",
          "cpuMs": 21589.389,
          "gpuMs": 2435.875,
          "speedup": 8.863,
          "cpuPlanningMs": 6.989,
          "gpuPlanningMs": 49.839,
          "cpuExecutionMs": 21582.681,
          "gpuExecutionMs": 2386.035,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9770,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 57597554571,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 2942.07,
          "sourceReadTimeMs": 2987.212,
          "operatorTimeMs": 671.362,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q08",
          "cpuMs": 11536.234,
          "gpuMs": 2349.057,
          "speedup": 4.911,
          "cpuPlanningMs": 7.547,
          "gpuPlanningMs": 41.645,
          "cpuExecutionMs": 11528.356,
          "gpuExecutionMs": 2304.452,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 10040,
          "parquetFiles": 40,
          "peakGpuMemoryBytes": 36339768301,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 15,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3597.203,
          "sourceReadTimeMs": 3601.483,
          "operatorTimeMs": 275.01,
          "materializationTimeMs": 0.027
        },
        {
          "queryId": "Q09",
          "cpuMs": 22612.879,
          "gpuMs": 5864.187,
          "speedup": 3.856,
          "cpuPlanningMs": 6.412,
          "gpuPlanningMs": 37.143,
          "cpuExecutionMs": 22606.695,
          "gpuExecutionMs": 5827.044,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 11665,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 68666858309,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 15,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 4000.664,
          "sourceReadTimeMs": 4015.733,
          "operatorTimeMs": 1619.559,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q10",
          "cpuMs": 8532.813,
          "gpuMs": 2809.762,
          "speedup": 3.037,
          "cpuPlanningMs": 5.723,
          "gpuPlanningMs": 45.91,
          "cpuExecutionMs": 8526.906,
          "gpuExecutionMs": 2762.328,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9730,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 45232163495,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2447.004,
          "sourceReadTimeMs": 2453.445,
          "operatorTimeMs": 904.325,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q11",
          "cpuMs": 2498.531,
          "gpuMs": 463.559,
          "speedup": 5.39,
          "cpuPlanningMs": 4.974,
          "gpuPlanningMs": 9.983,
          "cpuExecutionMs": 2493.556,
          "gpuExecutionMs": 453.696,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2145,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 32006684100,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 224.05,
          "sourceReadTimeMs": 224.156,
          "operatorTimeMs": 46.717,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q12",
          "cpuMs": 3385.175,
          "gpuMs": 2024.242,
          "speedup": 1.672,
          "cpuPlanningMs": 4.658,
          "gpuPlanningMs": 40.086,
          "cpuExecutionMs": 3380.407,
          "gpuExecutionMs": 1984.431,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9255,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 50654711946,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2116.026,
          "sourceReadTimeMs": 2116.103,
          "operatorTimeMs": 545.802,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q13",
          "cpuMs": 9987.326,
          "gpuMs": 1433.331,
          "speedup": 6.968,
          "cpuPlanningMs": 3.105,
          "gpuPlanningMs": 9.706,
          "cpuExecutionMs": 9984.221,
          "gpuExecutionMs": 1423.624,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2570,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 28620779378,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 1532.68,
          "sourceReadTimeMs": 1532.719,
          "operatorTimeMs": 670.368,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q14",
          "cpuMs": 3862.985,
          "gpuMs": 1766.079,
          "speedup": 2.187,
          "cpuPlanningMs": 4.613,
          "gpuPlanningMs": 37.238,
          "cpuExecutionMs": 3858.747,
          "gpuExecutionMs": 1727.383,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7420,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 34264835242,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2629.938,
          "sourceReadTimeMs": 2637.825,
          "operatorTimeMs": 342.696,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q15",
          "cpuMs": 7139.951,
          "gpuMs": 1542.894,
          "speedup": 4.628,
          "cpuPlanningMs": 6.221,
          "gpuPlanningMs": 32.852,
          "cpuExecutionMs": 7133.612,
          "gpuExecutionMs": 1509.252,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7190,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 14484348591,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2447.595,
          "sourceReadTimeMs": 2463.292,
          "operatorTimeMs": 308.121,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q16",
          "cpuMs": 1902.761,
          "gpuMs": 412.842,
          "speedup": 4.609,
          "cpuPlanningMs": 3.715,
          "gpuPlanningMs": 8.144,
          "cpuExecutionMs": 1899.046,
          "gpuExecutionMs": 404.698,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2405,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 16722977963,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 191.42,
          "sourceReadTimeMs": 191.431,
          "operatorTimeMs": 123.254,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q17",
          "cpuMs": 22851.651,
          "gpuMs": 4395.465,
          "speedup": 5.199,
          "cpuPlanningMs": 5.042,
          "gpuPlanningMs": 31.259,
          "cpuExecutionMs": 22846.609,
          "gpuExecutionMs": 4363.302,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 14575,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 48359450620,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3637.201,
          "sourceReadTimeMs": 3672.709,
          "operatorTimeMs": 3074.646,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q18",
          "cpuMs": 28099.876,
          "gpuMs": 2486.312,
          "speedup": 11.302,
          "cpuPlanningMs": 5.361,
          "gpuPlanningMs": 37.086,
          "cpuExecutionMs": 28094.01,
          "gpuExecutionMs": 2450.655,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 16880,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 41211031546,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2675.708,
          "sourceReadTimeMs": 2695.179,
          "operatorTimeMs": 561.176,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q19",
          "cpuMs": 6103.082,
          "gpuMs": 2011.958,
          "speedup": 3.033,
          "cpuPlanningMs": 5.362,
          "gpuPlanningMs": 31.426,
          "cpuExecutionMs": 6097.597,
          "gpuExecutionMs": 1979.826,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7420,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 23743606153,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3115.567,
          "sourceReadTimeMs": 3159.447,
          "operatorTimeMs": 432.271,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q20",
          "cpuMs": 7962.092,
          "gpuMs": 2362.399,
          "speedup": 3.37,
          "cpuPlanningMs": 5.897,
          "gpuPlanningMs": 33.443,
          "cpuExecutionMs": 7956.09,
          "gpuExecutionMs": 2330.065,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9565,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 31463220011,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3029.263,
          "sourceReadTimeMs": 3030.769,
          "operatorTimeMs": 596.181,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q21",
          "cpuMs": 40640.27,
          "gpuMs": 3830.135,
          "speedup": 10.611,
          "cpuPlanningMs": 6.489,
          "gpuPlanningMs": 54.767,
          "cpuExecutionMs": 40633.867,
          "gpuExecutionMs": 3775.821,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 23605,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 67482969389,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 5694.035,
          "sourceReadTimeMs": 5694.162,
          "operatorTimeMs": 720.852,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q22",
          "cpuMs": 1581.035,
          "gpuMs": 469.676,
          "speedup": 3.366,
          "cpuPlanningMs": 4.732,
          "gpuPlanningMs": 11.935,
          "cpuExecutionMs": 1576.303,
          "gpuExecutionMs": 457.843,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3040,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 19264831879,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 303.626,
          "sourceReadTimeMs": 303.727,
          "operatorTimeMs": 155.636,
          "materializationTimeMs": 0.0
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 22,
          "gpuTotalMs": 47422.656,
          "maxPeakGpuMemoryBytes": 68666858309,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 3046.694,
              "peakGpuMemoryBytes": 18439806890,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 345.48,
              "peakGpuMemoryBytes": 20311008552,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2108.729,
              "peakGpuMemoryBytes": 34210009001,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1257.191,
              "peakGpuMemoryBytes": 45336780652,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2634.69,
              "peakGpuMemoryBytes": 51113674936,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1372.099,
              "peakGpuMemoryBytes": 10661500039,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2435.875,
              "peakGpuMemoryBytes": 57597554571,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2349.057,
              "peakGpuMemoryBytes": 36339768301,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 5864.187,
              "peakGpuMemoryBytes": 68666858309,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 2809.762,
              "peakGpuMemoryBytes": 45232163495,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 463.559,
              "peakGpuMemoryBytes": 32006684100,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2024.242,
              "peakGpuMemoryBytes": 50654711946,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1433.331,
              "peakGpuMemoryBytes": 28620779378,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1766.079,
              "peakGpuMemoryBytes": 34264835242,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1542.894,
              "peakGpuMemoryBytes": 14484348591,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 412.842,
              "peakGpuMemoryBytes": 16722977963,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4395.465,
              "peakGpuMemoryBytes": 48359450620,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2486.312,
              "peakGpuMemoryBytes": 41211031546,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2011.958,
              "peakGpuMemoryBytes": 23743606153,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2362.399,
              "peakGpuMemoryBytes": 31463220011,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3830.135,
              "peakGpuMemoryBytes": 67482969389,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 469.676,
              "peakGpuMemoryBytes": 19264831879,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 21,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 51264610197,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 3156.755,
              "peakGpuMemoryBytes": 17802436600,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 384.589,
              "peakGpuMemoryBytes": 25791726688,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2144.392,
              "peakGpuMemoryBytes": 38335364767,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1227.141,
              "peakGpuMemoryBytes": 34303345586,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2762.599,
              "peakGpuMemoryBytes": 38804301393,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1389.688,
              "peakGpuMemoryBytes": 8094426987,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2389.6,
              "peakGpuMemoryBytes": 44191939896,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2388.039,
              "peakGpuMemoryBytes": 33348485522,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q10",
              "gpuMs": 2831.793,
              "peakGpuMemoryBytes": 44750525289,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 505.973,
              "peakGpuMemoryBytes": 25408007492,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2671.7,
              "peakGpuMemoryBytes": 51264610197,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1438.381,
              "peakGpuMemoryBytes": 22157729518,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1665.319,
              "peakGpuMemoryBytes": 28912331628,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1588.065,
              "peakGpuMemoryBytes": 11178481341,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 405.044,
              "peakGpuMemoryBytes": 16722977963,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4401.752,
              "peakGpuMemoryBytes": 40795309204,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2608.915,
              "peakGpuMemoryBytes": 35525765915,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2096.332,
              "peakGpuMemoryBytes": 17380013503,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2462.662,
              "peakGpuMemoryBytes": 25372214707,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3820.182,
              "peakGpuMemoryBytes": 51141443245,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 470.038,
              "peakGpuMemoryBytes": 19264831879,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 21,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 34277130963,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 3310.012,
              "peakGpuMemoryBytes": 9122009982,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 403.6,
              "peakGpuMemoryBytes": 25791726688,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2321.255,
              "peakGpuMemoryBytes": 25533217323,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1188.069,
              "peakGpuMemoryBytes": 23140750738,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2929.548,
              "peakGpuMemoryBytes": 29521241440,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1657.351,
              "peakGpuMemoryBytes": 5396953117,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 3435.889,
              "peakGpuMemoryBytes": 34277130963,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2331.316,
              "peakGpuMemoryBytes": 29354435574,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q10",
              "gpuMs": 3255.8,
              "peakGpuMemoryBytes": 33660717105,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 428.051,
              "peakGpuMemoryBytes": 24321129328,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2668.918,
              "peakGpuMemoryBytes": 32526176529,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1374.452,
              "peakGpuMemoryBytes": 16684266328,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1653.986,
              "peakGpuMemoryBytes": 21160641107,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1736.131,
              "peakGpuMemoryBytes": 8614397896,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 409.154,
              "peakGpuMemoryBytes": 16723759231,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4582.179,
              "peakGpuMemoryBytes": 24891351604,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2690.152,
              "peakGpuMemoryBytes": 27826655591,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2210.24,
              "peakGpuMemoryBytes": 11982316481,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2474.033,
              "peakGpuMemoryBytes": 17811733226,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3845.072,
              "peakGpuMemoryBytes": 31218389282,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 468.711,
              "peakGpuMemoryBytes": 19264831879,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 20,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 25766730663,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 4154.667,
              "peakGpuMemoryBytes": 11675672299,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q03",
              "gpuMs": 2527.303,
              "peakGpuMemoryBytes": 19227672823,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1206.725,
              "peakGpuMemoryBytes": 17729363775,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 3304.127,
              "peakGpuMemoryBytes": 20768098659,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1939.726,
              "peakGpuMemoryBytes": 5660658984,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 3615.662,
              "peakGpuMemoryBytes": 25699632286,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2603.011,
              "peakGpuMemoryBytes": 22286111182,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q10",
              "gpuMs": 3688.26,
              "peakGpuMemoryBytes": 25602420005,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 501.15,
              "peakGpuMemoryBytes": 22456478572,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 4864.92,
              "peakGpuMemoryBytes": 25766730663,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1693.669,
              "peakGpuMemoryBytes": 14667305960,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1717.974,
              "peakGpuMemoryBytes": 16190091254,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 2178.094,
              "peakGpuMemoryBytes": 7408047841,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 453.587,
              "peakGpuMemoryBytes": 14853446503,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4831.916,
              "peakGpuMemoryBytes": 18740957253,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2930.071,
              "peakGpuMemoryBytes": 23630069294,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2271.936,
              "peakGpuMemoryBytes": 9253111520,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2946.552,
              "peakGpuMemoryBytes": 17163940215,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 4066.894,
              "peakGpuMemoryBytes": 23902321506,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 479.452,
              "peakGpuMemoryBytes": 17549906823,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 15,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 16586163330,
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 4693.814,
              "peakGpuMemoryBytes": 5273991884,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q03",
              "gpuMs": 3150.178,
              "peakGpuMemoryBytes": 10621745708,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1270.889,
              "peakGpuMemoryBytes": 12134984442,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 4100.58,
              "peakGpuMemoryBytes": 15384590668,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 2247.145,
              "peakGpuMemoryBytes": 2893241004,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q08",
              "gpuMs": 2784.508,
              "peakGpuMemoryBytes": 15217784806,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q10",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q11",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q12",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q13",
              "gpuMs": 1825.68,
              "peakGpuMemoryBytes": 10582867366,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 3667.435,
              "peakGpuMemoryBytes": 10514828847,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 2388.868,
              "peakGpuMemoryBytes": 5999236463,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 459.427,
              "peakGpuMemoryBytes": 15415563326,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 5482.727,
              "peakGpuMemoryBytes": 14321691140,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": null,
              "peakGpuMemoryBytes": null,
              "failureCode": "query_memory_limit_exceeded"
            },
            {
              "queryId": "Q19",
              "gpuMs": 2666.654,
              "peakGpuMemoryBytes": 7982922976,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 3205.371,
              "peakGpuMemoryBytes": 15139542189,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 4178.456,
              "peakGpuMemoryBytes": 16586163330,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 493.809,
              "peakGpuMemoryBytes": 14427911933,
              "failureCode": null
            }
          ]
        }
      ]
    }
  ]
} as const satisfies { datasets: readonly { rows: readonly TpchBenchmarkRow[]; memoryLimits: readonly TpchMemoryLimit[]; [key: string]: unknown }[]; [key: string]: unknown };
