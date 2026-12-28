// Generated from limits-e603e9080/tpch/*/q*.tsv, tpch-memory/*/*/q*.tsv, layout.json and page-cache.json.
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
  pageCache: {totalBytes: number; residentFractionBefore: number; residentFractionAfter: number};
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
    "sourceRevision": "e603e908040bc65d0a7938efeacf9cdf4cb58c72",
    "cudfRevision": "7296622515aa0800bd5f8232364ca9915e8d2746",
    "treeHash": "3d5401fabf582ac1cfa930f5bceb84db822453a5",
    "measuredAtUtcDate": "2026-12-27",
    "worktreeChanges": false,
    "binarySha256": {
      "native_tpch_benchmark": "9d1359ca51b6c112df0e1672a730df89f0fefd398b19374fe3ac20f28bb703d0",
      "tpcds_gpu_cpu_bench": "6255d8a04abd57ef42a8bdc0842d4f7da2cfa5883ab09e60b0f558d3f2e6f26e",
      "native_tpcds_parity_report": "6397e8936481d2452c2eb03b9e37f58059bc9f10306b47265f0ac5168d74b710",
      "algeon_server": "9c6da3aaae62584a87384fe76ebf00880081a3584a196bdc1c5a44adc6510e64",
      "algeon_tools": "36675b78b9b4aec65358c5e24cc66407508e3a169b2f44f38259e6cc72ad1666"
    },
    "nativeLibSha256": {
      "libcudf_rust.so": "c1073007c4b6d273075cb0ca16b62a945d6192b67c7a7a679775486b05c884f9",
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
    "nativeMaxRowGroupsPerChunk": 1,
    "nativeMaxRetryAttempts": 3,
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
        "cpuTotalMs": 46177.447,
        "gpuTotalMs": 9821.78,
        "speedup": 4.702,
        "cpuPlanningTotalMs": 97.043,
        "gpuPlanningTotalMs": 253.434,
        "cpuPlanningShare": 0.0021,
        "gpuPlanningShare": 0.0258,
        "nativeQueryCount": 22,
        "parityMatchedCount": 22,
        "allPlanningAccepted": true,
        "allRuntimeSucceeded": true,
        "allParityMatched": true,
        "maxPeakGpuMemoryBytes": 27282800028,
        "parquetFilesSummedAcrossQueries": 400,
        "rowGroupsSelectedSummedAcrossQueries": 37345,
        "fastestSpeedupQuery": "Q21",
        "slowestSpeedupQuery": "Q12"
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 2362.377,
          "gpuMs": 640.595,
          "speedup": 3.688,
          "cpuPlanningMs": 3.618,
          "gpuPlanningMs": 9.721,
          "cpuExecutionMs": 2358.606,
          "gpuExecutionMs": 630.79,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1435,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 24822703191,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 613.165,
          "sourceReadTimeMs": 620.404,
          "operatorTimeMs": 498.27,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q02",
          "cpuMs": 744.913,
          "gpuMs": 152.068,
          "speedup": 4.899,
          "cpuPlanningMs": 6.685,
          "gpuPlanningMs": 10.146,
          "cpuExecutionMs": 738.2,
          "gpuExecutionMs": 141.841,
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
          "parquetReadTimeMs": 116.278,
          "sourceReadTimeMs": 116.376,
          "operatorTimeMs": 99.591,
          "materializationTimeMs": 0.142
        },
        {
          "queryId": "Q03",
          "cpuMs": 1452.874,
          "gpuMs": 471.35,
          "speedup": 3.082,
          "cpuPlanningMs": 4.086,
          "gpuPlanningMs": 13.522,
          "cpuExecutionMs": 1448.548,
          "gpuExecutionMs": 457.657,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1950,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 12838191080,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 562.636,
          "sourceReadTimeMs": 565.058,
          "operatorTimeMs": 94.221,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q04",
          "cpuMs": 725.031,
          "gpuMs": 286.576,
          "speedup": 2.53,
          "cpuPlanningMs": 3.294,
          "gpuPlanningMs": 9.99,
          "cpuExecutionMs": 721.924,
          "gpuExecutionMs": 276.839,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1855,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 16783227376,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 368.332,
          "sourceReadTimeMs": 368.35,
          "operatorTimeMs": 48.469,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q05",
          "cpuMs": 2231.331,
          "gpuMs": 574.369,
          "speedup": 3.885,
          "cpuPlanningMs": 4.767,
          "gpuPlanningMs": 14.108,
          "cpuExecutionMs": 2226.45,
          "gpuExecutionMs": 560.422,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1970,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 15873282326,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 624.842,
          "sourceReadTimeMs": 628.07,
          "operatorTimeMs": 158.668,
          "materializationTimeMs": 0.025
        },
        {
          "queryId": "Q06",
          "cpuMs": 575.211,
          "gpuMs": 299.678,
          "speedup": 1.919,
          "cpuPlanningMs": 2.455,
          "gpuPlanningMs": 8.29,
          "cpuExecutionMs": 572.789,
          "gpuExecutionMs": 291.256,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1435,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 12764524559,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 451.065,
          "sourceReadTimeMs": 456.671,
          "operatorTimeMs": 99.071,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q07",
          "cpuMs": 4088.981,
          "gpuMs": 560.178,
          "speedup": 7.299,
          "cpuPlanningMs": 5.572,
          "gpuPlanningMs": 17.18,
          "cpuExecutionMs": 4083.409,
          "gpuExecutionMs": 542.79,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1970,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 15475849576,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 659.417,
          "sourceReadTimeMs": 660.665,
          "operatorTimeMs": 149.003,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q08",
          "cpuMs": 2356.233,
          "gpuMs": 599.556,
          "speedup": 3.93,
          "cpuPlanningMs": 6.143,
          "gpuPlanningMs": 16.334,
          "cpuExecutionMs": 2350.279,
          "gpuExecutionMs": 583.644,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2030,
          "parquetFiles": 40,
          "peakGpuMemoryBytes": 13726087979,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 866.616,
          "sourceReadTimeMs": 867.347,
          "operatorTimeMs": 77.863,
          "materializationTimeMs": 0.025
        },
        {
          "queryId": "Q09",
          "cpuMs": 4580.972,
          "gpuMs": 787.954,
          "speedup": 5.814,
          "cpuPlanningMs": 5.296,
          "gpuPlanningMs": 13.499,
          "cpuExecutionMs": 4575.606,
          "gpuExecutionMs": 774.803,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2350,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 18352284593,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 823.411,
          "sourceReadTimeMs": 839.908,
          "operatorTimeMs": 304.759,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q10",
          "cpuMs": 1759.281,
          "gpuMs": 621.836,
          "speedup": 2.829,
          "cpuPlanningMs": 4.756,
          "gpuPlanningMs": 15.363,
          "cpuExecutionMs": 1754.622,
          "gpuExecutionMs": 606.302,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1955,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 11517645990,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 566.987,
          "sourceReadTimeMs": 570.865,
          "operatorTimeMs": 191.156,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q11",
          "cpuMs": 489.162,
          "gpuMs": 95.477,
          "speedup": 5.123,
          "cpuPlanningMs": 4.502,
          "gpuPlanningMs": 7.463,
          "cpuExecutionMs": 484.02,
          "gpuExecutionMs": 88.015,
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
          "parquetReadTimeMs": 57.644,
          "sourceReadTimeMs": 57.697,
          "operatorTimeMs": 8.131,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q12",
          "cpuMs": 711.338,
          "gpuMs": 426.336,
          "speedup": 1.668,
          "cpuPlanningMs": 3.517,
          "gpuPlanningMs": 12.277,
          "cpuExecutionMs": 707.976,
          "gpuExecutionMs": 414.35,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1855,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 15366161117,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 462.682,
          "sourceReadTimeMs": 462.719,
          "operatorTimeMs": 101.037,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q13",
          "cpuMs": 1784.397,
          "gpuMs": 304.637,
          "speedup": 5.857,
          "cpuPlanningMs": 2.73,
          "gpuPlanningMs": 5.266,
          "cpuExecutionMs": 1781.666,
          "gpuExecutionMs": 299.421,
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
          "parquetReadTimeMs": 341.767,
          "sourceReadTimeMs": 341.776,
          "operatorTimeMs": 118.935,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q14",
          "cpuMs": 815.236,
          "gpuMs": 395.443,
          "speedup": 2.062,
          "cpuPlanningMs": 3.36,
          "gpuPlanningMs": 11.273,
          "cpuExecutionMs": 812.104,
          "gpuExecutionMs": 384.17,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1490,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 11593940652,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 581.295,
          "sourceReadTimeMs": 582.943,
          "operatorTimeMs": 68.414,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q15",
          "cpuMs": 1622.333,
          "gpuMs": 376.728,
          "speedup": 4.306,
          "cpuPlanningMs": 5.412,
          "gpuPlanningMs": 11.583,
          "cpuExecutionMs": 1617.467,
          "gpuExecutionMs": 365.222,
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
          "parquetReadTimeMs": 582.463,
          "sourceReadTimeMs": 583.559,
          "operatorTimeMs": 67.863,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q16",
          "cpuMs": 441.608,
          "gpuMs": 126.191,
          "speedup": 3.5,
          "cpuPlanningMs": 3.827,
          "gpuPlanningMs": 5.798,
          "cpuExecutionMs": 437.781,
          "gpuExecutionMs": 120.546,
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
          "parquetReadTimeMs": 68.607,
          "sourceReadTimeMs": 68.618,
          "operatorTimeMs": 31.172,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q17",
          "cpuMs": 4083.097,
          "gpuMs": 764.366,
          "speedup": 5.342,
          "cpuPlanningMs": 3.985,
          "gpuPlanningMs": 10.985,
          "cpuExecutionMs": 4079.086,
          "gpuExecutionMs": 753.122,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2925,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 27282800028,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 820.799,
          "sourceReadTimeMs": 825.644,
          "operatorTimeMs": 275.696,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q18",
          "cpuMs": 5063.329,
          "gpuMs": 549.094,
          "speedup": 9.221,
          "cpuPlanningMs": 4.154,
          "gpuPlanningMs": 11.903,
          "cpuExecutionMs": 5059.352,
          "gpuExecutionMs": 537.175,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3385,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 17635077156,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 597.998,
          "sourceReadTimeMs": 602.426,
          "operatorTimeMs": 105.413,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q19",
          "cpuMs": 1334.397,
          "gpuMs": 479.502,
          "speedup": 2.783,
          "cpuPlanningMs": 4.122,
          "gpuPlanningMs": 10.959,
          "cpuExecutionMs": 1330.6,
          "gpuExecutionMs": 468.627,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1490,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 9023324134,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 700.911,
          "sourceReadTimeMs": 708.464,
          "operatorTimeMs": 115.55,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q20",
          "cpuMs": 1763.152,
          "gpuMs": 543.226,
          "speedup": 3.246,
          "cpuPlanningMs": 4.835,
          "gpuPlanningMs": 12.172,
          "cpuExecutionMs": 1758.095,
          "gpuExecutionMs": 531.122,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 1930,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 17668339298,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 661.514,
          "sourceReadTimeMs": 661.793,
          "operatorTimeMs": 131.133,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q21",
          "cpuMs": 6835.157,
          "gpuMs": 637.536,
          "speedup": 10.721,
          "cpuPlanningMs": 5.412,
          "gpuPlanningMs": 18.456,
          "cpuExecutionMs": 6829.745,
          "gpuExecutionMs": 618.785,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3305,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 26811463305,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 869.206,
          "sourceReadTimeMs": 869.248,
          "operatorTimeMs": 110.378,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q22",
          "cpuMs": 357.037,
          "gpuMs": 129.084,
          "speedup": 2.766,
          "cpuPlanningMs": 4.515,
          "gpuPlanningMs": 7.146,
          "cpuExecutionMs": 352.189,
          "gpuExecutionMs": 121.885,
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
          "parquetReadTimeMs": 99.677,
          "sourceReadTimeMs": 99.763,
          "operatorTimeMs": 18.745,
          "materializationTimeMs": 0.0
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 22,
          "gpuTotalMs": 9796.515,
          "maxPeakGpuMemoryBytes": 27282800028,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 646.592,
              "peakGpuMemoryBytes": 23582690477,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 147.445,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 468.488,
              "peakGpuMemoryBytes": 12838191080,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 284.135,
              "peakGpuMemoryBytes": 16825714615,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 580.115,
              "peakGpuMemoryBytes": 15873282326,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 292.278,
              "peakGpuMemoryBytes": 12515671003,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 562.323,
              "peakGpuMemoryBytes": 18391734644,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 603.025,
              "peakGpuMemoryBytes": 13825705257,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 807.488,
              "peakGpuMemoryBytes": 19669188927,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 616.362,
              "peakGpuMemoryBytes": 11345585557,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 95.934,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 419.758,
              "peakGpuMemoryBytes": 15366161117,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 294.171,
              "peakGpuMemoryBytes": 23322808630,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 398.674,
              "peakGpuMemoryBytes": 11593940652,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 367.514,
              "peakGpuMemoryBytes": 12317434817,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 125.461,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 768.735,
              "peakGpuMemoryBytes": 27282800028,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 546.47,
              "peakGpuMemoryBytes": 17635077156,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 469.161,
              "peakGpuMemoryBytes": 9023324134,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 533.726,
              "peakGpuMemoryBytes": 17668330970,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 641.104,
              "peakGpuMemoryBytes": 26811463305,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.556,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 22,
          "gpuTotalMs": 9882.005,
          "maxPeakGpuMemoryBytes": 26811463305,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 671.818,
              "peakGpuMemoryBytes": 16251313145,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 149.603,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 466.009,
              "peakGpuMemoryBytes": 12838191080,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 280.262,
              "peakGpuMemoryBytes": 16825714611,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 574.265,
              "peakGpuMemoryBytes": 15873282326,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 297.636,
              "peakGpuMemoryBytes": 9503082823,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 567.797,
              "peakGpuMemoryBytes": 18165848187,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 593.995,
              "peakGpuMemoryBytes": 13726087975,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 814.715,
              "peakGpuMemoryBytes": 18625705369,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 609.605,
              "peakGpuMemoryBytes": 11517645990,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 95.873,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 422.204,
              "peakGpuMemoryBytes": 17302859034,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 311.635,
              "peakGpuMemoryBytes": 17245884333,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 388.995,
              "peakGpuMemoryBytes": 11593940652,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 367.816,
              "peakGpuMemoryBytes": 9448552884,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 124.893,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 797.839,
              "peakGpuMemoryBytes": 24427113350,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 572.382,
              "peakGpuMemoryBytes": 21858648396,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 482.984,
              "peakGpuMemoryBytes": 8983319018,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 524.927,
              "peakGpuMemoryBytes": 12746020986,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 637.926,
              "peakGpuMemoryBytes": 26811463305,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 128.826,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 22,
          "gpuTotalMs": 10304.056,
          "maxPeakGpuMemoryBytes": 20801920256,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 702.006,
              "peakGpuMemoryBytes": 9275367646,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 145.576,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 463.714,
              "peakGpuMemoryBytes": 12838191080,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 287.383,
              "peakGpuMemoryBytes": 16783236600,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 572.554,
              "peakGpuMemoryBytes": 15873282326,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 344.146,
              "peakGpuMemoryBytes": 5408534121,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 573.537,
              "peakGpuMemoryBytes": 15455193197,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 605.933,
              "peakGpuMemoryBytes": 13825705257,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 807.016,
              "peakGpuMemoryBytes": 18825787468,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 610.859,
              "peakGpuMemoryBytes": 12119827331,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 94.817,
              "peakGpuMemoryBytes": 6720312716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 429.23,
              "peakGpuMemoryBytes": 15366161205,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 303.882,
              "peakGpuMemoryBytes": 12014624057,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 398.969,
              "peakGpuMemoryBytes": 11593940652,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 398.274,
              "peakGpuMemoryBytes": 6411419999,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 126.743,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 810.54,
              "peakGpuMemoryBytes": 20801920256,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 558.631,
              "peakGpuMemoryBytes": 14666456224,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 485.633,
              "peakGpuMemoryBytes": 8983319018,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 549.085,
              "peakGpuMemoryBytes": 9135040284,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 906.208,
              "peakGpuMemoryBytes": 20741759721,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 129.32,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 22,
          "gpuTotalMs": 10711.176,
          "maxPeakGpuMemoryBytes": 20741759721,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 844.445,
              "peakGpuMemoryBytes": 10142012603,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 146.439,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 465.403,
              "peakGpuMemoryBytes": 12838191080,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 282.655,
              "peakGpuMemoryBytes": 16773384656,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 577.739,
              "peakGpuMemoryBytes": 15873282326,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 391.122,
              "peakGpuMemoryBytes": 7025177988,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 561.523,
              "peakGpuMemoryBytes": 15450193121,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 599.606,
              "peakGpuMemoryBytes": 13825705257,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 851.657,
              "peakGpuMemoryBytes": 18423600111,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 619.793,
              "peakGpuMemoryBytes": 12118602671,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 95.571,
              "peakGpuMemoryBytes": 6720468976,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 428.909,
              "peakGpuMemoryBytes": 13793228863,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 333.526,
              "peakGpuMemoryBytes": 9342621756,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 400.423,
              "peakGpuMemoryBytes": 11593940652,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 469.367,
              "peakGpuMemoryBytes": 5363141545,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 126.217,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 828.622,
              "peakGpuMemoryBytes": 18634658970,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 572.506,
              "peakGpuMemoryBytes": 12795200700,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 494.441,
              "peakGpuMemoryBytes": 8983319018,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 593.741,
              "peakGpuMemoryBytes": 8604925594,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 899.672,
              "peakGpuMemoryBytes": 20741759721,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.799,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 22,
          "gpuTotalMs": 11471.356,
          "maxPeakGpuMemoryBytes": 16603606629,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 954.95,
              "peakGpuMemoryBytes": 5258308367,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 144.71,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 483.016,
              "peakGpuMemoryBytes": 7343398444,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 281.331,
              "peakGpuMemoryBytes": 11244980182,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 591.573,
              "peakGpuMemoryBytes": 12921039568,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 453.004,
              "peakGpuMemoryBytes": 2885418888,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 606.903,
              "peakGpuMemoryBytes": 10989246753,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 619.596,
              "peakGpuMemoryBytes": 10097678365,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 996.741,
              "peakGpuMemoryBytes": 13306880869,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 710.599,
              "peakGpuMemoryBytes": 9821983424,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 95.664,
              "peakGpuMemoryBytes": 6720625236,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 457.306,
              "peakGpuMemoryBytes": 11437803091,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 344.543,
              "peakGpuMemoryBytes": 6660908121,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 390.994,
              "peakGpuMemoryBytes": 8341331714,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 511.72,
              "peakGpuMemoryBytes": 3803884948,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 144.656,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 889.946,
              "peakGpuMemoryBytes": 12228166488,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 577.976,
              "peakGpuMemoryBytes": 10236471884,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 543.583,
              "peakGpuMemoryBytes": 6089362894,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 643.958,
              "peakGpuMemoryBytes": 6798172790,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 899.464,
              "peakGpuMemoryBytes": 16603606629,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 129.123,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 12884901888,
          "completedCount": 22,
          "gpuTotalMs": 12564.752,
          "maxPeakGpuMemoryBytes": 12624606828,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 1040.412,
              "peakGpuMemoryBytes": 6385999464,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 142.048,
              "peakGpuMemoryBytes": 4067219087,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 501.602,
              "peakGpuMemoryBytes": 6726218923,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 274.555,
              "peakGpuMemoryBytes": 8520156252,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 613.58,
              "peakGpuMemoryBytes": 8880117973,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 514.103,
              "peakGpuMemoryBytes": 2007728304,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 699.442,
              "peakGpuMemoryBytes": 9326662022,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 621.564,
              "peakGpuMemoryBytes": 7754394423,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 1243.598,
              "peakGpuMemoryBytes": 11019822173,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 800.292,
              "peakGpuMemoryBytes": 8785809168,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 99.715,
              "peakGpuMemoryBytes": 6314108824,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 504.351,
              "peakGpuMemoryBytes": 9605140432,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 376.5,
              "peakGpuMemoryBytes": 5003844177,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 415.28,
              "peakGpuMemoryBytes": 6481026451,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 562.806,
              "peakGpuMemoryBytes": 2947249003,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 145.285,
              "peakGpuMemoryBytes": 3344714821,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 1035.673,
              "peakGpuMemoryBytes": 11240881456,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 652.407,
              "peakGpuMemoryBytes": 8745799492,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 588.846,
              "peakGpuMemoryBytes": 4564711369,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 677.865,
              "peakGpuMemoryBytes": 5894613906,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 927.363,
              "peakGpuMemoryBytes": 12624606828,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.465,
              "peakGpuMemoryBytes": 3852976923,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 8589934592,
          "completedCount": 22,
          "gpuTotalMs": 15378.592,
          "maxPeakGpuMemoryBytes": 8537592474,
          "pageCache": {
            "totalBytes": 35790809382,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 1291.431,
              "peakGpuMemoryBytes": 4131496369,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 147.191,
              "peakGpuMemoryBytes": 5163207564,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 562.968,
              "peakGpuMemoryBytes": 5617372785,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 299.727,
              "peakGpuMemoryBytes": 5665294530,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 660.105,
              "peakGpuMemoryBytes": 6071320360,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 601.628,
              "peakGpuMemoryBytes": 1505131020,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 889.597,
              "peakGpuMemoryBytes": 6247944272,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 652.73,
              "peakGpuMemoryBytes": 5863334811,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 2389.874,
              "peakGpuMemoryBytes": 8537592474,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 972.455,
              "peakGpuMemoryBytes": 8250301806,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 101.924,
              "peakGpuMemoryBytes": 6268233716,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 656.566,
              "peakGpuMemoryBytes": 7404091602,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 444.437,
              "peakGpuMemoryBytes": 3800018353,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 474.32,
              "peakGpuMemoryBytes": 4543798820,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 639.647,
              "peakGpuMemoryBytes": 2234414937,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 148.21,
              "peakGpuMemoryBytes": 3344871089,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 1145.33,
              "peakGpuMemoryBytes": 7376406080,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 680.927,
              "peakGpuMemoryBytes": 6947772232,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 681.353,
              "peakGpuMemoryBytes": 2800557716,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 773.423,
              "peakGpuMemoryBytes": 4475165883,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 1037.36,
              "peakGpuMemoryBytes": 6780867927,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 127.389,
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
        "residentFractionBefore": 0.8616,
        "residentFractionAfter": 0.4657
      },
      "summary": {
        "queryCount": 22,
        "cpuTotalMs": 242131.374,
        "gpuTotalMs": 46235.138,
        "speedup": 5.237,
        "cpuPlanningTotalMs": 117.644,
        "gpuPlanningTotalMs": 729.86,
        "cpuPlanningShare": 0.00049,
        "gpuPlanningShare": 0.01579,
        "nativeQueryCount": 22,
        "parityMatchedCount": 22,
        "allPlanningAccepted": true,
        "allRuntimeSucceeded": true,
        "allParityMatched": true,
        "maxPeakGpuMemoryBytes": 55449323912,
        "parquetFilesSummedAcrossQueries": 405,
        "rowGroupsSelectedSummedAcrossQueries": 192790,
        "fastestSpeedupQuery": "Q18",
        "slowestSpeedupQuery": "Q12"
      },
      "rows": [
        {
          "queryId": "Q01",
          "cpuMs": 11250.71,
          "gpuMs": 3079.08,
          "speedup": 3.654,
          "cpuPlanningMs": 4.554,
          "gpuPlanningMs": 29.379,
          "cpuExecutionMs": 11246.067,
          "gpuExecutionMs": 3049.893,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7155,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 18441501979,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3348.914,
          "sourceReadTimeMs": 3390.985,
          "operatorTimeMs": 2207.672,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q02",
          "cpuMs": 3204.635,
          "gpuMs": 343.156,
          "speedup": 9.339,
          "cpuPlanningMs": 6.442,
          "gpuPlanningMs": 13.009,
          "cpuExecutionMs": 3198.316,
          "gpuExecutionMs": 330.193,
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
          "parquetReadTimeMs": 290.19,
          "sourceReadTimeMs": 290.306,
          "operatorTimeMs": 245.21,
          "materializationTimeMs": 0.689
        },
        {
          "queryId": "Q03",
          "cpuMs": 7333.002,
          "gpuMs": 2188.891,
          "speedup": 3.35,
          "cpuPlanningMs": 4.878,
          "gpuPlanningMs": 46.852,
          "cpuExecutionMs": 7327.794,
          "gpuExecutionMs": 2142.607,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9725,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 20142721791,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2733.816,
          "sourceReadTimeMs": 2745.102,
          "operatorTimeMs": 676.841,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q04",
          "cpuMs": 4033.73,
          "gpuMs": 1174.921,
          "speedup": 3.433,
          "cpuPlanningMs": 4.217,
          "gpuPlanningMs": 33.091,
          "cpuExecutionMs": 4029.685,
          "gpuExecutionMs": 1141.224,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9255,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 17729363775,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 1819.115,
          "sourceReadTimeMs": 1819.202,
          "operatorTimeMs": 241.206,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q05",
          "cpuMs": 12200.006,
          "gpuMs": 2695.275,
          "speedup": 4.526,
          "cpuPlanningMs": 6.055,
          "gpuPlanningMs": 41.148,
          "cpuExecutionMs": 12194.116,
          "gpuExecutionMs": 2654.912,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9770,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 18169622589,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3073.414,
          "sourceReadTimeMs": 3104.559,
          "operatorTimeMs": 1212.703,
          "materializationTimeMs": 0.031
        },
        {
          "queryId": "Q06",
          "cpuMs": 2707.376,
          "gpuMs": 1332.71,
          "speedup": 2.031,
          "cpuPlanningMs": 3.481,
          "gpuPlanningMs": 28.351,
          "cpuExecutionMs": 2704.151,
          "gpuExecutionMs": 1304.754,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7155,
          "parquetFiles": 5,
          "peakGpuMemoryBytes": 10661500038,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "no_joins",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2173.075,
          "sourceReadTimeMs": 2187.402,
          "operatorTimeMs": 390.249,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q07",
          "cpuMs": 22033.33,
          "gpuMs": 2581.013,
          "speedup": 8.537,
          "cpuPlanningMs": 6.791,
          "gpuPlanningMs": 52.663,
          "cpuExecutionMs": 22026.299,
          "gpuExecutionMs": 2526.176,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9770,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 36652408571,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 3042.75,
          "sourceReadTimeMs": 3055.639,
          "operatorTimeMs": 897.014,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q08",
          "cpuMs": 11766.031,
          "gpuMs": 2524.574,
          "speedup": 4.661,
          "cpuPlanningMs": 7.91,
          "gpuPlanningMs": 44.474,
          "cpuExecutionMs": 11758.411,
          "gpuExecutionMs": 2480.549,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 10040,
          "parquetFiles": 40,
          "peakGpuMemoryBytes": 18002816723,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 15,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 4055.86,
          "sourceReadTimeMs": 4066.131,
          "operatorTimeMs": 385.678,
          "materializationTimeMs": 0.027
        },
        {
          "queryId": "Q09",
          "cpuMs": 23062.428,
          "gpuMs": 4053.908,
          "speedup": 5.689,
          "cpuPlanningMs": 6.471,
          "gpuPlanningMs": 39.395,
          "cpuExecutionMs": 23055.957,
          "gpuExecutionMs": 4014.513,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 11665,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 55449323912,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 15,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 4209.909,
          "sourceReadTimeMs": 4276.3,
          "operatorTimeMs": 2062.391,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q10",
          "cpuMs": 8666.305,
          "gpuMs": 3015.346,
          "speedup": 2.874,
          "cpuPlanningMs": 5.653,
          "gpuPlanningMs": 49.057,
          "cpuExecutionMs": 8660.473,
          "gpuExecutionMs": 2966.289,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9730,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 34592407980,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 10,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2946.21,
          "sourceReadTimeMs": 2953.128,
          "operatorTimeMs": 1207.0,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q11",
          "cpuMs": 2588.036,
          "gpuMs": 360.271,
          "speedup": 7.184,
          "cpuPlanningMs": 5.054,
          "gpuPlanningMs": 10.28,
          "cpuExecutionMs": 2583.276,
          "gpuExecutionMs": 348.936,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2145,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 25408007492,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 335.032,
          "sourceReadTimeMs": 335.605,
          "operatorTimeMs": 31.868,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q12",
          "cpuMs": 3460.781,
          "gpuMs": 1978.538,
          "speedup": 1.749,
          "cpuPlanningMs": 4.564,
          "gpuPlanningMs": 41.933,
          "cpuExecutionMs": 3456.181,
          "gpuExecutionMs": 1936.605,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9255,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 40426884978,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2211.305,
          "sourceReadTimeMs": 2211.535,
          "operatorTimeMs": 731.0,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q13",
          "cpuMs": 10147.58,
          "gpuMs": 1418.766,
          "speedup": 7.152,
          "cpuPlanningMs": 3.203,
          "gpuPlanningMs": 9.906,
          "cpuExecutionMs": 10144.219,
          "gpuExecutionMs": 1408.449,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2570,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 28620778418,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 1543.715,
          "sourceReadTimeMs": 1543.754,
          "operatorTimeMs": 673.784,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q14",
          "cpuMs": 3920.37,
          "gpuMs": 1726.491,
          "speedup": 2.271,
          "cpuPlanningMs": 4.576,
          "gpuPlanningMs": 37.553,
          "cpuExecutionMs": 3915.845,
          "gpuExecutionMs": 1689.504,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7420,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 16190091166,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2442.457,
          "sourceReadTimeMs": 2460.367,
          "operatorTimeMs": 463.654,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q15",
          "cpuMs": 7409.739,
          "gpuMs": 1528.743,
          "speedup": 4.847,
          "cpuPlanningMs": 6.59,
          "gpuPlanningMs": 34.124,
          "cpuExecutionMs": 7403.199,
          "gpuExecutionMs": 1494.853,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7190,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 13779461481,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2510.369,
          "sourceReadTimeMs": 2522.633,
          "operatorTimeMs": 313.493,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q16",
          "cpuMs": 1908.666,
          "gpuMs": 429.296,
          "speedup": 4.446,
          "cpuPlanningMs": 3.922,
          "gpuPlanningMs": 8.515,
          "cpuExecutionMs": 1904.744,
          "gpuExecutionMs": 420.781,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 2405,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 13552847163,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 299.899,
          "sourceReadTimeMs": 299.927,
          "operatorTimeMs": 137.1,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q17",
          "cpuMs": 23270.446,
          "gpuMs": 4420.219,
          "speedup": 5.265,
          "cpuPlanningMs": 4.802,
          "gpuPlanningMs": 32.933,
          "cpuExecutionMs": 23265.644,
          "gpuExecutionMs": 4387.286,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 14575,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 54183489740,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3729.494,
          "sourceReadTimeMs": 3747.079,
          "operatorTimeMs": 3049.694,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q18",
          "cpuMs": 27266.321,
          "gpuMs": 2440.827,
          "speedup": 11.171,
          "cpuPlanningMs": 5.86,
          "gpuPlanningMs": 39.384,
          "cpuExecutionMs": 27259.929,
          "gpuExecutionMs": 2402.601,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 16880,
          "parquetFiles": 20,
          "peakGpuMemoryBytes": 45018059331,
          "sourcePredicatePushdownStatus": "absent,pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 2985.391,
          "sourceReadTimeMs": 3002.982,
          "operatorTimeMs": 631.462,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q19",
          "cpuMs": 6023.079,
          "gpuMs": 2264.375,
          "speedup": 2.66,
          "cpuPlanningMs": 5.34,
          "gpuPlanningMs": 32.637,
          "cpuExecutionMs": 6017.739,
          "gpuExecutionMs": 2232.067,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 7420,
          "parquetFiles": 10,
          "peakGpuMemoryBytes": 10924684237,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "partitioned",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3528.056,
          "sourceReadTimeMs": 3619.225,
          "operatorTimeMs": 495.172,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q20",
          "cpuMs": 7681.344,
          "gpuMs": 2352.236,
          "speedup": 3.266,
          "cpuPlanningMs": 5.835,
          "gpuPlanningMs": 34.233,
          "cpuExecutionMs": 7675.376,
          "gpuExecutionMs": 2318.217,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 9565,
          "parquetFiles": 25,
          "peakGpuMemoryBytes": 29854412937,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "thresholded",
          "parquetReadTimeMs": 3147.816,
          "sourceReadTimeMs": 3149.224,
          "operatorTimeMs": 613.204,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q21",
          "cpuMs": 40539.91,
          "gpuMs": 3844.21,
          "speedup": 10.546,
          "cpuPlanningMs": 6.492,
          "gpuPlanningMs": 58.59,
          "cpuExecutionMs": 40532.912,
          "gpuExecutionMs": 3785.46,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 23605,
          "parquetFiles": 30,
          "peakGpuMemoryBytes": 24784210963,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 5,
          "joinPartitioningStatus": "mixed",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 5880.615,
          "sourceReadTimeMs": 5880.931,
          "operatorTimeMs": 808.368,
          "materializationTimeMs": 0.0
        },
        {
          "queryId": "Q22",
          "cpuMs": 1657.549,
          "gpuMs": 482.292,
          "speedup": 3.437,
          "cpuPlanningMs": 4.954,
          "gpuPlanningMs": 12.353,
          "cpuExecutionMs": 1652.595,
          "gpuExecutionMs": 469.935,
          "planningOutcome": "selected",
          "runtimeOutcome": "succeeded",
          "parityStatus": "matched",
          "rowGroupsSelected": 3040,
          "parquetFiles": 15,
          "peakGpuMemoryBytes": 15834983687,
          "sourcePredicatePushdownStatus": "pruning_only",
          "partitionedJoinCount": 0,
          "joinPartitioningStatus": "not_partitioned",
          "aggregateMergeStatus": "not_applicable",
          "parquetReadTimeMs": 399.77,
          "sourceReadTimeMs": 399.875,
          "operatorTimeMs": 159.371,
          "materializationTimeMs": 0.0
        }
      ],
      "memoryLimits": [
        {
          "limitBytes": 68719476736,
          "completedCount": 22,
          "gpuTotalMs": 46460.064,
          "maxPeakGpuMemoryBytes": 55390583271,
          "pageCache": {
            "totalBytes": 181375044064,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 2985.446,
              "peakGpuMemoryBytes": 18439806890,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 345.551,
              "peakGpuMemoryBytes": 20311008552,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2150.791,
              "peakGpuMemoryBytes": 19227672823,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1168.207,
              "peakGpuMemoryBytes": 17729363771,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2657.397,
              "peakGpuMemoryBytes": 22452917048,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1478.483,
              "peakGpuMemoryBytes": 10661537088,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2580.517,
              "peakGpuMemoryBytes": 39448370432,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2674.814,
              "peakGpuMemoryBytes": 22286111182,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4059.656,
              "peakGpuMemoryBytes": 55390583271,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 2965.561,
              "peakGpuMemoryBytes": 34592407984,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 357.962,
              "peakGpuMemoryBytes": 25408007492,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2003.778,
              "peakGpuMemoryBytes": 37116566120,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1341.675,
              "peakGpuMemoryBytes": 28620778418,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1718.798,
              "peakGpuMemoryBytes": 16190091166,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1614.903,
              "peakGpuMemoryBytes": 14586482484,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 423.293,
              "peakGpuMemoryBytes": 15414801407,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4493.722,
              "peakGpuMemoryBytes": 54183643860,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2436.216,
              "peakGpuMemoryBytes": 42166791131,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2254.495,
              "peakGpuMemoryBytes": 9252084225,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2331.76,
              "peakGpuMemoryBytes": 29847724194,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3932.078,
              "peakGpuMemoryBytes": 23995935808,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 484.961,
              "peakGpuMemoryBytes": 15834983687,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 51539607552,
          "completedCount": 22,
          "gpuTotalMs": 47352.606,
          "maxPeakGpuMemoryBytes": 46904722502,
          "pageCache": {
            "totalBytes": 181375044064,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 3164.266,
              "peakGpuMemoryBytes": 13865144781,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 357.389,
              "peakGpuMemoryBytes": 25791726688,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2172.729,
              "peakGpuMemoryBytes": 19227672823,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1165.12,
              "peakGpuMemoryBytes": 17729363775,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2657.915,
              "peakGpuMemoryBytes": 22452917048,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1392.499,
              "peakGpuMemoryBytes": 7818485079,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2552.598,
              "peakGpuMemoryBytes": 36419332722,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2524.212,
              "peakGpuMemoryBytes": 22286111182,
              "failureCode": null
            },
            {
              "queryId": "Q09",
              "gpuMs": 4661.585,
              "peakGpuMemoryBytes": 46904722502,
              "failureCode": null
            },
            {
              "queryId": "Q10",
              "gpuMs": 2974.008,
              "peakGpuMemoryBytes": 34592408000,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 353.399,
              "peakGpuMemoryBytes": 25408007576,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 1948.179,
              "peakGpuMemoryBytes": 34702599540,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1453.932,
              "peakGpuMemoryBytes": 22157729518,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1746.21,
              "peakGpuMemoryBytes": 16190091166,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1619.669,
              "peakGpuMemoryBytes": 10585042453,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 426.983,
              "peakGpuMemoryBytes": 15415553007,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4431.444,
              "peakGpuMemoryBytes": 37582558372,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2628.924,
              "peakGpuMemoryBytes": 35525833223,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2295.161,
              "peakGpuMemoryBytes": 9252084225,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2459.072,
              "peakGpuMemoryBytes": 24005884137,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3894.826,
              "peakGpuMemoryBytes": 23983820843,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 472.486,
              "peakGpuMemoryBytes": 15834983687,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 34359738368,
          "completedCount": 21,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 32878115549,
          "pageCache": {
            "totalBytes": 181375044064,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 3341.395,
              "peakGpuMemoryBytes": 9121187881,
              "failureCode": null
            },
            {
              "queryId": "Q02",
              "gpuMs": 362.363,
              "peakGpuMemoryBytes": 25791726688,
              "failureCode": null
            },
            {
              "queryId": "Q03",
              "gpuMs": 2236.896,
              "peakGpuMemoryBytes": 19227672823,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1168.652,
              "peakGpuMemoryBytes": 17730650957,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2745.93,
              "peakGpuMemoryBytes": 22452917048,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1690.11,
              "peakGpuMemoryBytes": 5438664949,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 2959.599,
              "peakGpuMemoryBytes": 27512783297,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2635.954,
              "peakGpuMemoryBytes": 22286101255,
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
              "gpuMs": 3133.205,
              "peakGpuMemoryBytes": 32878115549,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 345.712,
              "peakGpuMemoryBytes": 24348017532,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2203.117,
              "peakGpuMemoryBytes": 30643298592,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1397.775,
              "peakGpuMemoryBytes": 17277852473,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1756.029,
              "peakGpuMemoryBytes": 16190091254,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 1763.568,
              "peakGpuMemoryBytes": 7822114834,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 429.348,
              "peakGpuMemoryBytes": 15412239743,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4777.833,
              "peakGpuMemoryBytes": 24891348912,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2718.307,
              "peakGpuMemoryBytes": 27286568830,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2281.248,
              "peakGpuMemoryBytes": 9252084225,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2468.385,
              "peakGpuMemoryBytes": 17785708991,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 3920.096,
              "peakGpuMemoryBytes": 23202818115,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 479.955,
              "peakGpuMemoryBytes": 15834983687,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 25769803776,
          "completedCount": 20,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 25568350925,
          "pageCache": {
            "totalBytes": 181375044064,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 4203.68,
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
              "gpuMs": 2303.739,
              "peakGpuMemoryBytes": 19227672823,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1168.838,
              "peakGpuMemoryBytes": 17730650953,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 2816.866,
              "peakGpuMemoryBytes": 22452910005,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 1962.069,
              "peakGpuMemoryBytes": 5660658984,
              "failureCode": null
            },
            {
              "queryId": "Q07",
              "gpuMs": 3514.767,
              "peakGpuMemoryBytes": 23154725617,
              "failureCode": null
            },
            {
              "queryId": "Q08",
              "gpuMs": 2694.931,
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
              "gpuMs": 3278.531,
              "peakGpuMemoryBytes": 23954731724,
              "failureCode": null
            },
            {
              "queryId": "Q11",
              "gpuMs": 343.257,
              "peakGpuMemoryBytes": 22268120864,
              "failureCode": null
            },
            {
              "queryId": "Q12",
              "gpuMs": 2855.101,
              "peakGpuMemoryBytes": 24813867197,
              "failureCode": null
            },
            {
              "queryId": "Q13",
              "gpuMs": 1691.626,
              "peakGpuMemoryBytes": 14667305960,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 1768.567,
              "peakGpuMemoryBytes": 16189678139,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 2206.6,
              "peakGpuMemoryBytes": 7408047841,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 433.12,
              "peakGpuMemoryBytes": 15412239751,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 4917.952,
              "peakGpuMemoryBytes": 18740957253,
              "failureCode": null
            },
            {
              "queryId": "Q18",
              "gpuMs": 2836.931,
              "peakGpuMemoryBytes": 24254785763,
              "failureCode": null
            },
            {
              "queryId": "Q19",
              "gpuMs": 2281.666,
              "peakGpuMemoryBytes": 9252540800,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 2929.039,
              "peakGpuMemoryBytes": 17785708991,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 4116.437,
              "peakGpuMemoryBytes": 25568350925,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 477.404,
              "peakGpuMemoryBytes": 15834983687,
              "failureCode": null
            }
          ]
        },
        {
          "limitBytes": 17179869184,
          "completedCount": 15,
          "gpuTotalMs": null,
          "maxPeakGpuMemoryBytes": 16735293728,
          "pageCache": {
            "totalBytes": 181375044064,
            "residentFractionBefore": 1.0,
            "residentFractionAfter": 1.0
          },
          "rows": [
            {
              "queryId": "Q01",
              "gpuMs": 4749.161,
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
              "gpuMs": 2618.411,
              "peakGpuMemoryBytes": 12731056044,
              "failureCode": null
            },
            {
              "queryId": "Q04",
              "gpuMs": 1202.492,
              "peakGpuMemoryBytes": 12134984442,
              "failureCode": null
            },
            {
              "queryId": "Q05",
              "gpuMs": 3443.518,
              "peakGpuMemoryBytes": 16735293728,
              "failureCode": null
            },
            {
              "queryId": "Q06",
              "gpuMs": 2287.504,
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
              "gpuMs": 2801.202,
              "peakGpuMemoryBytes": 15217775839,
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
              "gpuMs": 1826.466,
              "peakGpuMemoryBytes": 10582867366,
              "failureCode": null
            },
            {
              "queryId": "Q14",
              "gpuMs": 2032.51,
              "peakGpuMemoryBytes": 11093937330,
              "failureCode": null
            },
            {
              "queryId": "Q15",
              "gpuMs": 2421.114,
              "peakGpuMemoryBytes": 5999236463,
              "failureCode": null
            },
            {
              "queryId": "Q16",
              "gpuMs": 435.774,
              "peakGpuMemoryBytes": 16117829356,
              "failureCode": null
            },
            {
              "queryId": "Q17",
              "gpuMs": 5471.349,
              "peakGpuMemoryBytes": 14493718260,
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
              "gpuMs": 2657.2,
              "peakGpuMemoryBytes": 7982922976,
              "failureCode": null
            },
            {
              "queryId": "Q20",
              "gpuMs": 3203.125,
              "peakGpuMemoryBytes": 15215395064,
              "failureCode": null
            },
            {
              "queryId": "Q21",
              "gpuMs": 4778.801,
              "peakGpuMemoryBytes": 16586163330,
              "failureCode": null
            },
            {
              "queryId": "Q22",
              "gpuMs": 478.012,
              "peakGpuMemoryBytes": 14427911933,
              "failureCode": null
            }
          ]
        }
      ]
    }
  ]
} as const satisfies { datasets: readonly { rows: readonly TpchBenchmarkRow[]; memoryLimits: readonly TpchMemoryLimit[]; [key: string]: unknown }[]; [key: string]: unknown };
