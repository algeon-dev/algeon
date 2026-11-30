use std::{sync::Arc, time::Duration};

use arrow::datatypes::{DataType, Field, Schema};
use query_planning::error::{MemoryFailure, MemoryUsage, QueryError, QueryErrorCode};
use support::{
    filtered_global_q09_like_spec, filtered_global_tpcds_q09_sf100_spec, filtered_grouped_q09_like_spec,
    source_adjacent_group_key_evidence,
};

use super::{
    filtered_global::{
        FilteredGlobalSegmentRuntimeStats, record_filtered_global_segmented_failure,
        select_filtered_global_aggregate_strategy,
    },
    filtered_grouped::select_filtered_grouped_aggregate_strategy,
    *,
};

mod filtered_strategy;
mod support;
