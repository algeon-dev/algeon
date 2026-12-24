//! Calls and cache lookups of GPU table functions, counted per function.
//!
//! Function names and error codes are `&'static str` values from the
//! frontend's function catalog and error registry. Text from a statement cannot
//! become a label.

use std::{collections::BTreeMap, thread, time::Instant};

use query_planning::error::QueryErrorCode;
use serde::Serialize;

use super::{
    backend_fault::BackendFaultSignal,
    backend_metrics::{BackendHistogramSnapshot, BackendMetricsStore, HistogramState},
};
use crate::metrics::BACKEND_FUNCTION_DURATION_BUCKETS_NS;

/// Label value of `error.code` on a call that did not fail.
const NO_ERROR_CODE: &str = "none";
/// `error.code` of a call whose thread unwound before it reported an outcome.
const UNWOUND_ERROR_CODE: &str = QueryErrorCode::Internal.as_str();
/// `error.code` of a call that was cut off because no GPU can recover.
const DEVICE_FAULT_ERROR_CODE: &str = QueryErrorCode::DeviceFault.as_str();
/// `error.code` of a call that could not release what it held on the device.
const CLEANUP_FAILED_ERROR_CODE: &str = QueryErrorCode::CleanupFailed.as_str();

/// How one GPU table function call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFunctionCallOutcome {
    /// The function returned its result.
    Ok,
    /// The call failed with the named stable error code.
    Error(&'static str),
    /// The caller cancelled the call, its deadline expired, or its execution
    /// was dropped before it finished.
    Cancelled,
}

impl GpuFunctionCallOutcome {
    /// The outcome of a call dropped before it reported one: cancelled, or a
    /// failure with `internal` while its thread unwinds.
    #[doc(hidden)]
    pub fn abandoned() -> Self {
        if thread::panicking() { Self::Error(UNWOUND_ERROR_CODE) } else { Self::Cancelled }
    }

    /// Stable `call.outcome` label value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error(_) => "error",
            Self::Cancelled => "cancelled",
        }
    }

    /// Stable `error.code` label value, `none` unless the call failed.
    pub const fn error_code(self) -> &'static str {
        match self {
            Self::Error(code) => code,
            Self::Ok | Self::Cancelled => NO_ERROR_CODE,
        }
    }

    const fn duration_index(self) -> usize {
        match self {
            Self::Ok => 0,
            Self::Error(_) => 1,
            Self::Cancelled => 2,
        }
    }
}

/// A cache whose lookups are counted per GPU table function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFunctionCache {
    /// Resident cuVS indexes.
    VectorIndex,
    /// Resident cuGraph graphs.
    ResidentGraph,
    /// Parsed forest models.
    ForestModel,
}

impl GpuFunctionCache {
    /// Every cache in export order.
    pub const ALL: [Self; 3] = [Self::VectorIndex, Self::ResidentGraph, Self::ForestModel];

    /// Stable `cache.kind` label value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VectorIndex => "vector_index",
            Self::ResidentGraph => "resident_graph",
            Self::ForestModel => "forest_model",
        }
    }

    /// The outcomes a lookup in this cache can have. Their counts add up to
    /// the number of lookups.
    pub const fn outcomes(self) -> &'static [GpuCacheOutcome] {
        match self {
            Self::VectorIndex => {
                &[GpuCacheOutcome::Hit, GpuCacheOutcome::Loaded, GpuCacheOutcome::Built, GpuCacheOutcome::Bypass]
            },
            Self::ResidentGraph => &[GpuCacheOutcome::Hit, GpuCacheOutcome::Built, GpuCacheOutcome::Bypass],
            Self::ForestModel => &[GpuCacheOutcome::Hit, GpuCacheOutcome::Miss],
        }
    }
}

/// The outcome of one cache lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuCacheOutcome {
    /// The cache held the entry.
    Hit,
    /// The entry was absent from the device and was read from its directory on
    /// disk.
    Loaded,
    /// The call built the entry and the cache retained it.
    Built,
    /// The call ran without an entry the cache retains.
    Bypass,
    /// The entry was absent and had to be loaded.
    Miss,
}

impl GpuCacheOutcome {
    const COUNT: usize = 5;

    /// Stable `cache.outcome` label value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Loaded => "loaded",
            Self::Built => "built",
            Self::Bypass => "bypass",
            Self::Miss => "miss",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Hit => 0,
            Self::Built => 1,
            Self::Bypass => 2,
            Self::Miss => 3,
            Self::Loaded => 4,
        }
    }
}

/// Counters of one GPU table function.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct GpuFunctionMetricsSnapshot {
    /// Calls that returned a result.
    pub ok_calls: u64,
    /// Calls that were cancelled.
    pub cancelled_calls: u64,
    /// Failed calls by stable error code.
    pub failed_calls: BTreeMap<&'static str, u64>,
    /// Rows the calls read from their input relations.
    pub input_rows: u64,
    /// Rows the calls returned.
    pub output_rows: u64,
    durations: [BackendHistogramSnapshot; 3],
    cache_lookups: [[u64; GpuCacheOutcome::COUNT]; GpuFunctionCache::ALL.len()],
}

impl GpuFunctionMetricsSnapshot {
    /// Durations of the calls with the same `call.outcome` as `outcome`, over
    /// every error code for [`GpuFunctionCallOutcome::Error`].
    pub fn durations(&self, outcome: GpuFunctionCallOutcome) -> BackendHistogramSnapshot {
        self.durations[outcome.duration_index()]
    }

    /// Lookups in `cache` with `outcome`.
    pub fn cache_lookups(&self, cache: GpuFunctionCache, outcome: GpuCacheOutcome) -> u64 {
        self.cache_lookups[cache as usize][outcome.index()]
    }

    /// Whether this function has looked anything up in `cache`.
    pub(super) fn uses_cache(&self, cache: GpuFunctionCache) -> bool {
        self.cache_lookups[cache as usize].iter().any(|count| *count != 0)
    }

    /// Whether any call of this function has ended.
    pub(super) fn has_calls(&self) -> bool {
        self.ok_calls != 0 || self.cancelled_calls != 0 || !self.failed_calls.is_empty()
    }
}

#[derive(Debug, Default)]
pub(super) struct FunctionState {
    ok_calls: u64,
    cancelled_calls: u64,
    failed_calls: BTreeMap<&'static str, u64>,
    input_rows: u64,
    output_rows: u64,
    durations: [HistogramState; 3],
    cache_lookups: [[u64; GpuCacheOutcome::COUNT]; GpuFunctionCache::ALL.len()],
}

impl FunctionState {
    fn record_call(&mut self, outcome: GpuFunctionCallOutcome, elapsed_ns: u64, input_rows: u64, output_rows: u64) {
        let calls = match outcome {
            GpuFunctionCallOutcome::Ok => &mut self.ok_calls,
            GpuFunctionCallOutcome::Error(code) => self.failed_calls.entry(code).or_default(),
            GpuFunctionCallOutcome::Cancelled => &mut self.cancelled_calls,
        };
        *calls = calls.saturating_add(1);
        self.input_rows = self.input_rows.saturating_add(input_rows);
        self.output_rows = self.output_rows.saturating_add(output_rows);
        self.durations[outcome.duration_index()].record(elapsed_ns, &BACKEND_FUNCTION_DURATION_BUCKETS_NS);
    }

    pub(super) fn snapshot(&self) -> GpuFunctionMetricsSnapshot {
        GpuFunctionMetricsSnapshot {
            ok_calls: self.ok_calls,
            cancelled_calls: self.cancelled_calls,
            failed_calls: self.failed_calls.clone(),
            input_rows: self.input_rows,
            output_rows: self.output_rows,
            durations: self.durations.map(HistogramState::snapshot),
            cache_lookups: self.cache_lookups,
        }
    }
}

/// Records GPU table function calls and cache lookups on one backend. Read
/// them from [`BackendMetricsSnapshot::functions`](super::BackendMetricsSnapshot::functions).
#[derive(Debug, Clone)]
pub struct GpuFunctionMetrics {
    store: BackendMetricsStore,
    fault: BackendFaultSignal,
}

impl GpuFunctionMetrics {
    pub(super) fn new(store: BackendMetricsStore, fault: BackendFaultSignal) -> Self {
        Self { store, fault }
    }

    /// Starts timing one call of `function`, its catalog name.
    pub fn start_call(&self, function: &'static str) -> GpuFunctionCall {
        GpuFunctionCall { metrics: self.clone(), function, started: Instant::now(), finished: false }
    }

    /// Counts one lookup that a call or the planning of `function` made.
    pub fn record_cache_lookup(&self, function: &'static str, cache: GpuFunctionCache, outcome: GpuCacheOutcome) {
        self.store.record_function(function, |state| {
            let count = &mut state.cache_lookups[cache as usize][outcome.index()];
            *count = count.saturating_add(1);
        });
    }
}

/// One running GPU table function call. Dropping it without
/// [`Self::finish`] counts a cancelled call, or a failed one during an unwind.
#[derive(Debug)]
pub struct GpuFunctionCall {
    metrics: GpuFunctionMetrics,
    function: &'static str,
    started: Instant,
    finished: bool,
}

impl GpuFunctionCall {
    /// Counts the call with its outcome and row counts, and returns the
    /// outcome it was counted with and its duration in nanoseconds.
    ///
    /// The two outcomes differ on a backend that can no longer run GPU work,
    /// for a call that was cancelled or could not clean up: that fault cut
    /// the call off, so it counts as a failure with `device_fault`.
    pub fn finish(
        mut self,
        outcome: GpuFunctionCallOutcome,
        input_rows: u64,
        output_rows: u64,
    ) -> (GpuFunctionCallOutcome, u64) {
        self.finished = true;
        self.record(outcome, input_rows, output_rows)
    }

    /// Ends a call that the caller will start again, without counting it.
    pub fn discard(mut self) {
        self.finished = true;
    }

    fn record(
        &self,
        outcome: GpuFunctionCallOutcome,
        input_rows: u64,
        output_rows: u64,
    ) -> (GpuFunctionCallOutcome, u64) {
        let outcome = match outcome {
            GpuFunctionCallOutcome::Cancelled | GpuFunctionCallOutcome::Error(CLEANUP_FAILED_ERROR_CODE)
                if self.metrics.fault.fault().is_some() =>
            {
                GpuFunctionCallOutcome::Error(DEVICE_FAULT_ERROR_CODE)
            },
            outcome => outcome,
        };
        let elapsed_ns = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.metrics
            .store
            .record_function(self.function, |state| state.record_call(outcome, elapsed_ns, input_rows, output_rows));
        (outcome, elapsed_ns)
    }
}

impl Drop for GpuFunctionCall {
    fn drop(&mut self) {
        if !self.finished {
            self.record(GpuFunctionCallOutcome::abandoned(), 0, 0);
        }
    }
}
