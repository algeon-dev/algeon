use std::{fmt::Write, fs, path::Path, time::Duration};

use datafusion::{common::DataFusionError, physical_plan::displayable};
use query_runtime::observability::write_runtime_observation_jsonl;

use super::{
    DataFusionResult,
    execution::{ObservationCapture, PlannedNativeQuery, TimedNativeQueryRun, TimedQueryRun},
    plan_error,
};

const SAMPLES_HEADER: &str = "sample\tcpu_setup_ms\tcpu_planning_ms\tcpu_execution_ms\tcpu_wall_ms\tnative_setup_ms\tnative_planning_ms\tnative_execution_ms\tnative_wall_ms\tnative_iteration_wall_ms\n";

/// The native execution of a query whose runtime observation the artifact
/// directory keeps. Each has its own file name, so a query that fails after
/// its first measured iteration leaves both files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObservedExecution {
    /// The first measured iteration, which succeeded.
    FirstMeasured,
    /// The warm-up or measured iteration whose failure ended the query's native run.
    Failed,
}

impl ObservedExecution {
    fn file_name(self, query_id: &str) -> String {
        match self {
            Self::FirstMeasured => format!("{query_id}.observation.jsonl"),
            Self::Failed => format!("{query_id}.failed.observation.jsonl"),
        }
    }
}

/// An observation to write once backend shutdown has sealed every attempt.
#[derive(Debug)]
pub(super) struct PendingObservation {
    pub(super) query_id: String,
    pub(super) execution: ObservedExecution,
    pub(super) capture: ObservationCapture,
}

impl PendingObservation {
    /// Writes the captured observation into `dir`. The first measured
    /// observation must exist and be complete. A failed execution's
    /// observation is written as sealed, with its losses in the footer, and is
    /// absent when the attempt could not begin; neither case may replace the
    /// report row that carries the query's failure.
    pub(super) fn write(self, dir: &Path) -> DataFusionResult<()> {
        let Self { query_id, execution, capture } = self;
        let first_measured = execution == ObservedExecution::FirstMeasured;
        let captured =
            capture.lock().map_err(|_| plan_error("benchmark observation capture lock was poisoned"))?.take();
        let Some(observation) = captured else {
            return if first_measured {
                Err(plan_error(format!("{query_id} measured execution did not seal an observation")))
            } else {
                Ok(())
            };
        };
        let footer = observation.footer();
        if first_measured && (!footer.complete || footer.truncated || footer.degraded || footer.counter_overflow) {
            return Err(DataFusionError::Execution(format!("{query_id} measured runtime observation is incomplete")));
        }
        let mut bytes = Vec::new();
        write_runtime_observation_jsonl(&observation, &mut bytes)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        fs::write(dir.join(execution.file_name(&query_id)), bytes)
            .map_err(|error| DataFusionError::External(Box::new(error)))
    }
}

pub(super) fn write_measured_plan(
    dir: &Path,
    query_id: &str,
    planned: &PlannedNativeQuery,
    measured_planning: Duration,
) -> DataFusionResult<()> {
    let observation_name = ObservedExecution::FirstMeasured.file_name(query_id);
    let text = format!(
        "source=first_measured_execution\nmeasured_physical_planning_ms={:.3}\nruntime_observation_file={observation_name}\n\nphysical_plan:\n{}\n\nplanning_row:\n{:#?}\n",
        milliseconds(measured_planning),
        displayable(planned.plan.as_ref()).indent(true),
        planned.planning_row,
    );
    fs::write(dir.join(format!("{query_id}.plan.txt")), text)
        .map_err(|error| DataFusionError::External(Box::new(error)))
}

pub(super) fn write_samples(
    dir: &Path,
    query_id: &str,
    cpu: Option<&TimedQueryRun>,
    native: Option<&TimedNativeQueryRun>,
) -> DataFusionResult<()> {
    let mut output = String::from(SAMPLES_HEADER);
    let sample_count =
        cpu.map_or(0, |run| run.execution_samples.len()).max(native.map_or(0, |run| run.execution_samples.len()));
    let cpu_wall = cpu.map(TimedQueryRun::wall_samples);
    let native_wall = native.map(TimedNativeQueryRun::wall_samples);
    let cell = |samples: Option<&Vec<Duration>>, index: usize| {
        samples
            .and_then(|samples| samples.get(index))
            .map(|duration| format!("{:.3}", milliseconds(*duration)))
            .unwrap_or_default()
    };
    for index in 0..sample_count {
        let _ = writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            index + 1,
            cell(cpu.map(|run| &run.setup_samples), index),
            cell(cpu.map(|run| &run.planning_samples), index),
            cell(cpu.map(|run| &run.execution_samples), index),
            cell(cpu_wall.as_ref(), index),
            cell(native.map(|run| &run.setup_samples), index),
            cell(native.map(|run| &run.planning_samples), index),
            cell(native.map(|run| &run.execution_samples), index),
            cell(native_wall.as_ref(), index),
            cell(native.map(|run| &run.iteration_wall_samples), index),
        );
    }
    fs::write(dir.join(format!("{query_id}.samples.tsv")), output)
        .map_err(|error| DataFusionError::External(Box::new(error)))
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}
