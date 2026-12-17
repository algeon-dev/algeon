use query_planning::triage::{TriageCode, TriageSeverity, TriageSignal, TriageSummary, TriageVerdict};

use crate::metrics::QueryMetrics;

impl QueryMetrics {
    pub(crate) fn triage_summary(&self) -> TriageSummary {
        let mut signals = Vec::new();
        if self.retry_resource_exhausted_count > 0 {
            signals.push(TriageSignal::new(
                TriageSeverity::Warning,
                TriageCode::ResourceExhausted,
                format!("{} allocation(s) were rejected at the query memory cap", self.retry_resource_exhausted_count),
            ));
        }
        let verdict = if signals.is_empty() { TriageVerdict::Healthy } else { TriageVerdict::Degraded };
        TriageSummary::new(verdict, signals)
    }
}
