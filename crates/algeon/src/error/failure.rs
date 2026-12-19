use std::{error::Error as StdError, fmt, sync::Arc};

use datafusion::common::DataFusionError;

use super::{
    DataFusionErrorExt, Error, ErrorCode, ErrorKind, ErrorStatus, FailedStatement, classify,
    client::{datafusion_failure_sentence, embedded_message},
    sanitize_log_text,
};
use crate::attempt::{AttemptRetryAdvice, QueryAttemptReport};

/// Application result for setup, query execution and shutdown. Both adapter
/// and DataFusion errors propagate with `?` without erasing their sources.
pub type QueryResult<T> = std::result::Result<T, QueryFailure>;

/// A failed embedded operation and, if it ran as a [`crate::Query`], its
/// sealed report. The original DataFusion error remains the source, even
/// when Algeon classifies it for presentation.
///
/// `Display` and `Debug` omit caller detail, raw facts and the source chain.
/// Use [`Self::client_message`] for the submitting caller, not for logs.
pub struct QueryFailure {
    source: DataFusionError,
    report: Option<Arc<QueryAttemptReport>>,
}

impl QueryFailure {
    pub(crate) fn with_report(source: DataFusionError, report: Arc<QueryAttemptReport>) -> Self {
        Self { source, report: Some(report) }
    }

    /// The original framework error, including any DataFusion context or collection.
    pub fn datafusion_error(&self) -> &DataFusionError {
        &self.source
    }

    /// The first adapter identity, or `None` for a plain DataFusion error or
    /// when the bounded search found none. See [`Error::find`].
    pub fn algeon_error(&self) -> Option<&Error> {
        self.source.find_algeon_error()
    }

    /// Adapter code when present, otherwise the classification of the
    /// DataFusion source without statement-specific Flight SQL context.
    pub fn code(&self) -> ErrorCode {
        classify(&self.source, FailedStatement::Other)
    }

    /// Coarse category derived from [`Self::code`].
    pub fn kind(&self) -> ErrorKind {
        self.code().kind()
    }

    /// Source condition, not permission to retry. See [`Self::retry_advice`].
    pub fn status(&self) -> ErrorStatus {
        self.code().status()
    }

    /// Actionable text for the caller who submitted the query. May include
    /// SQL tokens and schema names, but not arbitrary facts or source chains.
    pub fn client_message(&self) -> String {
        embedded_message(&self.source)
    }

    /// Sealed report for a started query. Setup errors, rejected starts and
    /// errors converted directly with `?` have no report.
    pub fn report(&self) -> Option<&Arc<QueryAttemptReport>> {
        self.report.as_ref()
    }

    /// The report's recovery action and prerequisite, never inferred from
    /// status. `None` means there is no sealed report on this failure.
    pub fn retry_advice(&self) -> Option<AttemptRetryAdvice> {
        self.report().map(|report| report.retry_advice)
    }
}

impl From<DataFusionError> for QueryFailure {
    fn from(source: DataFusionError) -> Self {
        Self { source, report: None }
    }
}

impl From<Error> for QueryFailure {
    fn from(error: Error) -> Self {
        Self::from(DataFusionError::from(error))
    }
}

impl StdError for QueryFailure {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(&self.source)
    }
}

impl fmt::Display for QueryFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.algeon_error() {
            Some(error) => {
                write!(formatter, "{} at {}: {}", error.code(), error.operation(), sanitize_log_text(error.message()))
            },
            None => {
                let code = self.code();
                write!(formatter, "{code}: {}", datafusion_failure_sentence(code))
            },
        }
    }
}

impl fmt::Debug for QueryFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, formatter)
    }
}
