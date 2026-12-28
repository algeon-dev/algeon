//! Errors of statements that run with bound parameter values.
//!
//! Binding turns a parameter value into a literal of the plan. The plan's
//! expressions show it, and DataFusion, Arrow and the regex engine quote it in
//! their messages, also after constant folding changed it. Only text that
//! Algeon, a RAPIDS library or object storage wrote stays in such an error.

use std::{error::Error as StdError, fmt, io::Error as IoError};

use datafusion::{common::DataFusionError, object_store::Error as ObjectStoreError};
use query_planning::error::QueryError;

use super::{ClientDetail, Error, MAX_SOURCE_CHAIN_DEPTH, diagnostic_error_message, rapids_error_message};

/// Stands for the omitted text, in the source chain and in the client message.
const OMITTED_TEXT: &str = "the underlying message is omitted because it can quote a bound parameter value; run the query with the values written in the SQL to see it";

/// Facts of a solver that did not converge. `iterations` equals the
/// `max_iterations` option when the solver reached that limit.
const SOLVER_OPTION_FACTS: [&str; 3] = ["iterations", "max_iterations", "tolerance"];

/// A source error reduced to its message.
#[derive(Debug)]
struct RetainedSource {
    message: String,
    source: Option<Box<Self>>,
}

impl fmt::Display for RetainedSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl StdError for RetainedSource {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_deref().map(|source| source as &(dyn StdError + 'static))
    }
}

impl Error {
    /// This error without the texts that can quote a bound parameter value.
    /// The code, the messages of Algeon's own errors and the facts other than
    /// solver options stay.
    pub(crate) fn without_bound_values(&self) -> Self {
        let mut error = self.clone_with_message(self.message());
        for key in SOLVER_OPTION_FACTS {
            error.facts.remove(key);
        }
        error.source = retained_sources(self.source_error()).map(|source| Box::new(source) as _);
        let Some(details) = error.details.as_mut() else {
            return error;
        };
        details.plan_blocking = details.masked_plan_blocking.take();
        let masked = details
            .plan_blocking
            .as_ref()
            .map(|blocking| ClientDetail::BlockingSubject { text: blocking.text().to_string() });
        let mut omitted = false;
        details.client_detail = match details.client_detail.take() {
            Some(ClientDetail::BlockingSubject { .. }) => masked,
            // An unresolved column can be the name of an expression.
            Some(
                ClientDetail::DataFusionText { .. }
                | ClientDetail::ColumnReference { .. }
                | ClientDetail::RepeatedFunctionCall { .. },
            ) => {
                omitted = true;
                None
            },
            // An unprojected ORDER BY key is an expression, not a column name.
            Some(ClientDetail::OrderingKey { .. }) => None,
            schema_detail => schema_detail,
        };
        if omitted { error.with_fact("remedy", OMITTED_TEXT) } else { error }
    }
}

fn retained_sources(mut current: Option<&(dyn StdError + 'static)>) -> Option<RetainedSource> {
    let mut messages = Vec::new();
    let mut omitted = false;
    for _ in 0..MAX_SOURCE_CHAIN_DEPTH {
        let Some(error) = current else { break };
        if quotes_no_statement_value(error) {
            messages.push(diagnostic_error_message(error));
        } else if !matches!(error.downcast_ref(), Some(DataFusionError::External(_) | DataFusionError::Shared(_))) {
            omitted = true;
        }
        current = error.source();
    }
    if omitted || current.is_some() {
        messages.push(OMITTED_TEXT.to_string());
    }
    messages
        .into_iter()
        .rev()
        .fold(None, |source, message| Some(RetainedSource { message, source: source.map(Box::new) }))
}

/// Errors whose text names columns, options, files and sizes. Any other type
/// is taken to quote values.
fn quotes_no_statement_value(error: &(dyn StdError + 'static)) -> bool {
    error.is::<Error>()
        || error.is::<QueryError>()
        || error.is::<ObjectStoreError>()
        || rapids_error_message(error).is_some()
        // An operating system error carries no caller text; other I/O errors can wrap one.
        || error.downcast_ref::<IoError>().is_some_and(|error| error.raw_os_error().is_some())
}
