use std::error::Error as StdError;

use algeon_datafusion::{AlgeonGpuBackend, Error, ErrorCode, QueryFailure, QueryResult, error::ClientDetail};
use datafusion::common::DataFusionError;

#[test]
fn setup_errors_propagate_without_creating_retry_evidence() {
    fn validate() -> QueryResult<()> {
        AlgeonGpuBackend::builder().with_exclusive_device(0).with_exclusive_device(0).validate()?;
        Ok(())
    }

    let failure = validate().unwrap_err();
    assert_eq!(failure.code(), ErrorCode::InvalidConfiguration);
    assert!(failure.retry_advice().is_none());
    assert!(failure.algeon_error().unwrap().native_error().is_some());
}

#[test]
fn wrapped_adapter_failure_keeps_caller_detail_separate_from_diagnostics() {
    let adapter = Error::new(ErrorCode::FinalPlanRequirementUnsatisfied, "test.plan", "unsupported column")
        .with_client_detail(ClientDetail::UnsupportedColumn {
            name: "private_field".to_string(),
            data_type: "List(Int64)".to_string(),
            role: "projected",
        })
        .with_fact("raw", "private_fact");
    let collection = DataFusionError::Collection(vec![
        DataFusionError::Plan("private_sql".to_string()),
        DataFusionError::from(adapter),
    ]);
    let failure = QueryFailure::from(DataFusionError::Context("private_context".to_string(), Box::new(collection)));
    assert!(matches!(failure.datafusion_error(), DataFusionError::Context(_, _)));
    assert!(failure.source().unwrap().is::<DataFusionError>());
    assert_eq!(failure.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
    assert_eq!(Error::find(&failure).unwrap().fact_value("raw"), Some("private_fact"));
    assert!(failure.client_message().contains("private_field"));
    assert!(!failure.client_message().contains("private_fact"));
    assert!(!format!("{failure} {failure:?}").contains("private_"));
}

#[test]
fn foreign_internal_failures_do_not_disclose_sources_or_refer_to_flight() {
    let failure = QueryFailure::from(DataFusionError::Execution("private_path".to_string()));
    assert!(failure.algeon_error().is_none());
    assert_eq!(failure.code(), ErrorCode::Internal);
    assert!(!failure.client_message().contains("GetQueryStats"));
    assert!(!format!("{failure} {failure:?} {}", failure.client_message()).contains("private_path"));
}
