use std::{sync::Arc, time::Instant};

use arrow_flight::{Result as FlightResult, sql::metadata::GetCatalogsBuilder};
use datafusion::execution::SessionState;
use futures::stream::{iter, once, unfold};
use prost::bytes::Bytes;
use tokio::task::spawn_blocking;

use super::{
    ActionCancelQueryRequest, ActionCancelQueryResult, ActionClosePreparedStatementRequest,
    ActionCreatePreparedStatementRequest, ActionCreatePreparedStatementResult, BoxStream, CapturedError,
    CommandGetCatalogs, CommandGetCrossReference, CommandGetDbSchemas, CommandGetExportedKeys, CommandGetImportedKeys,
    CommandGetPrimaryKeys, CommandGetSqlInfo, CommandGetTableTypes, CommandGetTables, CommandPreparedStatementQuery,
    CommandPreparedStatementUpdate, CommandStatementQuery, CommandStatementUpdate, CoordinatorReportHandoffTerminal,
    DataFusionError, DatafusionAlgeonFlightSqlService, DoPutPreparedStatementResult, Error, ErrorCode,
    FLIGHT_SQL_CANCEL_RESULT_CANCELLING, FLIGHT_SQL_CANCEL_RESULT_NOT_CANCELLABLE, FailedStatement, FlightDescriptor,
    FlightEndpoint, FlightInfo, FlightService, FlightSqlService, GET_ADMISSION_STATS_ACTION,
    GET_QUERY_RUNTIME_ARTIFACT_ACTION, GET_QUERY_STATS_ACTION, GET_QUERY_STATS_SUMMARY_ACTION, GetDbSchemasBuilder,
    GetTablesBuilder, HandshakeRequest, HandshakeResponse, Instrument, LogicalPlan, Message, Owner,
    PeekableFlightDataStream, PreparedStatementEntry, ProstMessageExt, QueryPlanningLease, QueryStatsView, Request,
    Response, Schema, SqlInfo, StatementExecutionDomain, StatementParameters, StatementTicketKind, Status, Streaming,
    Ticket, TicketStatementQuery, TryStreamExt, UpdateStatementKind, adapter_error_to_status_and_capture,
    arrow_error_to_status_and_capture, arrow_error_to_status_for_operation, arrow_flight_error_to_status_for_operation,
    attach_query_response_metadata, build_table_types_batch, coverage_schema, datafusion_error_to_status_and_capture,
    empty_foreign_keys_batch, empty_primary_keys_batch, encode_flight_data_stream, flight_result_schema,
    flight_sql_foreign_keys_schema, flight_sql_primary_keys_schema, flight_sql_table_types_schema,
    flight_sql_transactions_unsupported_error, forest_model_digests, handle_handshake, has_placeholders,
    log_statement_status, metadata_flight_info, metadata_record_batch_stream, parse_explain_gpu,
    placeholders_not_accepted, read_parameter_rows, reject_ddl_placeholders, request_correlation_id,
    schema_to_ipc_bytes, sql_info_data, status_with_query_id_and_correlation_id, tracing_correlation_id,
};
use crate::{
    gpu_functions::plan_statement,
    server::{attempt::AttemptOptions, error::adapter_error_to_status},
};

#[tonic::async_trait]
impl FlightSqlService for DatafusionAlgeonFlightSqlService {
    type FlightService = Self;

    async fn do_handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<Response<BoxStream<'static, Result<HandshakeResponse, Status>>>, Status> {
        handle_handshake(&self.auth, request).await
    }

    async fn get_flight_info_statement(
        &self,
        query: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let sql = query.query;
        let parsed_statement = self.parse_flight_statement(&sql);
        let execution_domain = parsed_statement
            .as_ref()
            .map_or(StatementExecutionDomain::Data, |statement| self.classify_statement_candidate(statement));
        let registration = if query.transaction_id.is_some() || execution_domain == StatementExecutionDomain::Metadata {
            self.register_new_query(sql.clone(), correlation_id.clone())
        } else {
            self.register_new_attempt_query(sql.clone(), correlation_id.clone())
        };
        let (query_id, mut planning_lease) = registration.map_err(|(query_id, status)| {
            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
        })?;
        self.ownership.insert(query_id.clone(), caller);
        let query_span =
            DatafusionAlgeonFlightSqlService::query_span(&query_id, correlation_id.as_deref(), "get_flight_info");
        let _query_enter = query_span.enter();
        let planning_started_at = Instant::now();
        tracing::info!(
            query_id,
            correlation_id = tracing_correlation_id(correlation_id.as_deref()),
            "planning Flight SQL statement"
        );
        if query.transaction_id.is_some() {
            let (status, captured) = adapter_error_to_status_and_capture(flight_sql_transactions_unsupported_error());
            let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
            log_statement_status(&query_id, "planning", planning_started_at, &status);
            planning_lease.fail("planning", captured);
            return Err(status);
        }
        let explain_gpu = match parse_explain_gpu(&sql) {
            Ok(statement) => statement,
            Err(error) => {
                let attempt = match self.begin_attempt(AttemptOptions {
                    query_id: Some(query_id.clone()),
                    trace_context: correlation_id.clone(),
                    observation: planning_lease.observation_config(),
                    ..AttemptOptions::default()
                }) {
                    Ok(attempt) => attempt,
                    Err(begin_error) => {
                        self.coordinator.allow_missing_attempt_report(&query_id);
                        let (status, captured) = adapter_error_to_status_and_capture(begin_error);
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        log_statement_status(&query_id, "planning", planning_started_at, &status);
                        planning_lease.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                };
                if let Some(attempt) = attempt.as_ref() {
                    self.register_attempt_report_handoff(
                        attempt,
                        CoordinatorReportHandoffTerminal::planning(&planning_lease),
                    );
                    attempt.planning_failed_adapter(&error);
                }
                let (status, captured) = adapter_error_to_status_and_capture(error);
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                log_statement_status(&query_id, "planning", planning_started_at, &status);
                planning_lease.fail("planning", captured);
                return Err(status);
            },
        };
        // An entered span must not stay active across an await; `.instrument` carries it.
        drop(_query_enter);
        let descriptor = request.into_inner();
        let info_result = if let Some(explain_gpu) = explain_gpu {
            self.explain_gpu_flight_info(
                planning_lease,
                query_id.clone(),
                explain_gpu.inner_sql,
                explain_gpu.output_mode,
                correlation_id.clone(),
                descriptor,
                planning_started_at,
            )
        } else {
            self.statement_flight_info(
                planning_lease,
                query_id.clone(),
                sql.clone(),
                correlation_id.clone(),
                descriptor,
                planning_started_at,
                StatementTicketKind::Statement,
                None,
                parsed_statement,
                execution_domain,
                None,
                None,
            )
            .instrument(query_span.clone())
            .await
        };
        let info = match info_result {
            Ok(info) => info,
            Err(status) => {
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                log_statement_status(&query_id, "planning", planning_started_at, &status);
                return Err(status);
            },
        };
        let mut response = Response::new(info);
        attach_query_response_metadata(&mut response, &query_id, correlation_id.as_deref());
        Ok(response)
    }

    async fn get_flight_info_prepared_statement(
        &self,
        query: CommandPreparedStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let handle = match std::str::from_utf8(&query.prepared_statement_handle) {
            Ok(handle) => handle.to_string(),
            Err(error) => {
                let error = Error::new(
                    ErrorCode::InvalidRequest,
                    "algeon_datafusion.server.flight.get_flight_info_prepared_statement.handle",
                    format!("prepared statement handle is not valid UTF-8: {error}"),
                );
                return Err(record_non_attempt_failure(self, &correlation_id, error)?);
            },
        };
        self.ownership.authorize(&handle, &caller)?;
        let entry = match self.prepared_statements.get(&handle) {
            Some(entry) => entry,
            None => {
                let error = Error::new(
                    ErrorCode::ObjectNotFound,
                    "algeon_datafusion.server.flight.get_flight_info_prepared_statement.resolve",
                    format!("unknown prepared statement handle: {handle}"),
                );
                return Err(record_non_attempt_failure(self, &correlation_id, error)?);
            },
        };
        let sql = entry.sql.clone();
        let execution_domain = entry.execution_domain;
        // CreatePreparedStatement accepted this SQL, so a parse failure here is
        // only possible if the extension grammar changed underneath the handle.
        let explain_gpu = match parse_explain_gpu(&sql) {
            Ok(explain_gpu) => explain_gpu,
            Err(error) => return Err(record_non_attempt_failure(self, &correlation_id, error)?),
        };
        let registration = match execution_domain {
            StatementExecutionDomain::Metadata => self.register_new_query(sql.clone(), correlation_id.clone()),
            StatementExecutionDomain::Data => self.register_new_attempt_query(sql.clone(), correlation_id.clone()),
        };
        let (query_id, planning_lease) = registration.map_err(|(query_id, status)| {
            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
        })?;
        self.ownership.insert(query_id.clone(), caller);
        let query_span = DatafusionAlgeonFlightSqlService::query_span(
            &query_id,
            correlation_id.as_deref(),
            "get_flight_info_prepared_statement",
        );
        let _query_enter = query_span.enter();
        self.coordinator.set_sql(&query_id, sql.clone());

        let planning_started_at = Instant::now();
        tracing::info!(
            query_id,
            correlation_id = tracing_correlation_id(correlation_id.as_deref()),
            prepared_statement_handle = handle.as_str(),
            "planning Flight SQL prepared statement"
        );
        // An entered span must not stay active across an await; `.instrument` carries it.
        drop(_query_enter);
        let descriptor = request.into_inner();
        let info_result = if let Some(explain_gpu) = explain_gpu {
            self.explain_gpu_flight_info(
                planning_lease,
                query_id.clone(),
                explain_gpu.inner_sql,
                explain_gpu.output_mode,
                correlation_id.clone(),
                descriptor,
                planning_started_at,
            )
        } else {
            self.statement_flight_info(
                planning_lease,
                query_id.clone(),
                sql.clone(),
                correlation_id.clone(),
                descriptor,
                planning_started_at,
                StatementTicketKind::PreparedStatement,
                Some(handle.clone()),
                self.parse_prepared_statement(
                    &sql,
                    StatementTicketKind::PreparedStatement.create_logical_plan_operation(),
                )
                .map(|(statement, _parameter_count)| statement),
                execution_domain,
                Some(entry.forest_model_digests.clone()),
                entry.binding(),
            )
            .instrument(query_span.clone())
            .await
        };
        let info = match info_result {
            Ok(info) => info,
            Err(status) => {
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                log_statement_status(&query_id, "planning", planning_started_at, &status);
                return Err(status);
            },
        };
        let mut response = Response::new(info);
        attach_query_response_metadata(&mut response, &query_id, correlation_id.as_deref());
        Ok(response)
    }

    async fn get_flight_info_catalogs(
        &self,
        query: CommandGetCatalogs,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        // `CommandGetCatalogs` is a unit message; the builder produces a
        // static schema, and the (Copy) command is echoed back as the ticket.
        let schema = GetCatalogsBuilder::new().schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_schemas(
        &self,
        query: CommandGetDbSchemas,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = GetDbSchemasBuilder::from(query.clone()).schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_tables(
        &self,
        query: CommandGetTables,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = GetTablesBuilder::from(query.clone()).schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_table_types(
        &self,
        query: CommandGetTableTypes,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = flight_sql_table_types_schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_sql_info(
        &self,
        query: CommandGetSqlInfo,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let ticket = Ticket { ticket: query.as_any().encode_to_vec().into() };
        let endpoint = FlightEndpoint::new().with_ticket(ticket);
        let sql_info = sql_info_data()?;
        let info = FlightInfo::new()
            .try_with_schema(query.into_builder(&sql_info).schema().as_ref())
            .map_err(|error| {
                arrow_error_to_status_for_operation(
                    error,
                    "algeon_datafusion.server.flight.get_flight_info_sql_info.schema",
                    "failed to build Flight SQL SqlInfo FlightInfo schema",
                )
            })?
            .with_descriptor(descriptor)
            .with_endpoint(endpoint);
        Ok(Response::new(info))
    }

    async fn get_flight_info_primary_keys(
        &self,
        query: CommandGetPrimaryKeys,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = flight_sql_primary_keys_schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_exported_keys(
        &self,
        query: CommandGetExportedKeys,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = flight_sql_foreign_keys_schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_imported_keys(
        &self,
        query: CommandGetImportedKeys,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = flight_sql_foreign_keys_schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn get_flight_info_cross_reference(
        &self,
        query: CommandGetCrossReference,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.check_auth(&request)?;
        let descriptor = request.into_inner();
        let schema = flight_sql_foreign_keys_schema();
        Ok(Response::new(metadata_flight_info(query, descriptor, schema.as_ref())?))
    }

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let query_id = std::str::from_utf8(&ticket.statement_handle)
            .map_err(|error| Status::invalid_argument(error.to_string()))?
            .to_string();
        self.authorize_id(&request, &query_id)?;
        let request_correlation_id = request_correlation_id(&request)?;
        self.execute_ticket(query_id, request_correlation_id).await
    }

    async fn do_get_prepared_statement(
        &self,
        query: CommandPreparedStatementQuery,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let query_id = std::str::from_utf8(&query.prepared_statement_handle)
            .map_err(|error| Status::invalid_argument(error.to_string()))?
            .to_string();
        self.authorize_id(&request, &query_id)?;
        let request_correlation_id = request_correlation_id(&request)?;
        self.execute_ticket(query_id, request_correlation_id).await
    }

    async fn do_get_catalogs(
        &self,
        query: CommandGetCatalogs,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let mut builder = query.into_builder();
        for name in self.ctx.catalog_names() {
            builder.append(name);
        }
        let schema = builder.schema();
        let batch = builder.build().map_err(|error| {
            arrow_flight_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_catalogs.build",
                "failed to build Flight SQL catalogs metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            schema,
            batch,
            "algeon_datafusion.server.flight.do_get_catalogs.encode",
            "failed to encode Flight SQL catalogs metadata stream",
        )))
    }

    async fn do_get_schemas(
        &self,
        query: CommandGetDbSchemas,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let mut builder = GetDbSchemasBuilder::from(query);
        for catalog_name in self.ctx.catalog_names() {
            let Some(catalog) = self.ctx.catalog(&catalog_name) else {
                continue;
            };
            for schema_name in catalog.schema_names() {
                builder.append(&catalog_name, &schema_name);
            }
        }
        let schema = builder.schema();
        let batch = builder.build().map_err(|error| {
            arrow_flight_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_schemas.build",
                "failed to build Flight SQL schemas metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            schema,
            batch,
            "algeon_datafusion.server.flight.do_get_schemas.encode",
            "failed to encode Flight SQL schemas metadata stream",
        )))
    }

    async fn do_get_tables(
        &self,
        query: CommandGetTables,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let (schema, batch) = self.build_get_tables_response(query).await?;
        Ok(Response::new(metadata_record_batch_stream(
            schema,
            batch,
            "algeon_datafusion.server.flight.do_get_tables.encode",
            "failed to encode Flight SQL GetTables metadata stream",
        )))
    }

    async fn do_get_table_types(
        &self,
        _query: CommandGetTableTypes,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let batch = build_table_types_batch().map_err(|error| {
            arrow_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_table_types.build",
                "failed to build Flight SQL table-types metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            batch.schema(),
            batch,
            "algeon_datafusion.server.flight.do_get_table_types.encode",
            "failed to encode Flight SQL table-types metadata stream",
        )))
    }

    async fn do_get_sql_info(
        &self,
        query: CommandGetSqlInfo,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let sql_info = sql_info_data()?;
        let builder = query.into_builder(&sql_info);
        let schema = builder.schema();
        let batch = builder.build();
        let stream = encode_flight_data_stream(schema, once(async { batch })).map_err(|error| {
            arrow_flight_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_sql_info.encode",
                "failed to encode Flight SQL SqlInfo response",
            )
        });
        Ok(Response::new(Box::pin(stream)))
    }

    async fn do_get_primary_keys(
        &self,
        _query: CommandGetPrimaryKeys,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        // DataFusion's catalog does not carry primary-key constraints, so the
        // response is always an empty batch with the Flight SQL standard
        // schema. This lets clients (DataGrip, the Arrow Flight SQL JDBC
        // driver, ADBC) complete introspection without a UNIMPLEMENTED RPC
        // failure tearing down the session.
        let batch = empty_primary_keys_batch().map_err(|error| {
            arrow_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_primary_keys.build",
                "failed to build Flight SQL primary-keys metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            batch.schema(),
            batch,
            "algeon_datafusion.server.flight.do_get_primary_keys.encode",
            "failed to encode Flight SQL primary-keys metadata stream",
        )))
    }

    async fn do_get_exported_keys(
        &self,
        _query: CommandGetExportedKeys,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let batch = empty_foreign_keys_batch().map_err(|error| {
            arrow_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_exported_keys.build",
                "failed to build Flight SQL exported-keys metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            batch.schema(),
            batch,
            "algeon_datafusion.server.flight.do_get_exported_keys.encode",
            "failed to encode Flight SQL exported-keys metadata stream",
        )))
    }

    async fn do_get_imported_keys(
        &self,
        _query: CommandGetImportedKeys,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let batch = empty_foreign_keys_batch().map_err(|error| {
            arrow_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_imported_keys.build",
                "failed to build Flight SQL imported-keys metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            batch.schema(),
            batch,
            "algeon_datafusion.server.flight.do_get_imported_keys.encode",
            "failed to encode Flight SQL imported-keys metadata stream",
        )))
    }

    async fn do_get_cross_reference(
        &self,
        _query: CommandGetCrossReference,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.check_auth(&request)?;
        let batch = empty_foreign_keys_batch().map_err(|error| {
            arrow_error_to_status_for_operation(
                error,
                "algeon_datafusion.server.flight.do_get_cross_reference.build",
                "failed to build Flight SQL cross-reference metadata batch",
            )
        })?;
        Ok(Response::new(metadata_record_batch_stream(
            batch.schema(),
            batch,
            "algeon_datafusion.server.flight.do_get_cross_reference.encode",
            "failed to encode Flight SQL cross-reference metadata stream",
        )))
    }

    async fn do_put_statement_update(
        &self,
        query: CommandStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let sql = query.query;
        if query.transaction_id.is_some() {
            return Err(record_non_attempt_failure(
                self,
                &correlation_id,
                flight_sql_transactions_unsupported_error(),
            )?);
        }
        if let Some(error) = explain_gpu_endpoint_error(
            &sql,
            "algeon_datafusion.server.flight.do_put_statement_update.explain_gpu",
            "EXPLAIN GPU is a statement-query operation; use the Flight SQL statement query endpoint",
        ) {
            return Err(record_non_attempt_failure(self, &correlation_id, error)?);
        }
        let (query_id, planning_lease) =
            self.register_new_attempt_query(sql.clone(), correlation_id.clone()).map_err(|(query_id, status)| {
                status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
            })?;
        self.ownership.insert(query_id, caller);
        self.execute_update_sql(planning_lease, sql, correlation_id, UpdateStatementKind::Statement, None).await
    }

    async fn do_put_prepared_statement_query(
        &self,
        query: CommandPreparedStatementQuery,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<DoPutPreparedStatementResult, Status> {
        const OPERATION: &str = "algeon_datafusion.server.flight.do_put_prepared_statement_query";
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let handle = match std::str::from_utf8(&query.prepared_statement_handle) {
            Ok(handle) => handle.to_string(),
            Err(error) => {
                let message = format!("prepared statement handle is not valid UTF-8: {error}");
                let error = Error::new(ErrorCode::InvalidRequest, OPERATION, message);
                return Err(record_non_attempt_failure(self, &correlation_id, error)?);
            },
        };
        self.ownership.authorize(&handle, &caller)?;
        let Some(entry) = self.prepared_statements.get(&handle) else {
            let message = format!("unknown prepared statement handle: {handle}");
            let error = Error::new(ErrorCode::ObjectNotFound, OPERATION, message);
            return Err(record_non_attempt_failure(self, &correlation_id, error)?);
        };
        let binding = read_parameter_rows(request.into_inner(), OPERATION)
            .await
            .and_then(|rows| entry.parameters.bind(rows.as_ref(), OPERATION));
        match binding {
            Ok(binding) => entry.set_binding(binding),
            Err(error) => return Err(record_non_attempt_failure(self, &correlation_id, error)?),
        }
        // The row is stored under the handle, so the handle does not change.
        Ok(DoPutPreparedStatementResult { prepared_statement_handle: Some(query.prepared_statement_handle) })
    }

    async fn do_put_prepared_statement_update(
        &self,
        query: CommandPreparedStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let handle = match std::str::from_utf8(&query.prepared_statement_handle) {
            Ok(handle) => handle.to_string(),
            Err(error) => {
                let error = Error::new(
                    ErrorCode::InvalidRequest,
                    "algeon_datafusion.server.flight.do_put_prepared_statement_update.handle",
                    format!("prepared statement handle is not valid UTF-8: {error}"),
                );
                return Err(record_non_attempt_failure(self, &correlation_id, error)?);
            },
        };
        self.ownership.authorize(&handle, &caller)?;
        let entry = match self.prepared_statements.get(&handle) {
            Some(entry) => entry,
            None => {
                let error = Error::new(
                    ErrorCode::ObjectNotFound,
                    "algeon_datafusion.server.flight.do_put_prepared_statement_update.resolve",
                    format!("unknown prepared statement handle: {handle}"),
                );
                return Err(record_non_attempt_failure(self, &correlation_id, error)?);
            },
        };
        let sql = entry.sql.clone();
        let already_executed = entry.ddl_already_executed();
        // An update can carry its parameter row in the same DoPut. The only
        // supported updates are DDL, which has no placeholders, so a row with
        // columns is an error.
        const PARAMETERS_OPERATION: &str =
            "algeon_datafusion.server.flight.do_put_prepared_statement_update.parameters";
        let parameters =
            read_parameter_rows(request.into_inner(), PARAMETERS_OPERATION).await.and_then(|rows| match &rows {
                Some(rows) => entry.parameters.bind(Some(rows), PARAMETERS_OPERATION),
                None => Ok(None),
            });
        if let Err(error) = parameters {
            return Err(record_non_attempt_failure(self, &correlation_id, error)?);
        }
        if let Some(error) = explain_gpu_endpoint_error(
            &sql,
            "algeon_datafusion.server.flight.do_put_prepared_statement_update.explain_gpu",
            "EXPLAIN GPU is a statement-query operation and cannot be executed through a prepared update",
        ) {
            return Err(record_non_attempt_failure(self, &correlation_id, error)?);
        }
        let (query_id, planning_lease) =
            self.register_new_attempt_query(sql.clone(), correlation_id.clone()).map_err(|(query_id, status)| {
                status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
            })?;
        self.ownership.insert(query_id.clone(), caller);
        self.coordinator.set_sql(&query_id, sql.clone());

        // DataGrip-class clients may re-run the held handle after executing a
        // DDL through executeUpdate. A no-result-set DDL handle that already
        // executed once is a no-op on re-execution and does not return an
        // "already exists" rejection.
        if already_executed {
            tracing::info!(
                query_id,
                prepared_statement_handle = handle.as_str(),
                "deduplicated repeated prepared DDL execution on the update channel; returning a no-op"
            );
            return self.complete_deduplicated_update(planning_lease, correlation_id).await;
        }

        let record_count = self
            .execute_update_sql(
                planning_lease,
                sql,
                correlation_id,
                UpdateStatementKind::PreparedStatement,
                Some(entry.forest_model_digests.clone()),
            )
            .await?;
        entry.mark_executed();
        Ok(record_count)
    }

    async fn do_action_create_prepared_statement(
        &self,
        query: ActionCreatePreparedStatementRequest,
        request: Request<arrow_flight::Action>,
    ) -> Result<ActionCreatePreparedStatementResult, Status> {
        const PARAMETERS_OPERATION: &str =
            "algeon_datafusion.server.flight.do_action_create_prepared_statement.parameter_binding";
        let caller = self.check_auth(&request)?;
        let correlation_id = request_correlation_id(&request)?;
        let sql = query.query;
        let (query_id, mut planning_lease) =
            self.register_new_query(sql.clone(), correlation_id.clone()).map_err(|(query_id, status)| {
                status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
            })?;
        // Owned from registration, so a create that fails is still found by
        // its correlation id; the returned handle is this query id.
        self.ownership.insert(query_id.clone(), caller.clone());
        let query_span = DatafusionAlgeonFlightSqlService::query_span(
            &query_id,
            correlation_id.as_deref(),
            "create_prepared_statement",
        );
        let _query_enter = query_span.enter();
        if query.transaction_id.is_some() {
            let (status, captured) = adapter_error_to_status_and_capture(flight_sql_transactions_unsupported_error());
            let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
            planning_lease.finish_captured("planning", &status, captured);
            return Err(status);
        }
        match parse_explain_gpu(&sql) {
            Ok(None) => {},
            Ok(Some(explain_gpu)) => {
                return self.create_explain_gpu_prepared_statement(
                    planning_lease,
                    query_id,
                    sql,
                    &explain_gpu.inner_sql,
                    caller,
                    correlation_id,
                );
            },
            Err(error) => {
                let (status, captured) = adapter_error_to_status_and_capture(error);
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                planning_lease.finish_captured("planning", &status, captured);
                return Err(status);
            },
        }
        // Plan logically to derive the result-set schema the client needs
        // up-front. This does *not* run the physical optimizer rule and does
        // not consume GPU admission; the physical plan and plan-scoped native
        // ticket happen later when the client executes this prepared statement.
        let state = self.ctx.state();
        let parsed_statement = self.parse_prepared_statement(&sql, PARAMETERS_OPERATION);
        let execution_domain = parsed_statement
            .as_ref()
            .map_or(StatementExecutionDomain::Data, |(statement, _)| self.classify_statement_candidate(statement));
        // An entered span must not stay active across an await; `.instrument` carries it.
        drop(_query_enter);
        let (logical_plan, parameters) = tokio::select! {
            result = async {
                let (statement, parameter_count) = parsed_statement?;
                let plan = plan_statement(&state, statement).await?;
                reject_ddl_placeholders(&plan, PARAMETERS_OPERATION)?;
                let parameters = StatementParameters::of_plan(&plan, parameter_count, PARAMETERS_OPERATION)?;
                Ok::<_, DataFusionError>((plan, parameters))
            }
                .instrument(DatafusionAlgeonFlightSqlService::query_stage_span(&query_span, "planning")) => {
                match result {
                    Ok(plan) => plan,
                    Err(error) => {
                        let _query_enter = query_span.enter();
                        let (status, captured) = datafusion_error_to_status_and_capture(
                            error,
                            "algeon_datafusion.server.flight.do_action_create_prepared_statement.create_logical_plan",
                            FailedStatement::Other,
                        );
                        let status = status_with_query_id_and_correlation_id(
                            status,
                            &query_id,
                            correlation_id.as_deref(),
                        );
                        planning_lease.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                }
            },
            _ = self.shutdown_token.cancelled() => {
                let _query_enter = query_span.enter();
                let (status, captured) = adapter_error_to_status_and_capture(self.shutdown_token.cause().statement_error());
                let status = status_with_query_id_and_correlation_id(
                    status,
                    &query_id,
                    correlation_id.as_deref(),
                );
                planning_lease.finish_captured("planning", &status, captured);
                return Err(status);
            }
        };
        // The rest of the create runs without awaiting.
        let _query_enter = query_span.enter();
        if execution_domain == StatementExecutionDomain::Metadata
            && let Err(error) = self.verify_metadata_logical_plan(
                &logical_plan,
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.metadata_logical_proof",
            )
        {
            let (status, captured) = adapter_error_to_status_and_capture(error);
            let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
            planning_lease.finish_captured("planning", &status, captured);
            return Err(status);
        }
        if let Err(error) = self.verify_prepared_statement_plan(&logical_plan) {
            let (status, captured) = adapter_error_to_status_and_capture(error);
            let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
            planning_lease.finish_captured("planning", &status, captured);
            return Err(status);
        }
        let schemas = match prepared_schemas(&state, &logical_plan, &parameters) {
            Ok(schemas) => schemas,
            Err(failure) => {
                let (status, captured) = *failure;
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                planning_lease.finish_captured("planning", &status, captured);
                return Err(status);
            },
        };

        // DDL prepares without a result-set schema; classify it once here so
        // neither execution channel re-plans to decide whether a re-run of the
        // held handle should be deduplicated into a no-op.
        let no_result_ddl = matches!(logical_plan, LogicalPlan::Ddl(_));
        let entry = PreparedStatementEntry::new(
            sql,
            no_result_ddl,
            execution_domain,
            forest_model_digests(&logical_plan),
            parameters,
        );
        self.store_prepared_statement(planning_lease, query_id, caller, correlation_id, entry, schemas)
    }

    async fn do_action_close_prepared_statement(
        &self,
        query: ActionClosePreparedStatementRequest,
        request: Request<arrow_flight::Action>,
    ) -> Result<(), Status> {
        let handle = std::str::from_utf8(&query.prepared_statement_handle)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let caller = self.authorize_id(&request, handle)?;
        // Closing an unknown handle is not an error. Arrow-flight clients may
        // retry a close, and the handle may have been swept by a prior close on
        // the same connection. Trace-log the no-op so client
        // lifecycle bugs (e.g. double-close, close-after-eviction) are
        // observable without breaking the idempotent contract.
        if self.prepared_statements.remove(handle, &caller) {
            self.ownership.remove(handle);
        } else {
            tracing::trace!(
                prepared_statement_handle = handle,
                "close of unknown or already-closed prepared statement (no-op)"
            );
        }
        Ok(())
    }

    async fn do_action_cancel_query(
        &self,
        query: ActionCancelQueryRequest,
        request: Request<arrow_flight::Action>,
    ) -> Result<ActionCancelQueryResult, Status> {
        let caller = self.check_auth(&request)?;
        let result = if self.cancel_from_flight_info(&query.info, &caller)? {
            FLIGHT_SQL_CANCEL_RESULT_CANCELLING
        } else {
            FLIGHT_SQL_CANCEL_RESULT_NOT_CANCELLABLE
        };
        Ok(ActionCancelQueryResult { result })
    }

    async fn list_custom_actions(&self) -> Option<Vec<Result<arrow_flight::ActionType, Status>>> {
        Some(vec![
            Ok(arrow_flight::ActionType {
                r#type: GET_QUERY_STATS_ACTION.to_string(),
                description:
                    "Returns retained algeon-datafusion query diagnostics for a UTF-8 query_id or correlation_id body"
                        .to_string(),
            }),
            Ok(arrow_flight::ActionType {
                r#type: GET_QUERY_STATS_SUMMARY_ACTION.to_string(),
                description:
                    "Returns the header and trailer lines of GetQueryStats, without planning and execution records"
                        .to_string(),
            }),
            Ok(arrow_flight::ActionType {
                r#type: GET_QUERY_RUNTIME_ARTIFACT_ACTION.to_string(),
                description: "Returns a control frame and sealed native runtime JSONL artifact".to_string(),
            }),
            Ok(arrow_flight::ActionType {
                r#type: GET_ADMISSION_STATS_ACTION.to_string(),
                description: "Returns current algeon-datafusion admission and memory-governor diagnostics".to_string(),
            }),
        ])
    }

    async fn do_action_fallback(
        &self,
        request: Request<arrow_flight::Action>,
    ) -> Result<Response<<Self as FlightService>::DoActionStream>, Status> {
        let caller = self.check_auth(&request)?;
        let action_type = request.get_ref().r#type.as_str();
        if action_type == GET_ADMISSION_STATS_ACTION {
            let payload = self
                .admission
                .diagnostics_payload()
                .map_err(|error| Status::internal(format!("failed to read admission diagnostics: {error}")))?;
            let output = iter(vec![Ok(FlightResult { body: payload.into_bytes().into() })]);
            return Ok(Response::new(Box::pin(output) as <Self as FlightService>::DoActionStream));
        }
        if action_type == GET_QUERY_RUNTIME_ARTIFACT_ACTION {
            self.expire_stale_tickets(Instant::now());
            let query_id = std::str::from_utf8(&request.get_ref().body)
                .map_err(|error| {
                    Status::invalid_argument(format!("GetQueryRuntimeArtifact query_id body is not UTF-8: {error}"))
                })?
                .trim();
            if query_id.is_empty() {
                return Err(Status::invalid_argument("GetQueryRuntimeArtifact query_id body is empty"));
            }
            self.ownership.authorize(query_id, &caller)?;
            let response = self
                .coordinator
                .lease_runtime_artifact(query_id)
                .map_err(|error| {
                    adapter_error_to_status(
                        &error.adapter_error("algeon_datafusion.server.flight.get_query_runtime_artifact.egress"),
                    )
                })?
                .ok_or_else(|| Status::not_found(format!("unknown or expired query_id: {query_id}")))?;
            let output = unfold(response, |mut response| async move {
                response.next_frame().map(|body| (Ok(FlightResult { body }), response))
            });
            return Ok(Response::new(Box::pin(output) as <Self as FlightService>::DoActionStream));
        }
        let view = match action_type {
            GET_QUERY_STATS_ACTION => QueryStatsView::Full,
            GET_QUERY_STATS_SUMMARY_ACTION => QueryStatsView::Summary,
            _ => {
                return Err(Status::invalid_argument(format!(
                    "unknown action `{action_type}`; ListActions returns the supported actions"
                )));
            },
        };
        self.expire_stale_tickets(Instant::now());
        let id = std::str::from_utf8(&request.get_ref().body)
            .map_err(|error| Status::invalid_argument(format!("{action_type} body is not UTF-8: {error}")))?
            .trim();
        if id.is_empty() {
            return Err(Status::invalid_argument(format!("{action_type} body is empty")));
        }
        let not_found = || {
            Status::not_found(format!(
                "no retained query has query_id or correlation_id `{id}` for this caller; stats expire observability.sealed_ttl_secs after the query ends"
            ))
        };
        let query_id = self.resolve_query_stats_id(id, &caller)?.ok_or_else(not_found)?;
        // `lease_query_stats` waits on a `std` Condvar while another query
        // renders its stats. Run it on the blocking pool so this handler
        // never parks a tokio worker on another query's render.
        let coordinator = Arc::clone(&self.coordinator);
        let owned_query_id = query_id.clone();
        let leased = spawn_blocking(move || coordinator.lease_query_stats(&owned_query_id, view))
            .await
            .map_err(|error| Status::internal(format!("{action_type} blocking task failed: {error}")))?;
        let response = leased
            .map_err(|error| {
                adapter_error_to_status(&error.adapter_error("algeon_datafusion.server.flight.get_query_stats.egress"))
            })?
            .ok_or_else(not_found)?;
        let correlation_id = self.coordinator.correlation_id(&query_id);
        let output = unfold(response, |mut response| async move {
            response.next_frame().map(|body| (Ok(FlightResult { body }), response))
        });
        let mut response = Response::new(Box::pin(output) as <Self as FlightService>::DoActionStream);
        attach_query_response_metadata(&mut response, &query_id, correlation_id.as_deref());
        Ok(response)
    }

    async fn register_sql_info(&self, _id: i32, _result: &SqlInfo) {}
}

impl DatafusionAlgeonFlightSqlService {
    /// Query-id lookup takes precedence over correlation-id lookup.
    /// Client-chosen correlation ids can collide across principals;
    /// their lookup considers only the caller's own queries.
    fn resolve_query_stats_id(&self, id: &str, caller: &Owner) -> Result<Option<String>, Status> {
        self.ownership.authorize(id, caller)?;
        if self.coordinator.knows_query(id) {
            return Ok(Some(id.to_string()));
        }
        Ok(self
            .coordinator
            .query_ids_with_correlation_id(id)
            .into_iter()
            .find(|query_id| self.ownership.is_owned_by(query_id, caller)))
    }

    /// Prepare `EXPLAIN GPU` without planning the explained query. Its result
    /// set always has the coverage schema, and the query is planned when the
    /// handle executes, through the same ticket path as the statement query.
    fn create_explain_gpu_prepared_statement(
        &self,
        mut planning_lease: QueryPlanningLease,
        query_id: String,
        sql: String,
        inner_sql: &str,
        caller: Owner,
        correlation_id: Option<String>,
    ) -> Result<ActionCreatePreparedStatementResult, Status> {
        let mut fail = |(status, captured): (Status, CapturedError)| {
            let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
            planning_lease.finish_captured("planning", &status, captured);
            status
        };
        // An inner statement that does not parse is reported by the execution
        // that plans it, exactly as for the statement query endpoint.
        if let Ok(statement) = self.parse_flight_statement(inner_sql)
            && has_placeholders(&statement)
        {
            let error = placeholders_not_accepted(
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.parameter_binding",
            );
            return Err(fail(adapter_error_to_status_and_capture(error)));
        }
        let dataset_schema_ipc = schema_to_ipc_bytes(coverage_schema().as_ref()).map_err(|error| {
            fail(arrow_error_to_status_and_capture(
                error,
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.dataset_schema_ipc",
                "failed to encode Flight SQL prepared-statement dataset schema",
            ))
        })?;
        let entry = PreparedStatementEntry::new(
            sql,
            false,
            StatementExecutionDomain::Data,
            Vec::new(),
            StatementParameters::default(),
        );
        let schemas = PreparedSchemas { dataset: dataset_schema_ipc, parameters: Bytes::new() };
        self.store_prepared_statement(planning_lease, query_id, caller, correlation_id, entry, schemas)
    }

    fn store_prepared_statement(
        &self,
        mut planning_lease: QueryPlanningLease,
        query_id: String,
        caller: Owner,
        correlation_id: Option<String>,
        entry: PreparedStatementEntry,
        schemas: PreparedSchemas,
    ) -> Result<ActionCreatePreparedStatementResult, Status> {
        // Flight SQL's CreatePreparedStatement response has no query_id field.
        // Reuse the returned opaque handle as this action's query_id so the
        // successful create action remains addressable through GetQueryStats.
        let handle = query_id;
        // The cap check and the insert that consumes it are one operation in
        // the store, so concurrent creates cannot both pass the check.
        if let Err(limit) = self.prepared_statements.insert(handle.clone(), caller, entry) {
            let error = Error::new(
                ErrorCode::ServiceOverloaded,
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.admission",
                format!("{} (limit {})", limit.message(), limit.limit()),
            )
            .with_log_safe_fact("limit", limit.limit());
            let (status, captured) = adapter_error_to_status_and_capture(error);
            let status = status_with_query_id_and_correlation_id(status, &handle, correlation_id.as_deref());
            planning_lease.finish_captured("admission", &status, captured);
            return Err(status);
        }
        tracing::info!(prepared_statement_handle = handle.as_str(), "created Flight SQL prepared statement");
        planning_lease.succeed();

        Ok(ActionCreatePreparedStatementResult {
            prepared_statement_handle: handle.into_bytes().into(),
            dataset_schema: schemas.dataset,
            parameter_schema: schemas.parameters,
        })
    }
}

/// IPC schemas that `CreatePreparedStatement` returns. Empty bytes mean that
/// the statement has none.
struct PreparedSchemas {
    dataset: Bytes,
    parameters: Bytes,
}

fn prepared_schemas(
    state: &SessionState,
    plan: &LogicalPlan,
    parameters: &StatementParameters,
) -> Result<PreparedSchemas, Box<(Status, CapturedError)>> {
    let encode = |schema: &Schema| {
        schema_to_ipc_bytes(schema).map_err(|error| {
            Box::new(arrow_error_to_status_and_capture(
                error,
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.schema_ipc",
                "failed to encode a Flight SQL prepared-statement schema",
            ))
        })
    };
    let dataset = match flight_result_schema(state, plan) {
        _ if matches!(plan, LogicalPlan::Ddl(_)) => Bytes::new(),
        Ok(schema) => encode(&schema)?,
        // The result types depend on a parameter whose type is unknown until
        // the client binds it. FlightInfo returns the schema then.
        Err(_) if !parameters.all_types_are_known() => Bytes::new(),
        Err(error) => {
            return Err(Box::new(datafusion_error_to_status_and_capture(
                error,
                "algeon_datafusion.server.flight.do_action_create_prepared_statement.dataset_schema",
                FailedStatement::Other,
            )));
        },
    };
    let parameters = if parameters.is_empty() { Bytes::new() } else { encode(&parameters.schema())? };
    Ok(PreparedSchemas { dataset, parameters })
}

/// Record a Flight request failure that occurs before an attempt begins. The
/// coordinator report remains available to clients, but no attempt exists to
/// provide a terminal report.
fn record_non_attempt_failure(
    service: &DatafusionAlgeonFlightSqlService,
    correlation_id: &Option<String>,
    error: Error,
) -> std::result::Result<Status, Status> {
    let (query_id, planning_lease) =
        service.register_new_query(String::new(), correlation_id.clone()).map_err(|(query_id, status)| {
            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref())
        })?;
    let (status, captured) = adapter_error_to_status_and_capture(error);
    let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
    planning_lease.fail("planning", captured);
    Ok(status)
}

fn explain_gpu_endpoint_error(sql: &str, operation: &'static str, message: &'static str) -> Option<Error> {
    match parse_explain_gpu(sql) {
        Ok(Some(_)) | Err(_) => Some(Error::new(ErrorCode::InvalidRequest, operation, message)),
        Ok(None) => None,
    }
}
