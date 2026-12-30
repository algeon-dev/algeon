#[cfg(all(feature = "cuvs", feature = "cuml"))]
use arrow::{array::Float32Array, datatypes::Float32Type};

use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_sql_explain_gpu_reuses_coverage_schema_and_rejects_other_endpoints() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    config.native_optimizer_config =
        config.native_optimizer_config.clone().with_execution_mode(GpuExecutionMode::NativePreferred);
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let native_info = client.execute("EXPLAIN GPU SELECT x FROM (VALUES (1)) AS t(x)".to_string(), None).await.unwrap();
    let (native_schema, native_batches) = execute_flight_info_with_stream_schema(&mut client, native_info).await;
    let native_batch = &native_batches[0];
    let native_query_id = native_batch
        .column(native_schema.index_of("query_id").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let native_row_kind = native_batch
        .column(native_schema.index_of("row_kind").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let native_gpu_path = native_batch
        .column(native_schema.index_of("gpu_path").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(native_query_id.is_valid(0));
    assert!(!native_query_id.value(0).is_empty());
    assert_eq!(native_row_kind.value(0), "summary");
    assert_eq!(native_gpu_path.value(0), "native");
    let native_query_id = native_query_id.value(0).to_string();
    let native_stats = get_query_stats_raw(&mut client, &native_query_id).await;
    assert!(native_stats.contains("# outcome=succeeded"), "{native_stats}");
    assert!(native_stats.contains("# attempt_outcome=succeeded"), "{native_stats}");
    assert_single_sealed_attempt_report(&native_stats);

    // FlightInfo carries the fixed coverage schema without planning the inner
    // statement. A missing relation is represented as terminal coverage only
    // when DoGet performs its single validate_query invocation.
    let deferred_info =
        client.execute("EXPLAIN GPU SELECT * FROM explain_gpu_missing_relation".to_string(), None).await.unwrap();
    let (deferred_schema, deferred_batches) = execute_flight_info_with_stream_schema(&mut client, deferred_info).await;
    let deferred_batch = &deferred_batches[0];
    let deferred_gpu_path = deferred_batch
        .column(deferred_schema.index_of("gpu_path").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(deferred_batch.num_rows(), 1);
    assert_eq!(deferred_gpu_path.value(0), "rejected");
    // The rejected summary carries the code and the message that executing the
    // statement returns.
    let execution_status = unwrap_flight_status(
        client.execute("SELECT * FROM explain_gpu_missing_relation".to_string(), None).await.unwrap_err(),
    );
    assert_eq!(
        coverage_string(deferred_batch, &deferred_schema, "reason_code", 0),
        execution_status.metadata().get(ERROR_CODE_METADATA_KEY).unwrap().to_str().unwrap()
    );
    let deferred_detail: serde_json::Value =
        serde_json::from_str(coverage_string(deferred_batch, &deferred_schema, "detail_json", 0)).unwrap();
    assert_eq!(deferred_detail["detail"], execution_status.message());

    let rows_info = client.execute("EXPLAIN GPU VERBOSE SELECT random() AS r".to_string(), None).await.unwrap();
    let advertised_schema = rows_info.clone().try_decode_schema().unwrap();
    let expected_columns = [
        "query_id",
        "row_kind",
        "gpu_path",
        "gpu_fragments",
        "cpu_boundaries",
        "physical_root",
        "post_native_plan_root",
        "candidate_shape",
        "candidate_family",
        "outcome",
        "reason_code",
        "unsupported_category",
        "remedy_code",
        "remedy_kind",
        "remedy",
        "blocking",
        "detail_json",
        "coverage_json",
    ];
    assert_eq!(advertised_schema.fields().iter().map(|field| field.name()).collect::<Vec<_>>(), expected_columns);
    let (stream_schema, batches) = execute_flight_info_with_stream_schema(&mut client, rows_info).await;
    assert_eq!(stream_schema, advertised_schema);
    let batch = &batches[0];
    let row_kind_index = batch.schema().index_of("row_kind").unwrap();
    let reason_index = batch.schema().index_of("reason_code").unwrap();
    let remedy_code_index = batch.schema().index_of("remedy_code").unwrap();
    let remedy_kind_index = batch.schema().index_of("remedy_kind").unwrap();
    let row_kind = batch.column(row_kind_index).as_any().downcast_ref::<StringArray>().unwrap();
    let reason_code = batch.column(reason_index).as_any().downcast_ref::<StringArray>().unwrap();
    let remedy_code = batch.column(remedy_code_index).as_any().downcast_ref::<StringArray>().unwrap();
    let remedy_kind = batch.column(remedy_kind_index).as_any().downcast_ref::<StringArray>().unwrap();
    let candidate = (0..batch.num_rows())
        .find(|row| {
            row_kind.value(*row) == "candidate"
                && reason_code.is_valid(*row)
                && reason_code.value(*row) == "unsupported_expression"
        })
        .expect("random() must produce an unsupported-expression candidate row");
    assert_eq!(remedy_code.value(candidate), "rewrite_expression");
    assert_eq!(remedy_kind.value(candidate), "user_action");
    let blocking =
        batch.column(batch.schema().index_of("blocking").unwrap()).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(blocking.value(candidate), "scalar function random in `random()`");
    assert!(blocking.is_null(0), "the summary row names no blocking subject");

    // The two SQL surfaces intentionally share validation evidence and the
    // row projection. Their only per-surface value is Flight's query id.
    let udtf_info = client
        .execute("SELECT * FROM algeon_explain_coverage('SELECT random() AS r')".to_string(), None)
        .await
        .unwrap();
    let (udtf_schema, udtf_batches) = execute_flight_info_with_stream_schema(&mut client, udtf_info).await;
    assert_eq!(udtf_schema, advertised_schema);
    assert_eq!(udtf_batches.len(), 1);
    let udtf = &udtf_batches[0];
    let udtf_query_id =
        udtf.column(udtf_schema.index_of("query_id").unwrap()).as_any().downcast_ref::<StringArray>().unwrap();
    assert!((0..udtf.num_rows()).all(|row| udtf_query_id.is_null(row)));
    assert_coverage_rows_equal_except_query_id(udtf, batch);

    let json_info = client.execute("EXPLAIN GPU FORMAT JSON SELECT random() AS r".to_string(), None).await.unwrap();
    assert_eq!(json_info.clone().try_decode_schema().unwrap(), advertised_schema);
    let (json_stream_schema, json_batches) = execute_flight_info_with_stream_schema(&mut client, json_info).await;
    assert_eq!(json_stream_schema, advertised_schema);
    assert_eq!(json_batches.len(), 1);
    assert_eq!(json_batches[0].num_rows(), 1);
    let json_row_kind = json_batches[0]
        .column(json_batches[0].schema().index_of("row_kind").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let coverage_json = json_batches[0]
        .column(json_batches[0].schema().index_of("coverage_json").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(json_row_kind.value(0), "summary");
    let json_gpu_path = json_batches[0]
        .column(json_batches[0].schema().index_of("gpu_path").unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(json_gpu_path.value(0), "cpu");
    assert!(coverage_json.is_valid(0));
    let json: serde_json::Value = serde_json::from_str(coverage_json.value(0)).unwrap();
    assert!(json.get("overall").is_none());

    let regular_explain = client.execute("EXPLAIN SELECT 1 AS one".to_string(), None).await.unwrap();
    let regular_schema = regular_explain.try_decode_schema().unwrap();
    assert!(regular_schema.field_with_name("row_kind").is_err(), "regular EXPLAIN must keep its DataFusion schema");

    let update_error = client.execute_update("EXPLAIN GPU SELECT 1".to_string(), None).await.unwrap_err();
    let update_status = unwrap_flight_status(update_error);
    assert_eq!(update_status.code(), Code::InvalidArgument);
    assert_query_id_metadata(&update_status);
    assert_error_metadata(&update_status, "invalid_request", "invalid_input", "permanent");
    assert!(update_status.message().contains("statement-query operation"));

    server.abort();
}

/// ADBC's DB-API `cursor.execute()` prepares every statement, then runs
/// GetFlightInfo on the handle and DoGet on its ticket. A prepared `EXPLAIN GPU`
/// plans the explained query at that execution, so it can name a table that is
/// registered only after the prepare.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_sql_prepared_explain_gpu_plans_at_execution() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let sql = "EXPLAIN GPU SELECT a, b FROM prepared_explain_pairs WHERE a > 0";
    let mut prepared = client.prepare(sql.to_string(), None).await.unwrap();
    let dataset_schema = prepared.dataset_schema().unwrap().clone();
    let leading_columns = dataset_schema.fields().iter().take(3).map(|field| field.name().as_str()).collect::<Vec<_>>();
    assert_eq!(leading_columns, ["query_id", "row_kind", "gpu_path"]);

    let dir = tempfile::Builder::new().prefix("algeon-datafusion-flight-sql-prepared-explain-gpu-").tempdir().unwrap();
    let path = dir.path().join("pairs.parquet");
    write_int64_pairs_parquet(&path, ["a", "b"], [0, 1], [1, 2]);
    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE prepared_explain_pairs STORED AS PARQUET LOCATION '{}'",
            path.to_string_lossy()
        ),
    )
    .await;

    // The handle stays reusable, as for any prepared query.
    for _ in 0..2 {
        let flight_info = prepared.execute().await.unwrap();
        assert_eq!(flight_info.clone().try_decode_schema().unwrap(), dataset_schema);
        let (schema, batches) = execute_flight_info_with_stream_schema(&mut client, flight_info).await;
        assert_eq!(schema, dataset_schema);
        let batch = &batches[0];
        assert_eq!(coverage_string(batch, &schema, "row_kind", 0), "summary");
        assert_ne!(
            coverage_string(batch, &schema, "gpu_path", 0),
            "rejected",
            "the table registered after the prepare must be visible to the execution"
        );
        let query_id = coverage_string(batch, &schema, "query_id", 0).to_string();
        let stats = get_query_stats_raw(&mut client, &query_id).await;
        assert!(stats.contains("# outcome=succeeded"), "{stats}");
    }

    let update_status = unwrap_flight_status(prepared.execute_update().await.unwrap_err());
    assert_eq!(update_status.code(), Code::InvalidArgument);
    assert!(update_status.message().contains("cannot be executed through a prepared update"), "{update_status:?}");
    prepared.close().await.unwrap();

    let parameter_status = unwrap_flight_status(
        client
            .prepare("EXPLAIN GPU SELECT a FROM prepared_explain_pairs WHERE a = $1".to_string(), None)
            .await
            .unwrap_err(),
    );
    assert_eq!(parameter_status.code(), Code::InvalidArgument);
    assert_query_id_metadata(&parameter_status);
    assert!(
        parameter_status.message().contains("placeholders are accepted only in prepared queries"),
        "{parameter_status:?}"
    );

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_sql_explain_gpu_reports_native_and_partial_native_local_parquet_paths() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    config.native_optimizer_config =
        config.native_optimizer_config.clone().with_execution_mode(GpuExecutionMode::NativePreferred);
    let backend = build_injected_test_backend(&mut config);
    // Match the certified mixed shape, a CPU `reverse` filter directly over the
    // local-Parquet native leaf. The server's normal multi-partition defaults
    // insert RepartitionExec and correctly make this candidate unsupported.
    let single_partition_config = SessionConfig::new()
        .with_target_partitions(1)
        .with_repartition_file_scans(false)
        .with_repartition_joins(false)
        .with_repartition_aggregations(false)
        .with_repartition_sorts(false);
    let state_builder = backend
        .install_on(SessionStateBuilder::new_with_default_features().with_config(single_partition_config))
        .unwrap();
    let state = state_builder.build();
    let shutdown = CancellationToken::new();
    let server = FlightSqlServer::builder()
        .config(config)
        .backend(backend)
        .session_context(Arc::new(SessionContext::new_with_state(state)))
        .listener(listener)
        .shutdown(ServerShutdown::Token(shutdown.clone()))
        .build()
        .await
        .unwrap();
    let server = tokio::spawn(async move { server.serve().await });
    let mut client = connect_with_retry(addr).await;
    let dir = tempfile::Builder::new().prefix("algeon-datafusion-flight-sql-explain-gpu-").tempdir().unwrap();
    let parquet_path = dir.path().join("labels.parquet");
    write_explain_gpu_labels_parquet(&parquet_path);
    client
        .execute_update(
            format!(
                "CREATE EXTERNAL TABLE explain_gpu_labels STORED AS PARQUET LOCATION '{}'",
                parquet_path.to_string_lossy()
            ),
            None,
        )
        .await
        .unwrap();

    let native_info =
        client.execute("EXPLAIN GPU SELECT label FROM explain_gpu_labels".to_string(), None).await.unwrap();
    let (native_schema, native_batches) = execute_flight_info_with_stream_schema(&mut client, native_info).await;
    let native = &native_batches[0];
    let native_summary = coverage_summary_row(native, &native_schema);
    assert_coverage_summary(native, &native_schema, native_summary, "native");
    assert_eq!(coverage_string(native, &native_schema, "outcome", native_summary), "accepted_replaced");
    assert!(coverage_string_array(native, &native_schema, "physical_root").is_valid(native_summary));
    assert!(coverage_string_array(native, &native_schema, "post_native_plan_root").is_valid(native_summary));
    let native_physical_root = coverage_string(native, &native_schema, "physical_root", native_summary);
    let native_post_native_root = coverage_string(native, &native_schema, "post_native_plan_root", native_summary);
    let native_coverage_json: serde_json::Value =
        serde_json::from_str(coverage_string(native, &native_schema, "coverage_json", native_summary)).unwrap();
    assert_eq!(native_coverage_json["input_physical_plan_root"], native_physical_root);
    assert_eq!(native_coverage_json["physical_plan_root"], native_post_native_root);
    let native_selected = coverage_candidate_row(native, &native_schema, "selected");
    assert!(coverage_string_array(native, &native_schema, "candidate_family").is_valid(native_selected));

    let partial_info = client
        .execute("EXPLAIN GPU SELECT label FROM explain_gpu_labels WHERE reverse(label) ILIKE '%la'".to_string(), None)
        .await
        .unwrap();
    let (partial_schema, partial_batches) = execute_flight_info_with_stream_schema(&mut client, partial_info).await;
    let partial = &partial_batches[0];
    let partial_summary = coverage_summary_row(partial, &partial_schema);
    assert_coverage_summary(partial, &partial_schema, partial_summary, "partial_native");
    assert_eq!(coverage_string(partial, &partial_schema, "outcome", partial_summary), "accepted_replaced");
    let cpu_boundaries = partial
        .column(partial_schema.index_of("cpu_boundaries").unwrap())
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(cpu_boundaries.is_valid(partial_summary));
    assert!(cpu_boundaries.value(partial_summary) > 0, "partial summary={partial:?}");

    // The mixed-boundary certificate clears the duplicated Parquet pruning hint only
    // after keeping the exact CPU filter. Execute the query as a
    // semantic regression check that inspects the result rows, in addition to
    // the coverage shape asserted above.
    let result_batches =
        execute_batches(&mut client, "SELECT label FROM explain_gpu_labels WHERE reverse(label) ILIKE '%la'").await;
    let mut labels = result_batches.iter().flat_map(|batch| utf8_values(batch.column(0))).collect::<Vec<_>>();
    labels.sort_unstable();
    assert_eq!(labels, ["ALMANAC", "Alpha"]);

    drop(client);
    shutdown.cancel();
    server.await.unwrap().unwrap();
}

/// The status that running `sql` ends with, and whether GetFlightInfo already
/// returned it.
async fn rejected_status(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> (tonic::Status, bool) {
    match client.execute(sql.to_string(), None).await {
        Err(error) => (unwrap_flight_status(error), true),
        Ok(info) => {
            let ticket = info.endpoint[0].ticket.clone().unwrap();
            // A failure while the query runs ends the stream.
            let status = match client.do_get(ticket).await {
                Err(error) => unwrap_flight_status(error),
                Ok(stream) => unwrap_flight_status(stream.try_collect::<Vec<_>>().await.expect_err(sql)),
            };
            (status, false)
        },
    }
}

/// Checks that the status of running `sql` and its query statistics state the
/// subject and the remedy of its rejected `EXPLAIN GPU` summary. Returns the
/// batch, the subject and whether GetFlightInfo rejected the query.
async fn assert_rejection_surfaces_agree(
    client: &mut FlightSqlServiceClient<Channel>,
    sql: &str,
) -> (RecordBatch, serde_json::Value, bool) {
    let info = client.execute(format!("EXPLAIN GPU {sql}"), None).await.unwrap();
    let (schema, mut batches) = execute_flight_info_with_stream_schema(client, info).await;
    let batch = batches.remove(0);
    let summary = |column| {
        let values = coverage_string_array(&batch, &schema, column);
        values.is_valid(0).then(|| values.value(0).to_string())
    };
    assert_eq!(summary("gpu_path").as_deref(), Some("rejected"), "{sql}");
    let detail: serde_json::Value = serde_json::from_str(&summary("detail_json").unwrap()).unwrap();
    let blocking = detail["blocking"].clone();
    assert_eq!(summary("blocking").as_deref(), blocking["text"].as_str(), "{sql}");

    let (status, at_flight_info) = rejected_status(client, sql).await;
    let stats = get_query_stats_raw(client, &query_id_from_status(&status)).await;
    let blocking_text = |key: &str| blocking[key].as_str().map(str::to_string);
    // The facts of the call are beside the subject, which does not contradict
    // them.
    let stated = |key: &str| {
        let value = detail[key].as_str().map(str::to_string);
        assert!(blocking[key].is_null() || blocking_text(key) == value, "{sql}: {key}: {detail}");
        value
    };
    // The reason of a refused plan is the one of the candidate it names.
    let outcomes = coverage_string_array(&batch, &schema, "outcome");
    let reason = match (1..batch.num_rows()).find(|row| outcomes.value(*row) == "not_supported") {
        Some(candidate) => Some(coverage_string(&batch, &schema, "reason_code", candidate).to_string()),
        None => stated("reason"),
    };
    assert_eq!(stated("reason"), reason, "{sql}: {detail}");
    let (expected_types, lossy) = (&blocking["expected_types"], &blocking["precision_loss_possible"]);
    for (key, fact, expected) in [
        (ERROR_CODE_METADATA_KEY, None, summary("reason_code")),
        (REASON_METADATA_KEY, Some("reason"), reason),
        (BLOCKING_KIND_METADATA_KEY, Some("blocking_kind"), blocking_text("kind")),
        (BLOCKING_SUBJECT_METADATA_KEY, Some("blocking_subject"), blocking_text("text")),
        (FUNCTION_NAME_METADATA_KEY, Some("function_name"), stated("function_name")),
        (RELATION_ROLE_METADATA_KEY, Some("relation_role"), stated("relation_role")),
        (ARGUMENT_METADATA_KEY, Some("argument"), stated("argument")),
        (FIELD_METADATA_KEY, Some("field"), stated("field")),
        (ACTUAL_TYPE_METADATA_KEY, Some("actual_type"), blocking_text("actual_type")),
        (
            EXPECTED_TYPES_METADATA_KEY,
            Some("expected_types"),
            expected_types.is_array().then(|| expected_types.to_string()),
        ),
        (EXPECTED_TYPE_METADATA_KEY, Some("expected_type"), blocking_text("expected_type")),
        (COLUMN_METADATA_KEY, Some("column"), blocking_text("column")),
        (
            PRECISION_LOSS_POSSIBLE_METADATA_KEY,
            Some("precision_loss_possible"),
            lossy.is_boolean().then(|| lossy.to_string()),
        ),
        (REMEDY_CODE_METADATA_KEY, Some("remedy_code"), summary("remedy_code")),
        (REMEDY_KIND_METADATA_KEY, Some("remedy_kind"), summary("remedy_kind")),
        (REMEDY_METADATA_KEY, Some("remedy"), summary("remedy")),
    ] {
        let metadata = |key: &str| status.metadata().get(key).map(|value| value.to_str().unwrap());
        let line = |fact: &str| stats.lines().find_map(|line| line.strip_prefix(&format!("fact.{fact}=")));
        let is_omitted = |list: Option<&str>| list.is_some_and(|list| list.split(',').any(|key| Some(key) == fact));
        let in_status = expected.as_deref().filter(|_| !is_omitted(metadata(OMITTED_FACTS_METADATA_KEY)));
        assert_eq!(metadata(key), in_status, "{sql}: {key}");
        let Some(fact) = fact else { continue };
        let in_statistics = expected.as_deref().filter(|_| !is_omitted(line("omitted_facts")));
        assert_eq!(line(fact), in_statistics, "{sql}: {fact}: {stats}");
    }
    (batch, blocking, at_flight_info)
}

/// The rejected summary of a call with a `BIGINT` weight is all a client needs
/// to correct the call. The corrected query runs on the GPU and weighs each
/// edge by its count.
#[cfg(feature = "cugraph")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rejected_summary_states_what_the_corrected_call_needs() {
    const RECOMMEND: &str = "WITH purchase_edges AS (
             SELECT buyer AS src, item AS dst, COUNT(*) AS weight FROM purchases GROUP BY buyer, item)
         SELECT p.vertex, p.value FROM cugraph_personalized_pagerank(
             edges => (SELECT src, dst, weight FROM purchase_edges),
             personalization => (SELECT 123 AS vertex, 1 AS value),
             duplicate_edges => 'sum', directed => false) AS p
         JOIN products AS i ON i.id = p.vertex
         WHERE p.vertex <> 123 ORDER BY p.value DESC, p.vertex LIMIT 20";
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from([
        ("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string()),
        ("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string()),
    ]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    for view in [
        "purchases AS SELECT * FROM (VALUES (123, 1), (123, 1), (123, 1), (123, 2), (5, 1), (5, 3), (5, 3), (7, 2), \
         (7, 4)) AS t(buyer, item)",
        "products AS SELECT * FROM (VALUES (1), (2), (3), (4)) AS t(id)",
        "counted AS SELECT * FROM (VALUES (123, 1, 3.0), (123, 2, 1.0), (5, 1, 1.0), (5, 3, 2.0), (7, 2, 1.0), \
         (7, 4, 1.0)) AS t(src, dst, count)",
    ] {
        client.execute_update(format!("CREATE VIEW {view}"), None).await.unwrap();
    }

    let (batch, blocking, at_flight_info) = assert_rejection_surfaces_agree(&mut client, RECOMMEND).await;
    assert!(at_flight_info, "a cuGraph type error fails the logical plan");
    assert_eq!(batch.num_rows(), 1, "no candidate exists: {batch:?}");
    let schema = batch.schema();
    assert_eq!(coverage_string(&batch, &schema, "remedy_kind", 0), "user_action");
    assert_eq!(coverage_string(&batch, &schema, "remedy_code", 0), "cast_to_double");
    assert_eq!(
        coverage_string(&batch, &schema, "remedy", 0),
        "Cast the input column to DOUBLE if precision loss is acceptable."
    );
    assert_eq!(
        blocking,
        serde_json::json!({
            "kind": "relation_field",
            "text": "field `edges.weight` of cugraph_personalized_pagerank with Arrow type `Int64`",
            "reason": "unsupported_weight_dtype",
            "function_name": "cugraph_personalized_pagerank",
            "relation_role": "edges",
            "field": "weight",
            "actual_type": "Int64",
            "expected_types": ["Float32", "Float64"],
            "precision_loss_possible": true,
        })
    );

    // The role and the field locate the column to cast.
    let relation = format!("{} => (SELECT ", blocking["relation_role"].as_str().unwrap());
    let field = blocking["field"].as_str().unwrap();
    let (head, call) = RECOMMEND.split_once(&relation).unwrap();
    let corrected =
        format!("{head}{relation}{}", call.replacen(field, &format!("CAST({field} AS DOUBLE) AS {field}"), 1));
    let info = client.execute(format!("EXPLAIN GPU {corrected}"), None).await.unwrap();
    let (schema, batches) = execute_flight_info_with_stream_schema(&mut client, info).await;
    assert_coverage_summary(&batches[0], &schema, 0, "native");
    assert!(coverage_string_array(&batches[0], &schema, "remedy_code").is_null(0));

    let ranks = |batches: Vec<RecordBatch>| {
        let column = |batch: &RecordBatch, index: usize| {
            (0..batch.num_rows())
                .map(|row| array_value_to_string(batch.column(index), row).unwrap().parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        batches.iter().flat_map(|batch| column(batch, 0).into_iter().zip(column(batch, 1))).collect::<Vec<_>>()
    };
    let weighted = ranks(execute_batches(&mut client, &corrected).await);
    let from_view = |weight: &str| {
        let (_, tail) = corrected.split_once("FROM purchase_edges)").unwrap();
        format!(
            "SELECT p.vertex, p.value FROM cugraph_personalized_pagerank(
                 edges => (SELECT src, dst, {weight} AS weight FROM counted){tail}"
        )
    };
    let reference = ranks(execute_batches(&mut client, &from_view("CAST(count AS DOUBLE)")).await);
    let unweighted = ranks(execute_batches(&mut client, &from_view("1")).await);
    assert_eq!(weighted.len(), 4);
    let distance = |other: &[(f64, f64)]| {
        weighted.iter().zip(other).map(|(a, b)| (a.0 - b.0).abs() + (a.1 - b.1).abs()).fold(0.0, f64::max)
    };
    assert!(distance(&reference) < 1e-9, "{weighted:?} {reference:?}");
    assert!(distance(&unweighted) > 1e-3, "{weighted:?} {unweighted:?}");

    // The other rejections of a call reach every surface the same way. Two
    // relations share a name in each of the last two, and neither is a call of
    // a function with that name, so the function and its remedy stay out.
    for (sql, remedy) in [
        ("SELECT * FROM cugraph_pagerank(edges => (SELECT src FROM counted))", Some("provide_relation_column")),
        (
            "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst FROM counted))
             JOIN cugraph_pagerank(edges => (SELECT dst AS src, src AS dst FROM counted)) ON true",
            Some("alias_each_call"),
        ),
        ("SELECT nope FROM counted", None),
        (r#"SELECT c."Src" FROM counted AS c"#, None),
        (
            "WITH cugraph_scores AS (SELECT src FROM counted)
             SELECT * FROM cugraph_scores JOIN cugraph_scores ON true",
            None,
        ),
        (
            "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst FROM counted)) AS cuml_x
             JOIN cugraph_pagerank(edges => (SELECT dst AS src, src AS dst FROM counted)) AS cuml_x ON true",
            None,
        ),
    ] {
        let (batch, blocking, at_flight_info) = assert_rejection_surfaces_agree(&mut client, sql).await;
        assert!(at_flight_info, "{sql}");
        let code = coverage_string_array(&batch, &batch.schema(), "remedy_code");
        assert_eq!(code.is_valid(0).then(|| code.value(0)), remedy, "{sql}");
        let column = [("nope", "nope"), (r#""Src""#, r#"c."Src""#)].into_iter().find(|(name, _)| sql.contains(name));
        assert_eq!(blocking["column"].as_str(), column.map(|(_, column)| column), "{sql}");
        assert_eq!(blocking.is_null(), sql.contains("cugraph_scores") || sql.contains("cuml_x"), "{sql}: {blocking}");
    }

    // A rejection without a subject states the reason, the function and the
    // argument or the relation.
    const EDGES: &str = "edges => (SELECT src, dst FROM counted)";
    for (call, reason, argument, role) in [
        (format!("cugraph_pagerank({EDGES}, damping => 0.8)"), Some("unknown_option"), Some("damping"), None),
        ("cugraph_pagerank(alpha => 0.8)".to_string(), Some("missing_relation"), None, Some("edges")),
        (format!("cugraph_page_rank({EDGES})"), Some("unknown_gpu_function"), None, None),
        (
            format!("cugraph_pagerank({EDGES}, max_iterations => -1)"),
            Some("missing_or_invalid_option"),
            Some("max_iterations"),
            None,
        ),
        (
            format!(
                "cugraph_force_atlas2({EDGES}, vertex_attributes => (SELECT src AS vertex, dst AS size FROM counted))"
            ),
            Some("missing_vertex_attribute"),
            None,
            Some("vertex_attributes"),
        ),
    ] {
        let sql = format!("SELECT * FROM {call}");
        let (batch, blocking, _) = assert_rejection_surfaces_agree(&mut client, &sql).await;
        assert!(blocking.is_null(), "{sql}: {blocking}");
        let detail: serde_json::Value =
            serde_json::from_str(coverage_string(&batch, &batch.schema(), "detail_json", 0)).unwrap();
        assert_eq!(detail["function_name"].as_str(), call.split('(').next(), "{sql}: {detail}");
        assert_eq!(detail["reason"].as_str(), reason, "{sql}: {detail}");
        assert_eq!(
            (detail["argument"].as_str(), detail["relation_role"].as_str()),
            (argument, role),
            "{sql}: {detail}"
        );
    }

    // A name that one line cannot hold is left out of the status and of the
    // statistics, which list it. White space inside a line stays.
    for (name, omitted) in [("No\nCol", true), ("No\tCol", true), ("No  Col", false)] {
        let sql = format!("SELECT \"{name}\" FROM counted");
        let (_, blocking, _) = assert_rejection_surfaces_agree(&mut client, &sql).await;
        assert_eq!(blocking["column"], format!("\"{name}\""), "{blocking}");
        let (status, _) = rejected_status(&mut client, &sql).await;
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        let listed = status.metadata().get(OMITTED_FACTS_METADATA_KEY).map(|value| value.to_str().unwrap());
        assert_eq!(listed, omitted.then_some("column"), "{sql}");
        assert_eq!(stats.contains("fact.omitted_facts=column\n"), omitted, "{sql}: {stats}");
        assert_eq!(stats.contains("fact.error_facts_truncated=true\n"), omitted, "{sql}: {stats}");
    }

    // Only the caller reads the statistics, so they have what the caller wrote,
    // as the status does.
    for name in ["s3://bucket/key", "password=hunter2"] {
        let (status, _) = rejected_status(&mut client, &format!("SELECT \"{name}\" FROM counted")).await;
        let column = status.metadata().get(COLUMN_METADATA_KEY).map(|value| value.to_str().unwrap());
        assert_eq!(column, Some(format!("\"{name}\"").as_str()));
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        assert!(stats.contains(&format!("\nfact.column=\"{name}\"\n")), "{stats}");
        assert!(!stats.contains("fact.omitted_facts"), "{stats}");
    }

    // The type of a parameter without a cast is not known, and a cast gives it
    // one.
    let parameter = |weight: &str| {
        format!("SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, {weight} AS weight FROM counted))")
    };
    let status = unwrap_flight_status(client.prepare(parameter("$1"), None).await.unwrap_err());
    let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
    assert_eq!(metadata(FIELD_METADATA_KEY), Some("weight"));
    assert_eq!(metadata(REASON_METADATA_KEY), Some("parameter_without_type"));
    assert_eq!(metadata(ACTUAL_TYPE_METADATA_KEY), None);
    assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), Some("cast_parameter"));
    client.prepare(parameter("CAST($1 AS DOUBLE)"), None).await.unwrap();

    // Integer vertices accept an edge ID of some type, so there the missing type
    // is what rejects the parameter. String vertices accept none: a cast cannot
    // answer that rejection, which is the same with and without one.
    let edge_ids = |vertices: &str, edge_id: &str| {
        format!("SELECT * FROM cugraph_pagerank(edges => (SELECT {vertices}, {edge_id} AS edge_id))")
    };
    let integers = "1 AS src, 2 AS dst";
    let status = unwrap_flight_status(client.prepare(edge_ids(integers, "$1"), None).await.unwrap_err());
    let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
    assert_eq!(metadata(REASON_METADATA_KEY), Some("parameter_without_type"));
    assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), Some("cast_parameter"));
    client.prepare(edge_ids(integers, "CAST($1 AS BIGINT)"), None).await.unwrap();
    for (edge_id, actual_type) in [("$1", None), ("CAST($1 AS BIGINT)", Some("Int64"))] {
        let sql = edge_ids("'a' AS src, 'b' AS dst", edge_id);
        let status = unwrap_flight_status(client.prepare(sql.clone(), None).await.unwrap_err());
        let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
        assert_eq!(metadata(FIELD_METADATA_KEY), Some("edge_id"), "{sql}");
        assert_eq!(metadata(REASON_METADATA_KEY), Some("edge_id_with_mapped_vertices"), "{sql}");
        assert_eq!(metadata(ACTUAL_TYPE_METADATA_KEY), actual_type, "{sql}");
        assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), None, "{sql}");
        assert!(!status.message().contains("cast the parameter"), "{sql}: {}", status.message());
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        assert!(stats.contains("\nfact.reason=edge_id_with_mapped_vertices\n"), "{sql}: {stats}");
        assert!(!stats.contains("fact.remedy_code="), "{sql}: {stats}");
    }

    // The parameter value reaches no surface, and the facts of the call do.
    let sql = RECOMMEND.replace("p.vertex <> 123", "p.vertex <> $1");
    let status = unwrap_flight_status(client.prepare(sql, None).await.unwrap_err());
    let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
    assert_eq!(metadata(FIELD_METADATA_KEY), Some("weight"));
    assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), Some("cast_to_double"));

    server.abort();
}

/// Running an invalid call and `gpu_validate_call` name one defect the same way:
/// the reason, the function, the place, the types and the remedy.
#[cfg(all(feature = "cugraph", feature = "cuvs", feature = "cuml"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_validate_call_states_the_facts_that_running_the_call_states() {
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from([
        ("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string()),
        ("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string()),
    ]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    for view in [
        "edges AS SELECT * FROM (VALUES (1, 2), (2, 3)) AS t(src, dst)",
        "one_ended AS SELECT src FROM edges",
        "real_ids AS SELECT CAST(src AS DOUBLE) AS src, CAST(dst AS DOUBLE) AS dst FROM edges",
        "counted AS SELECT src, dst, 1 AS weight FROM edges",
        "labelled AS SELECT src, dst, 1.0 AS label FROM edges",
        "named AS SELECT CAST(src AS VARCHAR) AS vertex FROM edges",
        "vertices AS SELECT src AS vertex FROM edges",
        "edge_ids AS SELECT src AS edge_id FROM edges",
        "pairs AS SELECT src AS first, dst AS second FROM edges",
        "vectors AS SELECT src AS id, CAST(dst AS REAL) AS d0, CAST(src AS REAL) AS d1 FROM edges",
        "lists AS SELECT id, make_array(d0, d1) AS v FROM vectors",
        "lists_and_more AS SELECT id, make_array(d0, d1) AS v, d0 FROM vectors",
        "dates AS SELECT id, DATE '2024-01-01' AS day FROM vectors",
        "bytes AS SELECT id, arrow_cast(v, 'List(Int8)') AS v FROM lists",
        "bare_ids AS SELECT id FROM vectors",
    ] {
        client.execute_update(format!("CREATE VIEW {view}"), None).await.unwrap();
    }

    let kmeans = |more: &[(&'static str, serde_json::Value)]| {
        let options = [("n_clusters", serde_json::json!(1)), ("metric", serde_json::json!("sqeuclidean"))];
        options.into_iter().chain(more.iter().cloned()).collect::<Vec<_>>()
    };
    let json = |value: serde_json::Value| value;
    type Call<'a> = (&'a str, &'a [(&'a str, &'a str)], Vec<(&'a str, serde_json::Value)>, &'a str);
    let calls: Vec<Call<'_>> = vec![
        // A name.
        ("cugraph_page_rank", &[("edges", "edges")], vec![], "unknown_gpu_function"),
        ("cuvs_kmean", &[("input", "vectors")], vec![], "unknown_gpu_function"),
        ("cuml_svd", &[("input", "vectors")], vec![], "unknown_gpu_function"),
        ("cugraph_pagerank", &[("edges", "edges"), ("vertices", "vertices")], vec![], "unknown_relation_role"),
        ("cuvs_kmeans", &[("input", "vectors"), ("queries", "vectors")], kmeans(&[]), "unknown_relation_role"),
        ("cugraph_pagerank", &[("edges", "edges")], vec![("damping", json(0.8.into()))], "unknown_option"),
        ("cuvs_kmeans", &[("input", "vectors")], kmeans(&[("clusters", 1.into())]), "unknown_option"),
        (
            "cuml_tsvd",
            &[("input", "vectors")],
            vec![("n_components", 1.into()), ("components", 1.into())],
            "unknown_option",
        ),
        // A missing part.
        ("cugraph_pagerank", &[], vec![], "missing_relation"),
        ("cugraph_jaccard", &[("edges", "edges")], vec![], "missing_relation"),
        ("cuvs_kmeans", &[], kmeans(&[]), "missing_relation"),
        ("cuml_tsvd", &[], vec![("n_components", 1.into())], "missing_relation"),
        ("cugraph_sssp", &[("edges", "edges")], vec![], "missing_argument"),
        ("cuvs_kmeans", &[("input", "vectors")], vec![("metric", "sqeuclidean".into())], "missing_argument"),
        ("cuml_tsvd", &[("input", "vectors")], vec![], "missing_argument"),
        ("cugraph_bfs", &[("edges", "edges")], vec![], "missing_or_invalid_option"),
        (
            "cugraph_bfs",
            &[("edges", "edges"), ("sources", "vertices")],
            vec![("source_vertex", 1.into())],
            "missing_or_invalid_option",
        ),
        (
            "cugraph_bfs",
            &[("edges", "edges")],
            vec![("source_vertex", 1.into()), ("output_mode", "path".into())],
            "missing_relation",
        ),
        ("cugraph_force_atlas2", &[("edges", "edges")], vec![("prevent_overlapping", true.into())], "missing_relation"),
        // Values.
        ("cugraph_pagerank", &[("edges", "edges")], vec![("alpha", 2.0.into())], "missing_or_invalid_option"),
        ("cugraph_pagerank", &[("edges", "edges")], vec![("max_iterations", "x".into())], "missing_or_invalid_option"),
        (
            "cugraph_pagerank",
            &[("edges", "edges")],
            vec![("duplicate_edges", "sum".into())],
            "missing_or_invalid_option",
        ),
        (
            "cugraph_weakly_connected_components",
            &[("edges", "edges")],
            vec![("directed", true.into())],
            "unsupported_option",
        ),
        (
            "cugraph_jaccard",
            &[("edges", "edges"), ("vertex_pairs", "pairs")],
            vec![("directed", true.into())],
            "unsupported_option",
        ),
        (
            "cuvs_kmeans",
            &[("input", "vectors")],
            vec![("n_clusters", 0.into()), ("metric", "sqeuclidean".into())],
            "missing_or_invalid_option",
        ),
        ("cuml_tsvd", &[("input", "vectors")], vec![("n_components", 0.into())], "missing_or_invalid_option"),
        // Relations that do not go together.
        (
            "cugraph_bfs",
            &[("edges", "edges"), ("target_vertices", "vertices")],
            vec![("source_vertex", 1.into())],
            "missing_or_invalid_option",
        ),
        (
            "cugraph_bfs",
            &[("edges", "edges"), ("include_vertices", "vertices"), ("exclude_vertices", "vertices")],
            vec![("source_vertex", 1.into())],
            "conflicting_relations",
        ),
        (
            "cugraph_bfs",
            &[("edges", "edges"), ("include_edge_ids", "edge_ids")],
            vec![("source_vertex", 1.into())],
            "column_not_found",
        ),
        (
            "cugraph_force_atlas2",
            &[("edges", "edges"), ("vertex_attributes", "vertices")],
            vec![],
            "missing_vertex_attribute",
        ),
        // Columns.
        ("cugraph_pagerank", &[("edges", "one_ended")], vec![], "column_not_found"),
        ("cugraph_pagerank", &[("edges", "labelled")], vec![], "unrecognized_relation_column"),
        ("cugraph_pagerank", &[("edges", "real_ids")], vec![], "unsupported_vertex_dtype"),
        ("cugraph_pagerank", &[("edges", "counted")], vec![], "unsupported_weight_dtype"),
        ("cugraph_bfs", &[("edges", "edges"), ("sources", "named")], vec![], "vertex_dtype_mismatch"),
        ("cuvs_kmeans", &[("input", "edges")], kmeans(&[]), "column_not_found"),
        ("cuvs_kmeans", &[("input", "bare_ids")], kmeans(&[]), "missing_vector_features"),
        ("cuvs_kmeans", &[("input", "dates")], kmeans(&[]), "unsupported_type"),
        ("cuvs_kmeans", &[("input", "lists_and_more")], kmeans(&[]), "list_vector_with_additional_features"),
        ("cuml_tsvd", &[("input", "dates")], vec![("n_components", 1.into())], "unsupported_type"),
        (
            "cuvs_brute_force_knn",
            &[("dataset", "lists"), ("queries", "bytes")],
            vec![("k", 1.into()), ("metric", "sqeuclidean".into())],
            "unsupported_type",
        ),
    ];
    let mut defects = Vec::new();
    for (function, relations, options, reason) in &calls {
        let sql_value = |value: &serde_json::Value| match value {
            serde_json::Value::String(text) => format!("'{text}'"),
            other => other.to_string(),
        };
        let arguments = relations.iter().map(|(role, view)| format!("{role} => (SELECT * FROM {view})"));
        let arguments = arguments.chain(options.iter().map(|(name, value)| format!("{name} => {}", sql_value(value))));
        let sql = format!("SELECT * FROM {function}({})", arguments.collect::<Vec<_>>().join(", "));
        let (batch, _, _) = assert_rejection_surfaces_agree(&mut client, &sql).await;
        let summary: serde_json::Value =
            serde_json::from_str(coverage_string(&batch, &batch.schema(), "detail_json", 0)).unwrap();

        let relations = relations.iter().map(|(role, view)| (role.to_string(), serde_json::json!({ "table": view })));
        let options = options.iter().map(|(name, value)| (name.to_string(), value.clone()));
        let call = serde_json::json!({
            "relations": relations.collect::<serde_json::Map<_, _>>(),
            "options": options.collect::<serde_json::Map<_, _>>(),
        });
        let validate = format!(
            "SELECT error_code, function_name, details_json, message FROM gpu_validate_call('{function}', '{call}')"
        );
        let row = execute_batches(&mut client, &validate).await.remove(0);
        let cell = |column: usize| array_value_to_string(row.column(column), 0).unwrap();
        let details: serde_json::Value = serde_json::from_str(&cell(2)).unwrap();
        assert!(details["other_problems"].is_null(), "{sql}: {details}");
        if (cell(0), cell(1)) != (reason.to_string(), function.to_string()) {
            defects.push(format!("{sql}: expected {reason}: {row:?}"));
        }
        let mut compare = |fact: &str, stated: &serde_json::Value, validated: &serde_json::Value| {
            if stated != validated {
                defects.push(format!("{sql}: {fact}: {stated} when it runs, {validated} when it is validated"));
            }
        };
        compare("reason", &summary["reason"], &cell(0).into());
        compare("function_name", &summary["function_name"], &cell(1).into());
        for fact in ["argument", "relation_role", "field", "required_option"] {
            compare(fact, &summary[fact], &details[fact]);
        }
        for fact in ["actual_type", "expected_type", "expected_types", "precision_loss_possible"] {
            compare(fact, &summary["blocking"][fact], &details[fact]);
        }
        let schema = batch.schema();
        for fact in ["remedy_code", "remedy_kind", "remedy"] {
            let column = coverage_string_array(&batch, &schema, fact);
            compare(fact, &serde_json::json!(column.is_valid(0).then(|| column.value(0))), &details[fact]);
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
    server.abort();
}

/// The engine finds the values of these calls wrong while they run, so
/// `EXPLAIN GPU` plans them. The status of DoGet and the statistics state the
/// facts of a planning rejection, and the call that follows the remedy returns
/// rows.
#[cfg(all(feature = "cugraph", feature = "cuvs", feature = "cuml"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_rejected_for_its_values_states_the_facts_of_a_planning_rejection() {
    struct Case {
        function: &'static str,
        options: &'static str,
        rejected: &'static str,
        corrected: &'static str,
        reason: &'static str,
        names_the_column: bool,
        /// The code, or a part of the message when no code is right for every
        /// query with the reason.
        remedy: Result<(&'static str, &'static str), &'static str>,
    }
    let cases = [
        Case {
            function: "cugraph_pagerank",
            options: "",
            rejected: "CAST(s * 2 - 3 AS DOUBLE) AS weight FROM pairs",
            corrected: "CAST(s * 2 - 3 AS DOUBLE) AS weight FROM pairs WHERE s * 2 - 3 >= 0",
            reason: "weight_out_of_range",
            names_the_column: true,
            remedy: Ok((
                "filter_invalid_values",
                "Filter out or change the rows whose value in the column is negative, NaN or infinite.",
            )),
        },
        Case {
            function: "cugraph_pagerank",
            options: "",
            rejected: "CAST(3e38 AS FLOAT) AS weight FROM pairs",
            corrected: "CAST(CAST(3e38 AS FLOAT) AS DOUBLE) AS weight FROM pairs",
            reason: "weight_sum_overflow",
            names_the_column: true,
            remedy: Ok(("cast_to_double", "Cast the input column to DOUBLE if precision loss is acceptable.")),
        },
        Case {
            function: "cugraph_pagerank",
            options: "",
            rejected: "CAST(1e308 AS DOUBLE) AS weight FROM pairs",
            corrected: "CAST(1e308 AS DOUBLE) / 1e308 AS weight FROM pairs",
            reason: "weight_sum_overflow",
            names_the_column: true,
            remedy: Ok((
                "scale_down_values",
                "Divide every value in the column by the same large number. A ForceAtlas2 layout changes with the size \
                 of its weights.",
            )),
        },
        Case {
            function: "cugraph_pagerank",
            options: "",
            rejected: "CAST('1e-310' AS DOUBLE) AS weight FROM pairs",
            corrected: "CAST('1e-310' AS DOUBLE) * 1e200 AS weight FROM pairs",
            reason: "weight_out_of_range",
            names_the_column: true,
            remedy: Ok(("scale_up_values", "Multiply every value in the column by the same large number.")),
        },
        Case {
            function: "cugraph_sssp",
            options: ", source_vertex => 1",
            rejected: "CAST(0 AS DOUBLE) AS weight FROM pairs",
            corrected: "CAST(1 AS DOUBLE) AS weight FROM pairs",
            reason: "distance_step_too_small",
            names_the_column: true,
            remedy: Err("use cugraph_bfs"),
        },
        // No single input is known to be the cause.
        Case {
            function: "cugraph_force_atlas2",
            options: ", directed => false",
            rejected: "CAST(1e20 AS FLOAT) AS weight FROM pairs",
            corrected: "CAST(1 AS FLOAT) AS weight FROM pairs",
            reason: "positions_not_finite",
            names_the_column: false,
            remedy: Ok((
                "reduce_layout_values",
                "Use smaller weights, vertex attributes, initial positions and options, with every value finite and \
                 every mass above zero.",
            )),
        },
    ];
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from([
        ("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string()),
        ("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string()),
    ]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    client
        .execute_update(
            "CREATE VIEW pairs AS SELECT * FROM (VALUES (1, 2), (2, 3), (1, 3)) AS t(s, d)".to_string(),
            None,
        )
        .await
        .unwrap();

    for Case { function, options, rejected, corrected, reason, names_the_column, remedy } in cases {
        let call = |weight: &str| {
            format!(
                "SELECT * FROM {function}(edges => (SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, {weight})\
                 {options})"
            )
        };
        let sql = call(rejected);
        let info = client.execute(format!("EXPLAIN GPU {sql}"), None).await.unwrap();
        let (schema, batches) = execute_flight_info_with_stream_schema(&mut client, info).await;
        assert_coverage_summary(&batches[0], &schema, 0, "native");

        let (status, at_flight_info) = rejected_status(&mut client, &sql).await;
        assert!(!at_flight_info, "{sql}");
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        let subject = format!("field `edges.weight` of {function}");
        let of_column = |value| names_the_column.then_some(value);
        for (key, fact, expected) in [
            (ERROR_CODE_METADATA_KEY, None, Some("graph_input_invalid")),
            (REASON_METADATA_KEY, Some("reason"), Some(reason)),
            (BLOCKING_KIND_METADATA_KEY, Some("blocking_kind"), of_column("relation_field")),
            (BLOCKING_SUBJECT_METADATA_KEY, Some("blocking_subject"), of_column(&subject)),
            (FUNCTION_NAME_METADATA_KEY, Some("function_name"), Some(function)),
            (RELATION_ROLE_METADATA_KEY, Some("relation_role"), of_column("edges")),
            (FIELD_METADATA_KEY, Some("field"), of_column("weight")),
            (REMEDY_CODE_METADATA_KEY, Some("remedy_code"), remedy.ok().map(|(code, _)| code)),
            (REMEDY_KIND_METADATA_KEY, Some("remedy_kind"), remedy.ok().map(|_| "user_action")),
            (REMEDY_METADATA_KEY, Some("remedy"), remedy.ok().map(|(_, sentence)| sentence)),
            (OMITTED_FACTS_METADATA_KEY, Some("omitted_facts"), None),
        ] {
            let metadata = status.metadata().get(key).map(|value| value.to_str().unwrap());
            assert_eq!(metadata, expected, "{sql}: {key}: {status:?}");
            let Some(fact) = fact else { continue };
            let line = stats.lines().find_map(|line| line.strip_prefix(&format!("fact.{fact}=")));
            assert_eq!(line, expected, "{sql}: {fact}: {stats}");
        }
        if let Err(advice) = remedy {
            assert!(status.message().contains(advice), "{}", status.message());
        }

        let rows =
            execute_batches(&mut client, &call(corrected)).await.iter().map(RecordBatch::num_rows).sum::<usize>();
        assert!(rows > 0, "{corrected}");
    }

    // The function name is the one of the statement, also when a RAPIDS library
    // finds the defect, and a relation or a column is named when it is known.
    let graph = |call: &str| {
        let edges = "edges => (SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, CAST(1 AS DOUBLE) AS weight FROM";
        format!("SELECT * FROM {}", call.replace("EDGES", edges))
    };
    let text_source = |function: &str, vertex: &str| {
        format!(
            "SELECT * FROM {function}(edges => (SELECT CAST(s AS VARCHAR) AS src, CAST(d AS VARCHAR) AS dst, \
             CAST(1 AS DOUBLE) AS weight FROM pairs), source_vertex => '{vertex}')"
        )
    };
    let personalized = |value: &str| {
        graph(&format!(
            "cugraph_personalized_pagerank(EDGES pairs), \
             personalization => (SELECT CAST(1 AS INT) AS vertex, CAST({value} AS DOUBLE) AS value))"
        ))
    };
    let layout = |positions: &str| {
        graph(&format!(
            "cugraph_force_atlas2(EDGES pairs), directed => false, initial_positions => (SELECT vertex, \
             CAST(vertex AS FLOAT) AS x, CAST(1 AS FLOAT) AS y FROM (VALUES {positions}) AS p(vertex)))"
        ))
    };
    let positions = |vertices: &[i32]| {
        layout(&vertices.iter().map(|vertex| format!("(CAST({vertex} AS INT))")).collect::<Vec<_>>().join(", "))
    };
    let repeated = |options: &str| {
        graph(&format!(
            "cugraph_pagerank(EDGES (SELECT * FROM pairs UNION ALL SELECT d, s FROM pairs) AS b), directed => false{options})"
        ))
    };
    let kmeans = |feature: &str, clusters: u32| {
        format!(
            "SELECT * FROM cuvs_kmeans(input => (SELECT CAST(s * 10 + d AS BIGINT) AS id, {feature} AS d0 FROM pairs), \
             n_clusters => {clusters}, metric => 'sqeuclidean')"
        )
    };
    let regression = |label: &str| {
        let features = "CAST(s * 10 + d AS BIGINT) AS id, CAST(s AS FLOAT) AS d0, CAST(d AS FLOAT) AS d1";
        format!(
            "SELECT * FROM cuml_logistic_regression(training => (SELECT {features}, CAST({label} AS INT) AS label \
             FROM pairs), predict => (SELECT {features} FROM pairs))"
        )
    };
    let float = "CAST(s AS FLOAT)";
    for (rejected, corrected, function, reason, relation_role, field, remedy) in [
        (
            personalized("0"),
            personalized("1"),
            "cugraph_personalized_pagerank",
            Some("weight_out_of_range"),
            Some("personalization"),
            None,
            Some("provide_positive_value"),
        ),
        (
            graph("cugraph_bfs(EDGES pairs), source_vertex => 99)"),
            graph("cugraph_bfs(EDGES pairs), source_vertex => 1)"),
            "cugraph_bfs",
            None,
            None,
            None,
            None,
        ),
        (text_source("cugraph_sssp", "z"), text_source("cugraph_sssp", "1"), "cugraph_sssp", None, None, None, None),
        (text_source("cugraph_bfs", "z"), text_source("cugraph_bfs", "1"), "cugraph_bfs", None, None, None, None),
        (
            graph("cugraph_triangle_count_all(EDGES pairs), directed => true)"),
            graph("cugraph_triangle_count_all(EDGES pairs), directed => false)"),
            "cugraph_triangle_count_all",
            None,
            None,
            None,
            None,
        ),
        (
            repeated(""),
            repeated(", duplicate_edges => 'last'"),
            "cugraph_pagerank",
            Some("duplicate_edges"),
            Some("edges"),
            None,
            Some("resolve_duplicate_edges"),
        ),
        (
            positions(&[1, 2]),
            positions(&[1, 2, 3]),
            "cugraph_force_atlas2",
            Some("initial_positions_incomplete"),
            Some("initial_positions"),
            None,
            Some("complete_initial_positions"),
        ),
        (
            positions(&[1, 2, 2]),
            positions(&[1, 2, 3]),
            "cugraph_force_atlas2",
            Some("duplicate_vertex"),
            Some("initial_positions"),
            None,
            None,
        ),
        (
            kmeans(float, 200),
            kmeans(float, 2),
            "cuvs_kmeans",
            Some("cluster_count_exceeds_input_rows"),
            None,
            None,
            None,
        ),
        (
            kmeans("CASE WHEN s = 1 THEN CAST('NaN' AS FLOAT) ELSE 0.5 END", 2),
            kmeans(float, 2),
            "cuvs_kmeans",
            Some("non_finite_feature_value"),
            Some("input"),
            Some("d0"),
            None,
        ),
        (regression("1"), regression("s - 1"), "cuml_logistic_regression", None, None, None, None),
    ] {
        let (status, _) = rejected_status(&mut client, &rejected).await;
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        for (key, fact, expected) in [
            (FUNCTION_NAME_METADATA_KEY, "function_name", Some(function)),
            (RELATION_ROLE_METADATA_KEY, "relation_role", relation_role),
            (COLUMN_METADATA_KEY, "column", field),
            (REMEDY_CODE_METADATA_KEY, "remedy_code", remedy),
        ] {
            let metadata = status.metadata().get(key).map(|value| value.to_str().unwrap());
            assert_eq!(metadata, expected, "{rejected}: {key}: {status:?}");
            let line = stats.lines().find_map(|line| line.strip_prefix(&format!("fact.{fact}=")));
            assert_eq!(line, expected, "{rejected}: {fact}: {stats}");
        }
        if reason.is_some() {
            let metadata = status.metadata().get(REASON_METADATA_KEY).map(|value| value.to_str().unwrap());
            assert_eq!(metadata, reason, "{rejected}: {status:?}");
        }
        let rows = execute_batches(&mut client, &corrected).await.iter().map(RecordBatch::num_rows).sum::<usize>();
        assert!(rows > 0, "{corrected}");
    }

    server.abort();
}

/// A plan that `native_required` rejects states its first blocking candidate
/// on the summary row, in the status of DoGet and in the statistics. A remedy
/// is there only when its sentence is right for every query with that reason.
#[cfg(all(feature = "cuvs", feature = "cuml"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_required_native_plan_states_its_subject_and_remedy_on_every_surface() {
    const LISTS: &str = "FROM (VALUES (1, 10), (1, NULL), (1, 30), (2, NULL), (3, 5)) AS t(k, v) GROUP BY k ORDER BY k";
    let (listener, addr) = free_local_addr();
    let env =
        std::collections::BTreeMap::from([("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string())]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let dir = tempfile::tempdir().unwrap();
    write_update_edges_parquet(&dir.path().join("edges.parquet"));
    config.data_root = Some(dir.path().to_path_buf());
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let ignore_nulls = format!("SELECT k, array_agg(v) IGNORE NULLS AS vs {LISTS}");
    for (sql, remedy, facts) in [
        (
            "SELECT l.src FROM edges AS l LEFT JOIN edges AS r
             ON l.src = r.src AND CAST(l.dst AS DOUBLE) % CAST(r.dst AS DOUBLE) > 1",
            None,
            serde_json::json!({"kind": "binary_operator", "left_type": "Float64", "right_type": "Float64"}),
        ),
        (
            "SELECT l.src FROM edges AS l LEFT JOIN edges AS r ON l.src = r.src AND POWER(l.dst, r.dst) > 1",
            None,
            serde_json::json!({"kind": "scalar_function", "function": "power"}),
        ),
        (
            ignore_nulls.as_str(),
            Some("filter_out_nulls"),
            serde_json::json!({"kind": "aggregate_function", "function": "array_agg", "defect": "ignore_nulls"}),
        ),
        (
            "SELECT random() AS r FROM edges",
            Some("rewrite_expression"),
            serde_json::json!({"kind": "scalar_function", "function": "random"}),
        ),
        (
            "SELECT bit_xor(src) AS x FROM edges",
            Some("unsupported_operator_gap"),
            serde_json::json!({"kind": "aggregate_function", "function": "bit_xor"}),
        ),
        // A call that neither side can compute alone stays in the join.
        (
            "SELECT l.src FROM edges AS l LEFT JOIN edges AS r ON l.src = r.src AND to_hex(l.dst + r.dst) < 'a'",
            None,
            serde_json::json!({"kind": "scalar_function", "function": "to_hex"}),
        ),
    ] {
        let (batch, blocking, at_flight_info) = assert_rejection_surfaces_agree(&mut client, sql).await;
        assert!(!at_flight_info, "native lowering runs at execution: {sql}");
        for (key, value) in facts.as_object().unwrap() {
            assert_eq!(&blocking[key], value, "{sql}: {blocking}");
        }
        let schema = batch.schema();
        let candidate = coverage_candidate_row(&batch, &schema, "not_supported");
        for row in [0, candidate] {
            let code = coverage_string_array(&batch, &schema, "remedy_code");
            assert_eq!(code.is_valid(row).then(|| code.value(row)), remedy, "{sql}");
            assert_eq!(coverage_string(&batch, &schema, "blocking", row), blocking["text"], "{sql}");
            // The expression family and the types of both sides included.
            let detail: serde_json::Value =
                serde_json::from_str(coverage_string(&batch, &schema, "detail_json", row)).unwrap();
            assert_eq!(detail["blocking"], blocking, "{sql}");
        }
    }

    // The columns of a cuVS or cuML relation, which the binder resolves.
    const VECTORS: &str = "(SELECT src AS id, CAST(dst AS REAL) AS d0 FROM edges)";
    let kmeans = |input: &str| {
        format!("SELECT * FROM cuvs_kmeans(input => ({input}), n_clusters => 1, metric => 'sqeuclidean')")
    };
    let regression = |training: &str| {
        format!("SELECT * FROM cuml_logistic_regression(training => ({training}), predict => {VECTORS})")
    };
    for (sql, code, role, reason, field) in [
        (kmeans("SELECT src AS id, dst AS d0 FROM edges"), "unsupported_type", "input", None, "d0"),
        (
            kmeans(&format!("SELECT l.id, r.id, l.d0 FROM {VECTORS} AS l JOIN {VECTORS} AS r ON l.id = r.id")),
            "datafusion_planning",
            "input",
            Some("ambiguous_column"),
            "id",
        ),
        (
            kmeans("SELECT CAST(dst AS REAL) AS d0 FROM edges"),
            "field_not_found",
            "input",
            Some("column_not_found"),
            "id",
        ),
        (
            regression("SELECT src AS id, dst AS d0, CAST(src AS INT) AS label FROM edges"),
            "unsupported_type",
            "training",
            None,
            "d0",
        ),
        (
            regression(&format!(
                "SELECT l.id, r.id, l.d0, CAST(1 AS INT) AS label FROM {VECTORS} AS l JOIN {VECTORS} AS r ON true"
            )),
            "datafusion_planning",
            "training",
            Some("ambiguous_column"),
            "id",
        ),
        (
            regression("SELECT src AS id, CAST(dst AS REAL) AS d0 FROM edges"),
            "invalid_request",
            "training",
            Some("missing_label"),
            "label",
        ),
    ] {
        let (batch, blocking, at_flight_info) = assert_rejection_surfaces_agree(&mut client, &sql).await;
        assert!(at_flight_info, "{sql}");
        assert_eq!(coverage_string(&batch, &batch.schema(), "reason_code", 0), code, "{sql}");
        for (key, value) in [("kind", "relation_field"), ("relation_role", role), ("field", field)] {
            assert_eq!(blocking[key], value, "{sql}: {blocking}");
        }
        assert_eq!(blocking["reason"], reason.unwrap_or(code), "{sql}: {blocking}");
        assert_eq!(blocking["expected_type"].is_string(), code == "unsupported_type", "{sql}: {blocking}");
    }

    // A parameter without a cast has no type, and NULL has one.
    for (sql, reason, actual_type, remedy) in [
        (kmeans("SELECT src AS id, $1 AS d0 FROM edges"), "parameter_without_type", None, Some("cast_parameter")),
        (kmeans("SELECT src AS id, [$1] AS v FROM edges"), "parameter_without_type", None, Some("cast_parameter")),
        (
            regression("SELECT id, d0, CAST(1 AS INT) AS label FROM (SELECT src AS id, $1 AS d0 FROM edges) AS e"),
            "parameter_without_type",
            None,
            Some("cast_parameter"),
        ),
        (kmeans("SELECT src AS id, NULL AS d0 FROM edges"), "unsupported_type", Some("Null"), None),
    ] {
        let status = unwrap_flight_status(client.prepare(sql.clone(), None).await.unwrap_err());
        let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
        assert_eq!(metadata(REASON_METADATA_KEY), Some(reason), "{sql}");
        assert_eq!(metadata(ACTUAL_TYPE_METADATA_KEY), actual_type, "{sql}");
        assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), remedy, "{sql}");
    }

    // The type that the rejection states prepares a call that runs.
    let vector = ListArray::from_iter_primitive::<Float32Type, _, _>([Some([Some(1.0), Some(0.5)])]);
    for (dataset, expected, cast, value) in [
        (
            "SELECT CAST(1 AS BIGINT) AS id, CAST([1.0, 0.5] AS FLOAT[]) AS v",
            "FixedSizeList, List, or LargeList with Float32 elements",
            "FLOAT[]",
            Arc::new(vector) as ArrayRef,
        ),
        (
            "SELECT src AS id, CAST(dst AS REAL) AS v FROM edges",
            "Float32",
            "FLOAT",
            Arc::new(Float32Array::from(vec![1.0])) as ArrayRef,
        ),
    ] {
        let sql = format!(
            "SELECT neighbor_id FROM cuvs_brute_force_knn(dataset => ({dataset}), \
             queries => (SELECT CAST(0 AS BIGINT) AS id, $1 AS v), k => 1, metric => 'sqeuclidean')"
        );
        let status = unwrap_flight_status(client.prepare(sql.clone(), None).await.unwrap_err());
        let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
        assert_eq!(metadata(EXPECTED_TYPE_METADATA_KEY), Some(expected), "{sql}");
        let sql = sql.replace("$1", &format!("CAST($1 AS {cast})"));
        let mut prepared = client.prepare(sql, None).await.unwrap();
        prepared.set_parameters(RecordBatch::try_from_iter([("$1", value)]).unwrap()).unwrap();
        let info = prepared.execute().await.unwrap();
        let (_, batches) = execute_flight_info_with_stream_schema(&mut client, info).await;
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1, "{dataset}");
    }

    // A call that names no field, and a plan that query planning refuses.
    for (sql, reason, argument) in [
        (
            kmeans("SELECT src AS id, CAST(dst AS REAL) AS d0 FROM edges")
                .replace("n_clusters => 1", "n_clusters => 0"),
            "missing_or_invalid_option",
            Some("n_clusters"),
        ),
        (
            format!("SELECT * FROM cuvs_pairwise_distance(x => {VECTORS}, y => {VECTORS})"),
            "missing_argument",
            Some("metric"),
        ),
        (kmeans("SELECT src AS id FROM edges"), "missing_vector_features", None),
        (
            format!(
                "SELECT * FROM cuvs_pairwise_distance(metric => 'sqeuclidean', x => {VECTORS},
                     y => (SELECT src AS id, CAST(dst AS REAL) AS d0, CAST(dst AS REAL) AS d1 FROM edges))"
            ),
            "vector_dimension_mismatch",
            None,
        ),
        (
            format!(
                "SELECT * FROM cuml_logistic_regression(predict => (SELECT *, 1 AS label FROM {VECTORS}),
                     training => (SELECT src AS id, CAST(dst AS REAL) AS d0, CAST(src AS INT) AS label FROM edges))"
            ),
            "predict_relation_has_label",
            None,
        ),
        (
            "SELECT l.src FROM edges AS l LEFT JOIN edges AS r ON l.src = r.src AND l.dst / r.dst > 1".to_string(),
            "unsupported_expression",
            None,
        ),
    ] {
        let (batch, _, at_flight_info) = assert_rejection_surfaces_agree(&mut client, &sql).await;
        let detail: serde_json::Value =
            serde_json::from_str(coverage_string(&batch, &batch.schema(), "detail_json", 0)).unwrap();
        assert_eq!(
            (detail["reason"].as_str(), detail["argument"].as_str()),
            (Some(reason), argument),
            "{sql}: {detail}"
        );
        assert_eq!(detail["function_name"].is_string(), at_flight_info, "{sql}: {detail}");
    }

    // The server runs a metadata query on DataFusion in this mode too, and the
    // report says so.
    for sql in [
        "SELECT * FROM gpu_list_functions()",
        "SELECT table_name FROM information_schema.tables ORDER BY table_name",
        "SELECT (SELECT count(*) FROM gpu_list_functions()) AS n",
        "SELECT 1 WHERE EXISTS (SELECT 1 FROM gpu_list_functions())",
        "WITH c AS (SELECT table_name, column_name FROM information_schema.columns) SELECT * FROM c",
        "SELECT * FROM GPU_LIST_FUNCTIONS()",
        "SELECT * FROM \"gpu_list_functions\"()",
        "SELECT * FROM Algeon_Version()",
    ] {
        let info = client.execute(format!("EXPLAIN GPU {sql}"), None).await.unwrap();
        let (schema, batches) = execute_flight_info_with_stream_schema(&mut client, info).await;
        assert_coverage_summary(&batches[0], &schema, 0, "cpu");
        assert_eq!(batches[0].num_rows(), 1, "{sql}");
        for column in ["blocking", "remedy_code", "remedy"] {
            assert!(coverage_string_array(&batches[0], &schema, column).is_null(0), "{sql}: {column}");
        }
        let coverage: serde_json::Value =
            serde_json::from_str(coverage_string(&batches[0], &schema, "coverage_json", 0)).unwrap();
        assert_eq!(coverage["validated_under"]["final_plan_requirements"], serde_json::json!([]), "{coverage}");
        for statement in [sql.to_string(), format!("EXPLAIN {sql}"), format!("EXPLAIN ANALYZE {sql}")] {
            let rows = execute_batches(&mut client, &statement).await.iter().map(RecordBatch::num_rows).sum::<usize>();
            assert!(rows > 0, "{statement}");
        }
    }
    // `INTO` makes it a statement that creates a table, which has the
    // requirements of the mode.
    for writes in
        ["SELECT * INTO copied FROM gpu_list_functions()", "CREATE TABLE copied AS SELECT * FROM gpu_list_functions()"]
    {
        let (status, _) = rejected_status(&mut client, writes).await;
        let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
        assert_eq!(metadata(REASON_METADATA_KEY), Some("unsupported_operator"), "{writes}: {status:?}");
        assert_eq!(metadata(BLOCKING_SUBJECT_METADATA_KEY), Some("metadata function gpu_list_functions"), "{writes}");
    }
    for mixed in [
        "SELECT f.function_name FROM gpu_list_functions() AS f JOIN edges ON true",
        "WITH f AS (SELECT * FROM gpu_list_functions()) SELECT (SELECT count(*) FROM f), src FROM edges",
    ] {
        assert_rejection_surfaces_agree(&mut client, mixed).await;
        let (status, _) = rejected_status(&mut client, &format!("EXPLAIN ANALYZE {mixed}")).await;
        assert!(status.message().starts_with("native_required mode rejected a plan"), "{mixed}: {status:?}");
    }

    // `filter_out_nulls` keeps DataFusion's result, NULL for a group without a
    // value included, also when the aggregate has a filter and an order.
    let text = |batches: &[RecordBatch]| {
        let cell = |batch: &RecordBatch, row| {
            batch.columns().iter().map(|column| array_value_to_string(column, row).unwrap()).collect::<Vec<_>>()
        };
        batches.iter().flat_map(|batch| (0..batch.num_rows()).map(|row| cell(batch, row))).collect::<Vec<_>>()
    };
    for (rejected, corrected) in [
        ("array_agg(v) IGNORE NULLS", "array_agg(v) FILTER (WHERE v IS NOT NULL)"),
        (
            "array_agg(v ORDER BY v DESC) FILTER (WHERE v > 5) IGNORE NULLS",
            "array_agg(v ORDER BY v DESC) FILTER (WHERE v > 5 AND v IS NOT NULL)",
        ),
    ] {
        let expected = SessionContext::new().sql(&format!("SELECT k, {rejected} AS vs {LISTS}")).await.unwrap();
        let actual = execute_batches(&mut client, &format!("SELECT k, {corrected} AS vs {LISTS}")).await;
        assert_eq!(text(&actual), text(&expected.collect().await.unwrap()), "{corrected}");
    }

    // A bound value is a literal of the rejected expression. The subject shows
    // the expression without it.
    let mut prepared = client.prepare("SELECT to_hex(src + $1) AS h FROM edges".to_string(), None).await.unwrap();
    prepared
        .set_parameters(
            RecordBatch::try_from_iter([("p0", Arc::new(Int64Array::from(vec![8675309])) as ArrayRef)]).unwrap(),
        )
        .unwrap();
    let info = prepared.execute().await.unwrap();
    let status = unwrap_flight_status(client.do_get(info.endpoint[0].ticket.clone().unwrap()).await.unwrap_err());
    let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
    let subject = metadata(BLOCKING_SUBJECT_METADATA_KEY).unwrap();
    assert!(subject.starts_with("scalar function to_hex in `"), "{subject}");
    assert_eq!(metadata(REMEDY_CODE_METADATA_KEY), Some("rewrite_expression"));
    let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
    assert!(stats.contains(&format!("fact.blocking_subject={subject}\n")), "{stats}");
    for output in [format!("{status:?}"), stats] {
        assert!(!output.contains("8675309"), "{output}");
    }

    server.abort();
}

fn write_explain_gpu_labels_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![Field::new("label", DataType::Utf8, false)]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(StringArray::from(vec!["Alpha", "beta", "ALMANAC"]))])
            .unwrap();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, Some(WriterProperties::builder().build())).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn coverage_summary_row(batch: &RecordBatch, schema: &Schema) -> usize {
    (0..batch.num_rows())
        .find(|row| coverage_string(batch, schema, "row_kind", *row) == "summary")
        .expect("coverage output must have one summary row")
}

pub(super) fn coverage_candidate_row(batch: &RecordBatch, schema: &Schema, expected_outcome: &str) -> usize {
    (0..batch.num_rows())
        .find(|row| {
            coverage_string(batch, schema, "row_kind", *row) == "candidate"
                && coverage_string(batch, schema, "outcome", *row) == expected_outcome
        })
        .unwrap_or_else(|| panic!("coverage output must contain a {expected_outcome} candidate row: {batch:?}"))
}

fn assert_coverage_summary(batch: &RecordBatch, schema: &Schema, summary: usize, expected_gpu_path: &str) {
    assert_eq!(coverage_string(batch, schema, "row_kind", summary), "summary");
    assert_eq!(
        coverage_string(batch, schema, "gpu_path", summary),
        expected_gpu_path,
        "coverage_json={}",
        coverage_string(batch, schema, "coverage_json", summary)
    );
}

fn assert_coverage_rows_equal_except_query_id(expected: &RecordBatch, actual: &RecordBatch) {
    assert_eq!(expected.schema(), actual.schema());
    assert_eq!(expected.num_rows(), actual.num_rows());
    for column in 1..expected.num_columns() {
        assert_eq!(
            expected.column(column).to_data(),
            actual.column(column).to_data(),
            "coverage column {} differs between UDTF and EXPLAIN GPU",
            expected.schema().field(column).name()
        );
    }
}

fn utf8_values(array: &ArrayRef) -> Vec<String> {
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return values.iter().map(|value| value.expect("fixture labels are non-null").to_string()).collect();
    }
    if let Some(values) = array.as_any().downcast_ref::<StringViewArray>() {
        return values.iter().map(|value| value.expect("fixture labels are non-null").to_string()).collect();
    }
    panic!("mixed-boundary result label must be a UTF-8 Arrow array, got {:?}", array.data_type());
}

pub(super) fn coverage_string<'a>(batch: &'a RecordBatch, schema: &Schema, column: &str, row: usize) -> &'a str {
    let values = coverage_string_array(batch, schema, column);
    assert!(values.is_valid(row), "{column} must be non-null at row {row}: {batch:?}");
    values.value(row)
}

fn coverage_string_array<'a>(batch: &'a RecordBatch, schema: &Schema, column: &str) -> &'a StringArray {
    batch
        .column(schema.index_of(column).unwrap())
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap_or_else(|| panic!("{column} must be Utf8"))
}
