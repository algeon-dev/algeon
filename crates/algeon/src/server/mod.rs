//! Opt-in Flight SQL server for `algeon`.
//!
//! DataFusion applications can embed this module directly. The workspace's
//! `algeon-server` package is only a standalone process launcher over this
//! API; configuration, session construction, Flight SQL behavior, and error
//! projection are owned here.
//!
//! The listener serves plaintext unless [`ServerConfig::tls`] is set, for an
//! address-bound and a prebound listener alike.
//!
//! Accepted HTTP/2 connections use [`ServerConfig::http2_keepalive`], defaulting
//! to a ping after 30 seconds without inbound traffic and a 10-second acknowledgement timeout.
//! Connection loss drops the Flight result stream, cancelling its attempt and
//! releasing its grant after native cleanup. A client that acknowledges pings can keep
//! an unread result under backpressure; keepalive imposes no query idle deadline.

use std::{net::SocketAddr, sync::Arc, time::Instant};

use arrow_flight::flight_service_server::FlightServiceServer;
use async_trait::async_trait;
use datafusion::{catalog::SchemaProvider, prelude::SessionContext};
use futures::future::{BoxFuture, select_all};
use query_runtime::runtime::GpuBackendDeviceStartupRecord;
use tokio::{
    net::TcpListener,
    signal::unix::{SignalKind, signal},
    sync::oneshot,
    task::JoinHandle,
};
use tokio_util::sync::CancellationToken;
use tonic::transport::{Server, server::TcpIncoming};
use tonic_health::pb::health_server::HealthServer;

pub(crate) use crate::{
    attempt, backend, capability, cugraph_sql, cuml_sql, error as adapter_error, gpu_coverage, native_exec,
    native_report, planner, report, session as adapter_session,
};
use crate::{
    build_info::build_info,
    server::{
        backend::{GpuBackend, GpuDeviceInstallationBounds, GpuDeviceProfile, GpuMemoryOwnership, GpuQueuePolicy},
        config::{ConfigSources, non_default_settings},
        copy::CopyOutputs,
        cugraph_sql::CUGRAPH_OPERATION_REGISTRY,
        forced_exit::{ExitWatchdog, exit_after_gpu_fault},
        health::ServerHealth,
        otlp::MetricsExportTask,
        shutdown_token::{ServerShutdownToken, ShutdownCause},
    },
};

mod admission;
mod auth;
mod cancel;
mod config;
mod coordinator;
mod copy;
mod diagnostics;
mod error;
mod flight;
mod forced_exit;
mod health;
mod io_lifecycle;
mod observability;
mod otlp;
mod session;
mod shutdown_token;

pub use auth::{AuthConfig, AuthMode, PasswordHashError, StaticUserConfig, hash_password, verify_password};
pub use config::{
    ALGEON_SERVER_CONFIG_FILE_ENV, ALGEON_SERVER_LOG_ENV, ALGEON_SERVER_LOG_FORMAT_ENV, ConfigValueSource,
    CugraphServerConfig, Http2Keepalive, LoadedServerConfig, ServerConfig, ServerIcebergCatalogConfig,
    ServerIcebergCatalogKind, ServerIcebergGlueCatalogConfig, ServerIcebergRestAuth, ServerIcebergRestCatalogConfig,
    ServerIcebergSecret, ServerObservabilityConfig, ServerOtlpConfig,
};
pub use copy::CopyTarget;
pub use error::{
    ACTUAL_TYPE_METADATA_KEY, ARGUMENT_METADATA_KEY, BLOCKING_KIND_METADATA_KEY, BLOCKING_SUBJECT_METADATA_KEY,
    COLUMN_METADATA_KEY, ERROR_CODE_METADATA_KEY, ERROR_KIND_METADATA_KEY, ERROR_OPERATION_METADATA_KEY,
    ERROR_STATUS_METADATA_KEY, EXPECTED_TYPE_METADATA_KEY, EXPECTED_TYPES_METADATA_KEY, FIELD_METADATA_KEY,
    FUNCTION_NAME_METADATA_KEY, NATIVE_MESSAGE_METADATA_KEY, OMITTED_FACTS_METADATA_KEY,
    PRECISION_LOSS_POSSIBLE_METADATA_KEY, PREDICATE_ROLE_METADATA_KEY, REASON_METADATA_KEY, RELATION_ROLE_METADATA_KEY,
    REMEDY_CODE_METADATA_KEY, REMEDY_KIND_METADATA_KEY, REMEDY_METADATA_KEY, REQUIRED_OPTION_METADATA_KEY, Result,
    ServerError, UNSUPPORTED_COLUMN_METADATA_KEY, UNSUPPORTED_COLUMN_ROLE_METADATA_KEY,
    UNSUPPORTED_COLUMN_TYPE_METADATA_KEY,
};
pub use otlp::OtlpMetricsExporter;
pub use session::build_session_context_with_backend;

/// Build the server's bounded query-service backend from a validated config.
pub fn backend_from_server_config(config: &ServerConfig) -> Result<GpuBackend> {
    let devices = config.resolve_gpu_devices()?;
    let mut builder = GpuBackend::builder();
    if let Some(store) = &config.vector_indexes {
        builder = builder.with_vector_index_store(store.clone());
    }
    builder
        .with_execution_mode(config.native_optimizer_config.execution_mode())
        .with_native_execution_config(config.native_optimizer_config.native_execution_config().clone())
        .with_native_optimizer_options(config.native_optimizer_config.native_optimizer_options().clone())
        .with_devices(devices)
        .with_queue_policy(admission::server_queue_policy(config))
        .build()
        .map_err(backend_build_error)
}

/// A rejected configuration keeps its setting, value, and accepted range in
/// the server message. The startup log line prints the message in full, while
/// it bounds the cause chain.
fn backend_build_error(error: adapter_error::Error) -> ServerError {
    if error.code() == adapter_error::ErrorCode::InvalidConfiguration {
        return ServerError::session(format!("invalid server configuration: {}", error.message()), error);
    }
    ServerError::session("failed to initialize query service admission", error)
}

/// Flight SQL server shutdown source.
#[derive(Debug, Clone, Default)]
pub enum ServerShutdown {
    /// Drain on SIGINT or SIGTERM. For a process that only runs this server:
    /// a drain that outlives `observability.shutdown_grace_secs`, or a second
    /// signal, ends the process without running its `atexit` hooks. If the
    /// GPU backend cannot recover by the end of the drain, the process ends
    /// the same way with exit code 69.
    #[default]
    OsSignals,
    /// [`Self::OsSignals`], and drain when the GPU backend can no longer run
    /// work in this process. The drain after such a fault always ends the
    /// process with exit code 69, so that a supervisor restarts it.
    ///
    /// `algeon_server` selects this variant unless `exit_on_gpu_fault` is
    /// `false`. With the other variants a fault does not start a drain: the
    /// server keeps running, rejects GPU queries and reports `NOT_SERVING`;
    /// its owner learns of the fault from
    /// [`GpuBackend::wait_for_unrecoverable_fault`].
    OsSignalsOrGpuFault,
    /// Drain when the caller-controlled token is cancelled. Never ends the
    /// process.
    Token(CancellationToken),
}

/// Updates the table names of schemas backed by an external catalog.
///
/// `SchemaProvider::table_names` is synchronous, so a schema over a remote
/// catalog answers it from names it fetched earlier. The server calls
/// [`Self::refresh`] for each schema a Flight SQL `GetTables` request selects,
/// before it reads that schema's names.
#[async_trait]
pub trait TableListRefresher: Send + Sync {
    /// Fetches the current table names of `schema`. Succeeds without effect
    /// for a provider type the implementation does not recognize.
    ///
    /// A failure must leave the names `schema` already lists in place: the
    /// server logs the error and answers `GetTables` from them.
    async fn refresh(&self, schema: &dyn SchemaProvider) -> adapter_error::Result<()>;
}

/// Builder for the embeddable Flight SQL server.
#[derive(Default)]
pub struct FlightSqlServerBuilder {
    config: Option<ServerConfig>,
    sources: Option<ConfigSources>,
    backend: Option<GpuBackend>,
    session_context: Option<Arc<SessionContext>>,
    table_list_refresher: Option<Arc<dyn TableListRefresher>>,
    listener: Option<std::net::TcpListener>,
    shutdown: ServerShutdown,
}

/// Embeddable Flight SQL server assembled from a [`ServerConfig`].
pub struct FlightSqlServer {
    transport: Server,
    tls_enabled: bool,
    service: flight::DatafusionAlgeonFlightSqlService,
    listen: Listen,
    shutdown: ServerShutdown,
    ctx: Arc<SessionContext>,
    backend: GpuBackend,
    otlp: Option<ServerOtlpConfig>,
    local_addr: Option<SocketAddr>,
}

impl FlightSqlServer {
    /// Starts an embeddable server builder. Supply [`FlightSqlServerBuilder::config`] before building.
    pub fn builder() -> FlightSqlServerBuilder {
        FlightSqlServerBuilder::default()
    }

    /// Shared base session used by the server. Embedded frontends can clone it.
    pub fn session_context(&self) -> &Arc<SessionContext> {
        &self.ctx
    }

    /// Shared backend used by the server, when bounded query-service admission is active.
    pub fn backend(&self) -> Option<&GpuBackend> {
        Some(&self.backend)
    }

    /// Address of an adopted listener, when the caller pre-bound the socket.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }

    /// Serves Flight SQL until the configured shutdown source fires.
    ///
    /// Consumes the built server, drains RPCs and native attempts during shutdown,
    /// and returns transport or shutdown failures as [`ServerError`].
    pub async fn serve(self) -> Result<()> {
        serve_built_server(self).await
    }
}

impl FlightSqlServerBuilder {
    /// Supplies the required server configuration used for startup validation and service installation.
    pub fn config(mut self, config: ServerConfig) -> Self {
        self.config = Some(config);
        self.sources = None;
        self
    }

    /// Supplies a loaded configuration. Besides [`Self::config`], the
    /// startup log then names the config file, each setting that differs
    /// from its default with its source, and whether the device profiles
    /// were defaulted.
    pub fn loaded_config(mut self, loaded: LoadedServerConfig) -> Self {
        let (config, sources) = loaded.into_parts();
        self.config = Some(config);
        self.sources = Some(sources);
        self
    }

    /// Uses the supplied shared backend when constructing the server.
    ///
    /// [`Self::build`] rejects device, queue, or execution settings that conflict
    /// with the supplied server configuration.
    pub fn backend(mut self, backend: GpuBackend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Injects the shared base DataFusion session.
    ///
    /// An injected backend is required. [`Self::build`] validates that the session
    /// is bound to that backend and, under an execution mode that rejects
    /// DataFusion CPU operators, that it plans one target partition. Catalogs
    /// and SQL families registered on the session are used as supplied.
    pub fn session_context(mut self, ctx: Arc<SessionContext>) -> Self {
        self.session_context = Some(ctx);
        self
    }

    /// Refreshes the table names of external catalogs on each Flight SQL
    /// `GetTables` request. Without one, `GetTables` returns the names each
    /// registered schema already holds.
    pub fn table_list_refresher(mut self, refresher: Arc<dyn TableListRefresher>) -> Self {
        self.table_list_refresher = Some(refresher);
        self
    }

    /// Adopts an already-bound TCP listener, taking ownership of its socket.
    ///
    /// Its address replaces `ServerConfig::bind_addr`; the configured TLS policy
    /// applies to this listener as well.
    pub fn listener(mut self, listener: std::net::TcpListener) -> Self {
        self.listener = Some(listener);
        self
    }

    /// Selects the shutdown signal source; the default uses SIGINT and SIGTERM.
    pub fn shutdown(mut self, shutdown: ServerShutdown) -> Self {
        self.shutdown = shutdown;
        self
    }

    /// Validates startup configuration and assembles transport, backend, and the shared session.
    ///
    /// Does not bind or serve. It constructs a backend and session when they
    /// were not injected, and rejects incompatible injections. Invalid TLS material
    /// is rejected before a new backend initializes GPU resources. The
    /// shared session then registers the [`ServerConfig::data_root`] tables
    /// and runs the [`ServerConfig::init_sql`] statements, in that order; a
    /// failure in either fails the build with `invalid_configuration`.
    pub async fn build(self) -> Result<FlightSqlServer> {
        let config = self.config.ok_or_else(|| {
            ServerError::builder_validation(
                "server_config_required",
                "server config is required to build Flight SQL server",
            )
        })?;
        // `ServerConfig::from_env*` validates these during TOML loading, but
        // callers can also construct the public config struct directly.
        config.auth.mode.validate()?;
        config.validate_admission_within_live_query_capacity()?;
        let active_logical_capture_budget_bytes = config.active_logical_capture_budget_bytes()?;
        // Unusable TLS material must fail startup before the backend below
        // initializes CUDA, so the transport is built from the config first.
        let transport = transport_server(&config)?;
        let copy_outputs = CopyOutputs::new(&config)?;
        ensure_single_librmm_runtime_mapping()?;
        let listen = match self.listener {
            Some(listener) => Listen::Prebound(listener),
            None => Listen::Addr(config.bind_addr),
        };
        let addr = listen.addr()?;
        if self.session_context.is_some() && self.backend.is_none() {
            return Err(ServerError::builder_validation(
                "server_session_without_backend",
                "an injected server session_context requires an injected backend",
            ));
        }

        let backend = match self.backend {
            Some(backend) => {
                validate_injected_backend_matches_config(&backend, &config)?;
                backend
            },
            None => backend_from_server_config(&config)?,
        };
        let mut effective_config = config.clone();
        effective_config.native_optimizer_config = backend.optimizer_config().clone();
        log_server_config_snapshot(&effective_config, self.sources.as_ref(), active_logical_capture_budget_bytes);
        log_device_startup_records(&backend, self.sources.as_ref());
        log_kvikio_process_config(&backend);
        warn_if_cugraph_built_but_disabled(&effective_config);

        let admission_init_start = Instant::now();
        let admission = Arc::new(admission::QueryAdmission::from_backend(&backend));
        tracing::info!(
            elapsed_ms = u64::try_from(admission_init_start.elapsed().as_millis()).unwrap_or(u64::MAX),
            "query admission controller initialized"
        );
        admission.log_query_service_state(None, "server_startup");

        let io_lifecycle = Arc::new(io_lifecycle::ServerIoLifecycle::new());

        let ctx = match self.session_context {
            Some(ctx) => {
                validate_injected_session_matches_server_config(&ctx, &backend, &effective_config)?;
                ctx
            },
            None => Arc::new(session::build_session_context_with_backend(&effective_config, &backend).await?),
        };
        session::prepare_shared_session(&ctx, &effective_config).await?;

        let auth_interceptor = auth::AuthInterceptor::new(effective_config.auth.mode.clone(), auth::TokenStore::new());
        log_auth_mode_snapshot(&effective_config.auth.mode);
        let service = flight::DatafusionAlgeonFlightSqlService::new_with_io_lifecycle(
            Arc::clone(&ctx),
            admission,
            effective_config.statement_ticket_ttl,
            auth_interceptor,
            io_lifecycle,
        )
        .with_server_config(&effective_config, active_logical_capture_budget_bytes)
        .with_copy_outputs(copy_outputs)
        .with_table_list_refresher(self.table_list_refresher);
        let local_addr = matches!(&listen, Listen::Prebound(_)).then_some(addr);
        Ok(FlightSqlServer {
            transport,
            tls_enabled: effective_config.tls.is_some(),
            service,
            listen,
            shutdown: self.shutdown,
            ctx,
            backend,
            otlp: effective_config.observability.otlp,
            local_addr,
        })
    }
}

/// Initialize the process-wide CUDA device context for `ordinal`.
///
/// The first CUDA call in a process implicitly runs `cuInit()`, which establishes
/// the driver context; a one-time cost of a couple of seconds. [`serve`] triggers
/// this lazily while constructing the query-service admission controller; calling
/// it up front pays the cost before the server accepts connections, so binding is
/// not delayed by the cold start. The device count is cached, so
/// repeated calls within a process are cheap.
pub fn init_cuda_device(ordinal: usize) -> Result<()> {
    cudf::DeviceId::new(ordinal)
        .map(|_| ())
        .map_err(|error| ServerError::session("failed to initialize CUDA device context", error))
}

/// Start the Flight SQL server and serve until SIGINT/SIGTERM.
///
/// Graceful shutdown sequence on signal:
/// 1. Close the admission gate so pending and future execution admits
///    fail fast and do not acquire a permit during drain.
/// 2. Cancel the server-wide shutdown [`tokio_util::sync::CancellationToken`].
///    Every per-statement token is a child of this token, so cancellation
///    cascades to statements already executing as well as tickets still waiting
///    for `DoGet`.
/// 3. Let tonic stop accepting new connections and drain existing RPCs; the
///    `serve_with_shutdown` future returns once the last RPC finishes.
///
/// [`ServerShutdown::OsSignals`] describes the forced exit of a drain that
/// does not finish.
pub async fn serve(config: ServerConfig) -> Result<()> {
    FlightSqlServer::builder().config(config).build().await?.serve().await
}

/// Serve on an already-bound listener.
///
/// This lets a caller reserve the port up front and pass the live socket to the
/// server. Unlike [`serve`], which binds `config.bind_addr` only after CUDA,
/// session and admission startup finish, this TCP socket accepts connections
/// during startup: an early client connects at the TCP layer and its first RPC
/// waits until gRPC serves. `config.bind_addr` is ignored in favour of the
/// listener's address.
pub async fn serve_with_listener(config: ServerConfig, listener: std::net::TcpListener) -> Result<()> {
    FlightSqlServer::builder().config(config).listener(listener).build().await?.serve().await
}

/// How [`FlightSqlServer`] obtains its TCP socket.
enum Listen {
    /// Binds `addr` when serving starts, after backend and session
    /// initialization, so an open port means the server is ready. The
    /// readiness log line follows a successful bind; a failed bind names the
    /// address and never logs it.
    Addr(std::net::SocketAddr),
    /// Adopt a listener the caller already bound.
    Prebound(std::net::TcpListener),
}

impl Listen {
    fn addr(&self) -> Result<SocketAddr> {
        match self {
            Listen::Addr(addr) => Ok(*addr),
            Listen::Prebound(listener) => listener
                .local_addr()
                .map_err(|error| ServerError::session("failed to read Flight SQL listener address", error)),
        }
    }

    async fn incoming(self) -> Result<(SocketAddr, TcpIncoming)> {
        let listener = match self {
            Listen::Addr(addr) => TcpListener::bind(addr).await.map_err(|error| bind_error(addr, error))?,
            Listen::Prebound(listener) => {
                listener
                    .set_nonblocking(true)
                    .map_err(|error| ServerError::session("failed to set Flight SQL listener non-blocking", error))?;
                TcpListener::from_std(listener)
                    .map_err(|error| ServerError::session("failed to adopt Flight SQL listener", error))?
            },
        };
        let addr = listener
            .local_addr()
            .map_err(|error| ServerError::session("failed to read Flight SQL listener address", error))?;
        // `TcpIncoming::from` leaves TCP_NODELAY unset, while tonic's own
        // address-bound path enables it; keep gRPC latency the same.
        Ok((addr, TcpIncoming::from(listener).with_nodelay(Some(true))))
    }
}

/// `server_transport_failure` naming the address, with the OS error as cause.
fn bind_error(addr: SocketAddr, error: std::io::Error) -> ServerError {
    let message = format!("failed to bind Flight SQL listener at {addr}");
    // `ServerError::session` keeps an adapter error's code, operation and facts.
    ServerError::session(
        message.clone(),
        adapter_error::Error::new(
            adapter_error::ErrorCode::ServerTransportFailure,
            "algeon_datafusion.server.transport",
            message,
        )
        .with_fact("bind_addr", addr)
        .with_source(error),
    )
}

impl ServerConfig {
    /// Parses the configured TLS material the way serving does, without a
    /// GPU: a certificate chain that does not parse or a key that does not
    /// match it fails here with `invalid_configuration`, as it would at
    /// startup. A plaintext configuration passes.
    pub fn check_tls_material(&self) -> Result<()> {
        transport_server(self).map(|_| ())
    }
}

/// The tonic server with keepalive and TLS applied. tonic parses the PEM and
/// matches the private key to the certificate here, so the value serving
/// connections is the value that was validated.
fn transport_server(config: &ServerConfig) -> Result<Server> {
    let server = Server::builder()
        .http2_keepalive_interval(Some(config.http2_keepalive.interval))
        .http2_keepalive_timeout(Some(config.http2_keepalive.timeout));
    let Some(tls) = &config.tls else {
        return Ok(server);
    };
    // A config assembled in Rust skips the loader, which installs the provider.
    config::install_rustls_crypto_provider();
    server.tls_config(tls.clone()).map_err(|error| {
        ServerError::invalid_config_with_source(
            "tls",
            "must hold a PEM certificate chain, its matching private key, and any client CA as PEM",
            error,
        )
    })
}

async fn serve_built_server(server: FlightSqlServer) -> Result<()> {
    let FlightSqlServer { service, listen, shutdown, mut transport, tls_enabled, backend, otlp, .. } = server;
    let admission = Arc::clone(service.admission());
    let io_lifecycle = Arc::clone(service.io_lifecycle());
    let cancellations = Arc::clone(service.cancellations());
    let coordinator = Arc::clone(service.coordinator());
    let _admission_close_guard = AdmissionCloseGuard { admission: Arc::clone(&admission) };
    let shutdown_token = service.shutdown_token().clone();
    let maintenance = coordinator::QueryCoordinatorMaintenance::start(Arc::clone(&coordinator));
    let mut shutdown_supervisor = ShutdownSupervisor::start(
        Arc::clone(&admission),
        Arc::clone(&io_lifecycle),
        Arc::clone(&coordinator),
        maintenance,
        shutdown_token.clone(),
    );
    let (addr, incoming) = match listen.incoming().await {
        Ok(bound) => bound,
        Err(error) => {
            // Nothing was served, but the backend still drains through the
            // same supervised shutdown as a stopped server.
            if let Err(shutdown_error) = shutdown_supervisor.finish().await {
                tracing::warn!(error = %shutdown_error, "server shutdown after a failed bind did not complete cleanly");
            }
            return Err(error);
        },
    };
    tracing::info!(bind_addr = %addr, tls_enabled, "starting Algeon Flight SQL server");

    let health = ServerHealth::new(backend.clone(), shutdown_supervisor.trigger.started.clone());
    let metrics_export = otlp.as_ref().map(|otlp| MetricsExportTask::start(otlp, backend.clone())).transpose()?;

    let (shutdown, watchdog_rx) =
        shutdown_future(shutdown, backend, shutdown_supervisor.trigger(), cancellations, shutdown_token);

    let server_result = transport
        .add_service(HealthServer::new(health))
        .add_service(FlightServiceServer::new(service))
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await;

    // The serve future can return before its shutdown future runs (for
    // example, on a transport error). Start the same supervised shutdown path
    // there too; begin is idempotent and preserves the first absolute deadline.
    let shutdown_plan = shutdown_supervisor.begin_shutdown(Instant::now());
    let shutdown_result = shutdown_supervisor.finish().await;
    // Also after a drain that failed. A GPU fault leaves cached entries that
    // the backend cannot release, and these counters are what reports it.
    if let Some(metrics_export) = metrics_export {
        metrics_export.finish(shutdown_plan.deadline()).await;
    }
    // The sender is gone without a value unless a signal or a GPU fault
    // started the drain.
    if let Ok(watchdog) = watchdog_rx.await {
        watchdog.settle(&shutdown_result);
    }
    server_result.map_err(|error| ServerError::transport_at_addr(addr, error))?;
    shutdown_result?;

    tracing::info!("Algeon Flight SQL server stopped");
    Ok(())
}

/// Closes admission even when the caller cancels or aborts the server future.
///
/// The normal shutdown path closes admission before coordinator drain. This
/// guard extends the same ordering to future cancellation, where execution
/// never resumes after the tonic serve await.
struct AdmissionCloseGuard {
    admission: Arc<admission::QueryAdmission>,
}

#[derive(Clone)]
struct ShutdownSupervisorTrigger {
    admission: Arc<admission::QueryAdmission>,
    io_lifecycle: Arc<io_lifecycle::ServerIoLifecycle>,
    coordinator: Arc<coordinator::QueryCoordinator>,
    plan: Arc<std::sync::OnceLock<coordinator::QueryCoordinatorShutdownPlan>>,
    started: CancellationToken,
    /// Holds the cause of the drain, which a GPU fault sets before it begins.
    shutdown_token: ServerShutdownToken,
}

impl ShutdownSupervisorTrigger {
    fn begin_shutdown(&self, now: Instant) -> coordinator::QueryCoordinatorShutdownPlan {
        let plan = *self.plan.get_or_init(|| {
            self.io_lifecycle.close();
            after_closing_admission(&self.admission, || {
                self.coordinator.begin_shutdown(now, self.shutdown_token.cause())
            })
        });
        self.started.cancel();
        plan
    }

    #[cfg(test)]
    fn install_shutdown_plan(
        &self,
        plan: coordinator::QueryCoordinatorShutdownPlan,
    ) -> coordinator::QueryCoordinatorShutdownPlan {
        let plan = *self.plan.get_or_init(|| {
            self.io_lifecycle.close();
            self.admission.close();
            plan
        });
        self.started.cancel();
        plan
    }
}

/// Owns the complete server teardown under the coordinator's first absolute
/// shutdown deadline. Coordinator drain and native query-service cleanup run
/// concurrently, so neither component receives a second grace period.
struct ShutdownSupervisor {
    trigger: ShutdownSupervisorTrigger,
    task: Option<JoinHandle<Result<()>>>,
}

impl ShutdownSupervisor {
    fn start(
        admission: Arc<admission::QueryAdmission>,
        io_lifecycle: Arc<io_lifecycle::ServerIoLifecycle>,
        coordinator: Arc<coordinator::QueryCoordinator>,
        maintenance: coordinator::QueryCoordinatorMaintenance,
        shutdown_token: ServerShutdownToken,
    ) -> Self {
        let trigger = ShutdownSupervisorTrigger {
            admission: Arc::clone(&admission),
            io_lifecycle: Arc::clone(&io_lifecycle),
            coordinator: Arc::clone(&coordinator),
            plan: Arc::new(std::sync::OnceLock::new()),
            started: CancellationToken::new(),
            shutdown_token,
        };
        let worker_trigger = trigger.clone();
        let task = tokio::spawn(async move {
            worker_trigger.started.cancelled().await;
            let plan = *worker_trigger.plan.get().expect("shutdown plan is installed before its start signal");
            let deadline = plan.deadline();
            let (maintenance_result, admission_result, io_result) = tokio::join!(
                maintenance.finish(plan),
                admission.close_and_wait_for_quiescence_until(deadline),
                io_lifecycle.close_wait_and_drain_until(deadline),
            );
            let forced = maintenance_result.map_err(|error| {
                ServerError::shutdown_with_source(
                    "coordinator_maintenance_task_failed",
                    "query coordinator maintenance task failed during shutdown",
                    error,
                )
            })?;
            admission_result?;
            io_result?;
            if forced {
                return Err(ServerError::shutdown(
                    "coordinator_shutdown_timeout",
                    "query coordinator shutdown deadline expired; retained incomplete query diagnostics",
                ));
            }
            if Instant::now() >= deadline {
                return Err(ServerError::shutdown(
                    "server_shutdown_deadline_timeout",
                    "server shutdown completed after its absolute deadline",
                ));
            }
            Ok(())
        });
        Self { trigger, task: Some(task) }
    }

    fn trigger(&self) -> ShutdownSupervisorTrigger {
        self.trigger.clone()
    }

    #[cfg(test)]
    fn start_with_plan(
        admission: Arc<admission::QueryAdmission>,
        io_lifecycle: Arc<io_lifecycle::ServerIoLifecycle>,
        coordinator: Arc<coordinator::QueryCoordinator>,
        maintenance: coordinator::QueryCoordinatorMaintenance,
        plan: coordinator::QueryCoordinatorShutdownPlan,
    ) -> Self {
        let supervisor = Self::start(admission, io_lifecycle, coordinator, maintenance, ServerShutdownToken::default());
        supervisor.trigger.install_shutdown_plan(plan);
        supervisor
    }

    fn begin_shutdown(&self, now: Instant) -> coordinator::QueryCoordinatorShutdownPlan {
        self.trigger.begin_shutdown(now)
    }

    async fn finish(&mut self) -> Result<()> {
        self.begin_shutdown(Instant::now());
        let task = self.task.take().ok_or_else(|| {
            ServerError::shutdown("shutdown_supervisor_joined_twice", "shutdown supervisor was joined more than once")
        })?;
        task.await.map_err(|error| {
            ServerError::shutdown_with_source(
                "shutdown_supervisor_task_failed",
                "shutdown supervisor task failed",
                error,
            )
        })?
    }
}

impl Drop for ShutdownSupervisor {
    fn drop(&mut self) {
        // If the outer serve future is cancelled, detach the already-owned
        // cleanup task after triggering the same ordered teardown.
        self.begin_shutdown(Instant::now());
    }
}

impl Drop for AdmissionCloseGuard {
    fn drop(&mut self) {
        self.admission.close();
    }
}

type ShutdownFuture = BoxFuture<'static, ()>;

fn shutdown_future(
    shutdown: ServerShutdown,
    backend: GpuBackend,
    supervisor: ShutdownSupervisorTrigger,
    cancellations: Arc<cancel::QueryCancellation>,
    shutdown_token: ServerShutdownToken,
) -> (ShutdownFuture, oneshot::Receiver<ExitWatchdog>) {
    // A drain that the server's own token starts sends no watchdog.
    let (watchdog_tx, watchdog_rx) = oneshot::channel();
    let shutdown = async move {
        let (source, cause, owns_process) = match shutdown {
            ServerShutdown::OsSignals => {
                shutdown_signal().await;
                ("signal", ShutdownCause::Requested, true)
            },
            ServerShutdown::OsSignalsOrGpuFault => {
                tokio::select! {
                    () = shutdown_signal() => ("signal", ShutdownCause::Requested, true),
                    fault = backend.wait_for_unrecoverable_fault() => {
                        tracing::error!(%fault, "the GPU backend cannot recover; the server process will exit");
                        ("GPU fault", ShutdownCause::GpuFault, true)
                    },
                }
            },
            ServerShutdown::Token(token) => {
                token.cancelled().await;
                ("token", ShutdownCause::Requested, false)
            },
        };
        let coordinator = Arc::clone(&supervisor.coordinator);
        let in_flight = cancellations.len();
        if cause == ShutdownCause::GpuFault {
            // Before `begin_shutdown`, which cancels the running attempts and
            // records the token's cause: a statement must see the fault before
            // its attempt reports an ordinary cancellation.
            shutdown_token.cancel_for_gpu_fault();
        }
        let shutdown_plan = supervisor.begin_shutdown(Instant::now());
        if owns_process {
            match ExitWatchdog::arm(Arc::clone(&coordinator), backend.clone(), shutdown_plan.deadline()) {
                Ok(watchdog) => {
                    let _ = watchdog_tx.send(watchdog);
                },
                Err(error) if backend.unrecoverable_fault().is_some() => {
                    tracing::error!(%error, "failed to start the exit watchdog; exiting without a drain");
                    exit_after_gpu_fault(&coordinator, &backend);
                },
                Err(error) => {
                    tracing::error!(%error, "failed to start the exit watchdog; a stuck query can block process exit");
                },
            }
        }
        shutdown_token.cancel();
        tracing::info!(
            in_flight,
            coordinator_live = shutdown_plan.live_count(),
            "received shutdown {source}; draining Algeon Flight SQL server"
        );
    };
    (Box::pin(shutdown), watchdog_rx)
}

fn after_closing_admission<T>(admission: &admission::QueryAdmission, action: impl FnOnce() -> T) -> T {
    admission.close();
    action()
}

fn validate_injected_backend_matches_config(backend: &GpuBackend, config: &ServerConfig) -> Result<()> {
    validate_injected_queue_policy(backend.queue_policy(), config)?;
    validate_injected_startup_profiles(backend.device_startup_records(), config)
}

fn validate_injected_queue_policy(injected: &GpuQueuePolicy, config: &ServerConfig) -> Result<()> {
    let queue_policy = admission::server_queue_policy(config);
    if queue_policy.max_queued_attempts() != injected.max_queued_attempts() {
        return Err(ServerError::builder_conflict(
            "server_backend_admission_conflict",
            "admission.max_queued_attempts",
            queue_policy.max_queued_attempts(),
            injected.max_queued_attempts(),
        ));
    }
    if queue_policy.max_queue_wait() != injected.max_queue_wait() {
        return Err(ServerError::builder_conflict(
            "server_backend_admission_conflict",
            "admission.max_queue_wait_ms",
            queue_policy.max_queue_wait().as_millis(),
            injected.max_queue_wait().as_millis(),
        ));
    }
    Ok(())
}

/// Validate injected backends against the records frozen by the engine after
/// discovery and allocator installation. A planner budget is intentionally
/// absent from this comparison because it is an unadmitted planning template.
/// Capacity and query limits are ordinal-local controller facts.
fn validate_injected_startup_profiles(records: &[GpuBackendDeviceStartupRecord], config: &ServerConfig) -> Result<()> {
    let configured_profiles = configured_profile_map(config)?;
    let configured_ownership = configured_ownership_map(config)?;
    if records.len() != configured_profiles.len() {
        return Err(ServerError::builder_conflict(
            "server_backend_admission_conflict",
            "admission.device_profiles",
            configured_profiles.len(),
            records.len(),
        ));
    }
    for record in records {
        let ordinal = record.device_ordinal;
        let Some(profile) = configured_profiles.get(&ordinal) else {
            return Err(ServerError::builder_conflict(
                "server_backend_admission_conflict",
                "admission.device_profiles",
                format_usize_list(&config.gpu_devices()),
                ordinal,
            ));
        };
        let expected_ownership = configured_ownership.get(&ordinal).ok_or_else(|| {
            ServerError::builder_validation(
                "server_backend_admission_conflict",
                "server config has no deployment ownership declaration for an injected device profile",
            )
            .with_fact("device_ordinal", ordinal)
        })?;
        compare_profile_field(
            ordinal,
            "gpu_memory_ownership",
            format!("{expected_ownership:?}"),
            format!("{:?}", record.memory_ownership),
        )?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.memory_limit",
            format!("{:?}", profile.memory_limit()),
            format!("{:?}", record.memory_limit),
        )?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.backend_reserve_bytes",
            profile.backend_reserve_bytes(),
            record.backend_reserve_bytes,
        )?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.max_active_attempts",
            profile.max_active_attempts(),
            record.resource_profile.max_active_attempts,
        )?;
        if let Some(default_query_limit_bytes) = profile.default_query_limit_bytes() {
            compare_profile_field(
                ordinal,
                "admission.device_profiles.default_query_limit_bytes",
                default_query_limit_bytes,
                record.resource_profile.default_query_limit_bytes,
            )?;
        }
        let source_work = profile.source_work_per_attempt();
        compare_profile_field(
            ordinal,
            "admission.device_profiles.source_work_per_attempt",
            source_work,
            record.resource_profile.source_work_per_attempt,
        )?;
        let bounds = expected_profile_bounds(profile)?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.stream_pool_size",
            bounds.stream_pool_size,
            record.stream_pool_size,
        )?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.worker_count",
            bounds.worker_count,
            record.worker_count,
        )?;
        compare_profile_field(ordinal, "admission.device_profiles.lane_count", bounds.lane_count, record.lane_count)?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.capabilities",
            format!("{:?}", profile.device_capabilities()),
            format!("{:?}", record.resource_profile.device_capabilities),
        )?;
        compare_profile_field(
            ordinal,
            "admission.device_profiles.install_telemetry",
            profile.install_telemetry(),
            record.install_telemetry,
        )?;
    }
    Ok(())
}

fn configured_profile_map(config: &ServerConfig) -> Result<std::collections::BTreeMap<usize, &GpuDeviceProfile>> {
    let mut profiles = std::collections::BTreeMap::new();
    for profile in &config.gpu_device_profiles {
        let ordinal = profile.device_ordinal();
        if profiles.insert(ordinal, profile).is_some() {
            return Err(ServerError::builder_validation(
                "server_backend_admission_conflict",
                "server config contains duplicate device profiles",
            )
            .with_fact("device_ordinal", ordinal));
        }
    }
    Ok(profiles)
}

fn configured_ownership_map(config: &ServerConfig) -> Result<std::collections::BTreeMap<usize, GpuMemoryOwnership>> {
    let mut ownership = std::collections::BTreeMap::new();
    for (ordinal, value) in config.gpu_memory_ownership.iter().copied() {
        if ownership.insert(ordinal, value).is_some() {
            return Err(ServerError::builder_validation(
                "server_backend_admission_conflict",
                "server config contains duplicate GPU memory ownership declarations",
            )
            .with_fact("device_ordinal", ordinal));
        }
    }
    let selected = config.gpu_devices().into_iter().collect::<std::collections::BTreeSet<_>>();
    let declared = ownership.keys().copied().collect::<std::collections::BTreeSet<_>>();
    if declared != selected {
        return Err(ServerError::builder_conflict(
            "server_backend_admission_conflict",
            "gpu_memory_ownership",
            format_usize_list(&config.gpu_devices()),
            format_usize_list(&ownership.keys().copied().collect::<Vec<_>>()),
        ));
    }
    Ok(ownership)
}

fn expected_profile_bounds(profile: &GpuDeviceProfile) -> Result<GpuDeviceInstallationBounds> {
    if let Some(bounds) = profile.installation_bounds() {
        return Ok(bounds);
    }
    profile.derived_installation_bounds().map_err(|_error| {
        ServerError::builder_validation(
            "server_backend_admission_conflict",
            "configured device capacity overflowed while validating an injected backend",
        )
        .with_fact("device_ordinal", profile.device_ordinal())
    })
}

fn compare_profile_field(
    device_ordinal: usize,
    field: &'static str,
    configured: impl ToString,
    actual: impl ToString,
) -> Result<()> {
    let configured = configured.to_string();
    let actual = actual.to_string();
    if configured == actual {
        return Ok(());
    }
    Err(ServerError::builder_conflict("server_backend_admission_conflict", field, configured, actual)
        .with_fact("device_ordinal", device_ordinal))
}

fn validate_injected_session_matches_server_config(
    ctx: &SessionContext,
    backend: &GpuBackend,
    config: &ServerConfig,
) -> Result<()> {
    validate_injected_session_backend_binding(backend.is_session_state_bound(&ctx.state()))?;
    let requires_single_partition = config.native_optimizer_config.execution_mode().rejects_datafusion_cpu();
    let target_partitions = ctx.state().config_options().execution.target_partitions;
    if requires_single_partition && target_partitions != 1 {
        return Err(ServerError::builder_validation(
            "server_session_optimizer_policy_mismatch",
            "injected session_context target partitions were not derived from the strict injected backend",
        )
        .with_fact("config_field", "datafusion.execution.target_partitions")
        .with_fact("expected_value", 1)
        .with_fact("actual_value", target_partitions));
    }
    Ok(())
}

fn validate_injected_session_backend_binding(source_matches: bool) -> Result<()> {
    if !source_matches {
        return Err(ServerError::builder_validation(
            "server_session_backend_mismatch",
            "injected session_context is not installed on the injected backend query service",
        ));
    }
    Ok(())
}

fn format_usize_list(values: &[usize]) -> String {
    values.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
}

fn log_server_config_snapshot(
    config: &ServerConfig,
    sources: Option<&ConfigSources>,
    active_logical_capture_budget_bytes: u64,
) {
    let build = build_info();
    let native_execution = config.native_optimizer_config.native_execution_config();
    let source_chunking = native_execution.source_chunking();
    let source_scheduler = native_execution.source_scheduler_policy();
    let max_source_chunk_bytes =
        source_chunking.explicit_max_source_chunk_bytes().map_or_else(|| "auto".to_string(), |bytes| bytes.to_string());
    let auth_mode = match &config.auth.mode {
        AuthMode::Disabled => "disabled",
        AuthMode::BasicBearer { .. } => "basic_bearer",
    };
    tracing::info!(
        version = build.version,
        git_commit = build.git_commit.unwrap_or("unknown"),
        features = %build.features.join(","),
        datafusion_version = build.datafusion_version,
        config_file = %sources
            .and_then(ConfigSources::config_file)
            .map_or_else(|| "none".to_string(), |path| path.display().to_string()),
        bind_addr = %config.bind_addr,
        tls_enabled = config.tls.is_some(),
        auth_mode,
        execution_mode = config.native_optimizer_config.execution_mode().as_str(),
        statement_ticket_ttl_secs = config.statement_ticket_ttl.as_secs(),
        http2_keepalive_interval_secs = config.http2_keepalive.interval.as_secs(),
        http2_keepalive_timeout_secs = config.http2_keepalive.timeout.as_secs(),
        admission_max_queued_attempts = config.queue_policy.max_queued_attempts(),
        admission_max_queue_wait_ms = u64::try_from(config.queue_policy.max_queue_wait().as_millis()).unwrap_or(u64::MAX),
        observability_per_query_max_records = config.observability.per_query_max_records,
        observability_per_query_max_bytes = config.observability.per_query_max_bytes,
        observability_active_logical_capture_max_bytes = active_logical_capture_budget_bytes,
        observability_admission_logical_capture_bytes = config.admission_logical_capture_bytes(),
        observability_global_sealed_max_count = config.observability.global_sealed_max_count,
        observability_global_sealed_max_bytes = config.observability.global_sealed_max_bytes,
        observability_sealed_ttl_secs = config.observability.sealed_ttl.as_secs(),
        observability_shutdown_grace_secs = config.observability.shutdown_grace.as_secs(),
        native_max_source_chunk_bytes = %max_source_chunk_bytes,
        native_max_row_groups_per_chunk = source_chunking.max_row_groups_per_chunk.get(),
        native_max_retry_attempts = source_chunking.max_retry_attempts.get(),
        native_max_source_reads_in_flight = source_scheduler.max_source_reads_in_flight(),
        native_source_chunk_planning_mode = %native_execution.source_chunk_planning_mode(),
        native_statistical_aggregate_execution_mode = %native_execution.statistical_aggregate_execution_mode(),
        cugraph_enabled = cugraph_enabled(config),
        cugraph_registry_algorithm_count = cugraph_registry_algorithm_count(config),
        "server config snapshot"
    );
    // A config assembled in Rust has no file or environment provenance.
    let Some(sources) = sources else {
        return;
    };
    for (path, value, source) in non_default_settings(config, sources) {
        tracing::info!(setting = path, value = %value, source = %source, "server setting differs from its default");
    }
}

fn log_device_startup_records(backend: &GpuBackend, sources: Option<&ConfigSources>) {
    const GIB: f64 = (1u64 << 30) as f64;
    for record in backend.device_startup_records() {
        tracing::info!(
            device_ordinal = record.device_ordinal,
            device_name = record.model_name.as_deref().unwrap_or("unknown"),
            managed_capacity_bytes = record.capacity_bytes,
            managed_capacity_gib = format_args!("{:.2}", record.capacity_bytes as f64 / GIB),
            default_query_limit_bytes = record.resource_profile.default_query_limit_bytes,
            max_active_attempts = record.max_active_attempts,
            worker_count = record.worker_count,
            profile_defaulted = sources.is_some_and(ConfigSources::device_profiles_defaulted),
            "GPU device ready for admission"
        );
    }
}

/// One startup line naming the KvikIO settings every source read in this
/// process uses, so a capture can be attributed to them.
fn log_kvikio_process_config(backend: &GpuBackend) {
    match backend.kvikio_process_config() {
        Some(config) => tracing::info!(
            kvikio_compat_mode = config.compat_mode.as_str(),
            kvikio_threads = config.thread_count,
            kvikio_task_size_bytes = config.task_size_bytes,
            "source I/O ready"
        ),
        None => {
            tracing::info!("source I/O ready; this cuDF build has no KvikIO support, so libcudf's own settings apply")
        },
    }
}

fn cugraph_enabled(config: &ServerConfig) -> bool {
    config.cugraph.is_some()
}

/// One startup line when this binary was built with the `cugraph` feature
/// but `cugraph.enabled = false` left the `cugraph_*` functions unregistered,
/// so a call to one fails with `object_not_found` rather than a build
/// problem. The cfg-gated definitions keep this a no-op on feature-off
/// builds, where enabling the setting registers the frontend and execution
/// returns its capability error instead.
#[cfg(feature = "cugraph")]
fn warn_if_cugraph_built_but_disabled(config: &ServerConfig) {
    if config.cugraph.is_some() {
        return;
    }
    tracing::info!(
        cugraph_enabled = false,
        "cugraph.enabled = false: the cugraph_* functions are not registered, and a call to one fails with \
         object_not_found (ALGEON_SERVER_CUGRAPH_ENABLED=true registers them)"
    );
}

#[cfg(not(feature = "cugraph"))]
fn warn_if_cugraph_built_but_disabled(_config: &ServerConfig) {}

fn cugraph_registry_algorithm_count(config: &ServerConfig) -> usize {
    config.cugraph.as_ref().map_or(0, |_| CUGRAPH_OPERATION_REGISTRY.len())
}

/// Emit a one-shot startup line summarizing the configured application-layer
/// authentication mode. Authentication is intentionally owned by Flight RPCs.
/// GPU admission and controller code do not authenticate callers.
fn log_auth_mode_snapshot(mode: &AuthMode) {
    match mode {
        AuthMode::Disabled => tracing::warn!(
            auth_mode = "disabled",
            "Algeon Flight SQL server starting with auth DISABLED; every RPC will be accepted"
        ),
        AuthMode::BasicBearer { users, token_ttl_secs } => tracing::info!(
            auth_mode = "basic_bearer",
            user_count = users.len(),
            token_ttl_secs = *token_ttl_secs,
            "Algeon Flight SQL server starting with Basic+Bearer auth"
        ),
    }
}

/// Listens for SIGINT and SIGTERM from the time of this call, and resolves when
/// either arrives. Must be called inside a Tokio runtime. cudf and cugraph are
/// Linux-only, so the whole server is Linux-only and this code does not gate on
/// `unix`. The future resolves at once if neither handler could be installed,
/// so the server does not hang without a way to stop it.
fn shutdown_signal() -> impl Future<Output = ()> + Send {
    let mut listeners = Vec::new();
    for (name, kind) in [("SIGINT", SignalKind::interrupt()), ("SIGTERM", SignalKind::terminate())] {
        match signal(kind) {
            Ok(listener) => listeners.push(listener),
            Err(error) => tracing::error!(%error, signal = name, "failed to install a shutdown signal handler"),
        }
    }
    async move {
        if !listeners.is_empty() {
            select_all(listeners.iter_mut().map(|listener| Box::pin(listener.recv()))).await;
        }
    }
}

/// Refuse to serve when more than one distinct `librmm.so` build is mapped
/// into this process. RMM holds process-global device-resource state, and the
/// dynamic loader binds every exported rmm symbol to a single copy for the
/// whole process, so a second mapping (e.g. a stale copy resolved through
/// `LD_LIBRARY_PATH` next to the one libcugraph links) executes some consumers
/// against the wrong object layout and globals. The known failure mode is a
/// SIGSEGV inside `rmm::device_buffer::allocate_async` during the first
/// `DoGet`.
/// The build-time guard in `build.rs` pins what the link graph resolves; this
/// backstop catches what the loader mapped.
fn ensure_single_librmm_runtime_mapping() -> Result<()> {
    let maps = match std::fs::read_to_string("/proc/self/maps") {
        Ok(maps) => maps,
        Err(error) => {
            tracing::warn!(%error, "could not read /proc/self/maps; skipping the single-librmm runtime check");
            return Ok(());
        },
    };
    let mappings = distinct_librmm_mappings(&maps);
    if mappings.len() <= 1 {
        return Ok(());
    }
    Err(ServerError::startup(format!(
        "{} distinct librmm.so files are mapped into this process: {}. Every RAPIDS consumer in one process must \
         bind the same RMM build; a second mapping means some consumer executes against the wrong rmm object \
         layout and device-resource state. Rebuild the cugraph C++ tree against the cudf install prefix \
         (cmake -Drmm_ROOT=<cudf-install>) and remove stale librmm.so copies from every library search path \
         (rpaths, LD_LIBRARY_PATH).",
        mappings.len(),
        mappings.join(", ")
    )))
}

/// Distinct file paths in `/proc/self/maps` content whose file name is
/// `librmm.so` or a versioned `librmm.so.*`. Deleted mappings still count:
/// an unlinked stale copy keeps executing for the life of the process.
fn distinct_librmm_mappings(maps: &str) -> Vec<String> {
    let mut mappings = Vec::new();
    for line in maps.lines() {
        let Some(path_start) = line.find('/') else { continue };
        let path = line[path_start..].trim_end();
        let path = path.strip_suffix(" (deleted)").unwrap_or(path);
        let Some(file_name) = std::path::Path::new(path).file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if file_name != "librmm.so" && !file_name.starts_with("librmm.so.") {
            continue;
        }
        if !mappings.iter().any(|existing| existing == path) {
            mappings.push(path.to_string());
        }
    }
    mappings
}

#[cfg(test)]
mod tests;
