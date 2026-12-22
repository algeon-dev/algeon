//! Standalone Arrow Flight SQL server binary for `algeon`.

#[cfg(feature = "iceberg")]
use std::sync::Arc;
use std::{
    env,
    error::Error as StdError,
    io::{BufRead, IsTerminal, Write},
    net::SocketAddr,
    path::PathBuf,
    process::ExitCode,
};

#[cfg(feature = "iceberg")]
use algeon::server::{backend_from_server_config, build_session_context_with_backend};
use algeon::{
    backend::GpuMemoryOwnership,
    build_info::build_info,
    error::ErrorLogDiagnostics,
    server::{
        ALGEON_SERVER_CONFIG_FILE_ENV, ALGEON_SERVER_LOG_ENV, ALGEON_SERVER_LOG_FORMAT_ENV, FlightSqlServer,
        LoadedServerConfig, ServerError, ServerShutdown, hash_password,
    },
};
use health_check::Transport;
use tracing::Subscriber;
use tracing_subscriber::{fmt::MakeWriter, util::SubscriberInitExt};

mod health_check;

const USAGE: &str = "\
Usage:
  algeon_server [--config <path>] [--log <filter>] [--log-format <format>] [--check-config]
  algeon_server --version
  algeon_server --help
  algeon_server hash-password
  algeon_server health-check [--config <path>] [--addr <ip:port>]
                             [--client-cert <pem> --client-key <pem>]

Options:
  --config <path>   TOML server configuration (overrides ALGEON_SERVER_CONFIG_FILE)
  --log <filter>    tracing filter such as info or debug (overrides ALGEON_SERVER_LOG)
  --log-format <format>
                    text or json, one object per line (overrides ALGEON_SERVER_LOG_FORMAT)
  --check-config    load and validate the configuration, including the TLS files, without
                    touching the GPU, then print the effective configuration as TOML with
                    the source of each value
  --version         print the version, commit, features and DataFusion version
  --help            print this help

Commands:
  hash-password     read a password from stdin and print its Argon2 PHC string for
                    [[auth.mode.users]] password_hash
  health-check      ask the running server for its grpc.health.v1 status; exits 0 when it
                    is SERVING and 1 otherwise. The configuration gives the address and
                    whether to use TLS. --addr replaces the address. --client-cert and
                    --client-key are for a server with tls.client_ca_path.

Environment:
  ALGEON_SERVER_CONFIG_FILE   same as --config
  ALGEON_SERVER_LOG           same as --log (default: info)
  ALGEON_SERVER_LOG_FORMAT    same as --log-format (default: text)
  Every other setting has a TOML path; its override is ALGEON_SERVER_ followed by the
  path in upper case with `.` written as `_`, for example native.execution_mode is
  ALGEON_SERVER_NATIVE_EXECUTION_MODE.

Reference: https://algeon.dev/reference/server-configuration
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogFormat {
    Text,
    Json,
}

impl LogFormat {
    /// `source` names the flag or variable that holds `value`.
    fn parse(value: &str, source: &str) -> Result<Self, String> {
        match value {
            "text" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            _ => Err(format!("{source} must be `text` or `json`, got `{value}`")),
        }
    }

    /// Blank counts as unset, as for every other `ALGEON_SERVER_*` variable.
    fn from_env(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("") => Ok(Self::Text),
            Some(value) => Self::parse(value, ALGEON_SERVER_LOG_FORMAT_ENV),
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ServeArgs {
    config: Option<String>,
    log: Option<String>,
    log_format: Option<LogFormat>,
    check_config: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Serve(ServeArgs),
    Version,
    Help,
    HashPassword,
    HealthCheck(HealthCheckArgs),
}

#[derive(Debug, Default, PartialEq, Eq)]
struct HealthCheckArgs {
    config: Option<String>,
    addr: Option<SocketAddr>,
    client_identity: Option<(PathBuf, PathBuf)>,
}

fn parse_health_check_args(args: impl IntoIterator<Item = String>) -> Result<HealthCheckArgs, String> {
    let mut args = args.into_iter();
    let mut parsed = HealthCheckArgs::default();
    let (mut client_cert, mut client_key) = (None, None);
    while let Some(arg) = args.next() {
        let (name, value) = match arg.split_once('=') {
            Some((name, value)) => (name.to_string(), Some(value.to_string())),
            None => (arg, None),
        };
        if !matches!(name.as_str(), "--config" | "--addr" | "--client-cert" | "--client-key") {
            return Err(format!("unknown health-check argument `{name}`"));
        }
        let value = value.or_else(|| args.next()).ok_or_else(|| format!("{name} needs a value"))?;
        match name.as_str() {
            "--config" => parsed.config = Some(value),
            "--client-cert" => client_cert = Some(PathBuf::from(value)),
            "--client-key" => client_key = Some(PathBuf::from(value)),
            _ => {
                let addr =
                    value.parse().map_err(|_| format!("--addr must be an IP address and port, got `{value}`"))?;
                parsed.addr = Some(addr);
            },
        }
    }
    parsed.client_identity = match (client_cert, client_key) {
        (Some(cert), Some(key)) => Some((cert, key)),
        (None, None) => None,
        _ => return Err("--client-cert and --client-key need each other".to_string()),
    };
    Ok(parsed)
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let mut serve = ServeArgs::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--version" | "-V" => return Ok(Command::Version),
            "hash-password" if serve == ServeArgs::default() => {
                return match args.next() {
                    None => Ok(Command::HashPassword),
                    Some(extra) => Err(format!("hash-password takes no arguments, got `{extra}`")),
                };
            },
            "health-check" if serve == ServeArgs::default() => {
                return parse_health_check_args(args).map(Command::HealthCheck);
            },
            "--check-config" => serve.check_config = true,
            "--config" | "--log" | "--log-format" => {
                let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
                match arg.as_str() {
                    "--config" => serve.config = Some(value),
                    "--log" => serve.log = Some(value),
                    _ => serve.log_format = Some(LogFormat::parse(&value, &arg)?),
                }
            },
            other => match other.split_once('=') {
                Some(("--config", value)) => serve.config = Some(value.to_string()),
                Some(("--log", value)) => serve.log = Some(value.to_string()),
                Some((flag @ "--log-format", value)) => serve.log_format = Some(LogFormat::parse(value, flag)?),
                _ => return Err(format!("unknown argument `{other}`")),
            },
        }
    }
    Ok(Command::Serve(serve))
}

fn main() -> ExitCode {
    let command = match parse_args(env::args().skip(1)) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("algeon_server: {error}\n\n{USAGE}");
            return ExitCode::from(2);
        },
    };
    match command {
        Command::Help => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        },
        Command::Version => {
            print_version();
            ExitCode::SUCCESS
        },
        Command::HashPassword => hash_password_main(),
        Command::HealthCheck(args) => health_check_main(args),
        Command::Serve(args) => serve_main(args),
    }
}

fn print_version() {
    let build = build_info();
    let features = if build.features.is_empty() { "none".to_string() } else { build.features.join(",") };
    println!("algeon_server {}", build.version);
    println!("commit: {}", build.git_commit.unwrap_or("unknown"));
    println!("features: {features}");
    println!("datafusion: {}", build.datafusion_version);
}

fn hash_password_main() -> ExitCode {
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        // The standard library cannot turn off terminal echo, so the
        // password is visible while it is typed; pipe it to avoid that.
        eprint!("Password (shown as typed; pipe it on stdin to hide it): ");
        let _ = std::io::stderr().flush();
    }
    let mut line = String::new();
    if let Err(error) = stdin.lock().read_line(&mut line) {
        eprintln!("algeon_server hash-password: failed to read stdin: {error}");
        return ExitCode::FAILURE;
    }
    let password = line.strip_suffix('\n').map(|line| line.strip_suffix('\r').unwrap_or(line)).unwrap_or(&line);
    if password.is_empty() {
        eprintln!("algeon_server hash-password: the password is empty");
        return ExitCode::FAILURE;
    }
    match hash_password(password) {
        Ok(hash) => {
            println!("{hash}");
            ExitCode::SUCCESS
        },
        Err(error) => {
            eprintln!("algeon_server hash-password: {error}");
            ExitCode::FAILURE
        },
    }
}

#[tokio::main(flavor = "current_thread")]
async fn health_check_main(args: HealthCheckArgs) -> ExitCode {
    let config = match load_config(args.config) {
        Ok(loaded) => loaded.config,
        Err(error) => {
            eprintln!("algeon_server health-check: {}", error.message());
            return ExitCode::FAILURE;
        },
    };
    let addr = args.addr.unwrap_or_else(|| health_check::local_addr(config.bind_addr));
    let transport = match config.tls {
        Some(_) => Transport::Tls {
            identity: args.client_identity.as_ref().map(|(cert, key)| (cert.as_path(), key.as_path())),
        },
        None => Transport::Plaintext,
    };
    match health_check::check(addr, transport).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("algeon_server health-check: {addr}: {}", with_causes(error.as_ref()));
            ExitCode::FAILURE
        },
    }
}

/// The message of `error` and of every cause that adds text.
fn with_causes(error: &(dyn StdError + 'static)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !text.contains(&cause_text) {
            text = format!("{text}: {cause_text}");
        }
        source = cause.source();
    }
    text
}

#[tokio::main]
async fn serve_main(args: ServeArgs) -> ExitCode {
    // `--check-config` prints TOML on stdout, so its log lines go to stderr.
    if let Err(error) = init_tracing(args.log.as_deref(), args.log_format, args.check_config) {
        eprintln!("ERROR Algeon Flight SQL server failed to initialize logging: {error}");
        return ExitCode::FAILURE;
    }
    let failure = if args.check_config { CHECK_CONFIG_FAILED } else { SERVER_FAILED };
    let loaded = match load_config(args.config) {
        Ok(loaded) => loaded,
        Err(error) => {
            log_server_error(&error, failure);
            return ExitCode::FAILURE;
        },
    };
    if args.check_config {
        if let Err(error) = loaded.config.check_tls_material() {
            log_server_error(&error, failure);
            return ExitCode::FAILURE;
        }
        print!("{}", loaded.effective_toml());
        return ExitCode::SUCCESS;
    }
    match serve(loaded).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log_server_error(&error, failure);
            ExitCode::FAILURE
        },
    }
}

fn load_config(config_flag: Option<String>) -> Result<LoadedServerConfig, ServerError> {
    let mut vars = Vec::new();
    for (name, value) in env::vars_os() {
        let Some(name) = name.to_str().filter(|name| name.starts_with("ALGEON_SERVER_")) else {
            continue;
        };
        if config_flag.is_some() && name == ALGEON_SERVER_CONFIG_FILE_ENV {
            continue;
        }
        let value = value
            .into_string()
            .map_err(|_| ServerError::configuration(format!("environment variable {name} must be valid UTF-8")))?;
        vars.push((name.to_string(), value));
    }
    if let Some(path) = config_flag {
        vars.push((ALGEON_SERVER_CONFIG_FILE_ENV.to_string(), path));
    }
    LoadedServerConfig::from_vars(vars)
}

fn shutdown_source(loaded: &LoadedServerConfig) -> ServerShutdown {
    if loaded.config.exit_on_gpu_fault { ServerShutdown::OsSignalsOrGpuFault } else { ServerShutdown::OsSignals }
}

async fn serve(mut loaded: LoadedServerConfig) -> Result<(), ServerError> {
    // The standalone server owns every GPU it selects.
    let ownership = loaded
        .config
        .gpu_devices()
        .into_iter()
        .map(|ordinal| (ordinal, GpuMemoryOwnership::WholeDeviceExclusive))
        .collect::<Vec<_>>();
    loaded.config = loaded.config.with_gpu_memory_ownership(ownership);
    let builder = FlightSqlServer::builder().shutdown(shutdown_source(&loaded));
    #[cfg(feature = "iceberg")]
    let builder = {
        // Iceberg catalogs register on the shared session, which each
        // statement session clones, so the launcher builds that session.
        let backend = backend_from_server_config(&loaded.config)?;
        let ctx = build_session_context_with_backend(&loaded.config, &backend).await?;
        algeon_iceberg::register_iceberg_catalogs(&ctx, &loaded.config)
            .await
            .map_err(|error| ServerError::session("failed to register the Iceberg catalogs", error))?;
        builder
            .backend(backend)
            .session_context(Arc::new(ctx))
            .table_list_refresher(Arc::new(algeon_iceberg::IcebergTableListRefresher))
    };
    #[cfg(not(feature = "iceberg"))]
    if !loaded.config.iceberg_catalogs.is_empty() {
        return Err(ServerError::invalid_config(
            "iceberg.catalogs",
            "needs a server built with the `iceberg` feature; this binary was built without it",
        ));
    }
    builder.loaded_config(loaded).build().await?.serve().await
}

/// Configuration error fields emitted as dedicated tracing attributes rather
/// than concatenated into `error_facts`.
const DEDICATED_FACTS: [&str; 3] = ["config_field", "config_env", "reason"];

const SERVER_FAILED: &str = "Algeon Flight SQL server failed";
const CHECK_CONFIG_FAILED: &str = "Algeon server configuration check failed";

fn log_server_error(error: &ServerError, message: &'static str) {
    let diagnostics = ErrorLogDiagnostics::from_error(error.as_adapter_error());
    let other_facts = rendered_other_facts(error.message(), error.facts().iter());
    tracing::error!(
        target: "algeon_server_bin",
        error_code = error.code().as_str(),
        error_kind = error.kind().as_str(),
        error_status = error.status().as_str(),
        error_operation = error.operation(),
        error_message = error.message(),
        config_field = error.fact_value("config_field"),
        config_env = error.fact_value("config_env"),
        reason = error.fact_value("reason"),
        error_facts = (!other_facts.is_empty()).then_some(other_facts.as_str()),
        error_cause = diagnostics.cause().filter(|cause| !repeats_message(error.message(), cause)),
        error_source_path = diagnostics.source_path(),
        error_diagnostics_truncated = diagnostics.truncated().then_some(true),
        message
    );
}

/// Facts other than the dedicated fields, as space-separated `key=value`.
/// A wrapped native error's `native_message` is left out when the logged
/// message already contains it.
fn rendered_other_facts<'a>(message: &str, facts: impl Iterator<Item = (&'static str, &'a str)>) -> String {
    facts
        .filter(|(key, _)| !DEDICATED_FACTS.contains(key))
        .filter(|(key, value)| *key != "native_message" || !repeats_message(message, value))
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns true when `cause` repeats text in `message`. Because log
/// diagnostics rewrite line breaks in the cause, the comparison ignores
/// non-alphanumeric characters.
fn repeats_message(message: &str, cause: &str) -> bool {
    let squash = |text: &str| text.chars().filter(|ch| ch.is_alphanumeric()).collect::<String>();
    squash(message).contains(&squash(cause))
}

fn init_tracing(
    log_flag: Option<&str>,
    format_flag: Option<LogFormat>,
    to_stderr: bool,
) -> Result<(), Box<dyn StdError + Send + Sync>> {
    let format = match format_flag {
        Some(format) => format,
        None => LogFormat::from_env(env::var(ALGEON_SERVER_LOG_FORMAT_ENV).ok().as_deref())?,
    };
    let configured_log_filter = log_flag
        .map(str::to_string)
        .or_else(|| env::var(ALGEON_SERVER_LOG_ENV).ok())
        .unwrap_or_else(|| "info".to_string());
    let log_filter = format!("{configured_log_filter},algeon_server_bin=error");
    if to_stderr {
        log_subscriber(format, log_filter, std::io::stderr().is_terminal(), std::io::stderr).try_init()?;
    } else {
        log_subscriber(format, log_filter, std::io::stdout().is_terminal(), std::io::stdout).try_init()?;
    }
    Ok(())
}

fn log_subscriber(
    format: LogFormat,
    filter: String,
    terminal: bool,
    writer: impl for<'a> MakeWriter<'a> + Send + Sync + 'static,
) -> Box<dyn Subscriber + Send + Sync> {
    let builder = tracing_subscriber::fmt().with_env_filter(filter).with_writer(writer);
    match format {
        LogFormat::Text => Box::new(builder.with_ansi(terminal).finish()),
        LogFormat::Json => Box::new(builder.json().finish()),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::{File, read_to_string},
        sync::Mutex,
    };

    use tracing::subscriber::with_default;

    use super::*;

    #[test]
    fn startup_error_facts_drop_a_native_message_the_logged_message_repeats() {
        let message = "invalid server configuration: device 0 limit is too large [device_ordinal=0]";
        let facts =
            [("device_ordinal", "0"), ("native_message", "device 0 limit is too large"), ("reason", "too_large")];
        assert_eq!(rendered_other_facts(message, facts.into_iter()), "device_ordinal=0");

        let distinct = [("native_message", "the native layer said something else")];
        assert_eq!(
            rendered_other_facts(message, distinct.into_iter()),
            "native_message=the native layer said something else"
        );
    }

    #[test]
    fn the_server_exits_on_a_gpu_fault_unless_the_configuration_turns_it_off() {
        let source = |vars: &[(&str, &str)]| {
            shutdown_source(
                &LoadedServerConfig::from_vars(vars.iter().map(|(name, value)| (*name, value.to_string()))).unwrap(),
            )
        };
        assert!(matches!(source(&[]), ServerShutdown::OsSignalsOrGpuFault));
        assert!(matches!(source(&[("ALGEON_SERVER_EXIT_ON_GPU_FAULT", "false")]), ServerShutdown::OsSignals));
    }

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn flags_select_the_command_and_unknown_arguments_are_rejected() {
        assert_eq!(parse(&[]), Ok(Command::Serve(ServeArgs::default())));
        assert_eq!(
            parse(&["--config", "/etc/algeon/server.toml", "--log=debug", "--check-config"]),
            Ok(Command::Serve(ServeArgs {
                config: Some("/etc/algeon/server.toml".to_string()),
                log: Some("debug".to_string()),
                log_format: None,
                check_config: true,
            }))
        );
        assert_eq!(parse(&["--version"]), Ok(Command::Version));
        assert_eq!(parse(&["hash-password"]), Ok(Command::HashPassword));
        assert!(parse(&["--config"]).is_err());
        assert!(parse(&["--confg", "x"]).is_err());
        assert!(parse(&["serve"]).is_err());
        assert!(parse(&["hash-password", "extra"]).is_err());
        assert_eq!(
            parse(&["health-check", "--addr", "127.0.0.1:50052", "--client-cert=c.pem", "--client-key", "k.pem"]),
            Ok(Command::HealthCheck(HealthCheckArgs {
                config: None,
                addr: Some("127.0.0.1:50052".parse().unwrap()),
                client_identity: Some(("c.pem".into(), "k.pem".into())),
            }))
        );
        assert!(parse(&["health-check", "--addr", "localhost:50051"]).is_err());
        assert!(parse(&["health-check", "--client-cert", "c.pem"]).is_err());
        assert!(parse(&["health-check", "--log", "debug"]).is_err());
    }

    #[test]
    fn the_log_format_is_text_or_json() {
        let parsed = |args: &[&str]| match parse(args) {
            Ok(Command::Serve(serve)) => Ok(serve.log_format),
            Ok(other) => panic!("{other:?}"),
            Err(error) => Err(error),
        };
        assert_eq!(parsed(&["--log-format", "json"]), Ok(Some(LogFormat::Json)));
        assert_eq!(parsed(&["--log-format=text"]), Ok(Some(LogFormat::Text)));
        assert_eq!(
            parsed(&["--log-format", "yaml"]),
            Err("--log-format must be `text` or `json`, got `yaml`".to_string())
        );

        assert_eq!(LogFormat::from_env(None), Ok(LogFormat::Text));
        assert_eq!(LogFormat::from_env(Some("  ")), Ok(LogFormat::Text));
        assert_eq!(LogFormat::from_env(Some("json")), Ok(LogFormat::Json));
        let error = LogFormat::from_env(Some("JSONL")).unwrap_err();
        assert_eq!(error, "ALGEON_SERVER_LOG_FORMAT must be `text` or `json`, got `JSONL`");
    }

    #[test]
    fn json_logs_are_one_object_per_line_with_the_event_and_span_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("server.log");
        let writer = Mutex::new(File::create(&path).unwrap());
        with_default(log_subscriber(LogFormat::Json, "info".to_string(), true, writer), || {
            tracing::info_span!("flight_sql_query", query_id = "q-1").in_scope(|| {
                tracing::warn!(error_code = "sql_parse", elapsed_ms = 7, "failed\nstatement");
                tracing::debug!("below the filter");
            });
            tracing::info!("second");
        });

        let log = read_to_string(&path).unwrap();
        let lines = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect::<Vec<serde_json::Value>>();
        assert_eq!(lines.len(), 2, "{log}");
        assert_eq!(lines[0]["level"], "WARN");
        assert_eq!(lines[0]["fields"]["message"], "failed\nstatement");
        assert_eq!(lines[0]["fields"]["error_code"], "sql_parse");
        assert_eq!(lines[0]["fields"]["elapsed_ms"], 7);
        assert_eq!(lines[0]["spans"][0]["name"], "flight_sql_query");
        assert_eq!(lines[0]["spans"][0]["query_id"], "q-1");
    }

    #[test]
    fn a_cause_that_repeats_the_message_with_rewritten_line_breaks_is_not_logged_again() {
        let message = "failed to parse `x.toml`: TOML parse error at line 2, column 1\n  |\n2 | a = 1\n";
        assert!(repeats_message(message, "TOML parse error at line 2, column 1 | 2 | a = 1"));
        assert!(!repeats_message(
            "failed to bind Flight SQL listener at 127.0.0.1:1",
            "Address already in use (os error 98)"
        ));
    }
}
