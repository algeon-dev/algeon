use std::fmt;

use serde::Serialize;
use toml::de::Error as TomlDeError;

use super::{AuthConfig, AuthMode, Deserialize, Path, PathBuf, Result, ServerError, fs};

/// Raw shape of the server TOML file. Every server setting has exactly one
/// location here; environment overrides address the scalar leaves of this
/// shape by name (see `env.rs`).
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerFile {
    pub(super) bind: Option<String>,
    pub(super) statement_ticket_ttl_secs: Option<u64>,
    pub(super) http2_keepalive_interval_secs: Option<u64>,
    pub(super) http2_keepalive_timeout_secs: Option<u64>,
    pub(super) init_sql: Option<PathBuf>,
    pub(super) allow_client_ddl: Option<bool>,
    pub(super) exit_on_gpu_fault: Option<bool>,
    pub(super) metadata_cache_limit_bytes: Option<usize>,
    pub(super) admission: ServerAdmissionFileConfig,
    pub(super) native: ServerNativeFileConfig,
    pub(super) observability: ServerObservabilityFileConfig,
    pub(super) cugraph: ServerCugraphFileConfig,
    pub(super) models: ServerModelsFileConfig,
    pub(super) vector_indexes: ServerVectorIndexesFileConfig,
    pub(super) data: ServerDataFileConfig,
    pub(super) copy: ServerCopyFileConfig,
    pub(super) s3: Option<ServerS3FileConfig>,
    pub(super) iceberg: ServerIcebergFileConfig,
    pub(super) auth: AuthConfig,
    pub(super) tls: Option<ServerTlsFileConfig>,
}

/// `[cugraph]`: registration, the default construction backend, and
/// cumulative Arrow staging limits for explicit graph functions.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerCugraphFileConfig {
    pub(super) enabled: Option<bool>,
    pub(super) construction_policy: Option<String>,
    pub(super) max_input_staging_bytes: Option<usize>,
    pub(super) max_output_staging_bytes: Option<usize>,
}

/// `[tls]`: PEM files for the Flight SQL listener. Setting `client_ca_path`
/// makes the listener require client certificates signed by that CA.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ServerTlsFileConfig {
    pub(super) cert_path: PathBuf,
    pub(super) key_path: PathBuf,
    pub(super) client_ca_path: Option<PathBuf>,
}

/// `[models]`: the directory `cuml_forest_predict` reads model files from, and
/// the host memory that parsed models may use.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerModelsFileConfig {
    pub(super) root: Option<PathBuf>,
    pub(super) max_model_bytes: Option<u64>,
    pub(super) cache_limit_bytes: Option<u64>,
}

/// `[vector_indexes]`: the directory that keeps built vector indexes between
/// server processes, and the bytes that its files may use.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerVectorIndexesFileConfig {
    pub(super) directory: Option<PathBuf>,
    pub(super) limit_bytes: Option<u64>,
}

/// `[data]`: the directory whose Parquet files and dataset directories the
/// server registers as tables at startup.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerDataFileConfig {
    pub(super) root: Option<PathBuf>,
}

/// `[copy]`: the locations `COPY` may write to. An array has no environment
/// override form.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerCopyFileConfig {
    pub(super) allowed_targets: Vec<String>,
}

/// `[s3]`: the storage every `s3://` source reads through. Its presence,
/// even as an empty table, enables `s3://` locations; unset fields follow the
/// AWS environment.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerS3FileConfig {
    pub(super) endpoint: Option<String>,
    pub(super) region: Option<String>,
    pub(super) path_style: Option<bool>,
    pub(super) unsigned: Option<bool>,
}

/// `[iceberg]`: holds only the `[[iceberg.catalogs]]` array, so it has no
/// environment override form.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerIcebergFileConfig {
    pub(super) catalogs: Vec<ServerIcebergCatalogFileConfig>,
}

/// One `[[iceberg.catalogs]]` entry, tagged by `kind`. Each kind accepts only
/// its own keys.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ServerIcebergCatalogFileConfig {
    Rest {
        name: String,
        uri: String,
        warehouse: Option<String>,
        prefix: Option<String>,
        #[serde(default)]
        auth: ServerIcebergRestAuthFileConfig,
        local_metadata: Option<ServerIcebergLocalMetadataFileConfig>,
    },
    Glue {
        name: String,
        warehouse: String,
        catalog_id: Option<String>,
        region: Option<String>,
        endpoint: Option<String>,
        local_metadata: Option<ServerIcebergLocalMetadataFileConfig>,
    },
}

/// `[iceberg.catalogs.local_metadata]`: the read-only local mirror of one
/// catalog's Iceberg metadata files.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ServerIcebergLocalMetadataFileConfig {
    pub(super) directory: PathBuf,
    #[serde(default)]
    pub(super) on_miss: ServerIcebergLocalMetadataMissFileConfig,
}

/// `on_miss` of a `local_metadata` table.
#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ServerIcebergLocalMetadataMissFileConfig {
    #[default]
    Remote,
    Error,
}

/// `auth` of a REST catalog entry, tagged by `kind`. `None` is an empty
/// struct variant because serde ignores unknown keys beside the tag of a unit
/// variant, even under `deny_unknown_fields`.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ServerIcebergRestAuthFileConfig {
    None {},
    #[serde(rename = "oauth2")]
    OAuth2 {
        credential: FileSecret,
        server_uri: Option<String>,
        scope: Option<String>,
    },
    Token {
        token: FileSecret,
    },
}

impl Default for ServerIcebergRestAuthFileConfig {
    fn default() -> Self {
        Self::None {}
    }
}

/// A secret read from the config file, redacted from `Debug`.
#[derive(Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct FileSecret(pub(super) String);

impl fmt::Debug for FileSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerObservabilityFileConfig {
    pub(super) per_query_max_records: Option<u64>,
    pub(super) per_query_max_bytes: Option<u64>,
    pub(super) active_logical_capture_max_bytes: Option<u64>,
    pub(super) global_sealed_max_count: Option<usize>,
    pub(super) global_sealed_max_bytes: Option<u64>,
    pub(super) sealed_ttl_secs: Option<u64>,
    pub(super) shutdown_grace_secs: Option<u64>,
    pub(super) otlp: ServerOtlpFileConfig,
}

/// `[observability.otlp]`: the collector that receives the backend metrics.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerOtlpFileConfig {
    pub(super) endpoint: Option<String>,
    pub(super) export_interval_secs: Option<u64>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerAdmissionFileConfig {
    pub(super) max_queued_attempts: Option<usize>,
    pub(super) max_queue_wait_ms: Option<u64>,
    pub(super) query_timeout_ms: Option<u64>,
    pub(super) device_profiles: Vec<ServerAdmissionDeviceProfileFileConfig>,
}

/// One `[[admission.device_profiles]]` entry: the resource bounds of one GPU.
///
/// It contains resource inputs only. Deployment ownership and device
/// capabilities come from the embedding process through `ServerConfig`.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ServerAdmissionDeviceProfileFileConfig {
    pub(super) device_ordinal: usize,
    pub(super) memory_limit_bytes: Option<u64>,
    pub(super) backend_reserve_bytes: Option<u64>,
    pub(super) cache_cap_bytes: Option<u64>,
    pub(super) host_spill_limit_bytes: Option<u64>,
    pub(super) default_query_limit_bytes: Option<u64>,
    pub(super) source_work_per_attempt: Option<usize>,
    pub(super) max_active_attempts: Option<usize>,
    pub(super) stream_pool_size: Option<usize>,
    pub(super) worker_count: Option<usize>,
    pub(super) lane_count: Option<usize>,
    pub(super) install_telemetry: Option<bool>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub(super) struct ServerNativeFileConfig {
    pub(super) execution_mode: Option<String>,
    pub(super) max_source_chunk_bytes: Option<u64>,
    pub(super) max_row_groups_per_chunk: Option<usize>,
    pub(super) max_retry_attempts: Option<usize>,
    pub(super) max_source_reads_in_flight: Option<usize>,
    pub(super) source_chunk_planning_mode: Option<String>,
    pub(super) statistical_aggregate_execution_mode: Option<String>,
}

impl ServerFile {
    /// Populates scalar leaves with their TOML types for environment overrides.
    /// Exhaustive literals require new schema fields to appear in this template.
    pub(super) fn leaf_type_template() -> Self {
        Self {
            bind: Some(String::new()),
            statement_ticket_ttl_secs: Some(0),
            http2_keepalive_interval_secs: Some(0),
            http2_keepalive_timeout_secs: Some(0),
            init_sql: Some(PathBuf::new()),
            allow_client_ddl: Some(true),
            exit_on_gpu_fault: Some(true),
            metadata_cache_limit_bytes: Some(0),
            admission: ServerAdmissionFileConfig {
                max_queued_attempts: Some(0),
                max_queue_wait_ms: Some(0),
                query_timeout_ms: Some(0),
                device_profiles: Vec::new(),
            },
            native: ServerNativeFileConfig {
                execution_mode: Some(String::new()),
                max_source_chunk_bytes: Some(0),
                max_row_groups_per_chunk: Some(0),
                max_retry_attempts: Some(0),
                max_source_reads_in_flight: Some(0),
                source_chunk_planning_mode: Some(String::new()),
                statistical_aggregate_execution_mode: Some(String::new()),
            },
            observability: ServerObservabilityFileConfig {
                per_query_max_records: Some(0),
                per_query_max_bytes: Some(0),
                active_logical_capture_max_bytes: Some(0),
                global_sealed_max_count: Some(0),
                global_sealed_max_bytes: Some(0),
                sealed_ttl_secs: Some(0),
                shutdown_grace_secs: Some(0),
                otlp: ServerOtlpFileConfig { endpoint: Some(String::new()), export_interval_secs: Some(0) },
            },
            cugraph: ServerCugraphFileConfig {
                enabled: Some(false),
                construction_policy: Some(String::new()),
                max_input_staging_bytes: Some(0),
                max_output_staging_bytes: Some(0),
            },
            models: ServerModelsFileConfig {
                root: Some(PathBuf::new()),
                max_model_bytes: Some(0),
                cache_limit_bytes: Some(0),
            },
            vector_indexes: ServerVectorIndexesFileConfig { directory: Some(PathBuf::new()), limit_bytes: Some(0) },
            data: ServerDataFileConfig { root: Some(PathBuf::new()) },
            copy: ServerCopyFileConfig { allowed_targets: Vec::new() },
            s3: Some(ServerS3FileConfig {
                endpoint: Some(String::new()),
                region: Some(String::new()),
                path_style: Some(false),
                unsigned: Some(false),
            }),
            iceberg: ServerIcebergFileConfig { catalogs: Vec::new() },
            auth: AuthConfig { mode: AuthMode::BasicBearer { users: Vec::new(), token_ttl_secs: 0 } },
            tls: Some(ServerTlsFileConfig {
                cert_path: PathBuf::new(),
                key_path: PathBuf::new(),
                client_ca_path: Some(PathBuf::new()),
            }),
        }
    }
}

impl ServerAdmissionDeviceProfileFileConfig {
    /// Every field set, for the same reason as [`ServerFile::leaf_type_template`].
    pub(super) fn leaf_type_template() -> Self {
        Self {
            device_ordinal: 0,
            memory_limit_bytes: Some(0),
            backend_reserve_bytes: Some(0),
            cache_cap_bytes: Some(0),
            host_spill_limit_bytes: Some(0),
            default_query_limit_bytes: Some(0),
            source_work_per_attempt: Some(0),
            max_active_attempts: Some(0),
            stream_pool_size: Some(0),
            worker_count: Some(0),
            lane_count: Some(0),
            install_telemetry: Some(false),
        }
    }
}

/// Validates the file against the typed schema before returning its TOML table.
/// Direct parsing preserves line numbers in type and unknown-field errors;
/// deserialization after environment overrides loses those locations.
pub(super) fn load_file(path: &Path) -> Result<toml::Table> {
    let raw = fs::read_to_string(path).map_err(|error| {
        ServerError::configuration_with_source(format!("failed to read server config file `{}`", path.display()), error)
    })?;
    let parse_error = |error: TomlDeError| {
        let detail = error.to_string();
        ServerError::configuration_with_source(
            format!("failed to parse server config file `{}`: {detail}", path.display()),
            error,
        )
    };
    toml::from_str::<ServerFile>(&raw).map_err(parse_error)?;
    toml::from_str::<toml::Table>(&raw).map_err(parse_error)
}
