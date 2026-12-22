//! Object-store control-plane handles and shared runtime registry.

use std::{
    collections,
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, OnceLock},
    time,
    time::{Duration, Instant},
};

use bytes::Bytes;
use object_store::{
    aws::{AmazonS3, AmazonS3Builder, AwsCredential, AwsCredentialProvider},
    client::{HttpConnector, ReqwestConnector},
};
use query_planning::error::{QueryError, QueryErrorCode, Result};
use tokio::runtime::{Builder, Runtime as TokioRuntime};

use super::s3_create::{CreateOnlyConnector, S3CreateOnlyStore};

/// Storage profile used by native remote reads and cache maintenance.
///
/// The adapter translates its S3 storage settings into this shape before
/// execution. Secrets are held only as object-store builder inputs and are
/// redacted from [`Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct SourceStorageProfile {
    id: String,
    s3: S3SourceStorageProfile,
}

impl SourceStorageProfile {
    /// Builds an S3 storage profile with a stable non-secret identifier.
    pub fn s3(id: impl Into<String>, s3: S3SourceStorageProfile) -> Self {
        Self { id: id.into(), s3 }
    }

    /// Stable profile identifier referenced by resolved source contracts.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// S3-specific source storage settings.
    pub fn s3_profile(&self) -> &S3SourceStorageProfile {
        &self.s3
    }

    /// Builds an S3 object store with the same credential, endpoint, region,
    /// and addressing policy used by native source execution.
    ///
    /// Adapter-side metadata continuations use this to read Parquet footers
    /// without maintaining a second storage-profile interpretation.
    pub fn build_s3_object_store(
        &self,
        bucket: impl Into<String>,
        fallback_region: impl Into<String>,
    ) -> Result<Arc<dyn object_store::ObjectStore>> {
        let key = self.object_store_key(bucket.into(), fallback_region.into());
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(build_s3_store(&key, Some(self), ReqwestConnector::default())?);
        Ok(store)
    }

    /// Builds a store that writes new objects of one bucket and never replaces
    /// an existing one, under the settings of [`Self::build_s3_object_store`].
    pub fn build_s3_create_only_store(
        &self,
        bucket: impl Into<String>,
        fallback_region: impl Into<String>,
    ) -> Result<S3CreateOnlyStore> {
        let key = self.object_store_key(bucket.into(), fallback_region.into());
        Ok(S3CreateOnlyStore::new(build_s3_store(&key, Some(self), CreateOnlyConnector)?))
    }

    fn object_store_key(&self, bucket: String, region: String) -> S3ObjectStoreKey {
        S3ObjectStoreKey { bucket, region, storage_profile_id: Some(self.id.clone()) }
    }

    /// Whether this profile needs per-profile settings that libcudf/KvikIO
    /// cannot currently receive through the typed remote Parquet contract.
    pub fn requires_scoped_remote_direct_profile(&self) -> bool {
        self.s3.requires_scoped_remote_direct_profile()
    }
}

impl fmt::Debug for SourceStorageProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceStorageProfile").field("id", &self.id).field("s3", &self.s3).finish()
    }
}

/// S3-compatible storage settings for source object-store fetches.
#[derive(Clone, PartialEq, Eq)]
pub struct S3SourceStorageProfile {
    /// Region passed to the S3 client. When absent, the parsed source/fallback
    /// region is used.
    pub region: Option<String>,
    /// Optional S3-compatible endpoint such as `http://localhost:9000`.
    pub endpoint: Option<String>,
    /// Optional virtual-hosted addressing flag. Set to `Some(false)` for
    /// path-style S3-compatible stores such as RustFS/MinIO.
    pub virtual_hosted_style_request: Option<bool>,
    /// Optional HTTP allowance. If unset, `http://` endpoints imply `true`.
    pub(crate) allow_http: Option<bool>,
    /// Credential source used by this profile.
    pub credential: S3SourceStorageCredential,
}

impl S3SourceStorageProfile {
    /// Builds an S3 profile that uses the object-store crate's default
    /// credential/config chain unless fields are overridden.
    pub fn default_chain() -> Self {
        Self {
            region: None,
            endpoint: None,
            virtual_hosted_style_request: None,
            allow_http: None,
            credential: S3SourceStorageCredential::DefaultChain,
        }
    }

    /// Overrides the S3 region.
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Overrides the S3 endpoint.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// Selects path-style or virtual-hosted-style request addressing.
    pub fn with_path_style_access(mut self, path_style: bool) -> Self {
        self.virtual_hosted_style_request = Some(!path_style);
        self
    }

    /// Uses unsigned S3 requests without consulting ambient AWS credentials.
    pub fn with_unsigned_requests(mut self) -> Self {
        self.credential = S3SourceStorageCredential::Unsigned;
        self
    }

    /// Uses explicit static credentials for this profile.
    pub fn with_static_credentials(
        mut self,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
        session_token: Option<String>,
    ) -> Self {
        self.credential = S3SourceStorageCredential::Static {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token,
        };
        self
    }

    /// Whether remote-direct cuDF reads need settings scoped to this profile.
    /// Process-global KvikIO config does not provide them.
    pub fn requires_scoped_remote_direct_profile(&self) -> bool {
        self.region.as_ref().is_some_and(|region| !region.trim().is_empty())
            || !matches!(self.credential, S3SourceStorageCredential::DefaultChain)
            || self.endpoint.as_ref().is_some_and(|endpoint| !endpoint.trim().is_empty())
            || self.virtual_hosted_style_request.is_some()
            || self.allow_http.is_some()
    }
}

impl fmt::Debug for S3SourceStorageProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3SourceStorageProfile")
            .field("region", &self.region)
            .field("endpoint", &self.endpoint.as_ref().map(|_| "<configured>"))
            .field("virtual_hosted_style_request", &self.virtual_hosted_style_request)
            .field("allow_http", &self.allow_http)
            .field("credential", &self.credential)
            .finish()
    }
}

/// Credential source for an S3 source storage profile.
#[derive(Clone, PartialEq, Eq)]
pub enum S3SourceStorageCredential {
    /// Use the object-store crate's default AWS credential/config chain.
    DefaultChain,
    /// Use unsigned S3 requests and do not consult ambient AWS credentials.
    Unsigned,
    /// Use explicit static credentials supplied by the adapter.
    Static {
        /// Access key id. Redacted from [`Debug`] to keep logs uniformly secret-free.
        access_key_id: String,
        /// Secret access key. Never render in diagnostics.
        secret_access_key: String,
        /// Optional session token. Never render in diagnostics.
        session_token: Option<String>,
    },
}

impl fmt::Debug for S3SourceStorageCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DefaultChain => f.write_str("DefaultChain"),
            Self::Unsigned => f.write_str("Unsigned"),
            Self::Static { session_token, .. } => f
                .debug_struct("Static")
                .field("access_key_id", &"<redacted>")
                .field("secret_access_key", &"<redacted>")
                .field("session_token", &session_token.as_ref().map(|_| "<redacted>"))
                .finish(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct S3ObjectStoreKey {
    #[doc(hidden)]
    pub bucket: String,
    #[doc(hidden)]
    pub region: String,
    #[doc(hidden)]
    pub storage_profile_id: Option<String>,
}

pub struct ObjectStoreFetchResult {
    #[doc(hidden)]
    pub bytes: Result<Bytes>,
}

pub struct ObjectStoreCustomFetchResult<T> {
    #[doc(hidden)]
    pub value: Result<T>,
    #[doc(hidden)]
    pub elapsed: Duration,
}

/// Maximum age for reusing a resolved default-chain credential.
///
/// The provider owns refresh; this only avoids repeated cross-runtime lookups
/// and must stay well below the shortest credential lifetime.
pub(super) const RESOLVED_SOURCE_CREDENTIAL_REUSE_WINDOW: Duration = Duration::from_secs(60);

struct ResolvedSourceCredential {
    resolved_at: Instant,
    credential: Arc<AwsCredential>,
}

// Per-context S3 store and credential cache keyed by source storage profile.
pub(super) struct SourceObjectStoreRegistry {
    profiles: HashMap<String, SourceStorageProfile>,
    stores: Mutex<HashMap<S3ObjectStoreKey, Arc<AmazonS3>>>,
    resolved_credentials: Mutex<HashMap<S3ObjectStoreKey, ResolvedSourceCredential>>,
}

impl SourceObjectStoreRegistry {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            profiles: HashMap::new(),
            stores: Mutex::new(HashMap::new()),
            resolved_credentials: Mutex::new(HashMap::new()),
        }
    }

    pub(super) fn with_profiles(profiles: impl IntoIterator<Item = SourceStorageProfile>) -> Result<Self> {
        let profiles = profiles.into_iter().collect::<Vec<_>>();
        Self::validate_profiles(&profiles)?;
        let by_id = profiles.into_iter().map(|profile| (profile.id().to_string(), profile)).collect();
        Ok(Self {
            profiles: by_id,
            stores: Mutex::new(HashMap::new()),
            resolved_credentials: Mutex::new(HashMap::new()),
        })
    }

    pub(super) fn validate_profiles(profiles: &[SourceStorageProfile]) -> Result<()> {
        let mut profile_ids = collections::HashSet::with_capacity(profiles.len());
        for profile in profiles {
            if profile.id().trim().is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidConfiguration,
                    "query_engine.source_object_store.profile",
                    "source storage profile id must not be empty",
                )
                .with_fact("reason", "empty_profile_id"));
            }
            if !profile_ids.insert(profile.id()) {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidConfiguration,
                    "query_engine.source_object_store.profile",
                    "source storage profile ids must be unique",
                )
                .with_fact("storage_profile_id", profile.id())
                .with_fact("reason", "duplicate_profile_id"));
            }
        }
        Ok(())
    }

    pub(super) fn s3_store(&self, key: S3ObjectStoreKey) -> Result<Arc<dyn object_store::ObjectStore>> {
        let store: Arc<dyn object_store::ObjectStore> = self.s3_typed_store(key)?;
        Ok(store)
    }

    /// Returns the S3 credential provider shared with remote KvikIO reads.
    pub(super) fn s3_credential_provider(&self, key: S3ObjectStoreKey) -> Result<AwsCredentialProvider> {
        Ok(Arc::clone(self.s3_typed_store(key)?.credentials()))
    }

    /// Returns a cached resolved credential still within the reuse window.
    pub(super) fn recently_resolved_s3_credential(&self, key: &S3ObjectStoreKey) -> Option<Arc<AwsCredential>> {
        let resolved_credentials = self.resolved_credentials.lock().ok()?;
        let resolved = resolved_credentials.get(key)?;
        if resolved.resolved_at.elapsed() < RESOLVED_SOURCE_CREDENTIAL_REUSE_WINDOW {
            Some(Arc::clone(&resolved.credential))
        } else {
            None
        }
    }

    /// Records a freshly resolved credential for reuse.
    pub(super) fn record_resolved_s3_credential(&self, key: S3ObjectStoreKey, credential: Arc<AwsCredential>) {
        if let Ok(mut resolved_credentials) = self.resolved_credentials.lock() {
            resolved_credentials
                .insert(key, ResolvedSourceCredential { resolved_at: time::Instant::now(), credential });
        }
    }

    fn s3_typed_store(&self, key: S3ObjectStoreKey) -> Result<Arc<AmazonS3>> {
        let mut stores = self.stores.lock().map_err(|_error| {
            QueryError::new(
                QueryErrorCode::Internal,
                "query_engine.source_object_store.registry",
                "source object-store registry mutex was poisoned",
            )
        })?;
        if let Some(store) = stores.get(&key) {
            return Ok(Arc::clone(store));
        }
        let profile = key
            .storage_profile_id
            .as_ref()
            .map(|id| {
                self.profiles.get(id).ok_or_else(|| {
                    QueryError::new(
                        QueryErrorCode::InvalidPlan,
                        "query_engine.source_object_store.profile",
                        "source storage profile id was not registered",
                    )
                    .with_fact("storage_profile_id", id.as_str())
                })
            })
            .transpose()?;
        let store = Arc::new(build_s3_store(&key, profile, ReqwestConnector::default())?);
        stores.insert(key, Arc::clone(&store));
        Ok(store)
    }

    pub(super) fn profile(&self, id: &str) -> Result<&SourceStorageProfile> {
        self.profiles.get(id).ok_or_else(|| {
            QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.source_object_store.profile",
                "source storage profile id was not registered",
            )
            .with_fact("storage_profile_id", id)
        })
    }
}

fn build_s3_store(
    key: &S3ObjectStoreKey,
    profile: Option<&SourceStorageProfile>,
    connector: impl HttpConnector,
) -> Result<AmazonS3> {
    let s3_profile = profile.map(SourceStorageProfile::s3_profile);
    let region = s3_profile
        .and_then(|profile| profile.region.as_deref())
        .filter(|region| !region.is_empty())
        .unwrap_or(key.region.as_str());
    let mut builder = match s3_profile.map(|profile| &profile.credential) {
        Some(S3SourceStorageCredential::Static { access_key_id, secret_access_key, session_token }) => {
            let mut builder =
                AmazonS3Builder::new().with_access_key_id(access_key_id).with_secret_access_key(secret_access_key);
            if let Some(token) = session_token.as_ref().filter(|token| !token.is_empty()) {
                builder = builder.with_token(token);
            }
            builder
        },
        Some(S3SourceStorageCredential::Unsigned) => AmazonS3Builder::new().with_skip_signature(true),
        _ => AmazonS3Builder::from_env(),
    }
    .with_bucket_name(key.bucket.as_str())
    .with_region(region)
    .with_http_connector(connector);
    if let Some(profile) = s3_profile {
        if let Some(endpoint) = profile.endpoint.as_ref().filter(|endpoint| !endpoint.trim().is_empty()) {
            if endpoint_authority_contains_userinfo(endpoint) {
                // The endpoint is operator configuration; credentials belong
                // in the credential settings, never in the URL.
                return Err(QueryError::new(
                    QueryErrorCode::InvalidConfiguration,
                    "query_engine.source_object_store.s3",
                    "the S3 endpoint must not carry user information; configure credentials separately",
                )
                .with_fact("reason", "endpoint_userinfo_unsupported")
                .with_fact("endpoint_configured", true));
            }
            builder = builder.with_endpoint(endpoint);
            if profile.allow_http.unwrap_or_else(|| endpoint.trim_start().starts_with("http://")) {
                builder = builder.with_allow_http(true);
            }
        } else if let Some(allow_http) = profile.allow_http {
            builder = builder.with_allow_http(allow_http);
        }
        if let Some(virtual_hosted_style_request) = profile.virtual_hosted_style_request {
            builder = builder.with_virtual_hosted_style_request(virtual_hosted_style_request);
        }
    }
    builder.build().map_err(|_error| s3_store_build_error(key, region, s3_profile))
}

fn s3_store_build_error(
    key: &S3ObjectStoreKey,
    region: &str,
    s3_profile: Option<&S3SourceStorageProfile>,
) -> QueryError {
    let mut query_error = QueryError::new(
        QueryErrorCode::SourceDependencyFailure,
        "query_engine.source_object_store.s3",
        "failed to build S3 object-store client for native control-plane work",
    )
    .with_fact("bucket", key.bucket.as_str())
    .with_fact("region", region)
    .with_fact("endpoint_configured", s3_profile.and_then(|profile| profile.endpoint.as_ref()).is_some());
    if let Some(profile_id) = key.storage_profile_id.as_deref() {
        query_error = query_error.with_fact("storage_profile_id", profile_id);
    }
    query_error
}

fn endpoint_authority_contains_userinfo(endpoint: &str) -> bool {
    let trimmed = endpoint.trim();
    let after_scheme = trimmed.split_once("://").map_or(trimmed, |(_, after_scheme)| after_scheme);
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or(after_scheme);
    authority.contains('@')
}

impl fmt::Debug for SourceObjectStoreRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached_store_count = self.stores.lock().map_or(0, |stores| stores.len());
        f.debug_struct("SourceObjectStoreRegistry")
            .field("profile_count", &self.profiles.len())
            .field("cached_store_count", &cached_store_count)
            .finish()
    }
}

pub(super) fn default_object_store_control_runtime() -> Result<Arc<TokioRuntime>> {
    static RUNTIME: OnceLock<Arc<TokioRuntime>> = OnceLock::new();
    static INIT_LOCK: Mutex<()> = Mutex::new(());
    if let Some(runtime) = RUNTIME.get() {
        return Ok(Arc::clone(runtime));
    }
    let _guard = INIT_LOCK.lock().map_err(|_| {
        QueryError::new(
            QueryErrorCode::InternalInvariantViolation,
            "query_engine.runtime.object_store_control_runtime",
            "object-store control runtime initialization lock was poisoned",
        )
    })?;
    if let Some(runtime) = RUNTIME.get() {
        return Ok(Arc::clone(runtime));
    }
    let runtime =
        Arc::new(Builder::new_multi_thread().thread_name("algeon-object-store-control").enable_all().build().map_err(
            |error| {
                QueryError::new(
                    QueryErrorCode::Internal,
                    "query_engine.runtime.object_store_control_runtime",
                    "failed to initialize object-store control runtime",
                )
                .with_source(error)
            },
        )?);
    assert!(
        RUNTIME.set(Arc::clone(&runtime)).is_ok(),
        "object-store control runtime initialized while holding init lock"
    );
    Ok(runtime)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_storage_profile_debug_redacts_endpoint_and_credentials() {
        let profile = SourceStorageProfile::s3(
            "rest-s3",
            S3SourceStorageProfile::default_chain()
                .with_region("us-east-1")
                .with_endpoint("http://user:password@localhost:9000")
                .with_path_style_access(true)
                .with_static_credentials(
                    "access-key-value",
                    "secret-key-value",
                    Some("session-token-value".to_string()),
                ),
        );

        let rendered = format!("{profile:?}");

        assert!(rendered.contains("rest-s3"));
        assert!(rendered.contains("<configured>"));
        assert!(rendered.contains("<redacted>"));
        assert!(!rendered.contains("user:password"));
        assert!(!rendered.contains("access-key-value"));
        assert!(!rendered.contains("secret-key-value"));
        assert!(!rendered.contains("session-token-value"));
    }

    #[test]
    fn source_object_store_registry_rejects_duplicate_profile_ids() {
        let profile = SourceStorageProfile::s3("same", S3SourceStorageProfile::default_chain());
        let error = SourceObjectStoreRegistry::with_profiles([profile.clone(), profile]).unwrap_err();

        assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
        assert_eq!(error.fact_value("reason"), Some("duplicate_profile_id"));
        assert_eq!(error.fact_value("storage_profile_id"), Some("same"));
    }

    #[test]
    fn source_object_store_registry_rejects_empty_profile_ids() {
        let profile = SourceStorageProfile::s3("  ", S3SourceStorageProfile::default_chain());
        let error = SourceObjectStoreRegistry::with_profiles([profile]).unwrap_err();

        assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
        assert_eq!(error.fact_value("reason"), Some("empty_profile_id"));
    }

    #[test]
    fn source_object_store_registry_requires_registered_profile_id() {
        let error = SourceObjectStoreRegistry::new()
            .s3_store(S3ObjectStoreKey {
                bucket: "bucket".to_string(),
                region: "us-east-1".to_string(),
                storage_profile_id: Some("missing".to_string()),
            })
            .unwrap_err();

        assert_eq!(error.code(), QueryErrorCode::InvalidPlan);
        assert_eq!(error.fact_value("storage_profile_id"), Some("missing"));
    }

    #[test]
    fn source_storage_profile_reports_scoped_remote_direct_requirement_without_secrets() {
        let default_chain = SourceStorageProfile::s3("aws-default", S3SourceStorageProfile::default_chain());
        assert!(!default_chain.requires_scoped_remote_direct_profile());

        let region_override =
            SourceStorageProfile::s3("region", S3SourceStorageProfile::default_chain().with_region("us-west-2"));
        assert!(region_override.requires_scoped_remote_direct_profile());

        let static_credentials = SourceStorageProfile::s3(
            "static",
            S3SourceStorageProfile::default_chain().with_static_credentials("access", "secret", None),
        );
        assert!(static_credentials.requires_scoped_remote_direct_profile());

        let custom_endpoint = SourceStorageProfile::s3(
            "rustfs",
            S3SourceStorageProfile::default_chain().with_endpoint("http://localhost:9000").with_path_style_access(true),
        );
        assert!(custom_endpoint.requires_scoped_remote_direct_profile());
    }

    #[test]
    fn source_storage_profile_builds_object_store_for_adapter_metadata_reads() {
        let profile =
            SourceStorageProfile::s3("s3-profile", S3SourceStorageProfile::default_chain().with_unsigned_requests());

        let store = profile.build_s3_object_store("lakehouse", "us-east-1");

        if let Err(error) = store {
            panic!("native storage profile should build an S3 object store: {error}");
        }
    }

    #[test]
    fn s3_store_build_errors_do_not_expose_endpoint_userinfo() {
        let profile = SourceStorageProfile::s3(
            "bad-endpoint",
            S3SourceStorageProfile::default_chain()
                .with_endpoint("http://user:password@[::1")
                .with_path_style_access(true),
        );
        let key = S3ObjectStoreKey {
            bucket: "bucket".to_string(),
            region: "us-east-1".to_string(),
            storage_profile_id: Some("bad-endpoint".to_string()),
        };

        let error = build_s3_store(&key, Some(&profile), ReqwestConnector::default()).unwrap_err();
        let rendered = format!("{error:?}\n{error}");

        assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
        assert_eq!(error.fact_value("reason"), Some("endpoint_userinfo_unsupported"));
        assert_eq!(error.fact_value("endpoint_configured"), Some("true"));
        assert!(error.source_error().is_none());
        assert!(!rendered.contains("user:password"));
        assert!(!rendered.contains("password"));
    }

    #[test]
    fn s3_credential_provider_is_shared_with_control_plane_store_and_resolves_static_credentials() {
        let registry = SourceObjectStoreRegistry::with_profiles([SourceStorageProfile::s3(
            "static",
            S3SourceStorageProfile::default_chain().with_region("us-east-1").with_static_credentials(
                "access-key-value",
                "secret-key-value",
                Some("session-token-value".to_string()),
            ),
        )])
        .expect("registry builds");
        let key = S3ObjectStoreKey {
            bucket: "bucket".to_string(),
            region: "us-east-1".to_string(),
            storage_profile_id: Some("static".to_string()),
        };

        let _control_plane_store = registry.s3_store(key.clone()).expect("control-plane store builds");
        let provider = registry.s3_credential_provider(key).expect("credential provider resolves");
        let credential = default_object_store_control_runtime()
            .unwrap()
            .block_on(provider.get_credential())
            .expect("credential resolves");

        assert_eq!(credential.key_id, "access-key-value");
        assert_eq!(credential.secret_key, "secret-key-value");
        assert_eq!(credential.token.as_deref(), Some("session-token-value"));
    }

    #[test]
    fn resolved_s3_credentials_expire_and_are_replaced_per_key() {
        let registry = SourceObjectStoreRegistry::new();
        let key = S3ObjectStoreKey {
            bucket: "bucket".to_string(),
            region: "us-east-1".to_string(),
            storage_profile_id: Some("glue".to_string()),
        };
        let other_key = S3ObjectStoreKey { bucket: "other-bucket".to_string(), ..key.clone() };
        assert!(registry.recently_resolved_s3_credential(&key).is_none());

        let credential = Arc::new(AwsCredential {
            key_id: "resolved-access-key".to_string(),
            secret_key: "resolved-secret-key".to_string(),
            token: None,
        });
        registry.record_resolved_s3_credential(key.clone(), Arc::clone(&credential));

        let reused = registry.recently_resolved_s3_credential(&key).expect("fresh credential is reused");
        assert!(Arc::ptr_eq(&reused, &credential));
        assert!(registry.recently_resolved_s3_credential(&other_key).is_none());

        let rotated = Arc::new(AwsCredential {
            key_id: "rotated-access-key".to_string(),
            secret_key: "rotated-secret-key".to_string(),
            token: Some("rotated-session-token".to_string()),
        });
        registry.record_resolved_s3_credential(other_key.clone(), Arc::clone(&credential));

        // Age just this entry so expiration does not depend on a wall-clock wait.
        registry.resolved_credentials.lock().unwrap().get_mut(&key).unwrap().resolved_at =
            time::Instant::now().checked_sub(RESOLVED_SOURCE_CREDENTIAL_REUSE_WINDOW).unwrap();
        assert!(registry.recently_resolved_s3_credential(&key).is_none());

        registry.record_resolved_s3_credential(key.clone(), Arc::clone(&rotated));
        let reused = registry.recently_resolved_s3_credential(&key).expect("rotated credential is reused");
        assert!(Arc::ptr_eq(&reused, &rotated));
        let other = registry.recently_resolved_s3_credential(&other_key).expect("other key remains cached");
        assert!(Arc::ptr_eq(&other, &credential));
    }

    #[test]
    fn s3_store_rejects_endpoint_userinfo_without_scheme() {
        let profile = SourceStorageProfile::s3(
            "bad-endpoint",
            S3SourceStorageProfile::default_chain()
                .with_endpoint("user:password@localhost:9000")
                .with_path_style_access(true),
        );
        let key = S3ObjectStoreKey {
            bucket: "bucket".to_string(),
            region: "us-east-1".to_string(),
            storage_profile_id: Some("bad-endpoint".to_string()),
        };

        let error = build_s3_store(&key, Some(&profile), ReqwestConnector::default()).unwrap_err();

        assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration);
        assert_eq!(error.fact_value("reason"), Some("endpoint_userinfo_unsupported"));
        assert!(error.source_error().is_none());
    }
}
