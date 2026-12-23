use super::*;

const CACHED_DEVICE: &str = "[[admission.device_profiles]]\ndevice_ordinal = 0\ncache_cap_bytes = 1073741824\n";

#[test]
fn vector_indexes_toml_table_names_the_directory_and_applies_the_default_limit() {
    let (_dir, env) =
        env_with_server_toml(&format!("{CACHED_DEVICE}[vector_indexes]\ndirectory = \"/srv/vector-indexes\"\n"));
    let store = ServerConfig::from_vars(env).unwrap().vector_indexes.expect("configured index directory");
    assert_eq!(store.directory.as_os_str(), "/srv/vector-indexes");
    assert_eq!(store.limit_bytes, VectorIndexStoreConfig::DEFAULT_LIMIT_BYTES);

    let (_dir, mut env) = env_with_server_toml(CACHED_DEVICE);
    env.insert("ALGEON_SERVER_VECTOR_INDEXES_DIRECTORY", "/srv/vector-indexes".to_string());
    env.insert("ALGEON_SERVER_VECTOR_INDEXES_LIMIT_BYTES", "4096".to_string());
    let loaded = LoadedServerConfig::from_vars(env).unwrap();
    assert_eq!(loaded.config.vector_indexes.as_ref().unwrap().limit_bytes, 4096);
    let effective = loaded.effective_toml();
    assert!(effective.contains("directory = \"/srv/vector-indexes\"  # source: env"), "{effective}");

    let env = BTreeMap::<&str, String>::new();
    assert!(ServerConfig::from_vars(env).unwrap().vector_indexes.is_none());
}

#[test]
fn vector_indexes_toml_table_rejects_settings_that_cannot_keep_an_index() {
    let directory = "directory = \"/srv/vector-indexes\"\n";
    for (body, field) in [
        (format!("{CACHED_DEVICE}[vector_indexes]\nlimit_bytes = 4096\n"), "vector_indexes.limit_bytes"),
        (format!("{CACHED_DEVICE}[vector_indexes]\n{directory}limit_bytes = 0\n"), "vector_indexes.limit_bytes"),
        (format!("{CACHED_DEVICE}[vector_indexes]\ndirectory = \"\"\n"), "vector_indexes.directory"),
        // The default device profile has no cache share to load an index into.
        (format!("[vector_indexes]\n{directory}"), "vector_indexes.directory"),
    ] {
        let (_dir, env) = env_with_server_toml(&body);
        let error = ServerConfig::from_vars(env).expect_err(&body);
        assert_eq!(error.fact_value("config_field"), Some(field), "{body}: {error}");
    }
}
