use super::*;

#[test]
fn copy_targets_are_empty_by_default_and_load_resolved() {
    assert!(load(BTreeMap::new()).unwrap().copy_targets.is_empty());

    let root = tempfile::tempdir().expect("copy root");
    let directory = root.path().canonicalize().unwrap();
    let link = directory.join("link");
    std::fs::create_dir(directory.join("exports")).unwrap();
    std::os::unix::fs::symlink(directory.join("exports"), &link).unwrap();
    let (_dir, env) = env_with_server_toml(&format!(
        "[copy]\nallowed_targets = [{:?}, \"s3://results/algeon/\"]\n\n[s3]\nregion = \"us-east-1\"\n",
        link.join("..").join("link")
    ));
    let loaded = LoadedServerConfig::from_vars(env).expect("load copy targets");
    let targets = loaded.config.copy_targets.iter().map(ToString::to_string).collect::<Vec<_>>();
    assert_eq!(targets, [directory.join("exports").display().to_string(), "s3://results/algeon".to_string()]);

    let rendered = loaded.effective_toml();
    let line = format!("[copy]\nallowed_targets = [{:?}, \"s3://results/algeon\"]  # source: file", targets[0]);
    assert!(rendered.contains(&line), "missing `{line}` in\n{rendered}");
}

#[test]
fn copy_targets_must_be_existing_directories_or_configured_s3_prefixes() {
    let root = tempfile::tempdir().expect("copy root");
    let file = root.path().join("orders.parquet");
    std::fs::write(&file, b"PAR1").unwrap();
    for (entry, message) in [
        (root.path().join("missing").display().to_string(), "cannot be resolved"),
        (file.display().to_string(), "is not a directory"),
        ("exports".to_string(), "neither an absolute directory path"),
        ("gs://results/algeon".to_string(), "neither an absolute directory path"),
        (String::new(), "neither an absolute directory path"),
        ("s3://results/algeon".to_string(), "[s3]"),
    ] {
        let error = load_toml(&format!("[copy]\nallowed_targets = [{entry:?}]\n")).expect_err(&entry);
        assert_eq!(error.code(), ErrorCode::InvalidConfiguration, "{error}");
        assert_eq!(error.fact_value("config_field"), Some("copy.allowed_targets"), "{error}");
        assert!(error.message().contains(message), "{entry}: {error}");
    }
}
