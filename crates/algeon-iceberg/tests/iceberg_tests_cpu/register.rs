use std::{fs, net::TcpListener, sync::Arc, time::Duration};

use algeon::{
    error::ErrorCode,
    server::{ALGEON_SERVER_CONFIG_FILE_ENV, LoadedServerConfig, ServerConfig},
};
use algeon_iceberg::register_iceberg_catalogs;
use datafusion::{catalog::MemoryCatalogProvider, prelude::SessionContext};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::TcpListener as TokioTcpListener,
    time::timeout,
};

fn server_config(catalogs: &str) -> (tempfile::TempDir, ServerConfig) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("server.toml");
    let toml = format!("[s3]\nendpoint = \"http://127.0.0.1:9\"\npath_style = true\n\n{catalogs}");
    fs::write(&path, toml).unwrap();
    let loaded =
        LoadedServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV.to_string(), path.display().to_string())])
            .unwrap();
    (dir, loaded.config)
}

#[tokio::test]
async fn a_catalog_name_the_session_already_holds_is_refused() {
    let (_dir, config) =
        server_config("[[iceberg.catalogs]]\nname = \"lake\"\nkind = \"rest\"\nuri = \"http://127.0.0.1:9\"\n");
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(MemoryCatalogProvider::new()));

    let error = register_iceberg_catalogs(&ctx, &config).await.unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
    assert_eq!(error.fact_value("config_field"), Some("iceberg.catalogs.name"));
}

/// The catalog address refuses connections, so the directory is checked
/// before any catalog request.
#[tokio::test]
async fn a_local_metadata_directory_that_does_not_exist_fails_registration_before_the_catalog_is_contacted() {
    let mirrors = tempfile::tempdir().unwrap();
    let (_dir, config) = server_config(&format!(
        "[[iceberg.catalogs]]\nname = \"lake\"\nkind = \"rest\"\nuri = \"http://127.0.0.1:9\"\n\n\
         [iceberg.catalogs.local_metadata]\ndirectory = \"{}\"\n",
        mirrors.path().join("absent").display()
    ));
    let ctx = SessionContext::new();

    let error = register_iceberg_catalogs(&ctx, &config).await.unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
    assert_eq!(error.fact_value("config_field"), Some("iceberg.catalogs.local_metadata.directory"));
    assert_eq!(error.fact_value("catalog"), Some("lake"));
    assert!(ctx.catalog("lake").is_none());
}

#[tokio::test]
async fn an_unreachable_rest_catalog_fails_registration_with_a_source_error() {
    // A bound and closed port refuses the connection.
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (_dir, config) = server_config(&format!(
        "[[iceberg.catalogs]]\nname = \"lake\"\nkind = \"rest\"\nuri = \"http://127.0.0.1:{port}\"\n"
    ));
    let ctx = SessionContext::new();

    let error = register_iceberg_catalogs(&ctx, &config).await.unwrap_err();
    assert!(
        matches!(error.code(), ErrorCode::SourceTemporaryFailure | ErrorCode::SourceDependencyFailure),
        "{error:?}"
    );
    assert_eq!(error.fact_value("catalog"), Some("lake"));
    assert!(ctx.catalog("lake").is_none());
}

#[tokio::test]
async fn rest_catalog_denials_fail_registration_with_distinct_source_errors() {
    for (status, expected_code, detail) in [
        ("401 Unauthorized", ErrorCode::SourceUnauthenticated, "http_401"),
        ("403 Forbidden", ErrorCode::SourceAccessDenied, "http_403"),
    ] {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (_dir, config) = server_config(&format!(
            "[[iceberg.catalogs]]\nname = \"lake\"\nkind = \"rest\"\nuri = \"http://{address}\"\n"
        ));
        let ctx = SessionContext::new();
        let respond = async {
            let (stream, _) = listener.accept().await.unwrap();
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            assert!(line.starts_with("GET /v1/config"), "{line:?}");
            loop {
                line.clear();
                assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
            }
            let response = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            stream.get_mut().write_all(response.as_bytes()).await.unwrap();
        };
        let (result, ()) =
            timeout(Duration::from_secs(5), async { tokio::join!(register_iceberg_catalogs(&ctx, &config), respond) })
                .await
                .expect("REST config request and response complete on loopback");

        let error = result.unwrap_err();
        assert_eq!(error.code(), expected_code);
        assert_eq!(error.fact_value("aws_error_detail"), Some(detail));
        assert_eq!(error.fact_value("catalog"), Some("lake"));
        assert!(ctx.catalog("lake").is_none());
    }
}
