//! `algeon_server health-check`: asks a running server for its health.

use std::{
    error::Error as StdError,
    fs::File,
    io::BufReader,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::Arc,
    time::Duration,
};

use hyper_util::rt::TokioIo;
use rustls::{
    ClientConfig, DigitallySignedStruct, Error as TlsError, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, aws_lc_rs, verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime, pem::PemObject},
};
use tokio::{net::TcpStream, time::timeout};
use tokio_rustls::TlsConnector;
use tonic::transport::{Channel, Endpoint};
use tonic_health::pb::{HealthCheckRequest, health_check_response::ServingStatus, health_client::HealthClient};
use tower::service_fn;

type BoxError = Box<dyn StdError + Send + Sync>;

/// Below the 5 seconds the Docker HEALTHCHECK allows for the whole process.
const TIMEOUT: Duration = Duration::from_secs(3);

/// How the check connects.
pub(super) enum Transport<'a> {
    Plaintext,
    /// `identity` is the PEM certificate and key a listener with a client CA asks for.
    Tls {
        identity: Option<(&'a Path, &'a Path)>,
    },
}

/// The address a local client uses for a listener bound to `bind`.
pub(super) fn local_addr(bind: SocketAddr) -> SocketAddr {
    let ip = match bind.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => Ipv4Addr::LOCALHOST.into(),
        IpAddr::V6(ip) if ip.is_unspecified() => Ipv6Addr::LOCALHOST.into(),
        ip => ip,
    };
    SocketAddr::new(ip, bind.port())
}

/// Fails unless the server at `addr` reports `SERVING` within three seconds.
pub(super) async fn check(addr: SocketAddr, transport: Transport<'_>) -> Result<(), BoxError> {
    let status = timeout(TIMEOUT, async {
        let mut client = HealthClient::new(connect(addr, transport).await?);
        let response = client.check(HealthCheckRequest { service: String::new() }).await?;
        Ok::<_, BoxError>(response.into_inner().status())
    })
    .await
    .map_err(|_| format!("no answer within {} seconds", TIMEOUT.as_secs()))??;
    match status {
        ServingStatus::Serving => Ok(()),
        status => Err(format!("the server reports {}", status.as_str_name()).into()),
    }
}

async fn connect(addr: SocketAddr, transport: Transport<'_>) -> Result<Channel, BoxError> {
    // The connector below adds TLS itself; an https URI would make tonic
    // reject the endpoint for having no TLS configuration of its own.
    let endpoint = Endpoint::from_shared(format!("http://{addr}"))?;
    let Transport::Tls { identity } = transport else {
        return Ok(endpoint.connect().await?);
    };
    let connector = TlsConnector::from(Arc::new(tls_config(identity)?));
    let channel = endpoint
        .connect_with_connector(service_fn(move |_| {
            let connector = connector.clone();
            async move {
                let stream = TcpStream::connect(addr).await?;
                connector.connect(ServerName::from(addr.ip()), stream).await.map(TokioIo::new)
            }
        }))
        .await?;
    Ok(channel)
}

fn tls_config(identity: Option<(&Path, &Path)>) -> Result<ClientConfig, BoxError> {
    let provider = Arc::new(aws_lc_rs::default_provider());
    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServerCertificate(provider)));
    let mut config = match identity {
        None => builder.with_no_client_auth(),
        Some((cert_path, key_path)) => {
            let open = |path: &Path| {
                File::open(path).map(BufReader::new).map_err(|error| format!("`{}`: {error}", path.display()))
            };
            let chain = CertificateDer::pem_reader_iter(open(cert_path)?).collect::<Result<Vec<_>, _>>()?;
            builder.with_client_auth_cert(chain, PrivateKeyDer::from_pem_reader(open(key_path)?)?)?
        },
    };
    config.alpn_protocols = vec![b"h2".to_vec()];
    Ok(config)
}

/// Accepts every server certificate. The check connects by IP address, which
/// the certificate rarely names, and sends no secret. Kubernetes probes skip
/// the verification for the same reason.
#[derive(Debug)]
struct AnyServerCertificate(Arc<CryptoProvider>);

impl ServerCertVerifier for AnyServerCertificate {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        verify_tls12_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        verify_tls13_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

#[cfg(test)]
mod tests {
    use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair};
    use tonic::transport::{Certificate, Identity, Server, ServerTlsConfig, server::TcpIncoming};
    use tonic_health::{ServingStatus as ReportedStatus, server::health_reporter};

    use super::*;

    async fn serve(status: ReportedStatus, tls: Option<ServerTlsConfig>) -> SocketAddr {
        let (reporter, service) = health_reporter();
        reporter.set_service_status("", status).await;
        let incoming = TcpIncoming::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = incoming.local_addr().unwrap();
        let mut server = Server::builder();
        if let Some(tls) = tls {
            server = server.tls_config(tls).unwrap();
        }
        tokio::spawn(server.add_service(service).serve_with_incoming(incoming));
        addr
    }

    #[test]
    fn an_unspecified_bind_address_is_checked_through_loopback() {
        for (bind, local) in
            [("0.0.0.0:50051", "127.0.0.1:50051"), ("[::]:50051", "[::1]:50051"), ("10.0.0.5:50051", "10.0.0.5:50051")]
        {
            assert_eq!(local_addr(bind.parse().unwrap()), local.parse().unwrap());
        }
    }

    #[tokio::test]
    async fn only_a_serving_status_passes() {
        let addr = serve(ReportedStatus::Serving, None).await;
        check(addr, Transport::Plaintext).await.unwrap();

        let addr = serve(ReportedStatus::NotServing, None).await;
        let error = check(addr, Transport::Plaintext).await.unwrap_err();
        assert!(error.to_string().contains("NOT_SERVING"), "{error}");
    }

    #[tokio::test]
    async fn tls_accepts_a_private_certificate_and_presents_the_client_identity() {
        let ca_params = {
            let mut params = CertificateParams::default();
            params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            params.distinguished_name.push(DnType::CommonName, "health check test CA");
            params
        };
        let ca = CertifiedIssuer::self_signed(ca_params, KeyPair::generate().unwrap()).unwrap();
        let issue = |name: &str, usage| {
            let mut params = CertificateParams::new(vec![name.to_string()]).unwrap();
            params.extended_key_usages = vec![usage];
            let key = KeyPair::generate().unwrap();
            (params.signed_by(&key, &ca).unwrap().pem(), key.serialize_pem())
        };
        let (server_cert, server_key) = issue("algeon.internal", ExtendedKeyUsagePurpose::ServerAuth);
        let identity = Identity::from_pem(server_cert, server_key);
        let _ = aws_lc_rs::default_provider().install_default();

        let addr = serve(ReportedStatus::Serving, Some(ServerTlsConfig::new().identity(identity.clone()))).await;
        check(addr, Transport::Tls { identity: None }).await.unwrap();

        let mutual = ServerTlsConfig::new().identity(identity).client_ca_root(Certificate::from_pem(ca.pem()));
        let addr = serve(ReportedStatus::Serving, Some(mutual)).await;
        check(addr, Transport::Tls { identity: None }).await.unwrap_err();

        let (client_cert, client_key) = issue("probe", ExtendedKeyUsagePurpose::ClientAuth);
        let dir = tempfile::tempdir().unwrap();
        let (cert_path, key_path) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
        std::fs::write(&cert_path, client_cert).unwrap();
        std::fs::write(&key_path, client_key).unwrap();
        check(addr, Transport::Tls { identity: Some((&cert_path, &key_path)) }).await.unwrap();
    }
}
