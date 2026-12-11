//! Dual-transport serving. Every transport feeds the same `serve_connection` and router.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Incoming;
use hyper::header::CONTENT_TYPE;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use magnuzu_core::{BackendKind, TierPolicy};
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;

use crate::openai_schema::{
    ChatCompletionRequest, CompletionRequest, ErrorBody, ErrorDetail, ModelCard, ModelList,
};

pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug)]
pub struct AppState {
    pub model_id: String,
    pub backend: BackendKind,
    pub tiers: TierPolicy,
}

/// Serves one client connection over any async byte stream.
pub async fn serve_connection<IO>(io: IO, state: Arc<AppState>) -> Result<(), hyper::Error>
where
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let service = service_fn(move |req: Request<Incoming>| {
        let state = state.clone();
        async move { Ok::<_, Infallible>(route(req, &state).await) }
    });
    http1::Builder::new()
        .serve_connection(TokioIo::new(io), service)
        .await
}

fn spawn_connection<IO>(io: IO, state: Arc<AppState>)
where
    IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        if let Err(err) = serve_connection(io, state).await {
            eprintln!("magnuzu: connection error: {err}");
        }
    });
}

async fn route(req: Request<Incoming>, state: &AppState) -> Response<Full<Bytes>> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    match (method, path.as_str()) {
        (Method::GET, "/health") => json(
            StatusCode::OK,
            &serde_json::json!({
                "status": "ok",
                "backend": format!("{:?}", state.backend),
                "tiers": format!("{:?}", state.tiers),
            }),
        ),
        (Method::GET, "/v1/models") => json(
            StatusCode::OK,
            &ModelList {
                object: "list",
                data: vec![ModelCard {
                    id: state.model_id.clone(),
                    object: "model",
                    owned_by: "magnuzu",
                }],
            },
        ),
        (Method::POST, "/v1/chat/completions") => {
            validate_then_stub::<ChatCompletionRequest>(req).await
        }
        (Method::POST, "/v1/completions") => validate_then_stub::<CompletionRequest>(req).await,
        _ => error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "unknown route",
        ),
    }
}

/// Validates the request body against the OpenAI schema. Generation is not wired yet.
async fn validate_then_stub<T: DeserializeOwned>(req: Request<Incoming>) -> Response<Full<Bytes>> {
    let body = match Limited::new(req.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(_) => {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                "request body exceeds limit or could not be read",
            )
        }
    };
    if serde_json::from_slice::<T>(&body).is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "malformed JSON body",
        );
    }
    error(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "inference backend is not yet wired",
    )
}

fn json<T: Serialize>(status: StatusCode, body: &T) -> Response<Full<Bytes>> {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(bytes)))
        .expect("static response parts are valid")
}

fn error(status: StatusCode, kind: &str, message: &str) -> Response<Full<Bytes>> {
    json(
        status,
        &ErrorBody {
            error: ErrorDetail {
                message: message.to_owned(),
                kind: kind.to_owned(),
            },
        },
    )
}

/// Serves the local IPC endpoint: a Unix Domain Socket on Unix, a Named Pipe on Windows.
#[cfg(unix)]
pub async fn serve_local(endpoint: PathBuf, state: Arc<AppState>) -> Result<()> {
    use std::os::unix::fs::FileTypeExt;
    use tokio::net::UnixListener;

    // Remove only a stale socket. Refuse to delete any other file type.
    if let Ok(meta) = std::fs::symlink_metadata(&endpoint) {
        if meta.file_type().is_socket() {
            std::fs::remove_file(&endpoint)?;
        } else {
            bail!("{} exists and is not a socket", endpoint.display());
        }
    }
    let listener = UnixListener::bind(&endpoint)
        .with_context(|| format!("binding unix socket {}", endpoint.display()))?;
    eprintln!("magnuzu: local IPC on {}", endpoint.display());
    loop {
        let (stream, _) = listener.accept().await?;
        spawn_connection(stream, state.clone());
    }
}

#[cfg(windows)]
pub async fn serve_local(endpoint: PathBuf, state: Arc<AppState>) -> Result<()> {
    use tokio::net::windows::named_pipe::ServerOptions;

    let mut server = ServerOptions::new()
        .first_pipe_instance(true)
        .create(&endpoint)
        .with_context(|| format!("creating named pipe {}", endpoint.display()))?;
    eprintln!("magnuzu: local IPC on {}", endpoint.display());
    loop {
        server.connect().await?;
        let connected = server;
        // Create the next instance before serving so clients never see a gap.
        server = ServerOptions::new().create(&endpoint)?;
        spawn_connection(connected, state.clone());
    }
}

#[cfg(not(any(unix, windows)))]
pub async fn serve_local(_endpoint: PathBuf, _state: Arc<AppState>) -> Result<()> {
    bail!("no local IPC transport is available on this platform")
}

pub async fn serve_tcp(addr: SocketAddr, state: Arc<AppState>) -> Result<()> {
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    eprintln!("magnuzu: HTTP listening on http://{addr}");
    loop {
        let (stream, _peer) = listener.accept().await?;
        spawn_connection(stream, state.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn state() -> Arc<AppState> {
        Arc::new(AppState {
            model_id: "test-model".into(),
            backend: BackendKind::CpuReference,
            tiers: TierPolicy::DiscreteThreeTier,
        })
    }

    async fn exchange(request: &str) -> String {
        let (mut client, server) = tokio::io::duplex(64 * 1024);
        spawn_connection(server, state());
        client.write_all(request.as_bytes()).await.unwrap();
        let mut response = Vec::new();
        client.read_to_end(&mut response).await.unwrap();
        String::from_utf8(response).unwrap()
    }

    #[tokio::test]
    async fn health_responds_over_any_stream() {
        let resp =
            exchange("GET /health HTTP/1.1\r\nHost: magnuzu\r\nConnection: close\r\n\r\n").await;
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        assert!(resp.contains("\"status\":\"ok\""), "{resp}");
    }

    #[tokio::test]
    async fn models_lists_the_loaded_model() {
        let resp =
            exchange("GET /v1/models HTTP/1.1\r\nHost: magnuzu\r\nConnection: close\r\n\r\n").await;
        assert!(resp.contains("\"id\":\"test-model\""), "{resp}");
    }

    #[tokio::test]
    async fn chat_completions_rejects_malformed_bodies() {
        let body = "{not json";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: magnuzu\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = exchange(&req).await;
        assert!(resp.starts_with("HTTP/1.1 400"), "{resp}");
    }
}
