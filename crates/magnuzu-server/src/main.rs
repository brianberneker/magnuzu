mod openai_schema;
mod transport;

#[cfg(feature = "amd")]
use magnuzu_amd as _;
#[cfg(feature = "cuda")]
use magnuzu_cuda as _;
#[cfg(feature = "metal")]
use magnuzu_metal as _;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use magnuzu_core::{select_backend, HardwareProfile};
use tokio::task::JoinSet;
use transport::AppState;

const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:8080";

#[derive(Parser, Debug)]
#[command(
    name = "magnuzu",
    version,
    about = "Pure-Rust hardware-gated inference server"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Load a model and serve the OpenAI-compatible API.
    Serve(ServeArgs),
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Model directory or .fitq / .gguf shard set.
    #[arg(long)]
    model: PathBuf,

    /// Optional DFlash2 / MTP speculative draft weights.
    #[arg(long)]
    draft: Option<PathBuf>,

    /// Unix Domain Socket path (Windows: named pipe). Enabled by default.
    #[arg(long, value_name = "PATH", conflicts_with = "no_socket")]
    socket: Option<PathBuf>,

    /// Disable the local socket transport.
    #[arg(long)]
    no_socket: bool,

    /// Enable the TCP HTTP transport. Off by default, so no ports are opened unless requested.
    #[arg(
        long,
        value_name = "ADDR",
        num_args = 0..=1,
        default_missing_value = DEFAULT_HTTP_ADDR,
        conflicts_with = "no_http"
    )]
    http: Option<SocketAddr>,

    /// Disable the TCP HTTP transport.
    #[arg(long)]
    no_http: bool,

    /// Serve only the local socket. Conflicts with --http and --no-socket.
    #[arg(long, conflicts_with_all = ["http", "no_socket"])]
    socket_only: bool,

    /// Override the probed VRAM / wired Metal budget, in MB.
    #[arg(long, value_name = "MB")]
    vram_budget_mb: Option<u64>,

    /// Engram table placement.
    #[arg(long, value_enum, default_value_t = EngramMode::Auto)]
    engram_mode: EngramMode,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum EngramMode {
    Auto,
    Mmap,
    PinnedRam,
    Resident,
}

#[derive(Debug, PartialEq, Eq)]
struct TransportPlan {
    socket: Option<PathBuf>,
    http: Option<SocketAddr>,
}

fn transport_plan(args: &ServeArgs) -> Result<TransportPlan> {
    let socket = (!args.no_socket).then(|| args.socket.clone().unwrap_or_else(default_socket_path));
    let http = if args.socket_only || args.no_http {
        None
    } else {
        args.http
    };
    if socket.is_none() && http.is_none() {
        bail!("no transport enabled: pass --socket or --http");
    }
    Ok(TransportPlan { socket, http })
}

#[cfg(windows)]
fn default_socket_path() -> PathBuf {
    PathBuf::from(r"\\.\pipe\magnuzu")
}

#[cfg(not(windows))]
fn default_socket_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(|dir| PathBuf::from(dir).join("magnuzu.sock"))
        .unwrap_or_else(|| PathBuf::from("/tmp/magnuzu.sock"))
}

fn model_id(model: &Path) -> String {
    model
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("magnuzu")
        .to_owned()
}

#[tokio::main]
async fn main() -> Result<()> {
    let Cli {
        command: Command::Serve(args),
    } = Cli::parse();

    let plan = transport_plan(&args)?;
    if !args.model.exists() {
        bail!("model path does not exist: {}", args.model.display());
    }

    let profile = HardwareProfile::probe();
    let (backend, tiers) = select_backend(&profile);
    eprintln!(
        "magnuzu: backend={backend:?} tiers={tiers:?} system_ram={}MB engram_mode={:?} vram_budget_mb={:?} draft={:?}",
        profile.system_ram_bytes / (1024 * 1024),
        args.engram_mode,
        args.vram_budget_mb,
        args.draft,
    );

    let state = Arc::new(AppState {
        model_id: model_id(&args.model),
        backend,
        tiers,
    });

    let mut tasks = JoinSet::new();
    if let Some(endpoint) = plan.socket {
        tasks.spawn(transport::serve_local(endpoint, state.clone()));
    }
    if let Some(addr) = plan.http {
        tasks.spawn(transport::serve_tcp(addr, state.clone()));
    }
    while let Some(joined) = tasks.join_next().await {
        joined.context("transport task panicked")??;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(extra: &[&str]) -> ServeArgs {
        let mut argv = vec!["magnuzu", "serve", "--model", "/tmp/m"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv).expect("valid args").command {
            Command::Serve(a) => a,
        }
    }

    #[test]
    fn socket_is_the_default_transport_and_http_is_opt_in() {
        let plan = transport_plan(&args(&[])).unwrap();
        assert!(plan.socket.is_some());
        assert_eq!(plan.http, None);
    }

    #[test]
    fn http_flag_without_value_uses_loopback_default() {
        let plan = transport_plan(&args(&["--http", "--no-socket"])).unwrap();
        assert_eq!(plan.http, Some(DEFAULT_HTTP_ADDR.parse().unwrap()));
        assert_eq!(plan.socket, None);
    }

    #[test]
    fn disabling_every_transport_is_an_error() {
        assert!(transport_plan(&args(&["--no-socket"])).is_err());
        assert!(transport_plan(&args(&["--no-socket", "--no-http"])).is_err());
    }

    #[test]
    fn socket_only_suppresses_http() {
        let plan = transport_plan(&args(&["--socket-only"])).unwrap();
        assert!(plan.socket.is_some());
        assert_eq!(plan.http, None);
    }
}
