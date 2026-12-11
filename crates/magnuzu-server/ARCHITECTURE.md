# magnuzu-server: Architecture

## Role

`magnuzu-server` is the only binary in the workspace. It parses the CLI, probes the hardware, selects the backend, and starts one or more transports. It does not run inference yet. Every transport calls the same `serve_connection` and router.

## Components

```
main.rs ── parse CLI ── transport_plan() ──► TransportPlan { socket, http }
   │
   ├─ HardwareProfile::probe() → select_backend() → AppState
   │
   └─ JoinSet
        ├─ transport::serve_local   (Unix socket | Named Pipe)
        └─ transport::serve_tcp     (TcpListener)
              │
              ▼ per connection
        serve_connection(io, Arc<AppState>)   hyper http1
              │
              ▼
        route() ──► /health, /v1/models, /v1/{chat/,}completions
```

### Startup (`main.rs`)

- `transport_plan` turns the flags into a `TransportPlan`. Clap enforces the pairwise conflicts. `transport_plan` enforces the rest: it fails if no transport is enabled, and it ignores `--http` when `--socket-only` or `--no-http` is set.
- Hardware is probed once at startup. The backend and tier policy go into `AppState`, which is shared through an `Arc`.
- `JoinSet` holds the transport tasks. If any task returns an error, startup returns that error and the process exits.

### Transports (`transport.rs`)

| Transport | Implementation | Notes |
|---|---|---|
| Unix socket | `tokio::net::UnixListener` | Removes a stale socket file. Refuses to delete any other file type. |
| Named Pipe | `tokio::net::windows::named_pipe::ServerOptions` | `first_pipe_instance(true)`. Creates the next instance before serving the current one, so clients never see a gap. |
| TCP | `tokio::net::TcpListener` | Default bind is `127.0.0.1`. |

Every transport accepts any `AsyncRead + AsyncWrite + Unpin + Send` stream. `serve_connection` is generic over the stream, so the router and tests do not depend on the transport.

### Router

`route` dispatches on method and path. Bodies are read through `http_body_util::Limited` with `MAX_BODY_BYTES = 8 MiB`, so a client cannot exhaust memory. Chat and text completion bodies are parsed into the request types in `openai_schema.rs` to validate them. Generation is not wired yet, so a valid body returns `501`.

### Schema (`openai_schema.rs`)

Serde types for requests, model listings, error bodies, and SSE chunks. The chunk types are in place for the streaming follow-up. They are unused for now, so the module allows dead code.

## Feature wiring

`metal`, `cuda`, `amd`, and `vulkan` features forward to the backend crates. The server references `magnuzu_metal`, `magnuzu_cuda`, and `magnuzu_amd` through `use ... as _` when those features are on, which links them without using their symbols. `amd` enables `magnuzu-amd/rocm`, which lets `select_backend` return `AmdRocm`. `vulkan` only changes what `select_backend` can return.

## Testing

- Transport logic is tested with `tokio::io::duplex`. Requests go through the same `serve_connection` a socket would use, so no real socket or port is needed.
- CLI tests cover the transport defaults, the `--http` default address, the rule that at least one transport must be enabled, and `--socket-only`.

## Open items

- Generation: `ExecutionBackend` calls and SSE streaming.
- Shutdown handling: the socket file is not removed on exit.
- Using `--draft`, `--vram-budget-mb`, and `--engram-mode` in backend setup.
