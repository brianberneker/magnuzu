# magnuzu-server

Dual-transport OpenAI-compatible server for Magnuzu. It serves the same routes over a local socket (Unix Domain Socket or Windows Named Pipe) and optionally over TCP HTTP.

## Usage

```bash
# Local socket only (default); no TCP port opened
magnuzu serve --model /path/to/model

# TCP HTTP only
magnuzu serve --model /path/to/model --http 127.0.0.1:8080 --no-socket

# Optional features
cargo build -p magnuzu-server --features metal   # or cuda, amd, vulkan
```

Query the socket:

```bash
curl --unix-socket /tmp/magnuzu.sock http://localhost/health
```

Run the tests with `cargo test -p magnuzu-server`.

## Routes

| Method | Path | Behavior |
|---|---|---|
| GET | `/health` | `200` with `status`, `backend`, and `tiers`. |
| GET | `/v1/models` | `200` with the model id from the model path's file name. |
| POST | `/v1/chat/completions` | Validates the body. Returns `400` on malformed JSON, `413` over 8 MiB, else `501`. |
| POST | `/v1/completions` | Same as chat completions. |
| any | other | `404`. |

## CLI

| Flag | Behavior |
|---|---|
| `--model <PATH>` | Required. Must exist. |
| `--socket <PATH>` | Sets the local transport path. Enabled by default. Default: `$XDG_RUNTIME_DIR/magnuzu.sock`, or `/tmp/magnuzu.sock`. On Windows, `\\.\pipe\magnuzu`. Conflicts with `--no-socket`. |
| `--no-socket` | Disables the local transport. |
| `--http [ADDR]` | Enables TCP. Default `127.0.0.1:8080`. Conflicts with `--no-http`. |
| `--no-http` | Disables TCP. |
| `--socket-only` | Local transport only. Conflicts with `--http` and `--no-socket`. |
| `--draft`, `--vram-budget-mb`, `--engram-mode` | Parsed and logged. Not used yet. |

At least one transport must be enabled. Otherwise startup fails.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design of this crate.
