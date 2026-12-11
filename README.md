# Magnuzu

**A pure-Rust, hardware-gated hybrid inference engine built for maximum token throughput across consumer Macs and PCs.**

Magnuzu combines tiered out-of-core memory streaming with chip-tuned GPU kernels and tree-speculative decoding, so large sparse MoE and hybrid models like **Qwen4-35B-A3B** (57B total parameters) and **Inkling 2 Mini** can run at high speed on everything from a **16 GB MacBook** or **8 GB RTX GPU** up to a **24 GB RTX 3090** or **Blackwell workstation**.

> **Status:** Early scaffold. The workspace, configuration, IPC server, and core algorithms are in place. Backend kernels and model loading are not implemented yet; see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Why Magnuzu?

Most local inference engines force a trade-off:

* **In-memory speed engines** (`uzu`, `nanoattention`, `TensorFold`) are fast, but run out of memory when n-gram tables or routed experts exceed VRAM or unified memory, or they lock you to one GPU generation.
* **Disk-streaming engines** (`llama.cpp`, stock `Magnitude`) run large models on low-VRAM machines, but pay for double-buffered RAM copies, generic shaders, or single-token stalls.

**Magnuzu aims to bridge both in a single, zero-dependency Rust binary:**

1. **Automatic hardware gating.** Probes the GPU (Apple Silicon Metal, NVIDIA Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120`, AMD ROCm `gfx1030` / `gfx1100` / `gfx90a` / `gfx942`, or Vulkan), VRAM or unified memory, and system RAM at startup, then picks the memory tiers and backend.
2. **Zero-waste memory tiering.**
   * **16 GB MacBook (unified memory):** Collapses the RAM tier to zero. Cold experts stream from NVMe (`F_NOCACHE`) into `MTLResourceStorageModeShared` arena slots, and Engram n-gram rows are gathered on the CPU.
   * **8–12 GB discrete GPUs:** Uses CUDA Virtual Memory Management (`cuMemMap`) as an expert arena backed by page-locked host RAM (`cudaHostAlloc`) and async PCIe DMA.
   * **24 GB+ GPUs (e.g., RTX 3090) and 32 GB+ Macs:** Keeps all MoE experts resident and maps only static n-gram tables in host memory.
3. **Speculative I/O amortization.** A pure-Rust host suffix matcher paired with DFlash2 / MTP tree verification aims to validate several tokens per forward pass, reducing expert fetches.
4. **Port-free local IPC with an OpenAI API.** Serves the OpenAI-compatible JSON/SSE API over Unix Domain Sockets or Windows Named Pipes by default (no open ports, no firewall prompts), with an optional TCP HTTP listener.

---

## Supported Models & Quantizations

* **Qwen4-35B-A3B**: FITQ trellis packs (3.00–6.00 bpw), GGUF, and Safetensors, with Layer-2 Engram/PLE offloading and `fp8_scaled` Gated DeltaNet states. *Loading is not implemented yet.*
* **Thinking Machines Inkling 2 Mini**. *Loading is not implemented yet.*
* **DFlash2 / native MTP speculative drafters**. *Not implemented yet.*

---

## Quick Start

### Build from source

Requires Rust 1.85+. Building with `--features cuda` also needs the NVIDIA CUDA Toolkit (`nvcc`) to compile the `sm_86` / `sm_89` / `sm_120` PTX. Building with `--features amd` selects the ROCm backend on supported AMD GPUs; it does not need ROCm at build time, because the backend is a stub for now.

```bash
# macOS (Apple Silicon Metal; requires Xcode command-line tools for xcrun metal)
cargo build --release --features metal

# Linux / Windows (NVIDIA CUDA)
cargo build --release --features cuda

# Linux (AMD ROCm: RDNA2/3 and CDNA2/3; detected through rocminfo and rocm-smi at runtime)
cargo build --release --features amd

# Cross-platform Vulkan fallback
cargo build --release --features vulkan
```

### Run via local socket (no open TCP ports, default)

```bash
# macOS / Linux (Unix Domain Socket)
./target/release/magnuzu serve \
  --model /path/to/Qwen4-35B-A3B-FITQ-3.00bpw \
  --draft /path/to/Qwen4-35B-A3B-DFlash2 \
  --socket /tmp/magnuzu.sock

# Windows (Named Pipe)
magnuzu.exe serve ^
  --model C:\models\Qwen4-35B-A3B-FITQ-3.00bpw ^
  --socket \\.\pipe\magnuzu
```

### Run with the OpenAI HTTP endpoint

```bash
./target/release/magnuzu serve \
  --model /path/to/Qwen4-35B-A3B-FITQ-3.00bpw \
  --http 127.0.0.1:8080 \
  --no-socket
```

### Query over a Unix Domain Socket

```bash
curl --unix-socket /tmp/magnuzu.sock http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a scene header and dialogue block."}],
    "stream": true
  }'
```

Today this returns `501 Not Implemented` after validating the body, because generation is not wired yet. `GET /health` and `GET /v1/models` respond normally.

---

## CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--model <PATH>` | Required | Path to a model directory or `.fitq` / `.gguf` shard set. |
| `--draft <PATH>` | Optional | Path to DFlash2 / MTP speculative draft weights. |
| `--socket <PATH>` | `$XDG_RUNTIME_DIR/magnuzu.sock` or `/tmp/magnuzu.sock` (`\\.\pipe\magnuzu` on Windows) | Unix Domain Socket or Named Pipe path. |
| `--no-socket` | false | Disable the local socket listener. |
| `--http [ADDR]` | Off (`127.0.0.1:8080` when given without a value) | Enable the TCP HTTP/SSE listener. |
| `--no-http` | false | Disable the TCP HTTP listener. |
| `--socket-only` | false | Serve only the local socket. Conflicts with `--http` and `--no-socket`. |
| `--vram-budget-mb <MB>` | auto | Override the probed VRAM / wired Metal budget. |
| `--engram-mode <MODE>` | `auto` | `auto`, `mmap`, `pinned-ram`, or `resident`. |

At least one transport must be enabled.

---

## Architecture Overview

Magnuzu is a lean 7-crate Rust workspace. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

* **[magnuzu-core](crates/magnuzu-core/ARCHITECTURE.md):** Hardware probe, `ExecutionBackend` trait, host suffix matcher and draft-tree builder, Engram gatherer, and context cache.
* **[magnuzu-residency](crates/magnuzu-residency/ARCHITECTURE.md):** Expert slot arena, marginal-value tier planner (with unified-memory collapse), and checked execution contracts.
* **[magnuzu-io](crates/magnuzu-io/ARCHITECTURE.md):** Positional reads, mmap-backed Engram tables, and GGUF / Safetensors header parsers.
* **[magnuzu-metal](crates/magnuzu-metal/ARCHITECTURE.md)**, **[magnuzu-cuda](crates/magnuzu-cuda/ARCHITECTURE.md)**, and **[magnuzu-amd](crates/magnuzu-amd/ARCHITECTURE.md):** Hardware-gated backends. Metal shaders and CUDA kernels are compiled by their `build.rs` scripts when their features are on. The AMD backend is a stub: target validation only, no kernels yet.
* **[magnuzu-server](crates/magnuzu-server/ARCHITECTURE.md):** Dual-transport OpenAI-compatible server (Unix Domain Socket or Named Pipe, plus optional TCP HTTP).

Each crate also has a `README.md` covering its usage, modules, and behavior.

Run `cargo test --workspace` to exercise the current implementation.

---

## License

Dual-licensed under Apache-2.0 OR MIT. Designs are drawn from `magnitude`, `uzu`, `TensorFold`, and `nanoattention`. See their repositories for their respective licenses.