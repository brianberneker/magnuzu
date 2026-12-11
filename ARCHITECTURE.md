# Magnuzu Architectural Design Specification

## 1. Executive Summary & Core Philosophy

Magnuzu is a 100% pure-Rust, intersectional hybrid local inference engine designed to run large sparse Mixture-of-Experts (MoE) and hybrid linear-attention models, such as Qwen4-35B-A3B (57B total parameters including its 20.5B Layer-2 Engram/PLE n-gram lookup table) and Thinking Machines Inkling 2 Mini, across heterogeneous consumer hardware at maximum token throughput.

Rather than forcing a single memory model or hardware target, Magnuzu probes the host hardware at startup (`HardwareProfile`) and scales between:

* **Constrained unified memory** (e.g., 16 GB Apple Silicon MacBooks): collapses RAM and VRAM into a single zero-copy arena backed by direct NVMe streaming.
* **Constrained discrete GPUs** (e.g., 8–12 GB NVIDIA RTX 30/40/50-series cards paired with 16–32+ GB system RAM and NVMe).
* **High-VRAM workstations** (e.g., 24 GB RTX 3090 sm_86, RTX 4090 sm_89, RTX 5090 / PRO 6000 sm_120, or 32 GB+ Macs): hold 100% of MoE experts resident in VRAM while mapping only static n-gram tables in host RAM.

## 2. Source Repository Lineage & Intersectional Synthesis

Magnuzu is a pure-Rust workspace with zero Zig, Python, or C++ runtime glue. It synthesizes the strongest architectural primitives from three upstream open-source repositories, discarding their platform locks, build-system overhead, and out-of-core blind spots.

| Upstream Source Repository | What We Harvest (Best-of-Breed) | What We Discard | How It Integrates into Magnuzu |
|---|---|---|---|
| **1. magnitudedev/magnitude** (Apache-2.0, Rust) | • Three-tier marginal-value residency planner (VRAM -> RAM -> NVMe)<br>• Uncached direct storage I/O (F_NOCACHE on macOS, io_uring/O_DIRECT on Linux, OVERLAPPED on Windows)<br>• Router-guided lookahead prefetching<br>• Quantized K8V4 KV cache and seismic SPIR-V fallback | • Desktop Electron/React UI and Bun/Node monorepo wrappers<br>• Intermediate host-RAM staging pool on unified-memory Apple Silicon | Forms `magnuzu-residency` and `magnuzu-io`. On discrete GPUs, drives three-tier paging. On Apple Silicon (`unified_memory == true`), collapses the RAM tier to zero so NVMe reads land directly in shared Metal buffers. |
| **2. trymirai/uzu** (MIT, Rust / MSL) | • Chip-tuned Apple Silicon Metal kernels (Gated DeltaNet recurrence, QSA sparse attention, quantized dequant-GEMV)<br>• Zero-copy `MTLResourceStorageModeShared` buffer architecture<br>• Fused tree-speculative verification concept (DFlash / MTP) | • Flat upfront allocation of all model weights (which triggers OOM at 24.6 GB on 16 GB Macs)<br>• High-level Session/Generator wrapper bloat | Forms the foundation of `magnuzu-metal`, modified to accept dynamic slot-indirection tables (`expert_id -> arena_slot_offset`) rather than contiguous static weight buffers. |
| **3. aktor-lab/Qwen4-TensorFold-FITQ** (Apache-2.0 / CC-BY-4.0, Zig / CUDA), augmented by R&D tactics from justrach/nanoattention | • FITQ trellis quantization (3.00–6.00 bpw + r4096 Hadamard): cuts PCIe/NVMe expert slab transfer bytes by 25–40% at KL = 0.0 parity<br>• Host suffix matcher (`drafts.zig`): zero-GPU-overhead CPU n-gram/suffix-tree drafter (WAYS=16, MIN_MATCH=6..128)<br>• Mapped PLE/Engram table and `fp8_scaled` GDN states (1.56× linear state compression)<br>• (R&D donor nanoattention) MIT Metal 3 DFlash2 verify shaders, flat command-buffer dispatch, and checked index invariants | • Zig 0.17 build system and C-ABI bridges<br>• Hardcoded Blackwell (sm_120/sm_121) offload gate that blocks RTX 3090 (sm_86) and Ada (sm_89) cards | • `drafts.zig` and the long-ngram heuristics become `magnuzu-core`'s cross-platform Rust speculative controller.<br>• FITQ trellis math is ported to multi-arch CUDA PTX (sm_86, sm_89, sm_120) in `magnuzu-cuda` and to Metal in `magnuzu-metal`.<br>• nanoattention index proofs become Rust `debug_assert!` / proptest contracts in `magnuzu-residency`. |

## 3. Workspace Crate Architecture

Magnuzu is organized into seven Rust crates with strict dependency boundaries. (Earlier planning described five; the workspace contains seven, with `magnuzu-server` as the binary.) Each crate has its own `README.md` and `ARCHITECTURE.md`:

| Crate | Docs |
|---|---|
| `magnuzu-core` | [README](crates/magnuzu-core/README.md) · [ARCHITECTURE](crates/magnuzu-core/ARCHITECTURE.md) |
| `magnuzu-residency` | [README](crates/magnuzu-residency/README.md) · [ARCHITECTURE](crates/magnuzu-residency/ARCHITECTURE.md) |
| `magnuzu-io` | [README](crates/magnuzu-io/README.md) · [ARCHITECTURE](crates/magnuzu-io/ARCHITECTURE.md) |
| `magnuzu-metal` | [README](crates/magnuzu-metal/README.md) · [ARCHITECTURE](crates/magnuzu-metal/ARCHITECTURE.md) |
| `magnuzu-cuda` | [README](crates/magnuzu-cuda/README.md) · [ARCHITECTURE](crates/magnuzu-cuda/ARCHITECTURE.md) |
| `magnuzu-amd` | [README](crates/magnuzu-amd/README.md) · [ARCHITECTURE](crates/magnuzu-amd/ARCHITECTURE.md) |
| `magnuzu-server` | [README](crates/magnuzu-server/README.md) · [ARCHITECTURE](crates/magnuzu-server/ARCHITECTURE.md) |

```
magnuzu/
├── Cargo.toml                  # Workspace manifest (pure Rust, zero Zig/Python)
├── crates/
│   ├── magnuzu-core/           # Zero-GPU domain logic: HardwareProfile gate, ExecutionBackend trait,
│   │                           #   host suffix + DFlash tree speculative controller, Engram CPU gatherer,
│   │                           #   and double-buffered context KV state router.
│   ├── magnuzu-residency/      # Marginal-value LRU slab allocator, 3-tier -> 2-tier unified memory
│   │                           #   collapser, and checked execution contracts (bounds/alignment invariants).
│   ├── magnuzu-io/             # Direct-storage reader (io_uring, F_NOCACHE, Win32 OVERLAPPED; uncached paths pending),
│   │                           #   memmap2 (MADV_RANDOM) Engram table, and GGUF/Safetensors header parsers.
│   ├── magnuzu-metal/          # Apple Silicon backend: Metal shader build, UzuMetalBackend,
│   │                           #   and the flat MTLCommandBuffer ring (planned).
│   ├── magnuzu-cuda/           # NVIDIA backend: build.rs multi-arch PTX (sm_86, sm_89, sm_120),
│   │                           #   CUDA VMM plan (cuMemCreate/cuMemMap pending).
│   ├── magnuzu-amd/            # AMD backend (stub, `rocm` feature): ROCm target validation for RDNA2/3 and
│   │                           #   CDNA2/3 (gfx1030, gfx1100, gfx90a, gfx942); no kernels or runtime yet.
│   └── magnuzu-server/         # Dual-transport IPC server: OpenAI-compatible JSON/SSE over local sockets
│                               #   (Unix Domain Socket / Windows Named Pipe) and optional TCP HTTP (--http).
```

## 4. Hardware-Gated Dynamic Scaling (HardwareProfile)

At startup, `magnuzu-core::hardware::HardwareProfile::probe()` inspects the GPU vendor, compute capability (sm_XX), unified vs. discrete memory topology, usable VRAM / wired Metal budget, and system RAM. `select_backend()` then binds the backend and tier policy. PCIe and NVMe bandwidth probing is planned but not yet implemented.

| Hardware Tier / Target | Selected Backend | Tier 0: Pinned Resident | Tier 1: Dynamic Expert Arena | Tier 2: Warm RAM & Cold NVMe |
|---|---|---|---|---|
| **Apple Silicon (16–24 GB)** (e.g., M1–M5 MacBook) | `UzuMetal` (flat Metal ring + NEON) | ~2.2–3.4 GB: dense trunk, routers, shared experts, `fp8_scaled` GDN states, K8V4 KV cache, 2B MTP head | ~4.5–6.0 GB: `MTLResourceStorageModeShared` LRU slot ring buffer | 2-tier collapse (0 GB RAM staging): 11.5 GB Engram table via mmap (`MADV_RANDOM`, 16-row NEON gather); cold experts stream via `F_NOCACHE` directly into Tier 1 slots. |
| **Apple Silicon (32 GB+)** (e.g., M3/M4/M5 Pro/Max) | `UzuMetal` | ~3.5 GB | 100% of MoE experts resident (~14–18 GB) | Engram-only mmap (or full resident if ≥48 GB). Zero expert disk I/O during decode. |
| **NVIDIA 8–12 GB discrete** (RTX 3060/3070/4060/4070) | `CudaAmpere` (sm_86) or `CudaAda` (sm_89) | ~3.4–3.8 GB VRAM | ~3.8–7.2 GB VRAM: CUDA VMM (`cuMemMap`) 2 MB page ring buffer | 3-tier: 11.5 GB Engram plus warm experts pinned in host RAM (`cudaHostAlloc`), streamed via async DMA; spills to io_uring/OVERLAPPED NVMe if RAM ≤ 16 GB. |
| **NVIDIA 24 GB+ workstation** (RTX 3090 sm_86, 4090 sm_89, 5090 / PRO 6000 sm_120) | `CudaAmpere` / `CudaAda` / `CudaBlackwell` | ~3.8–4.5 GB VRAM | 100% of MoE experts resident in VRAM (~12–18 GB at 3.0–4.0 bpw FITQ) | Engram-only host RAM (`cudaHostAlloc`): 16 rows (~32 KB) gathered per token over PCIe (~1 µs); zero expert swapping. |
| **AMD RDNA2/3 or CDNA2/3** (gfx1030, gfx1100, gfx90a, gfx942) | `AmdRocm` (with the `rocm` feature; stub, dispatch returns `Unimplemented`); otherwise `VulkanMagnitude` (with `vulkan`), else `CpuReference` | Discrete: `DiscreteThreeTier` | Planned: VRAM expert arena | 3-tier VRAM -> RAM -> NVMe marginal-value planner. |
| **Intel / other AMD / fallback** | `VulkanMagnitude` (with the `vulkan` feature), otherwise `CpuReference` | Magnitude seismic SPIR-V kernels | Sparse Vulkan buffer arena | 3-tier VRAM -> RAM -> NVMe marginal-value planner. |

### Multi-Arch NVIDIA Kernel Strategy (magnuzu-cuda)

So that legacy Ampere cards (RTX 3090, sm_86) and Ada cards (sm_89) can run aktor-lab's 3.00–4.00 bpw FITQ weights without Blackwell hardware:

* `fitq_trellis_gemv.cu`: replaces Blackwell tcgen05 with Ampere/Ada `mma.sync.aligned.m16n8k16` (FP16) tensor-core instructions. The r4096 Fast Walsh-Hadamard Transform runs in warp shuffles (`__shfl_xor_sync`) and shared memory.
* `gdn_recurrence.cu`: replaces Blackwell TMA bulk loads with `cp.async.ca.shared.global`, and reads and writes `fp8_scaled` linear states (native FP8 on sm_89+, `__nv_fp8_e4m3` conversion intrinsics on sm_86).
* `dflash2_tree_verify.cu`: standard FP16 `mma.sync` tree-attention verification, portable across sm_86, sm_89, and sm_120.

### AMD ROCm target strategy (magnuzu-amd)

`select_backend` chooses `AmdRocm` only when the `rocm` feature is on and the probed `gfx` target is in `SUPPORTED_GFX`. The probe reads the target from `rocminfo` (skipping the `gfx000` CPU agent) and the VRAM total from `rocm-smi --showmeminfo vram`. `GfxArch::parse` turns the name into `{ major, minor, stepping }`, and `GfxArch::name()` rebuilds it, so code objects are named `<kernel>_<gfx>.hsaco`.

| Target | Family | Backend |
|---|---|---|
| `gfx1030` | RDNA2 | `AmdRocm` |
| `gfx1100` | RDNA3 | `AmdRocm` |
| `gfx90a` | CDNA2 | `AmdRocm` |
| `gfx942` | CDNA3 | `AmdRocm` |
| Other `gfx` targets (e.g. RDNA1 `gfx1010`) | none | Vulkan or CPU reference |

**Decision: HIP C++ (`.hip`) kernels, compiled per target with `hipcc --genco --offload-arch=<gfx>` into `.hsaco` code objects, one per `SUPPORTED_GFX` entry, and loaded at runtime through the HIP driver API via FFI.** HIP is ROCm's native compiler. It is the AMD path that reaches the matrix units the CUDA kernels rely on: MFMA on CDNA2/3 and WMMA on RDNA3. Vulkan with SPIR-V (`VulkanMagnitude`) stays the broad-compatibility fallback for AMD GPUs outside the ROCm list and for Windows, where ROCm support is more limited.

Rejected alternatives:

* **Vulkan/SPIR-V as primary:** a generic compute path with less direct control over the matrix units, so a lower peak on the supported targets.
* **OpenCL:** no ROCm-first tuning path.
* **Triton:** Python, which guardrail 1 excludes.

Guardrail 1 is amended to allow `.hip` sources. `magnuzu-amd` still has no `build.rs` and no kernel files until the kernels land.

## 5. Dual-Transport OpenAI-Compatible IPC (magnuzu-server)

To avoid TCP port collisions, firewall prompts, and localhost sniffing when embedded in desktop applications (such as Creamwriter), Magnuzu implements the OpenAI JSON/SSE contract (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) over two configurable transports:

* **Local socket RPC** (enabled by default, `--socket <path>`):
  * macOS / Linux: HTTP/1.1 (with SSE streams) over a Unix Domain Socket. Default: `$XDG_RUNTIME_DIR/magnuzu.sock`, or `/tmp/magnuzu.sock` when that variable is unset.
  * Windows: a Named Pipe. Default: `\\.\pipe\magnuzu`.
  * Disable with `--no-socket` when running purely as an HTTP server or when using `magnuzu-core` as a Rust library.
* **TCP HTTP server** (opt-in, `--http [ADDR]`, default address `127.0.0.1:8080`):
  * Disable with `--no-http`, or use `--socket-only`, so that no network ports are opened on the host.
  * Zero ports are open unless `--http` is passed. (The earlier draft described TCP as both opt-in and on by default; this specification adopts opt-in.)

Both transports route through the same `serve_connection` and router.

## 6. Speculative Decoding & Hierarchical Context Caching

* **Amortized speculative pipeline.** Every forward pass combines `magnuzu-core`'s pure-Rust host suffix and long-ngram matcher (WAYS=16, MIN_MATCH=6..128) with the model's resident 2B MTP / DFlash2 drafter. It verifies 3–4 candidate tokens in a single tree-attention pass. The goal is to divide cold NVMe/PCIe expert fetch latency by roughly 2.5–3×. `DraftTree` provides the flattened prefix-tree representation.
* **Hierarchical context / screenplay KV slab router.** Static domain contexts (screenplay bibles, character sheets, active scenes) are stored as slab-aligned KV/state buffers tagged with fixed-dimensional vectors taken from Qwen4's own hidden states, so no separate embedding model is needed. `ContextRouter` selects by cosine similarity. `DoubleBufferedContext` lets background write-back become visible with a single swap.

## 7. Status of This Scaffold

Implemented and tested: the hardware probe and backend selection, the host suffix matcher and draft-tree builder, the Engram hash and gather, the context cache and router, the expert arena and tier planner, the checked execution contracts (with proptest), the GGUF and Safetensors header parsers, the mmap table, the dual-transport server (routes, CLI validation, and HTTP over an in-memory stream), and the Metal and CUDA build scripts.

Also implemented as a stub: AMD ROCm target parsing and probing (`GfxArch`, `rocminfo` and `rocm-smi` parsers), `select_backend` gating for the `rocm` feature, and `magnuzu-amd` target validation.

Not yet implemented: model loading, the FITQ format, all kernels (Metal `.metal` and CUDA `.cu` files are compile-checked stubs; there are no AMD kernels yet), uncached direct I/O (`F_NOCACHE`, `O_DIRECT`, io_uring, `FILE_FLAG_NO_BUFFERING`), the CUDA VMM mapping, the `cudarc` runtime, SSE streaming, and generation in the `ExecutionBackend` implementations (these return `BackendError::Unimplemented`).
