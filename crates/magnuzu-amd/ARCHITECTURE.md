# magnuzu-amd: Architecture

## Role

`magnuzu-amd` is the AMD execution backend. `select_backend` chooses it for the ROCm targets in `SUPPORTED_GFX`: RDNA2 (`gfx1030`), RDNA3 (`gfx1100`), CDNA2 (`gfx90a`), and CDNA3 (`gfx942`). AMD parts have discrete memory here, so `TierPolicy::DiscreteThreeTier` applies, the same as for NVIDIA.

The crate is gated twice. The `rocm` feature on `magnuzu-core` controls whether `select_backend` can return `AmdRocm`. The `rocm` feature on this crate forwards to it. The server's `amd` feature links the crate. Without the feature, AMD GPUs fall back to Vulkan (with `vulkan`) or the CPU reference backend.

## Components

```
   HardwareProfile::probe() ──► rocminfo (gfx target) + rocm-smi (VRAM)
                                        │
                                        ▼
   select_backend ──► rocm feature + SUPPORTED_GFX ──► AmdRocm
                                        │
                                        ▼
   AmdRocmBackend::new(GfxArch) ──► code_object_file_name()
                                        │
                                        ▼
   ExecutionBackend (every method: Unimplemented)
```

### Target validation (`lib.rs`)

`GfxArch` lives in `magnuzu-core`. `GfxArch::parse` accepts names such as `gfx1030` and `gfx90a`. The major part is one digit for `gfx9xx` and two digits otherwise. `GfxArch::name` is the inverse, and a unit test checks that they round-trip for every supported target.

`AmdRocmBackend::new` accepts only targets in `SUPPORTED_GFX`. Any other target returns `InvalidInput`. Code objects are named `<kernel>_<gfx>.hsaco` by `code_object_file_name`.

## Kernel strategy (not started)

No kernels exist yet. The kernel language is HIP C++ (`.hip`). Each file is compiled with `hipcc --genco --offload-arch=<gfx>` for every `SUPPORTED_GFX` target, and the output is named by `code_object_file_name`. The planned kernels mirror the CUDA set: a FITQ trellis GEMV, the GDN recurrence, and FP16 tree verification. They use MFMA on CDNA2/3 and WMMA on RDNA3 in place of Ampere `mma.sync`. RDNA2 (`gfx1030`) has no WMMA, so it gets a scalar or packed-FMA path. Vulkan is the fallback for AMD GPUs outside the supported list.

Rejected: Vulkan/SPIR-V as primary (lower peak on the matrix units), OpenCL (no ROCm-first tuning path), and Triton (Python).

## Constraints

- No ROCm runtime is linked. The backend cannot launch anything.
- Probing uses `rocminfo` and `rocm-smi` as subprocesses. Their output format is parsed, so an output change would break detection. The parsers are unit-tested with sample text.
- Unified memory (APU) targets are not routed here yet. The probe reports `unified_memory: false` for AMD.
