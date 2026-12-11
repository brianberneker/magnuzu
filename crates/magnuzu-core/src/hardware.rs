//! Startup hardware probe and backend / memory-tier selection.

use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Apple,
    Nvidia,
    Amd,
    Intel,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    UzuMetal,
    CudaAmpere,
    CudaAda,
    CudaBlackwell,
    VulkanMagnitude,
    CpuReference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierPolicy {
    /// Unified memory: the VRAM and RAM tiers collapse into one zero-copy arena.
    UnifiedTwoTier,
    /// Discrete GPU: VRAM -> RAM -> NVMe marginal-value planner.
    DiscreteThreeTier,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub vendor: GpuVendor,
    /// CUDA compute capability as `(major, minor)`, e.g. `(8, 6)` for sm_86.
    pub compute_capability: Option<(u32, u32)>,
    pub unified_memory: bool,
    pub gpu_memory_bytes: Option<u64>,
    pub system_ram_bytes: u64,
}

/// Selects the execution backend and tier policy for a probed profile.
///
/// Only the sm_86, sm_89, and sm_120 CUDA targets have dedicated backends.
/// Other NVIDIA parts fall back to Vulkan (when the `vulkan` feature is on) or
/// the CPU reference backend.
pub fn select_backend(profile: &HardwareProfile) -> (BackendKind, TierPolicy) {
    let tiers = if profile.unified_memory {
        TierPolicy::UnifiedTwoTier
    } else {
        TierPolicy::DiscreteThreeTier
    };
    let backend = match (profile.vendor, profile.compute_capability) {
        (GpuVendor::Apple, _) if profile.unified_memory => BackendKind::UzuMetal,
        (GpuVendor::Nvidia, Some((8, 6))) => BackendKind::CudaAmpere,
        (GpuVendor::Nvidia, Some((8, 9))) => BackendKind::CudaAda,
        (GpuVendor::Nvidia, Some((12, 0) | (12, 1))) => BackendKind::CudaBlackwell,
        (GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel, _) => vulkan_or_cpu(),
        _ => BackendKind::CpuReference,
    };
    (backend, tiers)
}

fn vulkan_or_cpu() -> BackendKind {
    if cfg!(feature = "vulkan") {
        BackendKind::VulkanMagnitude
    } else {
        BackendKind::CpuReference
    }
}

impl HardwareProfile {
    /// Probes the host. Apple Silicon reports its unified pool as the GPU budget
    /// (an approximation of the wired Metal limit). NVIDIA is probed through
    /// `nvidia-smi` for the first GPU only.
    pub fn probe() -> Self {
        let system_ram_bytes = system_ram_bytes();
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Self {
                vendor: GpuVendor::Apple,
                compute_capability: None,
                unified_memory: true,
                gpu_memory_bytes: Some(system_ram_bytes),
                system_ram_bytes,
            };
        }
        if let Some((cc, gpu_bytes)) = query_nvidia_smi() {
            return Self {
                vendor: GpuVendor::Nvidia,
                compute_capability: Some(cc),
                unified_memory: false,
                gpu_memory_bytes: Some(gpu_bytes),
                system_ram_bytes,
            };
        }
        Self {
            vendor: GpuVendor::None,
            compute_capability: None,
            unified_memory: false,
            gpu_memory_bytes: None,
            system_ram_bytes,
        }
    }
}

/// Parses one `nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits` line.
pub fn parse_nvidia_smi(csv: &str) -> Option<((u32, u32), u64)> {
    let line = csv.lines().next()?;
    let mut parts = line.split(',').map(str::trim);
    let (major, minor) = parts.next()?.split_once('.')?;
    let mib: u64 = parts.next()?.parse().ok()?;
    Some((
        (major.parse().ok()?, minor.parse().ok()?),
        mib * 1024 * 1024,
    ))
}

fn query_nvidia_smi() -> Option<((u32, u32), u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_nvidia_smi(&String::from_utf8(out.stdout).ok()?)
}

#[cfg(target_os = "linux")]
fn system_ram_bytes() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| parse_meminfo_total(&s))
        .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn system_ram_bytes() -> u64 {
    Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn system_ram_bytes() -> u64 {
    0
}

/// Parses the `MemTotal:` line of `/proc/meminfo` (reported in kB).
pub fn parse_meminfo_total(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(vendor: GpuVendor, cc: Option<(u32, u32)>, unified: bool) -> HardwareProfile {
        HardwareProfile {
            vendor,
            compute_capability: cc,
            unified_memory: unified,
            gpu_memory_bytes: None,
            system_ram_bytes: 0,
        }
    }

    #[test]
    fn apple_unified_selects_metal_with_two_tiers() {
        let p = profile(GpuVendor::Apple, None, true);
        assert_eq!(
            select_backend(&p),
            (BackendKind::UzuMetal, TierPolicy::UnifiedTwoTier)
        );
    }

    #[test]
    fn nvidia_architectures_map_to_dedicated_backends() {
        let cases = [
            ((8, 6), BackendKind::CudaAmpere),
            ((8, 9), BackendKind::CudaAda),
            ((12, 0), BackendKind::CudaBlackwell),
            ((12, 1), BackendKind::CudaBlackwell),
        ];
        for (cc, expected) in cases {
            let p = profile(GpuVendor::Nvidia, Some(cc), false);
            assert_eq!(
                select_backend(&p),
                (expected, TierPolicy::DiscreteThreeTier),
                "cc={cc:?}"
            );
        }
    }

    #[test]
    fn no_gpu_falls_back_to_cpu_reference() {
        let p = profile(GpuVendor::None, None, false);
        assert_eq!(select_backend(&p).0, BackendKind::CpuReference);
    }

    #[test]
    fn parses_nvidia_smi_csv() {
        assert_eq!(
            parse_nvidia_smi("8.6, 24576\n"),
            Some(((8, 6), 24576 * 1024 * 1024))
        );
        assert_eq!(parse_nvidia_smi("garbage"), None);
    }

    #[test]
    fn parses_meminfo_total_in_bytes() {
        let text = "MemTotal:       16384000 kB\nMemFree:  1 kB\n";
        assert_eq!(parse_meminfo_total(text), Some(16_384_000 * 1024));
    }
}
