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
    AmdRocm,
    VulkanMagnitude,
    CpuReference,
}

/// AMD GPU architecture from a ROCm `gfx` target name, e.g. `gfx1100` or `gfx90a`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GfxArch {
    pub major: u32,
    pub minor: u32,
    pub stepping: u32,
}

/// AMD architectures that have a dedicated ROCm backend: RDNA2, RDNA3, CDNA2, and CDNA3.
pub const SUPPORTED_GFX: [GfxArch; 4] = [
    GfxArch {
        major: 10,
        minor: 3,
        stepping: 0,
    },
    GfxArch {
        major: 11,
        minor: 0,
        stepping: 0,
    },
    GfxArch {
        major: 9,
        minor: 0,
        stepping: 10,
    },
    GfxArch {
        major: 9,
        minor: 4,
        stepping: 2,
    },
];

impl GfxArch {
    /// Parses names such as `gfx1030`, `gfx1100`, `gfx90a`, and `gfx942`.
    /// The major part is one digit for `gfx9xx` and two digits otherwise.
    pub fn parse(name: &str) -> Option<Self> {
        let digits = name.strip_prefix("gfx")?;
        if !digits.is_ascii() || !(3..=4).contains(&digits.len()) {
            return None;
        }
        let split = digits.len() - 2;
        let major: u32 = digits[..split].parse().ok()?;
        let mut tail = digits[split..].chars();
        let minor = tail.next()?.to_digit(16)?;
        let stepping = tail.next()?.to_digit(16)?;
        Some(Self {
            major,
            minor,
            stepping,
        })
    }

    /// The ROCm target name, the inverse of [`GfxArch::parse`].
    pub fn name(&self) -> String {
        format!("gfx{}{}{:x}", self.major, self.minor, self.stepping)
    }

    pub fn is_supported(&self) -> bool {
        SUPPORTED_GFX.contains(self)
    }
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
    /// ROCm target for AMD GPUs, e.g. `gfx1100`. `None` for other vendors or when unparsable.
    pub gfx_arch: Option<GfxArch>,
}

/// Selects the execution backend and tier policy for a probed profile.
///
/// Only the sm_86, sm_89, and sm_120 CUDA targets and the supported ROCm
/// targets (see [`SUPPORTED_GFX`]) have dedicated backends. The ROCm backend
/// is selected only when the `rocm` feature is on. Other GPUs fall back to
/// Vulkan (when the `vulkan` feature is on) or the CPU reference backend.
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
        (GpuVendor::Amd, _) if rocm_supports(profile.gfx_arch) => BackendKind::AmdRocm,
        (GpuVendor::Nvidia | GpuVendor::Amd | GpuVendor::Intel, _) => vulkan_or_cpu(),
        _ => BackendKind::CpuReference,
    };
    (backend, tiers)
}

fn rocm_supports(arch: Option<GfxArch>) -> bool {
    cfg!(feature = "rocm") && arch.is_some_and(|a| a.is_supported())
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
                gfx_arch: None,
            };
        }
        if let Some((cc, gpu_bytes)) = query_nvidia_smi() {
            return Self {
                vendor: GpuVendor::Nvidia,
                compute_capability: Some(cc),
                unified_memory: false,
                gpu_memory_bytes: Some(gpu_bytes),
                system_ram_bytes,
                gfx_arch: None,
            };
        }
        if let Some(name) = query_rocm_gfx() {
            return Self {
                vendor: GpuVendor::Amd,
                compute_capability: None,
                unified_memory: false,
                gpu_memory_bytes: query_rocm_vram(),
                system_ram_bytes,
                gfx_arch: GfxArch::parse(&name),
            };
        }
        Self {
            vendor: GpuVendor::None,
            compute_capability: None,
            unified_memory: false,
            gpu_memory_bytes: None,
            system_ram_bytes,
            gfx_arch: None,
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

/// Returns the first GPU `gfx` target reported by `rocminfo`, skipping the `gfx000` CPU agent.
fn query_rocm_gfx() -> Option<String> {
    let out = Command::new("rocminfo").output().ok()?;
    if !out.status.success() {
        return None;
    }
    parse_rocminfo_gfx(&String::from_utf8(out.stdout).ok()?).map(str::to_owned)
}

/// Parses the first `Name: gfxNNNN` line of `rocminfo` output that is a GPU agent.
pub fn parse_rocminfo_gfx(text: &str) -> Option<&str> {
    text.lines().find_map(|line| {
        let name = line.trim().strip_prefix("Name:")?.trim();
        (name.starts_with("gfx") && name != "gfx000").then_some(name)
    })
}

fn query_rocm_vram() -> Option<u64> {
    let out = Command::new("rocm-smi")
        .args(["--showmeminfo", "vram"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_rocm_smi_vram(&String::from_utf8(out.stdout).ok()?)
}

/// Parses the first `VRAM Total Memory (B): <bytes>` line of `rocm-smi --showmeminfo vram`.
pub fn parse_rocm_smi_vram(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.contains("VRAM Total Memory (B)"))?;
    line.rsplit(':').next()?.trim().parse().ok()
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
            gfx_arch: None,
        }
    }

    fn amd_profile(gfx: &str) -> HardwareProfile {
        HardwareProfile {
            gfx_arch: GfxArch::parse(gfx),
            ..profile(GpuVendor::Amd, None, false)
        }
    }

    #[test]
    fn parses_gfx_names_and_round_trips() {
        assert_eq!(
            GfxArch::parse("gfx1100"),
            Some(GfxArch {
                major: 11,
                minor: 0,
                stepping: 0
            })
        );
        assert_eq!(
            GfxArch::parse("gfx90a"),
            Some(GfxArch {
                major: 9,
                minor: 0,
                stepping: 10
            })
        );
        assert_eq!(
            GfxArch::parse("gfx942"),
            Some(GfxArch {
                major: 9,
                minor: 4,
                stepping: 2
            })
        );
        assert_eq!(GfxArch::parse("cuda"), None);
        assert_eq!(GfxArch::parse("gfx"), None);
        for arch in SUPPORTED_GFX {
            assert_eq!(GfxArch::parse(&arch.name()), Some(arch));
        }
    }

    #[test]
    fn amd_selects_rocm_only_for_supported_arch_with_feature() {
        let expected = if cfg!(feature = "rocm") {
            BackendKind::AmdRocm
        } else if cfg!(feature = "vulkan") {
            BackendKind::VulkanMagnitude
        } else {
            BackendKind::CpuReference
        };
        for gfx in ["gfx1030", "gfx1100", "gfx90a", "gfx942"] {
            assert_eq!(select_backend(&amd_profile(gfx)).0, expected, "gfx={gfx}");
        }
        // RDNA1 (gfx1010) has no dedicated backend and falls back to Vulkan / CPU.
        assert_ne!(
            select_backend(&amd_profile("gfx1010")).0,
            BackendKind::AmdRocm
        );
    }

    #[test]
    fn parses_rocminfo_and_rocm_smi_output() {
        let rocminfo = "Agent 1\n  Name:                    gfx000\nAgent 2\n  Name:                    gfx1100\n";
        assert_eq!(parse_rocminfo_gfx(rocminfo), Some("gfx1100"));
        assert_eq!(parse_rocminfo_gfx("no agents"), None);
        let smi = "GPU[0]\t\t: VRAM Total Memory (B): 25753026560\nGPU[0]\t\t: VRAM Total Used Memory (B): 1024\n";
        assert_eq!(parse_rocm_smi_vram(smi), Some(25_753_026_560));
        assert_eq!(parse_rocm_smi_vram("GPU[0]: nothing"), None);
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
