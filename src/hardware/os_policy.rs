use serde::Serialize;

use super::GpuBackend;
use crate::MIB;

// WDDM spills into slow shared memory instead of failing the allocation.
pub const WDDM_SAFETY_MARGIN: u64 = 450 * MIB;
pub const LINUX_VRAM_RESERVE: u64 = 256 * MIB;
pub const RAM_RESERVE: u64 = 1024 * MIB;

// 97 to 131 MiB on an RTX 2060 with llama.cpp b13731.
pub const CUDA_CONTEXT: u64 = 150 * MIB;
// Not measured.
pub const METAL_CONTEXT: u64 = 64 * MIB;
// Around 290 MiB in the same runs. The rest is for context checkpoints and other buffers.
pub const HOST_PROCESS: u64 = 512 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OsKind {
    Windows,
    Linux,
    // The Windows host still manages the GPU through WDDM.
    Wsl,
    MacOs,
    Other,
}

impl OsKind {
    pub fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "linux") {
            let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
            Self::from_kernel_release(&release)
        } else {
            Self::Other
        }
    }

    fn from_kernel_release(release: &str) -> Self {
        if release.to_ascii_lowercase().contains("microsoft") {
            Self::Wsl
        } else {
            Self::Linux
        }
    }

    pub fn uses_wddm(self) -> bool {
        matches!(self, Self::Windows | Self::Wsl)
    }

    pub fn default_vram_reserve(self, backend: GpuBackend) -> u64 {
        match backend {
            GpuBackend::None => 0,
            GpuBackend::Unified => 0,
            GpuBackend::Cuda if self.uses_wddm() => WDDM_SAFETY_MARGIN,
            GpuBackend::Cuda => LINUX_VRAM_RESERVE,
        }
    }
}

pub fn runtime_overhead(backend: GpuBackend) -> u64 {
    match backend {
        GpuBackend::Cuda => CUDA_CONTEXT,
        GpuBackend::Unified => METAL_CONTEXT,
        GpuBackend::None => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsl_uses_wddm_margin() {
        let wsl = OsKind::from_kernel_release("6.6.87.2-microsoft-standard-WSL2");
        assert_eq!(wsl, OsKind::Wsl);
        assert_eq!(
            wsl.default_vram_reserve(GpuBackend::Cuda),
            WDDM_SAFETY_MARGIN
        );
        let native = OsKind::from_kernel_release("6.17.0-8-generic");
        assert_eq!(native, OsKind::Linux);
        assert_eq!(
            native.default_vram_reserve(GpuBackend::Cuda),
            LINUX_VRAM_RESERVE
        );
    }
}
