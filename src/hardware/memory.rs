use sysinfo::{MemoryRefreshKind, RefreshKind, System};

use super::{GpuBackend, GpuInfo, GpuProbe, RamInfo};
use crate::{Error, Result};

// Approximation of Metal's recommendedMaxWorkingSetSize, which can be lower on small Macs.
pub const UNIFIED_GPU_PERCENT: u64 = 75;

pub fn read() -> Result<RamInfo> {
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    )
    .map_err(|_| Error::RamUnavailable)?;
    let ram = RamInfo {
        total_bytes: system.total_memory(),
        available_bytes: system.available_memory(),
    };
    if ram.total_bytes == 0 {
        return Err(Error::RamUnavailable);
    }
    Ok(ram)
}

pub fn unified_gpu(ram: RamInfo) -> GpuInfo {
    let cap = ram.total_bytes / 100 * UNIFIED_GPU_PERCENT;
    let free = cap.min(ram.available_bytes);
    GpuInfo {
        index: 0,
        name: "Apple Silicon GPU".into(),
        vram_total_bytes: cap,
        vram_used_bytes: cap - free,
        vram_free_bytes: free,
    }
}

pub(super) fn apple_gpu(ram: RamInfo, apple_silicon: bool) -> (GpuBackend, GpuProbe) {
    if apple_silicon {
        let probe = GpuProbe {
            gpus: vec![unified_gpu(ram)],
            notes: vec![format!(
                "The GPU shares system RAM and may use up to {UNIFIED_GPU_PERCENT}% of it"
            )],
        };
        (GpuBackend::Unified, probe)
    } else {
        let probe = GpuProbe {
            gpus: Vec::new(),
            notes: vec!["Intel Macs are planned as CPU only".into()],
        };
        (GpuBackend::None, probe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GIB;

    #[test]
    fn reads_ram() {
        let ram = read().unwrap();
        assert!(ram.available_bytes > 0 && ram.available_bytes <= ram.total_bytes);
    }

    #[test]
    fn unified_cap() {
        let mut ram = RamInfo {
            total_bytes: 16 * GIB,
            available_bytes: 15 * GIB,
        };
        let near = |bytes: u64, gib: u64| bytes.abs_diff(gib * GIB) < 100;
        assert!(near(unified_gpu(ram).vram_free_bytes, 12));
        ram.available_bytes = 5 * GIB;
        assert_eq!(unified_gpu(ram).vram_free_bytes, 5 * GIB);
    }

    #[test]
    fn intel_mac() {
        let ram = RamInfo {
            total_bytes: GIB,
            available_bytes: GIB,
        };
        assert_eq!(apple_gpu(ram, false).0, GpuBackend::None);
    }
}
