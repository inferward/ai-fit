pub mod memory;
#[cfg(any(windows, target_os = "linux"))]
pub mod nvidia;
pub mod os_policy;

use serde::Serialize;

use crate::{MIB, Result};
pub use os_policy::OsKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GpuBackend {
    Cuda,
    Unified,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_free_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RamInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HardwareSnapshot {
    pub os: OsKind,
    pub backend: GpuBackend,
    pub gpus: Vec<GpuInfo>,
    pub ram: RamInfo,
    pub simulated: bool,
    pub notes: Vec<String>,
}

pub trait HardwareProvider {
    fn snapshot(&self) -> Result<HardwareSnapshot>;
}

#[derive(Debug, Default)]
pub struct GpuProbe {
    pub gpus: Vec<GpuInfo>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SystemHardware;

impl HardwareProvider for SystemHardware {
    fn snapshot(&self) -> Result<HardwareSnapshot> {
        let os = OsKind::current();
        let ram = memory::read()?;
        let (backend, probe) = if os == OsKind::MacOs {
            memory::apple_gpu(ram, cfg!(target_arch = "aarch64"))
        } else {
            let probe = discrete_gpus();
            let backend = if probe.gpus.is_empty() {
                GpuBackend::None
            } else {
                GpuBackend::Cuda
            };
            (backend, probe)
        };
        Ok(HardwareSnapshot {
            os,
            backend,
            gpus: probe.gpus,
            ram,
            simulated: false,
            notes: probe.notes,
        })
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn discrete_gpus() -> GpuProbe {
    nvidia::probe()
}

#[cfg(not(any(windows, target_os = "linux")))]
fn discrete_gpus() -> GpuProbe {
    GpuProbe::default()
}

#[derive(Debug, Clone, Copy)]
pub struct SimulatedHardware {
    pub os: OsKind,
    pub free_vram_mib: u64,
    pub available_ram_mib: u64,
}

impl SimulatedHardware {
    pub fn new(free_vram_mib: u64, available_ram_mib: u64) -> Self {
        Self {
            os: OsKind::current(),
            free_vram_mib,
            available_ram_mib,
        }
    }
}

impl HardwareProvider for SimulatedHardware {
    fn snapshot(&self) -> Result<HardwareSnapshot> {
        let ram = self.available_ram_mib.saturating_mul(MIB);
        let mut snapshot = HardwareSnapshot {
            os: self.os,
            backend: GpuBackend::None,
            gpus: Vec::new(),
            ram: RamInfo {
                total_bytes: ram,
                available_bytes: ram,
            },
            simulated: true,
            notes: Vec::new(),
        };
        snapshot.simulate_vram(self.free_vram_mib);
        Ok(snapshot)
    }
}

impl HardwareSnapshot {
    /// 0 removes the GPU.
    pub fn simulate_vram(&mut self, free_mib: u64) {
        let bytes = free_mib.saturating_mul(MIB);
        self.simulated = true;
        self.notes = vec!["Memory values are simulated".into()];
        if bytes == 0 {
            self.backend = GpuBackend::None;
            self.gpus.clear();
            return;
        }
        if self.backend == GpuBackend::None {
            self.backend = GpuBackend::Cuda;
        }
        self.gpus = vec![GpuInfo {
            index: 0,
            name: "Simulated GPU".into(),
            vram_total_bytes: bytes,
            vram_used_bytes: 0,
            vram_free_bytes: bytes,
        }];
    }

    pub fn simulate_ram(&mut self, available_mib: u64) {
        let bytes = available_mib.saturating_mul(MIB);
        self.simulated = true;
        self.ram = RamInfo {
            total_bytes: bytes,
            available_bytes: bytes,
        };
        if self.backend == GpuBackend::Unified {
            self.gpus = vec![memory::unified_gpu(self.ram)];
        }
        self.notes = vec!["Memory values are simulated".into()];
    }

    pub fn select_gpu(&self, index: Option<u32>) -> Result<Option<&GpuInfo>> {
        match index {
            None => Ok(self.gpus.iter().max_by_key(|g| g.vram_free_bytes)),
            Some(index) => match self.gpus.iter().find(|g| g.index == index) {
                Some(gpu) => Ok(Some(gpu)),
                None => Err(crate::Error::NoSuchGpu {
                    index,
                    count: self.gpus.len(),
                }),
            },
        }
    }
}
