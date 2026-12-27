use nvml_wrapper::{Nvml, error::NvmlError};

use super::{GpuInfo, GpuProbe};

pub fn probe() -> GpuProbe {
    let mut probe = GpuProbe::default();
    let nvml = match load() {
        Ok(nvml) => nvml,
        Err(NvmlError::LibloadingError(_)) => {
            probe.notes.push(
                "No NVIDIA driver found, planning for CPU only (AMD and Intel GPUs are not supported)"
                    .into(),
            );
            return probe;
        }
        Err(error) => {
            probe
                .notes
                .push(format!("The NVIDIA driver did not start: {error}"));
            return probe;
        }
    };

    let count = match nvml.device_count() {
        Ok(count) => count,
        Err(error) => {
            probe
                .notes
                .push(format!("Could not count NVIDIA GPUs: {error}"));
            return probe;
        }
    };
    for index in 0..count {
        match read(&nvml, index) {
            Ok(gpu) => probe.gpus.push(gpu),
            Err(error) => probe
                .notes
                .push(format!("Could not read NVIDIA GPU {index}: {error}")),
        }
    }
    if count == 0 {
        probe.notes.push("The NVIDIA driver reports no GPU".into());
    }
    probe
}

fn read(nvml: &Nvml, index: u32) -> Result<GpuInfo, NvmlError> {
    let device = nvml.device_by_index(index)?;
    let memory = device.memory_info()?;
    Ok(GpuInfo {
        index,
        name: device.name().unwrap_or_else(|_| "NVIDIA GPU".into()),
        vram_total_bytes: memory.total,
        vram_used_bytes: memory.used,
        vram_free_bytes: memory.free,
    })
}

// Absolute path, so a DLL dropped next to the binary is not loaded.
#[cfg(windows)]
fn load() -> Result<Nvml, NvmlError> {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let path = std::path::Path::new(&root).join(r"System32\nvml.dll");
    Nvml::builder().lib_path(path.as_os_str()).init()
}

#[cfg(not(windows))]
fn load() -> Result<Nvml, NvmlError> {
    Nvml::init()
}
