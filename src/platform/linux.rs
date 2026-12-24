use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs;
use std::path::Path;

use crate::GIB;
use crate::hardware::{Gpu, GpuKind, Memory, Power, vendor_name};

const RTLD_NOW: c_int = 2;
const SMALLEST_UNIFIED_CARVEOUT: u64 = 4 * GIB;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub struct Library(*mut c_void);

impl Library {
    pub fn nvml() -> Option<Self> {
        let handle = unsafe { dlopen(c"libnvidia-ml.so.1".as_ptr(), RTLD_NOW) };
        (!handle.is_null()).then(|| Self(handle))
    }

    pub fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        let address = unsafe { dlsym(self.0, name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0) };
    }
}

fn read(path: impl AsRef<Path>) -> Option<String> {
    Some(fs::read_to_string(path).ok()?.trim().to_string())
}

fn read_u64(path: impl AsRef<Path>) -> Option<u64> {
    read(path)?.parse().ok()
}

fn read_hex(path: impl AsRef<Path>) -> Option<u32> {
    u32::from_str_radix(read(path)?.trim_start_matches("0x"), 16).ok()
}

fn region(device: &Path, pool: &str) -> Option<Memory> {
    let total = read_u64(device.join(format!("mem_info_{pool}_total")))?;
    let used = read_u64(device.join(format!("mem_info_{pool}_used")))?;
    Some(Memory {
        total,
        free: total.saturating_sub(used),
    })
}

fn on_root_bus(device: &Path) -> bool {
    fs::canonicalize(device)
        .ok()
        .and_then(|p| Some(p.file_name()?.to_str()?.starts_with("0000:00:")))
        .unwrap_or(false)
}

fn gpu(device: &Path) -> Option<Gpu> {
    let vendor_id = read_hex(device.join("vendor"))?;
    let device_id = read_hex(device.join("device")).unwrap_or(0);
    let vendor = vendor_name(vendor_id);
    if vendor == "unknown" {
        return None;
    }

    let mut vram = region(device, "vram");
    let shared = region(device, "gtt");
    let integrated = match (vendor, vram) {
        ("intel", _) => on_root_bus(device),
        ("amd", Some(vram)) => {
            vram.total < SMALLEST_UNIFIED_CARVEOUT && !device.join("mem_busy_percent").exists()
        }
        _ => false,
    };
    if integrated && vram.is_none() {
        vram = Some(Memory { total: 0, free: 0 });
    }

    Some(Gpu {
        name: read(device.join("product_name"))
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("{vendor} [{vendor_id:04x}:{device_id:04x}]")),
        vendor,
        kind: if integrated {
            GpuKind::Integrated
        } else {
            GpuKind::Discrete
        },
        source: "sysfs",
        vram,
        shared,
    })
}

pub fn gpus() -> Vec<Gpu> {
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut cards: Vec<_> = entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            name.to_str()
                .and_then(|n| n.strip_prefix("card"))
                .is_some_and(|n| n.parse::<u32>().is_ok())
        })
        .map(|e| e.path())
        .collect();
    cards.sort();
    cards
        .iter()
        .filter_map(|c| gpu(&c.join("device")))
        .collect()
}

pub fn ram() -> Option<Memory> {
    parse_meminfo(&read("/proc/meminfo")?)
}

fn parse_meminfo(text: &str) -> Option<Memory> {
    let field = |name: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(name))?;
        let kib: u64 = line.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    };
    Some(Memory {
        total: field("MemTotal:")?,
        free: field("MemAvailable:")?,
    })
}

pub fn power() -> Power {
    let mut power = Power::default();
    let Ok(supplies) = fs::read_dir("/sys/class/power_supply") else {
        return power;
    };
    let mut plugged_in = false;
    for supply in supplies.flatten().map(|e| e.path()) {
        if read(supply.join("scope")).as_deref() == Some("Device") {
            continue;
        }
        if read(supply.join("type")).as_deref() == Some("Battery") {
            let status = read(supply.join("status"));
            power.on_battery |= status.as_deref() == Some("Discharging");
            let percent = read_u64(supply.join("capacity")).map(|c| c.min(100) as u8);
            power.battery_percent = power.battery_percent.max(percent);
        } else {
            plugged_in |= read_u64(supply.join("online")) == Some(1);
        }
    }
    power.on_battery &= !plugged_in;
    power
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_available_rather_than_free_memory() {
        let text = "MemTotal: 1000 kB\nMemFree: 10 kB\nMemAvailable: 600 kB\n";
        let ram = parse_meminfo(text).unwrap();
        assert_eq!((ram.total, ram.free), (1_024_000, 614_400));
    }
}
