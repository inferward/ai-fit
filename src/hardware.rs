use std::thread;

use crate::{nvml, platform};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    pub total: u64,
    pub free: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuKind {
    Discrete,
    Integrated,
}

#[derive(Debug, Clone)]
pub struct Gpu {
    pub name: String,
    pub vendor: &'static str,
    pub kind: GpuKind,
    pub source: &'static str,
    pub vram: Option<Memory>,
    pub shared: Option<Memory>,
}

#[derive(Debug, Clone)]
pub struct Cpu {
    pub name: String,
    pub arch: &'static str,
    pub threads: usize,
    pub features: Vec<&'static str>,
}

impl Cpu {
    pub fn has(&self, feature: &str) -> bool {
        self.features.contains(&feature)
    }

    pub fn can_run_models(&self) -> bool {
        self.has("avx2") || self.has("neon")
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Power {
    pub on_battery: bool,
    pub battery_percent: Option<u8>,
    pub saver: bool,
}

#[derive(Debug, Clone)]
pub struct Hardware {
    pub ram: Memory,
    pub gpus: Vec<Gpu>,
    pub cpu: Cpu,
    pub power: Power,
}

pub fn probe() -> Option<Hardware> {
    let (nvidia, others) = thread::scope(|s| {
        let nvidia = s.spawn(nvml::gpus);
        let others = platform::gpus();
        (nvidia.join().unwrap_or_default(), others)
    });

    Some(Hardware {
        ram: platform::ram()?,
        gpus: merge(nvidia, others),
        cpu: cpu(),
        power: platform::power(),
    })
}

fn merge(nvidia: Vec<Gpu>, others: Vec<Gpu>) -> Vec<Gpu> {
    if nvidia.is_empty() {
        return others;
    }
    let mut gpus = nvidia;
    gpus.extend(others.into_iter().filter(|g| g.vendor != "nvidia"));
    gpus
}

pub(crate) fn vendor_name(id: u32) -> &'static str {
    match id {
        0x10de => "nvidia",
        0x1002 | 0x1022 => "amd",
        0x8086 => "intel",
        0x5143 | 0x4d4f4351 => "qualcomm",
        _ => "unknown",
    }
}

fn cpu() -> Cpu {
    Cpu {
        name: cpu_name(),
        arch: std::env::consts::ARCH,
        threads: thread::available_parallelism().map_or(1, |n| n.get()),
        features: cpu_features(),
    }
}

#[cfg(target_arch = "x86_64")]
fn cpu_features() -> Vec<&'static str> {
    macro_rules! detect {
        ($($name:tt => $label:literal),* $(,)?) => {
            [$((is_x86_feature_detected!($name), $label)),*]
        };
    }
    detect! {
        "sse4.2" => "sse4_2",
        "avx" => "avx",
        "f16c" => "f16c",
        "fma" => "fma",
        "avx2" => "avx2",
        "avxvnni" => "avx_vnni",
        "avx512f" => "avx512f",
        "avx512bw" => "avx512bw",
        "avx512vl" => "avx512vl",
        "avx512vnni" => "avx512_vnni",
        "avx512bf16" => "avx512_bf16",
    }
    .into_iter()
    .filter_map(|(present, label)| present.then_some(label))
    .collect()
}

#[cfg(target_arch = "aarch64")]
fn cpu_features() -> Vec<&'static str> {
    use std::arch::is_aarch64_feature_detected as has;
    [
        (has!("neon"), "neon"),
        (has!("dotprod"), "dotprod"),
        (has!("i8mm"), "i8mm"),
        (has!("sve"), "sve"),
    ]
    .into_iter()
    .filter_map(|(present, label)| present.then_some(label))
    .collect()
}

#[cfg(target_arch = "x86_64")]
fn cpu_name() -> String {
    use std::arch::x86_64::__cpuid;

    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return "unknown".into();
    }
    let mut raw = Vec::with_capacity(48);
    for leaf in 0x8000_0002u32..=0x8000_0004 {
        let r = __cpuid(leaf);
        for reg in [r.eax, r.ebx, r.ecx, r.edx] {
            raw.extend_from_slice(&reg.to_le_bytes());
        }
    }
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).trim().to_string()
}

#[cfg(target_arch = "aarch64")]
fn cpu_name() -> String {
    "unknown".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: &'static str, source: &'static str) -> Gpu {
        Gpu {
            name: vendor.into(),
            vendor,
            kind: GpuKind::Discrete,
            source,
            vram: None,
            shared: None,
        }
    }

    #[test]
    fn nvml_replaces_the_os_view_of_nvidia_cards() {
        let gpus = merge(
            vec![gpu("nvidia", "nvml")],
            vec![gpu("intel", "wddm"), gpu("nvidia", "wddm")],
        );
        let seen: Vec<_> = gpus.iter().map(|g| (g.vendor, g.source)).collect();
        assert_eq!(seen, [("nvidia", "nvml"), ("intel", "wddm")]);
    }

    #[test]
    fn os_view_is_kept_when_nvml_is_missing() {
        assert_eq!(merge(vec![], vec![gpu("nvidia", "wddm")]).len(), 1);
    }
}
