use crate::fit::{Fit, Placement, Reason};
use crate::hardware::{Cpu, Gpu, GpuKind, Hardware, Memory, Power};
use crate::json::Json;
use crate::model::Model;

impl From<Memory> for Json {
    fn from(m: Memory) -> Self {
        Json::Object(vec![
            ("total_bytes", m.total.into()),
            ("free_bytes", m.free.into()),
        ])
    }
}

impl From<&Gpu> for Json {
    fn from(gpu: &Gpu) -> Self {
        let kind = match gpu.kind {
            GpuKind::Discrete => "discrete",
            GpuKind::Integrated => "integrated",
        };
        Json::Object(vec![
            ("name", gpu.name.as_str().into()),
            ("vendor", gpu.vendor.into()),
            ("kind", kind.into()),
            ("source", gpu.source.into()),
            ("vram", gpu.vram.into()),
            ("shared", gpu.shared.into()),
        ])
    }
}

impl From<&Cpu> for Json {
    fn from(cpu: &Cpu) -> Self {
        Json::Object(vec![
            ("name", cpu.name.as_str().into()),
            ("arch", cpu.arch.into()),
            ("threads", (cpu.threads as u64).into()),
            ("avx2", cpu.has("avx2").into()),
            ("avx512", cpu.has("avx512f").into()),
            ("features", cpu.features.clone().into()),
        ])
    }
}

impl From<Power> for Json {
    fn from(power: Power) -> Self {
        Json::Object(vec![
            ("on_battery", power.on_battery.into()),
            (
                "battery_percent",
                power.battery_percent.map(u32::from).into(),
            ),
            ("saver", power.saver.into()),
        ])
    }
}

impl From<&Hardware> for Json {
    fn from(hw: &Hardware) -> Self {
        Json::Object(vec![
            ("ram", hw.ram.into()),
            ("gpus", hw.gpus.iter().collect::<Vec<_>>().into()),
            ("cpu", (&hw.cpu).into()),
            ("power", hw.power.into()),
        ])
    }
}

impl From<&Model> for Json {
    fn from(model: &Model) -> Self {
        Json::Object(vec![
            ("params", model.params.into()),
            ("quant", model.quant.name.into()),
            ("context", model.context.into()),
            ("layers", model.layers.into()),
            ("kv_width", model.kv_width.into()),
        ])
    }
}

impl Placement {
    pub fn as_str(self) -> &'static str {
        match self {
            Placement::Gpu => "gpu",
            Placement::Partial => "partial_offload",
            Placement::Cpu => "cpu",
            Placement::Cloud => "cloud",
        }
    }
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::Fits => "fits",
            Reason::NotEnoughMemory => "not_enough_memory",
            Reason::TooSlowOnHost => "too_slow_on_host",
            Reason::CpuTooOld => "cpu_too_old",
            Reason::OnBattery => "on_battery",
            Reason::BatteryLow => "battery_low",
        }
    }
}

impl From<&Fit> for Json {
    fn from(fit: &Fit) -> Self {
        let need = &fit.footprint;
        Json::Object(vec![
            ("placement", fit.placement.as_str().into()),
            ("reason", fit.reason.as_str().into()),
            ("gpu_index", fit.gpu.map(|i| i as u64).into()),
            ("gpu_layers", fit.gpu_layers.into()),
            ("total_layers", fit.total_layers.into()),
            ("vram_bytes", fit.vram_bytes.into()),
            ("ram_bytes", fit.ram_bytes.into()),
            (
                "needs",
                Json::Object(vec![
                    ("weights_bytes", need.weights.into()),
                    ("kv_cache_bytes", need.kv_cache.into()),
                    ("runtime_bytes", need.runtime.into()),
                    ("total_bytes", need.total().into()),
                ]),
            ),
        ])
    }
}
