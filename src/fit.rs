use crate::hardware::{Gpu, GpuKind, Hardware};
use crate::model::{Footprint, Model};
use crate::{GIB, MIB};

const HOST_PROCESS: u64 = 512 * MIB;
const LOW_BATTERY_PERCENT: u8 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Placement {
    Cloud,
    Cpu,
    Partial,
    Gpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Fits,
    NotEnoughMemory,
    TooSlowOnHost,
    CpuTooOld,
    OnBattery,
    BatteryLow,
}

#[derive(Debug, Clone)]
pub struct Policy {
    pub vram_reserve: Option<u64>,
    pub ram_reserve: Option<u64>,
    pub max_host_weights: u64,
    pub ignore_battery: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            vram_reserve: None,
            ram_reserve: None,
            max_host_weights: 6 * GIB,
            ignore_battery: false,
        }
    }
}

impl Policy {
    fn vram_budget(&self, total: u64, free: u64) -> u64 {
        let reserve = self.vram_reserve.unwrap_or((total / 10).max(512 * MIB));
        free.saturating_sub(reserve)
    }

    fn ram_budget(&self, total: u64, free: u64) -> u64 {
        let reserve = self.ram_reserve.unwrap_or((total / 10).max(1536 * MIB));
        free.saturating_sub(reserve)
    }
}

#[derive(Debug, Clone)]
pub struct Fit {
    pub placement: Placement,
    pub reason: Reason,
    pub gpu: Option<usize>,
    pub gpu_layers: u32,
    pub total_layers: u32,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub footprint: Footprint,
}

struct Checker<'a> {
    hw: &'a Hardware,
    policy: &'a Policy,
    need: Footprint,
    blocks: u32,
    ram_budget: u64,
    on_battery: bool,
}

pub fn check(hw: &Hardware, model: &Model, policy: &Policy) -> Fit {
    let checker = Checker {
        hw,
        policy,
        need: model.footprint(),
        blocks: model.layers + 1,
        ram_budget: policy.ram_budget(hw.ram.total, hw.ram.free),
        on_battery: hw.power.on_battery && !policy.ignore_battery,
    };

    let nearly_empty = hw
        .power
        .battery_percent
        .is_some_and(|p| p <= LOW_BATTERY_PERCENT);
    if checker.on_battery && (nearly_empty || hw.power.saver) {
        return checker.cloud(Reason::BatteryLow);
    }

    let mut best: Option<Fit> = None;
    let mut blocker = None;
    let attempts = hw
        .gpus
        .iter()
        .enumerate()
        .map(|(i, gpu)| checker.on_gpu(i, gpu))
        .chain([checker.on_cpu()]);
    for attempt in attempts {
        match attempt {
            Ok(fit) => {
                let rank = |f: &Fit| (f.placement, f.gpu_layers, f.vram_bytes);
                if best.as_ref().is_none_or(|b| rank(&fit) > rank(b)) {
                    best = Some(fit);
                }
            }
            Err(reason) => {
                if matches!(blocker, None | Some(Reason::NotEnoughMemory)) {
                    blocker = Some(reason);
                }
            }
        }
    }
    best.unwrap_or_else(|| checker.cloud(blocker.unwrap_or(Reason::NotEnoughMemory)))
}

impl Checker<'_> {
    fn fit(
        &self,
        placement: Placement,
        gpu: Option<usize>,
        layers: u32,
        vram: u64,
        ram: u64,
    ) -> Fit {
        Fit {
            placement,
            reason: Reason::Fits,
            gpu,
            gpu_layers: layers,
            total_layers: self.blocks,
            vram_bytes: vram,
            ram_bytes: ram,
            footprint: self.need,
        }
    }

    fn cloud(&self, reason: Reason) -> Fit {
        Fit {
            reason,
            ..self.fit(Placement::Cloud, None, 0, 0, 0)
        }
    }

    fn on_gpu(&self, index: usize, gpu: &Gpu) -> Result<Fit, Reason> {
        match gpu.kind {
            GpuKind::Discrete => self.on_discrete(index, gpu),
            GpuKind::Integrated => self.on_integrated(index, gpu),
        }
    }

    fn on_discrete(&self, index: usize, gpu: &Gpu) -> Result<Fit, Reason> {
        let vram = gpu.vram.ok_or(Reason::NotEnoughMemory)?;
        let budget = self.policy.vram_budget(vram.total, vram.free);
        let total = self.need.total();
        if total <= budget && HOST_PROCESS <= self.hw.ram.free {
            return Ok(self.fit(
                Placement::Gpu,
                Some(index),
                self.blocks,
                total,
                HOST_PROCESS,
            ));
        }

        let blocks = self.blocks as u64;
        let per_block = (self.need.weights + self.need.kv_cache).div_ceil(blocks);
        let on_gpu = (budget.saturating_sub(self.need.runtime) / per_block).min(blocks - 1);
        if on_gpu == 0 {
            return Err(Reason::NotEnoughMemory);
        }

        let on_host = blocks - on_gpu;
        let ram = on_host * per_block + HOST_PROCESS;
        self.host_can_take(self.need.weights / blocks * on_host, ram)?;
        let vram = on_gpu * per_block + self.need.runtime;
        Ok(self.fit(Placement::Partial, Some(index), on_gpu as u32, vram, ram))
    }

    fn on_integrated(&self, index: usize, gpu: &Gpu) -> Result<Fit, Reason> {
        let carved_out = gpu.vram.map_or(0, |v| v.free);
        let shared_limit = gpu.shared.map_or(u64::MAX, |s| s.free);
        let total = self.need.total();
        let vram = total.min(carved_out);
        let shared = total - vram;

        if shared > shared_limit || shared + HOST_PROCESS > self.ram_budget {
            return Err(Reason::NotEnoughMemory);
        }
        if self.need.weights.saturating_sub(carved_out) > self.policy.max_host_weights {
            return Err(Reason::TooSlowOnHost);
        }
        Ok(self.fit(
            Placement::Gpu,
            Some(index),
            self.blocks,
            vram,
            shared + HOST_PROCESS,
        ))
    }

    fn on_cpu(&self) -> Result<Fit, Reason> {
        let ram = self.need.total();
        self.host_can_take(self.need.weights, ram)?;
        Ok(self.fit(Placement::Cpu, None, 0, 0, ram))
    }

    fn host_can_take(&self, weights: u64, ram: u64) -> Result<(), Reason> {
        if ram > self.ram_budget {
            Err(Reason::NotEnoughMemory)
        } else if weights > self.policy.max_host_weights {
            Err(Reason::TooSlowOnHost)
        } else if !self.hw.cpu.can_run_models() {
            Err(Reason::CpuTooOld)
        } else if self.on_battery {
            Err(Reason::OnBattery)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{Cpu, Memory, Power};
    use crate::model::Quant;

    fn gib(total: u64, free: u64) -> Memory {
        Memory {
            total: total * GIB,
            free: free * GIB,
        }
    }

    fn machine(ram: Memory, vram: Option<Memory>) -> Hardware {
        Hardware {
            ram,
            gpus: vram
                .map(|vram| Gpu {
                    name: "test".into(),
                    vendor: "nvidia",
                    kind: GpuKind::Discrete,
                    source: "nvml",
                    vram: Some(vram),
                    shared: None,
                })
                .into_iter()
                .collect(),
            cpu: Cpu {
                name: "test".into(),
                arch: "x86_64",
                threads: 8,
                features: vec!["avx2"],
            },
            power: Power::default(),
        }
    }

    fn model(billions: u64) -> Model {
        Model::new(
            billions * 1_000_000_000,
            Quant::find("Q4_K_M").unwrap(),
            8192,
        )
    }

    fn run(hw: &Hardware, billions: u64) -> Fit {
        check(hw, &model(billions), &Policy::default())
    }

    #[test]
    fn small_model_goes_fully_on_a_big_gpu() {
        let fit = run(&machine(gib(32, 20), Some(gib(12, 11))), 8);
        assert_eq!(fit.placement, Placement::Gpu);
        assert_eq!(fit.gpu_layers, fit.total_layers);
    }

    #[test]
    fn tight_vram_splits_layers_within_both_budgets() {
        let hw = machine(gib(32, 20), Some(gib(6, 5)));
        let fit = run(&hw, 8);
        assert_eq!(fit.placement, Placement::Partial);
        assert!(fit.gpu_layers > 0 && fit.gpu_layers < fit.total_layers);
        assert!(fit.vram_bytes <= 5 * GIB - 614 * MIB);
        assert!(fit.vram_bytes + fit.ram_bytes >= fit.footprint.total());
    }

    #[test]
    fn huge_model_falls_back_to_cloud() {
        let fit = run(&machine(gib(16, 8), Some(gib(6, 5))), 70);
        assert_eq!(fit.placement, Placement::Cloud);
        assert_eq!(fit.reason, Reason::NotEnoughMemory);
    }

    #[test]
    fn plenty_of_ram_does_not_make_a_huge_model_usable() {
        let fit = run(&machine(gib(128, 110), Some(gib(6, 5))), 70);
        assert_eq!(fit.placement, Placement::Cloud);
        assert_eq!(fit.reason, Reason::TooSlowOnHost);
    }

    #[test]
    fn small_model_runs_on_cpu_without_a_gpu() {
        let mut hw = machine(gib(16, 10), None);
        assert_eq!(run(&hw, 3).placement, Placement::Cpu);
        hw.cpu.features.clear();
        assert_eq!(run(&hw, 3).reason, Reason::CpuTooOld);
    }

    #[test]
    fn battery_rules_out_host_inference_but_not_the_gpu() {
        let mut hw = machine(gib(32, 20), Some(gib(6, 5)));
        hw.power.on_battery = true;
        hw.power.battery_percent = Some(80);
        assert_eq!(run(&hw, 8).reason, Reason::OnBattery);
        assert_eq!(run(&hw, 3).placement, Placement::Gpu);

        hw.power.battery_percent = Some(15);
        assert_eq!(run(&hw, 3).reason, Reason::BatteryLow);

        let policy = Policy {
            ignore_battery: true,
            ..Policy::default()
        };
        assert_eq!(check(&hw, &model(8), &policy).placement, Placement::Partial);
    }

    #[test]
    fn integrated_gpu_is_limited_by_system_ram() {
        let mut hw = machine(gib(16, 9), Some(gib(0, 0)));
        hw.gpus[0].kind = GpuKind::Integrated;
        hw.gpus[0].shared = Some(gib(8, 8));
        assert_eq!(run(&hw, 3).placement, Placement::Gpu);
        hw.ram.free = 3 * GIB;
        assert_eq!(run(&hw, 3).placement, Placement::Cloud);
    }
}
