pub mod command;
pub mod kv_cache;

use serde::Serialize;

use crate::hardware::{GpuBackend, GpuInfo, HardwareSnapshot, os_policy};
use crate::models::{ModelSpec, Quant, WeightBytes};
use crate::{Error, MIB, Result};
use command::Target;
pub use kv_cache::KvQuant;

// llama.cpp default for -ub.
pub(crate) const UBATCH: u64 = 512;

// Llama 3.2 3B, Qwen 3 4B and Gemma 3 4B needed 26 to 43 MiB on top of the formula.
const FULL_OFFLOAD_SCRATCH: u64 = 48 * MIB;

pub const MAX_CONTEXT: u32 = 16 * 1024 * 1024;
pub const MIN_CONTEXT: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    FullGpu,
    PartialOffload,
    CpuOnly,
    DoesNotFit,
}

#[derive(Debug, Clone)]
pub struct FitRequest {
    pub ctx_len: u32,
    pub kv_quant: KvQuant,
    pub vram_reserve_bytes: Option<u64>,
    pub ram_reserve_bytes: Option<u64>,
    pub gpu_index: Option<u32>,
}

impl Default for FitRequest {
    fn default() -> Self {
        Self {
            ctx_len: 8192,
            kv_quant: KvQuant::F16,
            vram_reserve_bytes: None,
            ram_reserve_bytes: None,
            gpu_index: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuPlan {
    pub index: u32,
    pub name: String,
    pub free_bytes: u64,
    pub reserve_bytes: u64,
    pub runtime_bytes: u64,
    pub compute_buffer_bytes: u64,
    pub output_layer_bytes: u64,
    pub layer_weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub total_bytes: u64,
    pub headroom_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RamPlan {
    pub available_bytes: u64,
    pub reserve_bytes: u64,
    pub process_bytes: u64,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub shared_with_gpu_bytes: u64,
    pub total_bytes: u64,
    pub headroom_bytes: u64,
    /// Zero when the model fits.
    pub shortfall_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FitReport {
    pub model: ModelSpec,
    pub quant: Quant,
    pub ctx_len: u32,
    pub kv_quant: KvQuant,
    pub verdict: FitVerdict,
    pub recommended_gpu_layers: u32,
    pub total_layers: u32,
    /// `-ngl` counts the output layer too, so this is `recommended_gpu_layers + 1`.
    pub ngl: u32,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub gpu: Option<GpuPlan>,
    pub ram: RamPlan,
    pub warnings: Vec<String>,
    pub llama_server_command: Option<String>,
}

#[derive(Debug)]
pub struct FitPlanner<'a> {
    hardware: &'a HardwareSnapshot,
    request: FitRequest,
    gpu: Option<&'a GpuInfo>,
    vram_reserve: u64,
    ram_reserve: u64,
}

impl<'a> FitPlanner<'a> {
    pub fn new(hardware: &'a HardwareSnapshot, request: FitRequest) -> Result<Self> {
        if !(MIN_CONTEXT..=MAX_CONTEXT).contains(&request.ctx_len) {
            return Err(Error::InvalidInput(format!(
                "context length must be between {MIN_CONTEXT} and {MAX_CONTEXT} tokens, got {}",
                request.ctx_len
            )));
        }
        let gpu = hardware.select_gpu(request.gpu_index)?;
        let vram_reserve = request
            .vram_reserve_bytes
            .unwrap_or_else(|| hardware.os.default_vram_reserve(hardware.backend));
        let ram_reserve = request.ram_reserve_bytes.unwrap_or(os_policy::RAM_RESERVE);
        Ok(Self {
            hardware,
            request,
            gpu,
            vram_reserve,
            ram_reserve,
        })
    }

    pub fn vram_reserve_bytes(&self) -> u64 {
        self.vram_reserve
    }

    pub fn ram_reserve_bytes(&self) -> u64 {
        self.ram_reserve
    }

    pub fn plan(&self, model: &ModelSpec, quant: Quant) -> Result<FitReport> {
        model.validate()?;
        self.check_kv_blocks(model)?;

        let need = Need::new(model, quant, &self.request);
        let gpu_plan = self.gpu.and_then(|gpu| self.most_layers(&need, gpu));
        let layers = gpu_plan.as_ref().map_or(0, |(layers, _)| *layers);
        let ram = self.ram_plan(&need, layers, gpu_plan.as_ref().map(|(_, plan)| plan));

        let verdict = if ram.shortfall_bytes > 0 {
            FitVerdict::DoesNotFit
        } else if layers == model.n_layers {
            FitVerdict::FullGpu
        } else if layers > 0 {
            FitVerdict::PartialOffload
        } else {
            FitVerdict::CpuOnly
        };
        let fits = verdict != FitVerdict::DoesNotFit;
        let gpu = gpu_plan.map(|(_, plan)| plan).filter(|_| fits);
        let layers = if fits { layers } else { 0 };
        let ngl = if layers > 0 { layers + 1 } else { 0 };
        let target = match &gpu {
            Some(plan) => Target::Gpu {
                ngl,
                pin: (self.hardware.gpus.len() > 1).then_some(plan.index),
            },
            None => Target::Cpu {
                disable_gpu: self.gpu.is_some(),
            },
        };

        Ok(FitReport {
            verdict,
            recommended_gpu_layers: layers,
            total_layers: model.n_layers,
            ngl,
            weights_bytes: need.weights.total(),
            kv_cache_bytes: need.kv_cache(0..model.n_layers),
            gpu,
            ram,
            warnings: self.warnings(model, verdict),
            llama_server_command: fits.then(|| {
                command::llama_server(
                    model,
                    quant,
                    self.request.ctx_len,
                    self.request.kv_quant,
                    target,
                )
            }),
            quant,
            ctx_len: self.request.ctx_len,
            kv_quant: self.request.kv_quant,
            model: model.clone(),
        })
    }

    /// Most precise quant that runs fully on the GPU (Q3_K_M or better), else Q4_K_M.
    pub fn best_quant(&self, model: &ModelSpec) -> Result<FitReport> {
        for quant in Quant::ALL.into_iter().rev().filter(|&q| q >= Quant::Q3KM) {
            let report = self.plan(model, quant)?;
            if report.verdict == FitVerdict::FullGpu {
                return Ok(report);
            }
        }
        self.plan(model, Quant::Q4KM)
    }

    fn check_kv_blocks(&self, model: &ModelSpec) -> Result<()> {
        let global = model.sliding_window.map_or(32, |w| w.global_head_dim);
        let aligned = model.head_dim.is_multiple_of(32) && global.is_multiple_of(32);
        if self.request.kv_quant.is_quantized() && !aligned {
            return Err(Error::InvalidInput(format!(
                "a {} KV cache needs a head size divisible by 32, use f16 for this model",
                self.request.kv_quant
            )));
        }
        Ok(())
    }

    fn most_layers(&self, need: &Need<'_>, gpu: &GpuInfo) -> Option<(u32, GpuPlan)> {
        let budget = gpu.vram_free_bytes.saturating_sub(self.vram_reserve);
        (1..=need.model.n_layers).rev().find_map(|layers| {
            let plan = self.gpu_plan(need, layers, gpu);
            (plan.total_bytes <= budget).then_some((layers, plan))
        })
    }

    fn gpu_plan(&self, need: &Need<'_>, layers: u32, gpu: &GpuInfo) -> GpuPlan {
        let all = need.model.n_layers;
        let runtime = os_policy::runtime_overhead(self.hardware.backend);
        let compute = if layers < all {
            // RAM layers get copied to the GPU during prompt processing.
            need.compute_buffer + need.split_scratch + need.layer_weights(1)
        } else {
            need.compute_buffer + FULL_OFFLOAD_SCRATCH
        };
        let output = need.weights.output_on_gpu;
        let weights = need.layer_weights(layers);
        // llama.cpp offloads from the last layer backwards.
        let kv = need.kv_cache(all - layers..all);
        let total = runtime + compute + output + weights + kv;
        GpuPlan {
            index: gpu.index,
            name: gpu.name.clone(),
            free_bytes: gpu.vram_free_bytes,
            reserve_bytes: self.vram_reserve,
            runtime_bytes: runtime,
            compute_buffer_bytes: compute,
            output_layer_bytes: output,
            layer_weights_bytes: weights,
            kv_cache_bytes: kv,
            total_bytes: total,
            headroom_bytes: gpu
                .vram_free_bytes
                .saturating_sub(self.vram_reserve)
                .saturating_sub(total),
        }
    }

    fn ram_plan(&self, need: &Need<'_>, gpu_layers: u32, gpu: Option<&GpuPlan>) -> RamPlan {
        let host_layers = need.model.n_layers - gpu_layers;
        let mut process = os_policy::HOST_PROCESS;
        let mut weights = need.weights.input + need.weights.layers - need.layer_weights(gpu_layers);
        if gpu.is_none() {
            process += need.compute_buffer;
            weights += need.weights.output_in_file;
        }
        let kv = need.kv_cache(0..host_layers);
        let shared = match (self.hardware.backend, gpu) {
            (GpuBackend::Unified, Some(plan)) => plan.total_bytes,
            _ => 0,
        };
        let total = process + weights + kv + shared;
        let available = self.hardware.ram.available_bytes;
        let budget = available.saturating_sub(self.ram_reserve);
        RamPlan {
            available_bytes: available,
            reserve_bytes: self.ram_reserve,
            process_bytes: process,
            weights_bytes: weights,
            kv_cache_bytes: kv,
            shared_with_gpu_bytes: shared,
            total_bytes: total,
            headroom_bytes: budget.saturating_sub(total),
            shortfall_bytes: total.saturating_sub(budget),
        }
    }

    fn warnings(&self, model: &ModelSpec, verdict: FitVerdict) -> Vec<String> {
        let mut warnings = Vec::new();
        match verdict {
            FitVerdict::PartialOffload if self.hardware.backend == GpuBackend::Cuda => warnings
                .push("Layers in RAM run on the CPU. Expect far lower speed than full GPU".into()),
            FitVerdict::PartialOffload | FitVerdict::CpuOnly => {
                warnings.push("Expect far lower speed than full GPU".into());
            }
            FitVerdict::FullGpu | FitVerdict::DoesNotFit => {}
        }
        if let Some(trained) = model.ctx_train
            && self.request.ctx_len > trained
        {
            warnings.push(format!(
                "{} was trained for {trained} tokens, longer contexts may give poor output",
                model.name
            ));
        }
        warnings
    }
}

struct Need<'m> {
    model: &'m ModelSpec,
    weights: WeightBytes,
    kv_per_layer: Vec<u64>,
    compute_buffer: u64,
    split_scratch: u64,
}

impl<'m> Need<'m> {
    fn new(model: &'m ModelSpec, quant: Quant, request: &FitRequest) -> Self {
        Self {
            model,
            weights: model.weight_bytes(quant),
            kv_per_layer: (0..model.n_layers)
                .map(|i| kv_cache::layer_bytes(model, i, request.ctx_len, request.kv_quant))
                .collect(),
            compute_buffer: compute_buffer(model, request.ctx_len),
            // Fitted to 8k and 32k runs of Llama 3.1 8B.
            split_scratch: 6 * u64::from(request.ctx_len) * UBATCH,
        }
    }

    fn layer_weights(&self, layers: u32) -> u64 {
        let all = u64::from(self.model.n_layers);
        (self.weights.layers * u64::from(layers)).div_ceil(all)
    }

    fn kv_cache(&self, layers: std::ops::Range<u32>) -> u64 {
        self.kv_per_layer
            .iter()
            .skip(layers.start as usize)
            .take(layers.len())
            .sum()
    }
}

// Four hidden states and the f16 attention mask for one batch. llama-server keeps the logits of a
// single token per slot, so the vocabulary does not matter here.
fn compute_buffer(model: &ModelSpec, ctx_len: u32) -> u64 {
    (16 * u64::from(model.n_embd) + 2 * u64::from(ctx_len)) * UBATCH
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{OsKind, RamInfo, memory};
    use crate::registry;

    struct Mock(HardwareSnapshot);

    impl crate::HardwareProvider for Mock {
        fn snapshot(&self) -> Result<HardwareSnapshot> {
            Ok(self.0.clone())
        }
    }

    fn machine(os: OsKind, gpu: Option<(&str, u64, u64)>, ram: (u64, u64)) -> HardwareSnapshot {
        let gpus: Vec<_> = gpu
            .map(|(name, total, used)| GpuInfo {
                index: 0,
                name: name.into(),
                vram_total_bytes: total * MIB,
                vram_used_bytes: used * MIB,
                vram_free_bytes: (total - used) * MIB,
            })
            .into_iter()
            .collect();
        let mock = Mock(HardwareSnapshot {
            os,
            backend: if gpus.is_empty() {
                GpuBackend::None
            } else {
                GpuBackend::Cuda
            },
            gpus,
            ram: RamInfo {
                total_bytes: ram.0 * MIB,
                available_bytes: ram.1 * MIB,
            },
            simulated: false,
            notes: Vec::new(),
        });
        crate::HardwareProvider::snapshot(&mock).unwrap()
    }

    fn rtx_2060() -> HardwareSnapshot {
        machine(
            OsKind::Windows,
            Some(("NVIDIA GeForce RTX 2060", 6144, 1434)),
            (16_384, 9_000),
        )
    }

    fn apple(total: u64, available: u64) -> HardwareSnapshot {
        let mut hw = machine(OsKind::MacOs, None, (total, available));
        hw.backend = GpuBackend::Unified;
        hw.gpus = vec![memory::unified_gpu(hw.ram)];
        hw
    }

    fn plan(hw: &HardwareSnapshot, id: &str, ctx_len: u32, kv_quant: KvQuant) -> FitReport {
        let request = FitRequest {
            ctx_len,
            kv_quant,
            ..FitRequest::default()
        };
        FitPlanner::new(hw, request)
            .unwrap()
            .plan(registry::find(id).unwrap(), Quant::Q4KM)
            .unwrap()
    }

    fn assert_adds_up(report: &FitReport) {
        if let Some(g) = &report.gpu {
            let parts = g.runtime_bytes
                + g.compute_buffer_bytes
                + g.output_layer_bytes
                + g.layer_weights_bytes
                + g.kv_cache_bytes;
            assert_eq!(parts, g.total_bytes);
            assert_eq!(
                g.total_bytes + g.reserve_bytes + g.headroom_bytes,
                g.free_bytes
            );
            assert_eq!(
                g.kv_cache_bytes + report.ram.kv_cache_bytes,
                report.kv_cache_bytes
            );
        }
        let r = &report.ram;
        assert_eq!(
            r.process_bytes + r.weights_bytes + r.kv_cache_bytes + r.shared_with_gpu_bytes,
            r.total_bytes
        );
    }

    #[test]
    fn rtx_2060_8b_8k_vs_32k() {
        let hw = rtx_2060();
        let short = plan(&hw, "llama3.1-8b", 8192, KvQuant::F16);
        let long = plan(&hw, "llama3.1-8b", 32_768, KvQuant::F16);
        for report in [&short, &long] {
            assert_eq!(report.verdict, FitVerdict::PartialOffload);
            assert_eq!(report.ngl, report.recommended_gpu_layers + 1);
            assert_adds_up(report);
        }
        // 4260 MiB budget, 750 MiB of fixed parts, 124.8 MiB of weights and 32 MiB of KV cache
        // per layer. At 32k the fixed parts are 846 MiB and the KV cache is 128 MiB per layer.
        assert_eq!(short.recommended_gpu_layers, 22);
        assert_eq!(long.recommended_gpu_layers, 13);
        let gpu = short.gpu.unwrap();
        assert_eq!(gpu.reserve_bytes, os_policy::WDDM_SAFETY_MARGIN);
        let per_layer = (gpu.layer_weights_bytes + gpu.kv_cache_bytes) / 22;
        assert!(gpu.headroom_bytes < per_layer);
    }

    #[test]
    fn kv_quant_frees_layers() {
        let hw = rtx_2060();
        let layers =
            KvQuant::ALL.map(|kv| plan(&hw, "llama3.1-8b", 32_768, kv).recommended_gpu_layers);
        assert!(layers[0] < layers[1] && layers[1] < layers[2], "{layers:?}");
    }

    #[test]
    fn rtx_2060_3b_full_gpu() {
        let report = plan(&rtx_2060(), "llama3.2-3b", 8192, KvQuant::F16);
        assert_eq!(report.verdict, FitVerdict::FullGpu);
        assert_eq!((report.recommended_gpu_layers, report.ngl), (28, 29));
        assert!(report.llama_server_command.unwrap().contains("-ngl 29 "));
    }

    #[test]
    fn apple_16gb() {
        let hw = apple(16_384, 14_000);
        let small = plan(&hw, "llama3.1-8b", 8192, KvQuant::F16);
        assert_eq!(small.verdict, FitVerdict::FullGpu);
        assert_adds_up(&small);
        let gpu = small.gpu.unwrap();
        assert!(gpu.free_bytes <= hw.ram.total_bytes / 4 * 3);
        assert_eq!(small.ram.shared_with_gpu_bytes, gpu.total_bytes);
        // same pool, splitting does not help
        let large = plan(&hw, "qwen3-32b", 8192, KvQuant::F16);
        assert_eq!(large.verdict, FitVerdict::DoesNotFit);
    }

    #[test]
    fn apple_64gb_70b_is_split() {
        let hw = apple(65_536, 62_000);
        let report = plan(&hw, "llama3.3-70b", 32_768, KvQuant::F16);
        assert_eq!(report.verdict, FitVerdict::PartialOffload);
        assert_adds_up(&report);
    }

    #[test]
    fn linux_no_gpu() {
        let hw = machine(OsKind::Linux, None, (16_384, 12_000));
        let report = plan(&hw, "llama3.1-8b", 8192, KvQuant::F16);
        assert_eq!(report.verdict, FitVerdict::CpuOnly);
        assert_eq!((report.recommended_gpu_layers, report.ngl), (0, 0));
        assert!(report.gpu.is_none());
        assert_adds_up(&report);
        let command = report.llama_server_command.unwrap();
        assert!(command.contains("-ngl 0") && !command.contains("--device"));
    }

    #[test]
    fn full_vram_uses_cpu() {
        let hw = machine(
            OsKind::Windows,
            Some(("GPU", 6144, 5_900)),
            (32_768, 20_000),
        );
        let report = plan(&hw, "llama3.1-8b", 8192, KvQuant::F16);
        assert_eq!(report.verdict, FitVerdict::CpuOnly);
        assert!(
            report
                .llama_server_command
                .unwrap()
                .contains("--device none")
        );
    }

    #[test]
    fn llama_70b_does_not_fit() {
        let report = plan(&rtx_2060(), "llama3.3-70b", 8192, KvQuant::F16);
        assert_eq!(report.verdict, FitVerdict::DoesNotFit);
        assert_eq!(report.recommended_gpu_layers, 0);
        assert!(report.ram.shortfall_bytes > 0);
        assert!(report.gpu.is_none() && report.llama_server_command.is_none());
    }

    #[test]
    fn best_quant() {
        let hw = machine(OsKind::Linux, Some(("GPU", 12_288, 0)), (32_768, 24_000));
        let planner = FitPlanner::new(&hw, FitRequest::default()).unwrap();
        let best = |id| planner.best_quant(registry::find(id).unwrap()).unwrap();
        assert_eq!(best("llama3.1-8b").quant, Quant::Q8_0);
        let split = best("qwen3-32b");
        assert_eq!(split.quant, Quant::Q4KM);
        assert_eq!(split.verdict, FitVerdict::PartialOffload);
    }

    #[test]
    fn multi_gpu() {
        let mut hw = machine(
            OsKind::Linux,
            Some(("busy", 24_576, 20_000)),
            (65_536, 50_000),
        );
        hw.gpus.push(GpuInfo {
            index: 1,
            name: "idle".into(),
            vram_total_bytes: 12_288 * MIB,
            vram_used_bytes: 0,
            vram_free_bytes: 12_288 * MIB,
        });
        let report = plan(&hw, "llama3.1-8b", 8192, KvQuant::F16);
        assert_eq!(report.gpu.unwrap().name, "idle");
        assert!(
            report
                .llama_server_command
                .unwrap()
                .contains("--main-gpu 1")
        );

        let request = FitRequest {
            gpu_index: Some(2),
            ..FitRequest::default()
        };
        assert!(matches!(
            FitPlanner::new(&hw, request),
            Err(Error::NoSuchGpu { index: 2, count: 2 })
        ));
    }

    #[test]
    fn invalid_requests() {
        let hw = rtx_2060();
        let request = FitRequest {
            ctx_len: 0,
            ..FitRequest::default()
        };
        assert!(FitPlanner::new(&hw, request).is_err());

        let request = FitRequest {
            kv_quant: KvQuant::Q8_0,
            ..FitRequest::default()
        };
        let odd_heads = ModelSpec::custom(8.0, 32, 8, 100, None, None).unwrap();
        let planner = FitPlanner::new(&hw, request).unwrap();
        assert!(planner.plan(&odd_heads, Quant::Q4KM).is_err());
    }

    #[test]
    fn warns_past_trained_context() {
        let report = plan(&rtx_2060(), "phi4-14b", 32_768, KvQuant::F16);
        assert!(report.warnings.iter().any(|w| w.contains("16384")));
    }

    // Buffer sizes logged by llama-server b13731.
    #[test]
    fn compute_buffer_covers_measured() {
        let hw = rtx_2060();
        for (ctx, kv, logged) in [
            (8192, KvQuant::F16, 155),
            (32_768, KvQuant::F16, 257),
            (32_768, KvQuant::Q8_0, 277),
        ] {
            let gpu = plan(&hw, "llama3.1-8b", ctx, kv).gpu.unwrap();
            let planned = gpu.compute_buffer_bytes / MIB;
            assert!((logged..logged + 40).contains(&planned), "{ctx} {planned}");
        }
    }

    #[test]
    fn no_overflow_at_limits() {
        let hw = rtx_2060();
        let request = FitRequest {
            ctx_len: MAX_CONTEXT,
            vram_reserve_bytes: Some(u64::MAX),
            ram_reserve_bytes: Some(u64::MAX),
            ..FitRequest::default()
        };
        let huge = ModelSpec::custom(10_000.0, 1_000, 1_024, 8_192, None, None).unwrap();
        let planner = FitPlanner::new(&hw, request).unwrap();
        let report = planner.plan(&huge, Quant::F16).unwrap();
        assert_eq!(report.verdict, FitVerdict::DoesNotFit);
    }
}
