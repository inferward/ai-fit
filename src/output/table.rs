use std::fmt::Write;

use crate::hardware::{GpuBackend, HardwareSnapshot, OsKind};
use crate::planner::{FitReport, FitVerdict};
use crate::{GIB, MIB};

const NAME_WIDTH: usize = 28;

#[derive(Debug, Clone, Copy)]
pub struct Table {
    pub color: bool,
}

impl Table {
    pub fn hardware(&self, hw: &HardwareSnapshot) -> String {
        let mut out = String::new();
        for gpu in &hw.gpus {
            let _ = writeln!(out, "GPU {}  {}", gpu.index, gpu.name);
            size(&mut out, "Total", gpu.vram_total_bytes);
            size(&mut out, "Used", gpu.vram_used_bytes);
            size(&mut out, "Free", gpu.vram_free_bytes);
            out.push('\n');
        }
        if hw.gpus.is_empty() {
            out.push_str("GPU    none\n\n");
        }
        let _ = writeln!(out, "RAM");
        size(&mut out, "Total", hw.ram.total_bytes);
        size(&mut out, "Available", hw.ram.available_bytes);
        for note in &hw.notes {
            let _ = writeln!(out, "\nNote: {note}");
        }
        out
    }

    pub fn scan(&self, hw: &HardwareSnapshot, reports: &[FitReport]) -> String {
        let mut out = String::new();
        summary(&mut out, hw);
        if let Some(first) = reports.first() {
            let _ = writeln!(
                out,
                "Context {} tokens, KV cache {}\n",
                first.ctx_len, first.kv_quant
            );
        }
        let _ = writeln!(
            out,
            "{:<18}{:<8}{:<17}{:>10}{:>11}{:>11}",
            "MODEL", "QUANT", "VERDICT", "GPU LAYERS", "VRAM GiB", "RAM GiB"
        );
        for r in reports {
            let layers = format!("{}/{}", r.recommended_gpu_layers, r.total_layers);
            let vram = r
                .gpu
                .as_ref()
                .map_or_else(|| "-".into(), |g| gib(g.total_bytes));
            let _ = writeln!(
                out,
                "{:<18}{:<8}{}{layers:>10}{vram:>11}{:>11}",
                r.model.id,
                r.quant,
                self.verdict(r.verdict, 17),
                gib(r.ram.total_bytes)
            );
        }
        out
    }

    pub fn check(&self, hw: &HardwareSnapshot, r: &FitReport) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{}  {}  context {}  KV cache {}\n",
            r.model.name, r.quant, r.ctx_len, r.kv_quant
        );
        let detail = match r.verdict {
            FitVerdict::FullGpu => format!("all {} layers on the GPU", r.total_layers),
            FitVerdict::PartialOffload => format!(
                "{} of {} layers on the GPU, {} in RAM",
                r.recommended_gpu_layers,
                r.total_layers,
                r.total_layers - r.recommended_gpu_layers
            ),
            FitVerdict::CpuOnly => format!("all {} layers in RAM", r.total_layers),
            FitVerdict::DoesNotFit => {
                format!("{} MiB of RAM short", mib(r.ram.shortfall_bytes))
            }
        };
        let _ = writeln!(out, "{}  {detail}\n", self.verdict(r.verdict, 0));

        size(&mut out, "Weights (file size)", r.weights_bytes);
        size(&mut out, "KV cache (all layers)", r.kv_cache_bytes);
        out.push('\n');

        if let Some(g) = &r.gpu {
            let _ = writeln!(out, "VRAM   {}", g.name);
            size(&mut out, "Free now", g.free_bytes);
            minus(&mut out, reserve_label(hw), g.reserve_bytes);
            minus(&mut out, "Driver context", g.runtime_bytes);
            minus(&mut out, "Compute buffer", g.compute_buffer_bytes);
            minus(&mut out, "Output layer", g.output_layer_bytes);
            minus(
                &mut out,
                &format!("Weights, {} layers", r.recommended_gpu_layers),
                g.layer_weights_bytes,
            );
            minus(
                &mut out,
                &format!("KV cache, {} layers", r.recommended_gpu_layers),
                g.kv_cache_bytes,
            );
            size(&mut out, "Left over", g.headroom_bytes);
            out.push('\n');
        } else if r.verdict == FitVerdict::CpuOnly && !hw.gpus.is_empty() {
            let _ = writeln!(out, "VRAM   not enough free for a single layer\n");
        }

        let ram = &r.ram;
        let title = if r.verdict == FitVerdict::DoesNotFit && !hw.gpus.is_empty() {
            "RAM    after the GPU takes every layer it can"
        } else {
            "RAM"
        };
        let _ = writeln!(out, "{title}");
        size(&mut out, "Available now", ram.available_bytes);
        minus(&mut out, "Kept free", ram.reserve_bytes);
        minus(&mut out, "Server process", ram.process_bytes);
        minus(&mut out, "Weights in RAM", ram.weights_bytes);
        if ram.kv_cache_bytes > 0 {
            minus(&mut out, "KV cache in RAM", ram.kv_cache_bytes);
        }
        if ram.shared_with_gpu_bytes > 0 {
            minus(
                &mut out,
                "Used by the GPU (above)",
                ram.shared_with_gpu_bytes,
            );
        }
        if ram.shortfall_bytes > 0 {
            size(&mut out, "Short by", ram.shortfall_bytes);
        } else {
            size(&mut out, "Left over", ram.headroom_bytes);
        }

        for warning in &r.warnings {
            let _ = writeln!(out, "\nWarning: {warning}");
        }
        for note in &hw.notes {
            let _ = writeln!(out, "\nNote: {note}");
        }
        match &r.llama_server_command {
            Some(command) => {
                let _ = writeln!(out, "\n{command}");
            }
            None => {
                out.push_str("\nTry a smaller model, --quant or --ctx, or close other programs\n")
            }
        }
        out
    }

    fn verdict(&self, verdict: FitVerdict, width: usize) -> String {
        let (label, code) = match verdict {
            FitVerdict::FullGpu => ("FULL GPU", 32),
            FitVerdict::PartialOffload => ("PARTIAL OFFLOAD", 33),
            FitVerdict::CpuOnly => ("CPU ONLY", 33),
            FitVerdict::DoesNotFit => ("DOES NOT FIT", 31),
        };
        if self.color {
            let padding = width.saturating_sub(label.len());
            format!("\x1b[1;{code}m{label}\x1b[0m{:padding$}", "")
        } else {
            format!("{label:width$}")
        }
    }
}

fn summary(out: &mut String, hw: &HardwareSnapshot) {
    match hw.gpus.iter().max_by_key(|g| g.vram_free_bytes) {
        Some(g) => {
            let _ = writeln!(
                out,
                "{}: {} of {} GiB VRAM free",
                g.name,
                gib(g.vram_free_bytes),
                gib(g.vram_total_bytes)
            );
        }
        None => {
            let _ = writeln!(out, "No supported GPU");
        }
    }
    let _ = writeln!(
        out,
        "RAM: {} of {} GiB available",
        gib(hw.ram.available_bytes),
        gib(hw.ram.total_bytes)
    );
}

fn reserve_label(hw: &HardwareSnapshot) -> &'static str {
    match (hw.backend, hw.os) {
        (GpuBackend::Cuda, OsKind::Windows | OsKind::Wsl) => "WDDM reserve",
        _ => "Kept free",
    }
}

fn size(out: &mut String, label: &str, bytes: u64) {
    let _ = writeln!(out, "  {label:<NAME_WIDTH$}{:>9} MiB", mib(bytes));
}

fn minus(out: &mut String, label: &str, bytes: u64) {
    let amount = format!("-{}", mib(bytes));
    let _ = writeln!(out, "  {label:<NAME_WIDTH$}{amount:>9} MiB");
}

fn mib(bytes: u64) -> u64 {
    (bytes + MIB / 2) / MIB
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FitPlanner, FitRequest, HardwareProvider, Quant, SimulatedHardware, registry};

    #[test]
    fn color_and_ascii() {
        for vram in [0, 4_700, 24_000] {
            let hw = SimulatedHardware::new(vram, 9_000).snapshot().unwrap();
            let planner = FitPlanner::new(&hw, FitRequest::default()).unwrap();
            for id in ["llama3.1-8b", "llama3.3-70b"] {
                let model = registry::find(id).unwrap();
                let report = planner.plan(model, Quant::Q4KM).unwrap();
                let plain = Table { color: false };
                let text =
                    plain.check(&hw, &report) + &plain.scan(&hw, std::slice::from_ref(&report));
                assert!(text.is_ascii() && !text.contains('\x1b'));
                assert!(Table { color: true }.check(&hw, &report).contains("\x1b["));
            }
        }
    }
}
