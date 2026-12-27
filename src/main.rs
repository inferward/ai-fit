use std::cmp::Reverse;
use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;

use ai_fit::output::{Constraints, Document, table::Table};
use ai_fit::{
    Error, FitPlanner, FitReport, FitRequest, FitVerdict, HardwareProvider, HardwareSnapshot,
    KvQuant, MIB, ModelSpec, Quant, Result, SimulatedHardware, SystemHardware, registry,
};
use clap::{Args, Parser, Subcommand};

const EXIT_ERROR: u8 = 1;
const EXIT_DOES_NOT_FIT: u8 = 2;
const EXIT_NOT_FULL_GPU: u8 = 3;

const EXIT_CODES: &str = "\
Exit codes:
  0  the model fits, or the scan or hardware report succeeded
  1  invalid argument or runtime error
  2  check: the model does not fit
  3  check --strict-gpu: the model fits, but not fully on the GPU";

/// Checks which local LLMs fit in the VRAM and RAM that are free right now
#[derive(Parser)]
#[command(version, after_help = EXIT_CODES)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    global: Global,
}

#[derive(Args)]
struct Global {
    /// Print JSON instead of a table
    #[arg(long, global = true)]
    json: bool,
    /// VRAM to keep free, in MiB [default: 450 on Windows and WSL, 256 on Linux, 0 on macOS]
    #[arg(long, global = true, value_name = "MIB")]
    vram_reserve_mb: Option<u64>,
    /// RAM to keep free, in MiB [default: 1024]
    #[arg(long, global = true, value_name = "MIB")]
    ram_reserve_mb: Option<u64>,
    /// GPU to plan for [default: the one with the most free VRAM]
    #[arg(long, global = true, value_name = "INDEX")]
    gpu: Option<u32>,
    /// Pretend that one GPU has this much free VRAM, in MiB (0 for no GPU)
    #[arg(long, global = true, value_name = "MIB")]
    simulate_vram_mb: Option<u64>,
    /// Pretend that this much RAM is available, in MiB
    #[arg(long, global = true, value_name = "MIB")]
    simulate_ram_mb: Option<u64>,
}

#[derive(Subcommand)]
enum Command {
    /// List the built-in models and how each would run now (default)
    Scan(Scan),
    /// Show the memory breakdown and the llama-server command for one model
    Check(Check),
    /// Show live GPU and RAM state
    Hardware,
}

#[derive(Args)]
struct Workload {
    /// Context length in tokens
    #[arg(long, value_name = "TOKENS", default_value_t = 8192)]
    ctx: u32,
    /// KV cache type: f16, q8_0 or q4_0
    #[arg(long, value_name = "TYPE", default_value_t = KvQuant::F16)]
    kv_quant: KvQuant,
}

#[derive(Args)]
struct Scan {
    #[command(flatten)]
    workload: Workload,
    /// Quantizations to list, separated by commas, or "all"
    /// [default: per model, the most precise one that runs fully on the GPU, else Q4_K_M]
    #[arg(long, value_name = "NAMES", verbatim_doc_comment)]
    quant: Option<String>,
}

#[derive(Args)]
struct Check {
    /// Built-in model, for example llama3.1-8b (run "ai-fit scan" for the list)
    #[arg(long, value_name = "NAME", required_unless_present = "params_b")]
    model: Option<String>,
    /// Weight quantization: Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 or F16
    #[arg(long, value_name = "NAME", default_value_t = Quant::Q4KM)]
    quant: Quant,
    #[command(flatten)]
    workload: Workload,
    /// Exit with code 3 unless the model runs fully on the GPU
    #[arg(long)]
    strict_gpu: bool,
    #[command(flatten)]
    custom: Custom,
}

#[derive(Args)]
#[command(next_help_heading = "Custom model")]
struct Custom {
    /// Parameters in billions, for example 8.03
    #[arg(long, value_name = "N", conflicts_with = "model", requires_all = ["layers", "kv_heads", "head_dim"])]
    params_b: Option<f64>,
    /// Transformer layers (num_hidden_layers)
    #[arg(long, value_name = "N", requires = "params_b")]
    layers: Option<u32>,
    /// KV heads (num_key_value_heads)
    #[arg(long, value_name = "N", requires = "params_b")]
    kv_heads: Option<u32>,
    /// Size of one head (head_dim, or hidden_size / num_attention_heads)
    #[arg(long, value_name = "N", requires = "params_b")]
    head_dim: Option<u32>,
    /// Embedding length (hidden_size), estimated when omitted
    #[arg(long, value_name = "N", requires = "params_b")]
    embedding_length: Option<u32>,
    /// Vocabulary size (vocab_size), estimated when omitted
    #[arg(long, value_name = "N", requires = "params_b")]
    vocab_size: Option<u32>,
}

impl Global {
    fn snapshot(&self) -> Result<HardwareSnapshot> {
        if let (Some(vram), Some(ram)) = (self.simulate_vram_mb, self.simulate_ram_mb) {
            return SimulatedHardware::new(vram, ram).snapshot();
        }
        let mut hardware = SystemHardware.snapshot()?;
        if let Some(ram) = self.simulate_ram_mb {
            hardware.simulate_ram(ram);
        }
        if let Some(vram) = self.simulate_vram_mb {
            hardware.simulate_vram(vram);
        }
        Ok(hardware)
    }

    fn request(&self, workload: Option<&Workload>) -> FitRequest {
        let bytes = |mib: u64| mib.saturating_mul(MIB);
        let mut request = FitRequest {
            vram_reserve_bytes: self.vram_reserve_mb.map(bytes),
            ram_reserve_bytes: self.ram_reserve_mb.map(bytes),
            gpu_index: self.gpu,
            ..FitRequest::default()
        };
        if let Some(workload) = workload {
            request.ctx_len = workload.ctx;
            request.kv_quant = workload.kv_quant;
        }
        request
    }
}

impl Check {
    fn model(&self) -> Result<ModelSpec> {
        if let Some(name) = &self.model {
            return registry::find(name).cloned();
        }
        let c = &self.custom;
        let (Some(params), Some(layers), Some(kv_heads), Some(head_dim)) =
            (c.params_b, c.layers, c.kv_heads, c.head_dim)
        else {
            return Err(Error::InvalidInput(
                "a custom model needs --params-b, --layers, --kv-heads and --head-dim".into(),
            ));
        };
        ModelSpec::custom(
            params,
            layers,
            kv_heads,
            head_dim,
            c.embedding_length,
            c.vocab_size,
        )
    }

    fn exit_code(&self, verdict: FitVerdict) -> u8 {
        match verdict {
            FitVerdict::DoesNotFit => EXIT_DOES_NOT_FIT,
            FitVerdict::PartialOffload | FitVerdict::CpuOnly if self.strict_gpu => {
                EXIT_NOT_FULL_GPU
            }
            _ => 0,
        }
    }
}

impl Scan {
    fn run(&self, planner: &FitPlanner<'_>) -> Result<Vec<FitReport>> {
        let quants = match self.quant.as_deref() {
            None => None,
            Some(all) if all.eq_ignore_ascii_case("all") => Some(Quant::ALL.to_vec()),
            Some(list) => Some(
                list.split(',')
                    .map(|name| name.trim().parse())
                    .collect::<Result<Vec<Quant>>>()?,
            ),
        };
        let mut reports = Vec::new();
        for model in registry::all() {
            match &quants {
                None => reports.push(planner.best_quant(model)?),
                Some(quants) => {
                    for &quant in quants {
                        reports.push(planner.plan(model, quant)?);
                    }
                }
            }
        }
        reports.sort_by_key(|r| {
            let share = r.recommended_gpu_layers * 1000 / r.total_layers;
            (
                r.verdict,
                Reverse(share),
                Reverse(r.model.params),
                Reverse(r.quant),
            )
        });
        Ok(reports)
    }
}

// The old Windows console may print escape codes as text.
fn use_color() -> bool {
    let set = |name| std::env::var_os(name).is_some_and(|value| !value.is_empty());
    let capable = !cfg!(windows) || set("WT_SESSION") || set("TERM_PROGRAM") || set("TERM");
    io::stdout().is_terminal() && capable && !set("NO_COLOR")
}

fn run(cli: &Cli) -> Result<(String, u8)> {
    let default_scan = Command::Scan(Scan {
        workload: Workload {
            ctx: 8192,
            kv_quant: KvQuant::F16,
        },
        quant: None,
    });
    let command = cli.command.as_ref().unwrap_or(&default_scan);
    let workload = match command {
        Command::Scan(scan) => Some(&scan.workload),
        Command::Check(check) => Some(&check.workload),
        Command::Hardware => None,
    };
    let request = cli.global.request(workload);
    let hardware = cli.global.snapshot()?;
    let planner = FitPlanner::new(&hardware, request.clone())?;
    let table = Table { color: use_color() };

    let mut code = 0;
    let (results, text) = match command {
        Command::Hardware => (Vec::new(), table.hardware(&hardware)),
        Command::Scan(scan) => {
            let reports = scan.run(&planner)?;
            let text = table.scan(&hardware, &reports);
            (reports, text)
        }
        Command::Check(check) => {
            let report = planner.plan(&check.model()?, check.quant)?;
            code = check.exit_code(report.verdict);
            let text = table.check(&hardware, &report);
            (vec![report], text)
        }
    };
    if !cli.global.json {
        return Ok((text, code));
    }
    let constraints = Constraints::new(&planner, workload.map(|_| &request));
    let json = Document::new(&hardware, constraints, &results).to_json()?;
    Ok((json + "\n", code))
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            // clap would exit with 2, which is taken by "does not fit"
            let code = if error.use_stderr() { EXIT_ERROR } else { 0 };
            return match error.print() {
                Ok(()) => ExitCode::from(code),
                Err(_) => ExitCode::from(EXIT_ERROR),
            };
        }
    };
    match run(&cli) {
        Ok((text, code)) => match io::stdout().write_all(text.as_bytes()) {
            Ok(()) => ExitCode::from(code),
            // ai-fit scan | head
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::from(code),
            Err(_) => ExitCode::from(EXIT_ERROR),
        },
        Err(error) => {
            let _ = writeln!(io::stderr(), "ai-fit: {error}");
            ExitCode::from(EXIT_ERROR)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_definition() {
        Cli::command().debug_assert();
    }
}
