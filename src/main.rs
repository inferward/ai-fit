use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use ai_fit::json::Json;
use ai_fit::{GIB, Hardware, MIB, Model, Placement, Policy, Quant, check, probe};

const CATALOG: [(&str, u64); 6] = [
    ("1B", 1_000_000_000),
    ("3B", 3_000_000_000),
    ("8B", 8_000_000_000),
    ("14B", 14_000_000_000),
    ("32B", 32_000_000_000),
    ("70B", 70_000_000_000),
];

const HELP: &str = "\
Usage: ai-fit [OPTIONS]

Without --params, common model sizes are checked and the largest usable one is reported.

Model:
  -p, --params <N>         parameter count, e.g. 8B or 350M
  -q, --quant <NAME>       quantization [default: Q4_K_M]
  -c, --context <N>        context length in tokens, e.g. 8192 or 8k [default: 8k]
      --layers <N>         layer count, estimated from --params when omitted
      --kv-width <N>       KV heads x head size, estimated when omitted

Limits:
      --reserve-vram <S>   VRAM to leave free, e.g. 1G or 800M
      --reserve-ram <S>    RAM to leave free
      --max-host <S>       most weights to run from system RAM [default: 6G]
      --ignore-battery     do not avoid local work on battery

Output:
      --pretty             indent the JSON
  -h, --help
  -V, --version";

struct Args {
    params: Option<u64>,
    quant: Quant,
    context: u32,
    layers: Option<u32>,
    kv_width: Option<u32>,
    policy: Policy,
    pretty: bool,
}

enum Command {
    Run(Args),
    Print(String),
}

fn parse_scaled(text: &str, units: &[(char, f64)], max: f64) -> Option<u64> {
    let unit = text.chars().last()?.to_ascii_uppercase();
    let (number, scale) = match units.iter().find(|(u, _)| *u == unit) {
        Some(&(_, scale)) => (&text[..text.len() - 1], scale),
        None => (text, 1.0),
    };
    let value = number.parse::<f64>().ok()? * scale;
    (0.0..=max).contains(&value).then_some(value as u64)
}

fn parse_params(text: &str) -> Option<u64> {
    parse_scaled(text, &[('M', 1e6), ('B', 1e9), ('T', 1e12)], 1e14).filter(|&n| n >= 1_000_000)
}

fn parse_size(text: &str) -> Option<u64> {
    parse_scaled(text, &[('M', MIB as f64), ('G', GIB as f64)], 1e15)
}

fn parse_context(text: &str) -> Option<u32> {
    let tokens = parse_scaled(text, &[('K', 1024.0), ('M', 1024.0 * 1024.0)], 1e8)?;
    (tokens > 0).then_some(tokens as u32)
}

fn parse_count(text: &str) -> Option<u32> {
    text.parse().ok().filter(|n| (1..=65_536).contains(n))
}

fn parse_args(mut argv: impl Iterator<Item = String>) -> Result<Command, String> {
    let mut args = Args {
        params: None,
        quant: Quant::find("Q4_K_M").ok_or("missing default quantization")?,
        context: 8192,
        layers: None,
        kv_width: None,
        policy: Policy::default(),
        pretty: false,
    };

    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Print(HELP.into())),
            "-V" | "--version" => {
                return Ok(Command::Print(format!(
                    "ai-fit {}",
                    env!("CARGO_PKG_VERSION")
                )));
            }
            "--pretty" => {
                args.pretty = true;
                continue;
            }
            "--ignore-battery" => {
                args.policy.ignore_battery = true;
                continue;
            }
            "-p" | "--params" | "-q" | "--quant" | "-c" | "--context" | "--layers"
            | "--kv-width" | "--reserve-vram" | "--reserve-ram" | "--max-host" => {}
            _ => return Err(format!("unknown option '{flag}', see --help")),
        }

        let value = argv.next().ok_or(format!("{flag} needs a value"))?;
        let invalid = || format!("invalid value '{value}' for {flag}");
        match flag.as_str() {
            "-p" | "--params" => args.params = Some(parse_params(&value).ok_or_else(invalid)?),
            "-q" | "--quant" => {
                args.quant = Quant::find(&value).ok_or_else(|| {
                    let known: Vec<_> = Quant::names().collect();
                    format!("{}, expected one of {}", invalid(), known.join(", "))
                })?;
            }
            "-c" | "--context" => args.context = parse_context(&value).ok_or_else(invalid)?,
            "--layers" => args.layers = Some(parse_count(&value).ok_or_else(invalid)?),
            "--kv-width" => args.kv_width = Some(parse_count(&value).ok_or_else(invalid)?),
            "--reserve-vram" => {
                args.policy.vram_reserve = Some(parse_size(&value).ok_or_else(invalid)?);
            }
            "--reserve-ram" => {
                args.policy.ram_reserve = Some(parse_size(&value).ok_or_else(invalid)?);
            }
            _ => args.policy.max_host_weights = parse_size(&value).ok_or_else(invalid)?,
        }
    }

    if args.params.is_none() && (args.layers.is_some() || args.kv_width.is_some()) {
        return Err("--layers and --kv-width need --params".into());
    }
    Ok(Command::Run(args))
}

fn check_one(hw: &Hardware, args: &Args, params: u64) -> Vec<(&'static str, Json)> {
    let mut model = Model::new(params, args.quant, args.context);
    model.layers = args.layers.unwrap_or(model.layers);
    model.kv_width = args.kv_width.unwrap_or(model.kv_width);
    let fit = check(hw, &model, &args.policy);
    vec![("model", (&model).into()), ("fit", (&fit).into())]
}

fn check_catalog(hw: &Hardware, args: &Args) -> Vec<(&'static str, Json)> {
    let mut largest_on_gpu = None;
    let mut largest_local = None;
    let mut models = Vec::new();
    for (name, params) in CATALOG {
        let fit = check(
            hw,
            &Model::new(params, args.quant, args.context),
            &args.policy,
        );
        if fit.placement == Placement::Gpu {
            largest_on_gpu = Some(name);
        }
        if fit.placement != Placement::Cloud {
            largest_local = Some(name);
        }
        models.push(Json::Object(vec![
            ("size", name.into()),
            ("fit", (&fit).into()),
        ]));
    }
    vec![
        ("quant", args.quant.name.into()),
        ("context", args.context.into()),
        ("largest_on_gpu", largest_on_gpu.into()),
        ("largest_local", largest_local.into()),
        ("models", Json::Array(models)),
    ]
}

fn run(args: &Args) -> Result<String, String> {
    let started = Instant::now();
    let hw = probe().ok_or("could not read system memory")?;
    let results = match args.params {
        Some(params) => check_one(&hw, args, params),
        None => check_catalog(&hw, args),
    };

    let elapsed = started.elapsed().as_micros() as f64 / 1000.0;
    let mut fields = vec![
        ("version", env!("CARGO_PKG_VERSION").into()),
        ("elapsed_ms", elapsed.into()),
        ("hardware", (&hw).into()),
    ];
    fields.extend(results);
    let report = Json::Object(fields);
    Ok(if args.pretty {
        format!("{report:#}")
    } else {
        report.to_string()
    })
}

fn main() -> ExitCode {
    let output = match parse_args(std::env::args().skip(1)) {
        Ok(Command::Print(text)) => text,
        Ok(Command::Run(args)) => match run(&args) {
            Ok(text) => text,
            Err(message) => {
                eprintln!("ai-fit: {message}");
                return ExitCode::FAILURE;
            }
        },
        Err(message) => {
            eprintln!("ai-fit: {message}");
            return ExitCode::from(2);
        }
    };
    match writeln!(io::stdout(), "{output}") {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_human_units() {
        assert_eq!(parse_params("8B"), Some(8_000_000_000));
        assert_eq!(parse_params("350m"), Some(350_000_000));
        assert_eq!(parse_size("1.5G"), Some(1536 * MIB));
        assert_eq!(parse_context("8k"), Some(8192));
    }

    #[test]
    fn rejects_nonsense() {
        for text in ["", "B", "-8B", "nan", "inf", "8é", "0", "8"] {
            assert_eq!(parse_params(text), None, "{text}");
        }
        assert_eq!(parse_context("0"), None);
    }
}
