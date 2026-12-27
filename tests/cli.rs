use std::process::{Command, Output};

const RTX_2060_BUSY: &[&str] = &[
    "--simulate-vram-mb",
    "4710",
    "--simulate-ram-mb",
    "9000",
    "--vram-reserve-mb",
    "450",
];

fn ai_fit(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ai-fit"))
        .args(args)
        .output()
        .unwrap()
}

fn on_rtx_2060(args: &[&str]) -> Output {
    ai_fit(&[args, RTX_2060_BUSY].concat())
}

fn json(output: &Output) -> serde_json::Value {
    assert!(output.stderr.is_empty());
    assert!(!output.stdout.contains(&0x1b));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn json_is_clean() {
    for args in [
        &["--json"][..],
        &["scan", "--json"],
        &["hardware", "--json"],
        &["check", "--model", "llama3.2-1b", "--json"],
    ] {
        let value = json(&ai_fit(args));
        assert_eq!(value["schema_version"], "2.0");
        for key in ["timestamp_unix", "hardware", "constraints", "results"] {
            assert!(!value[key].is_null(), "{args:?} {key}");
        }
    }
}

#[test]
fn check_exit_codes() {
    let check = |model: &'static str, extra: &[&str]| {
        on_rtx_2060(&[&["check", "--model", model][..], extra].concat())
            .status
            .code()
    };
    assert_eq!(check("llama3.2-3b", &["--strict-gpu"]), Some(0));
    assert_eq!(check("llama3.1-8b", &[]), Some(0));
    assert_eq!(check("llama3.1-8b", &["--strict-gpu"]), Some(3));
    assert_eq!(check("llama3.3-70b", &[]), Some(2));
    assert_eq!(check("llama3.3-70b", &["--strict-gpu"]), Some(2));
}

#[test]
fn errors_go_to_stderr() {
    for args in [
        &["check", "--json"][..],
        &["check", "--json", "--model", "nope"],
        &["check", "--json", "--model", "llama3.1-8b", "--quant", "Q9"],
        &["check", "--json", "--model", "llama3.1-8b", "--ctx", "0"],
        &["check", "--json", "--params-b", "8"],
        &["scan", "--json", "--quant", "Q4_K_M,nope"],
        &["scan", "--json", "--gpu", "9"],
        &["frobnicate"],
    ] {
        let output = on_rtx_2060(args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(!output.stderr.is_empty(), "{args:?}");
    }
}

#[test]
fn help_and_version() {
    for args in [["--help"], ["--version"]] {
        let output = ai_fit(&args);
        assert_eq!(output.status.code(), Some(0));
        assert!(!output.stdout.is_empty());
    }
}

#[test]
fn scan_order() {
    let value = json(&on_rtx_2060(&["scan", "--json", "--quant", "all"]));
    let results = value["results"].as_array().unwrap();
    assert_eq!(results.len(), ai_fit::registry::all().len() * 7);
    let rank = |r: &serde_json::Value| match r["verdict"].as_str().unwrap() {
        "full_gpu" => 0,
        "partial_offload" => 1,
        "cpu_only" => 2,
        "does_not_fit" => 3,
        other => panic!("{other}"),
    };
    assert!(results.iter().map(rank).is_sorted());
    assert_eq!(rank(&results[0]), 0);
}

#[test]
fn custom_model() {
    let layers = |args: &[&str]| {
        json(&on_rtx_2060(&[&["check", "--json"], args].concat()))["results"][0]
            ["recommended_gpu_layers"]
            .as_u64()
            .unwrap()
    };
    let custom = layers(&[
        "--params-b",
        "8.03",
        "--layers",
        "32",
        "--kv-heads",
        "8",
        "--head-dim",
        "128",
    ]);
    let known = layers(&["--model", "llama3.1-8b"]);
    assert!(custom.abs_diff(known) <= 1, "{custom} {known}");
}

#[test]
fn no_gpu() {
    let output = ai_fit(&[
        "check",
        "--model",
        "llama3.1-8b",
        "--json",
        "--simulate-vram-mb",
        "0",
        "--simulate-ram-mb",
        "16000",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(json(&output)["results"][0]["verdict"], "cpu_only");
}
