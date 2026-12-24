use std::process::{Command, Output};

fn ai_fit(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ai-fit"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn default_output_is_a_single_json_line() {
    for args in [&[][..], &["--params", "8B"]] {
        let out = ai_fit(args);
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(out.status.success());
        assert!(out.stderr.is_empty());
        assert_eq!(text.lines().count(), 1);
        assert!(text.starts_with("{\"version\":") && text.ends_with("}\n"));
    }
}

#[test]
fn errors_never_reach_stdout() {
    let out = ai_fit(&["--params", "nope"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());
}
