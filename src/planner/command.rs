use super::KvQuant;
use crate::models::{ModelSpec, Quant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Gpu { ngl: u32, pin: Option<u32> },
    Cpu { disable_gpu: bool },
}

// The server defaults to 4 slots and an 8 GiB prompt cache, hence -np 1 and --cache-ram 0.
pub fn llama_server(
    model: &ModelSpec,
    quant: Quant,
    ctx_len: u32,
    kv: KvQuant,
    target: Target,
) -> String {
    let placement = match target {
        Target::Gpu { ngl, pin: None } => format!("-ngl {ngl}"),
        Target::Gpu {
            ngl,
            pin: Some(index),
        } => format!("-ngl {ngl} --split-mode none --main-gpu {index}"),
        Target::Cpu { disable_gpu: true } => "-ngl 0 --device none".into(),
        Target::Cpu { disable_gpu: false } => "-ngl 0".into(),
    };
    format!(
        "llama-server -m {}-{quant}.gguf {placement} -c {ctx_len} -np 1 -fa on --cache-type-k {kv} --cache-type-v {kv} --cache-ram 0",
        model.id
    )
}
