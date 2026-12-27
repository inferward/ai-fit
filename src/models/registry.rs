use std::sync::LazyLock;

use super::{ModelSpec, OutputHead, SlidingWindow};
use crate::{Error, Result};

// id, name, params, layers, heads, KV heads, head size, hidden size, vocab, trained context, output
type Row = (
    &'static str,
    &'static str,
    u64,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    OutputHead,
);

const SEPARATE: OutputHead = OutputHead::Separate;
const TIED: OutputHead = OutputHead::Tied;
const TIED_LOW: OutputHead = OutputHead::TiedLowPrecision;

#[rustfmt::skip]
const ROWS: &[Row] = &[
    ("llama3.2-1b", "Llama 3.2 1B", 1_235_814_432, 16, 32, 8, 64, 2048, 128_256, 131_072, TIED),
    ("llama3.2-3b", "Llama 3.2 3B", 3_212_749_888, 28, 24, 8, 128, 3072, 128_256, 131_072, TIED),
    ("llama3.1-8b", "Llama 3.1 8B", 8_030_261_312, 32, 32, 8, 128, 4096, 128_256, 131_072, SEPARATE),
    ("llama3.3-70b", "Llama 3.3 70B", 70_553_706_560, 80, 64, 8, 128, 8192, 128_256, 131_072, SEPARATE),
    ("qwen2.5-3b", "Qwen 2.5 3B", 3_085_938_688, 36, 16, 2, 128, 2048, 151_936, 32_768, TIED),
    ("qwen2.5-7b", "Qwen 2.5 7B", 7_615_616_512, 28, 28, 4, 128, 3584, 152_064, 32_768, SEPARATE),
    ("qwen2.5-14b", "Qwen 2.5 14B", 14_770_033_664, 48, 40, 8, 128, 5120, 152_064, 32_768, SEPARATE),
    ("qwen2.5-32b", "Qwen 2.5 32B", 32_763_876_352, 64, 40, 8, 128, 5120, 152_064, 32_768, SEPARATE),
    ("qwen3-4b", "Qwen 3 4B", 4_022_468_096, 36, 32, 8, 128, 2560, 151_936, 40_960, TIED),
    ("qwen3-8b", "Qwen 3 8B", 8_190_735_360, 36, 32, 8, 128, 4096, 151_936, 40_960, SEPARATE),
    ("qwen3-14b", "Qwen 3 14B", 14_768_307_200, 40, 40, 8, 128, 5120, 151_936, 40_960, SEPARATE),
    ("qwen3-32b", "Qwen 3 32B", 32_762_123_264, 64, 64, 8, 128, 5120, 151_936, 40_960, SEPARATE),
    ("qwen3-30b-a3b", "Qwen 3 30B A3B", 30_532_122_624, 48, 32, 4, 128, 2048, 151_936, 40_960, SEPARATE),
    ("gemma3-4b", "Gemma 3 4B", 3_880_263_168, 34, 8, 4, 256, 2560, 262_208, 131_072, TIED),
    ("gemma3-12b", "Gemma 3 12B", 11_766_034_176, 48, 16, 8, 256, 3840, 262_208, 131_072, TIED),
    ("gemma3-27b", "Gemma 3 27B", 27_009_346_304, 62, 32, 16, 128, 5376, 262_208, 131_072, TIED),
    ("gemma4-e2b", "Gemma 4 E2B", 4_647_450_147, 35, 8, 1, 256, 1536, 262_144, 131_072, TIED_LOW),
    ("gemma4-e4b", "Gemma 4 E4B", 7_518_069_290, 42, 8, 2, 256, 2560, 262_144, 131_072, TIED_LOW),
    ("gemma4-12b", "Gemma 4 12B", 11_907_350_576, 48, 16, 8, 256, 3840, 262_144, 262_144, TIED_LOW),
    ("gemma4-31b", "Gemma 4 31B", 30_697_345_596, 60, 32, 16, 256, 5376, 262_144, 262_144, TIED_LOW),
    ("deepseek-r1-7b", "DeepSeek R1 Distill 7B", 7_615_616_512, 28, 28, 4, 128, 3584, 152_064, 131_072, SEPARATE),
    ("deepseek-r1-8b", "DeepSeek R1 Distill 8B", 8_030_261_312, 32, 32, 8, 128, 4096, 128_256, 131_072, SEPARATE),
    ("deepseek-r1-14b", "DeepSeek R1 Distill 14B", 14_770_033_664, 48, 40, 8, 128, 5120, 152_064, 131_072, SEPARATE),
    ("deepseek-r1-32b", "DeepSeek R1 Distill 32B", 32_763_876_352, 64, 40, 8, 128, 5120, 152_064, 131_072, SEPARATE),
    ("phi4-14b", "Phi 4 14B", 14_659_507_200, 40, 40, 10, 128, 5120, 100_352, 16_384, SEPARATE),
    ("mistral-7b", "Mistral 7B v0.3", 7_248_023_552, 32, 32, 8, 128, 4096, 32_768, 32_768, SEPARATE),
    ("mistral-nemo-12b", "Mistral Nemo 12B", 12_247_782_400, 40, 32, 8, 128, 5120, 131_072, 131_072, SEPARATE),
];

// Keys are normalized, see normalize().
const ALIASES: &[(&str, &str)] = &[
    ("phi4", "phi4-14b"),
    ("mistralnemo", "mistral-nemo-12b"),
    ("nemo12b", "mistral-nemo-12b"),
    ("mistral7bv03", "mistral-7b"),
    ("gemma44b", "gemma4-e4b"),
    ("deepseekr1distillqwen7b", "deepseek-r1-7b"),
    ("deepseekr1distillllama8b", "deepseek-r1-8b"),
    ("deepseekr1distillqwen14b", "deepseek-r1-14b"),
    ("deepseekr1distillqwen32b", "deepseek-r1-32b"),
];

static MODELS: LazyLock<Vec<ModelSpec>> = LazyLock::new(|| ROWS.iter().map(spec).collect());

fn spec(row: &Row) -> ModelSpec {
    let &(id, name, params, layers, heads, kv_heads, head_dim, embd, vocab, ctx, head) = row;
    let window = |tokens, global_every, global_kv_heads, global_head_dim| {
        Some(SlidingWindow {
            tokens,
            global_every,
            global_kv_heads,
            global_head_dim,
        })
    };
    let mut spec = ModelSpec {
        id: id.into(),
        name: name.into(),
        params,
        n_layers: layers,
        n_heads: heads,
        n_kv_heads: kv_heads,
        head_dim,
        n_embd: embd,
        n_vocab: vocab,
        ctx_train: Some(ctx),
        output_head: head,
        sliding_window: None,
        shared_kv_layers: 0,
        per_layer_embedding_params: 0,
        unquantized_layer_bytes: 0,
    };
    match id {
        "gemma3-4b" | "gemma3-12b" | "gemma3-27b" => {
            spec.sliding_window = window(1024, 6, kv_heads, head_dim);
        }
        "gemma4-e2b" => {
            spec.sliding_window = window(512, 5, 1, 512);
            spec.shared_kv_layers = 20;
            spec.per_layer_embedding_params = 2_362_573_056;
            spec.unquantized_layer_bytes = 92_000_000;
        }
        "gemma4-e4b" => {
            spec.sliding_window = window(512, 6, 2, 512);
            spec.shared_kv_layers = 18;
            spec.per_layer_embedding_params = 2_846_097_664;
            spec.unquantized_layer_bytes = 195_000_000;
        }
        "gemma4-12b" => spec.sliding_window = window(1024, 6, 1, 512),
        "gemma4-31b" => spec.sliding_window = window(1024, 6, 4, 512),
        _ => {}
    }
    spec
}

pub fn all() -> &'static [ModelSpec] {
    &MODELS
}

pub fn find(name: &str) -> Result<&'static ModelSpec> {
    let wanted = normalize(name);
    let id = ALIASES
        .iter()
        .find(|(alias, _)| *alias == wanted)
        .map_or(wanted, |(_, id)| normalize(id));
    all()
        .iter()
        .find(|m| normalize(&m.id) == id)
        .ok_or_else(|| Error::UnknownModel {
            name: name.into(),
            known: ROWS.iter().map(|r| r.0).collect::<Vec<_>>().join(", "),
        })
}

fn normalize(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn entries_are_valid() {
        let mut seen = HashSet::new();
        for model in all() {
            model.validate().unwrap();
            assert!(seen.insert(normalize(&model.id)), "{}", model.id);
        }
    }

    #[test]
    fn lookup() {
        for name in ["llama3.1-8b", "Llama-3.1-8B", "LLAMA 3.1 8b"] {
            assert_eq!(find(name).unwrap().id, "llama3.1-8b");
        }
        assert_eq!(find("Phi-4").unwrap().id, "phi4-14b");
        for (_, id) in ALIASES {
            assert!(find(id).is_ok(), "{id}");
        }
        assert!(find("gpt-5").is_err());
    }
}
