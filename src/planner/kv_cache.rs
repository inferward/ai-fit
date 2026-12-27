use std::fmt;
use std::str::FromStr;

use serde::Serialize;

use super::UBATCH;
use crate::models::ModelSpec;
use crate::{Error, Result};

// llama.cpp pads the cache to 256 cells.
const CELL_ALIGNMENT: u64 = 256;
const BLOCK: u64 = 32;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuant {
    #[default]
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl KvQuant {
    pub const ALL: [Self; 3] = [Self::F16, Self::Q8_0, Self::Q4_0];

    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn is_quantized(self) -> bool {
        self != Self::F16
    }

    fn bytes_per_block(self) -> u64 {
        match self {
            Self::F16 => 64,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
        }
    }
}

impl fmt::Display for KvQuant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

impl FromStr for KvQuant {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|q| q.name().eq_ignore_ascii_case(text))
            .ok_or_else(|| Error::UnknownQuant {
                name: text.into(),
                known: Self::ALL.map(Self::name).join(", "),
            })
    }
}

pub fn layer_bytes(model: &ModelSpec, layer: u32, ctx_len: u32, quant: KvQuant) -> u64 {
    if layer >= model.n_layers.saturating_sub(model.shared_kv_layers) {
        return 0;
    }
    let context = u64::from(ctx_len).next_multiple_of(CELL_ALIGNMENT);
    let (cells, heads, head_dim) = match model.sliding_window {
        Some(w) if (layer + 1).is_multiple_of(w.global_every) => {
            (context, w.global_kv_heads, w.global_head_dim)
        }
        Some(w) => {
            let window = (u64::from(w.tokens) + UBATCH).next_multiple_of(CELL_ALIGNMENT);
            (context.min(window), model.n_kv_heads, model.head_dim)
        }
        None => (context, model.n_kv_heads, model.head_dim),
    };
    let row = (u64::from(heads) * u64::from(head_dim) * quant.bytes_per_block()).div_ceil(BLOCK);
    2 * cells * row
}

pub fn total_bytes(model: &ModelSpec, ctx_len: u32, quant: KvQuant) -> u64 {
    (0..model.n_layers)
        .map(|layer| layer_bytes(model, layer, ctx_len, quant))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GIB, MIB, registry};

    #[test]
    fn llama_8b_at_8k() {
        let model = registry::find("llama3.1-8b").unwrap();
        let elements = 2 * 32 * 8 * 128 * 8192_u64;
        assert_eq!(total_bytes(model, 8192, KvQuant::F16), elements * 2);
        assert_eq!(total_bytes(model, 8192, KvQuant::F16), GIB);
        assert_eq!(total_bytes(model, 8192, KvQuant::Q8_0), elements * 34 / 32);
        assert_eq!(total_bytes(model, 8192, KvQuant::Q4_0), elements * 18 / 32);
    }

    #[test]
    fn kv_quant_ratios() {
        for model in registry::all() {
            let f16 = total_bytes(model, 32_768, KvQuant::F16);
            assert_eq!(total_bytes(model, 32_768, KvQuant::Q8_0) * 64, f16 * 34);
            assert_eq!(total_bytes(model, 32_768, KvQuant::Q4_0) * 64, f16 * 18);
        }
    }

    #[test]
    fn gqa_vs_mha() {
        let gqa = registry::find("llama3.1-8b").unwrap();
        let mut mha = gqa.clone();
        mha.n_kv_heads = mha.n_heads;
        let size = |m| total_bytes(m, 8192, KvQuant::F16);
        assert_eq!(size(&mha), 4 * size(gqa));
    }

    #[test]
    fn gemma3_sliding_window() {
        // Gemma 3 4B: 29 local layers of 1536 cells and 5 global layers.
        let model = registry::find("gemma3-4b").unwrap();
        let row = 4 * 256 * 2 * 2_u64;
        assert_eq!(
            total_bytes(model, 32_768, KvQuant::F16),
            row * (29 * 1536 + 5 * 32_768)
        );
    }

    #[test]
    fn gemma4_shared_kv() {
        let model = registry::find("gemma4-e2b").unwrap();
        assert_eq!(layer_bytes(model, 15, 8192, KvQuant::F16), 0);
        // 12 local layers of 1024 cells and 3 global layers of 8192.
        assert_eq!(
            total_bytes(model, 8192, KvQuant::F16),
            12 * 1024 * 256 * 4 + 3 * 8192 * 512 * 4
        );
        assert!(total_bytes(model, 8192, KvQuant::F16) < 64 * MIB);
    }

    #[test]
    fn context_padding() {
        let model = registry::find("llama3.1-8b").unwrap();
        let size = |ctx| total_bytes(model, ctx, KvQuant::F16);
        assert_eq!(size(8_193), size(8_448));
    }
}
