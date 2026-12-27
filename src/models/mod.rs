pub mod registry;

use std::fmt;
use std::str::FromStr;

use serde::{Serialize, Serializer};

use crate::{Error, MIB, Result};

// Header and tokenizer.
const GGUF_METADATA: u64 = 8 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quant {
    Q2K,
    Q3KM,
    Q4KM,
    Q5KM,
    Q6K,
    Q8_0,
    F16,
}

// Thousandths of a bit per weight. llama.cpp uses different types for the embeddings, the
// output head and the layers. Layer values are averages from published GGUF files.
#[derive(Debug, Clone, Copy)]
struct Bits {
    embedding: u64,
    output: u64,
    layer: u64,
    per_layer_embedding: u64,
}

impl Quant {
    pub const ALL: [Self; 7] = [
        Self::Q2K,
        Self::Q3KM,
        Self::Q4KM,
        Self::Q5KM,
        Self::Q6K,
        Self::Q8_0,
        Self::F16,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Q2K => "Q2_K",
            Self::Q3KM => "Q3_K_M",
            Self::Q4KM => "Q4_K_M",
            Self::Q5KM => "Q5_K_M",
            Self::Q6K => "Q6_K",
            Self::Q8_0 => "Q8_0",
            Self::F16 => "F16",
        }
    }

    fn bits(self) -> Bits {
        let (embedding, output, layer, per_layer_embedding) = match self {
            Self::Q2K => (2_625, 6_563, 2_940, 4_500),
            Self::Q3KM => (3_438, 6_563, 3_850, 4_500),
            Self::Q4KM => (4_500, 6_563, 4_800, 5_580),
            Self::Q5KM => (5_500, 6_563, 5_660, 5_600),
            Self::Q6K => (6_563, 6_563, 6_563, 8_500),
            Self::Q8_0 => (8_500, 8_500, 8_500, 8_500),
            Self::F16 => (16_000, 16_000, 16_000, 16_000),
        };
        Bits {
            embedding,
            output,
            layer,
            per_layer_embedding,
        }
    }
}

impl fmt::Display for Quant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.name())
    }
}

impl Serialize for Quant {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

impl FromStr for Quant {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputHead {
    Separate,
    /// Shares the embedding tensor, stored at output precision.
    Tied,
    /// Same, but stored at embedding precision (Gemma 4).
    TiedLowPrecision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SlidingWindow {
    pub tokens: u32,
    /// Every n-th layer caches the whole context.
    pub global_every: u32,
    pub global_kv_heads: u32,
    pub global_head_dim: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSpec {
    pub id: String,
    pub name: String,
    pub params: u64,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    pub ctx_train: Option<u32>,
    pub output_head: OutputHead,
    pub sliding_window: Option<SlidingWindow>,
    /// Trailing layers that reuse an earlier KV cache.
    pub shared_kv_layers: u32,
    /// Always stays in RAM.
    pub per_layer_embedding_params: u64,
    /// Extra layer bytes that no quantization shrinks.
    pub unquantized_layer_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightBytes {
    pub input: u64,
    pub output_in_file: u64,
    pub output_on_gpu: u64,
    pub layers: u64,
}

impl WeightBytes {
    pub fn total(&self) -> u64 {
        self.input + self.output_in_file + self.layers
    }
}

impl ModelSpec {
    pub fn custom(
        params_billions: f64,
        n_layers: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_embd: Option<u32>,
        n_vocab: Option<u32>,
    ) -> Result<Self> {
        if !(0.001..=10_000.0).contains(&params_billions) {
            return Err(Error::InvalidInput(
                "parameters must be between 0.001 and 10000 billion".into(),
            ));
        }
        let params = (params_billions * 1e9) as u64;
        // params ~ 13 * layers * n_embd^2
        let estimated_embd =
            || ((params as f64 / (13.0 * f64::from(n_layers.max(1)))).sqrt()) as u32;
        let n_embd = n_embd.unwrap_or_else(|| estimated_embd().clamp(64, 32_768));
        let largest_vocab = params / 4 / u64::from(n_embd.max(1));
        let n_vocab = n_vocab.unwrap_or_else(|| largest_vocab.min(131_072) as u32);
        let spec = Self {
            id: "custom".into(),
            name: format!("Custom {params_billions}B"),
            params,
            n_layers,
            n_heads: (n_embd / head_dim.max(1)).max(n_kv_heads),
            n_kv_heads,
            head_dim,
            n_embd,
            n_vocab,
            ctx_train: None,
            output_head: OutputHead::Separate,
            sliding_window: None,
            shared_kv_layers: 0,
            per_layer_embedding_params: 0,
            unquantized_layer_bytes: 0,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        let window = self.sliding_window;
        let limits = [
            ("layers", self.n_layers, 1, 1_000),
            ("KV heads", self.n_kv_heads, 1, 1_024),
            ("head size", self.head_dim, 1, 8_192),
            ("embedding length", self.n_embd, 1, 262_144),
            ("vocabulary size", self.n_vocab, 1, 4_000_000),
            ("shared KV layers", self.shared_kv_layers, 0, self.n_layers),
            (
                "global layer interval",
                window.map_or(1, |w| w.global_every),
                1,
                1_000,
            ),
            (
                "global KV heads",
                window.map_or(1, |w| w.global_kv_heads),
                1,
                1_024,
            ),
            (
                "global head size",
                window.map_or(1, |w| w.global_head_dim),
                1,
                8_192,
            ),
        ];
        for (what, value, min, max) in limits {
            if !(min..=max).contains(&value) {
                return Err(Error::InvalidInput(format!(
                    "{what} must be between {min} and {max}, got {value}"
                )));
            }
        }
        if self.params > 10_000_000_000_000 {
            return Err(Error::InvalidInput(
                "parameters must be at most 10000 billion".into(),
            ));
        }
        if self.unquantized_layer_bytes > self.params.saturating_mul(4) {
            return Err(Error::InvalidInput(
                "unquantized layer bytes exceed the size of the model".into(),
            ));
        }
        if self.non_layer_params() >= self.params {
            return Err(Error::InvalidInput(
                "embeddings are larger than the whole model, check the parameter count, embedding length and vocabulary size"
                    .into(),
            ));
        }
        Ok(())
    }

    fn embedding_params(&self) -> u64 {
        u64::from(self.n_vocab) * u64::from(self.n_embd)
    }

    fn non_layer_params(&self) -> u64 {
        let tables = match self.output_head {
            OutputHead::Separate => 2,
            OutputHead::Tied | OutputHead::TiedLowPrecision => 1,
        };
        (self.embedding_params() * tables).saturating_add(self.per_layer_embedding_params)
    }

    pub fn weight_bytes(&self, quant: Quant) -> WeightBytes {
        let bits = quant.bits();
        let bytes = |params: u64, millibits: u64| params.saturating_mul(millibits) / 8_000;
        let table = self.embedding_params();
        let (embedding, output_in_file, output_on_gpu) = match self.output_head {
            OutputHead::Separate => {
                let output = bytes(table, bits.output);
                (bytes(table, bits.embedding), output, output)
            }
            OutputHead::Tied => {
                let shared = bytes(table, bits.output);
                (shared, 0, shared)
            }
            OutputHead::TiedLowPrecision => {
                let shared = bytes(table, bits.embedding);
                (shared, 0, shared)
            }
        };
        let layer_params = self.params.saturating_sub(self.non_layer_params());
        WeightBytes {
            input: embedding
                + bytes(self.per_layer_embedding_params, bits.per_layer_embedding)
                + GGUF_METADATA,
            output_in_file,
            output_on_gpu,
            layers: bytes(layer_params, bits.layer) + self.unquantized_layer_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_names() {
        for quant in Quant::ALL {
            assert_eq!(quant.name().to_lowercase().parse::<Quant>().unwrap(), quant);
        }
        assert!("Q9".parse::<Quant>().is_err());
    }

    #[test]
    fn published_gguf_sizes() {
        // bartowski and unsloth uploads on Hugging Face
        use Quant::*;
        let files: &[(&str, Quant, u64)] = &[
            ("llama3.2-1b", Q4KM, 807_694_464),
            ("llama3.2-3b", Q4KM, 2_019_377_696),
            ("llama3.2-3b", F16, 6_433_687_840),
            ("llama3.1-8b", Q2K, 3_179_136_416),
            ("llama3.1-8b", Q3KM, 4_018_922_912),
            ("llama3.1-8b", Q4KM, 4_920_739_232),
            ("llama3.1-8b", Q5KM, 5_732_992_416),
            ("llama3.1-8b", Q6K, 6_596_011_424),
            ("llama3.1-8b", Q8_0, 8_540_775_840),
            ("llama3.3-70b", Q4KM, 42_520_398_816),
            ("qwen2.5-3b", Q4KM, 1_929_903_264),
            ("qwen2.5-7b", Q4KM, 4_683_074_240),
            ("qwen2.5-7b", F16, 15_237_853_600),
            ("qwen2.5-14b", Q4KM, 8_988_110_976),
            ("qwen2.5-32b", Q4KM, 19_851_336_576),
            ("qwen3-4b", Q4KM, 2_497_281_312),
            ("qwen3-8b", Q4KM, 5_027_784_512),
            ("qwen3-14b", Q4KM, 9_001_753_984),
            ("qwen3-32b", Q4KM, 19_762_150_048),
            ("qwen3-30b-a3b", Q4KM, 18_556_686_912),
            ("gemma3-4b", Q4KM, 2_489_894_016),
            ("gemma3-12b", Q4KM, 7_300_778_336),
            ("gemma3-27b", Q4KM, 16_546_688_736),
            ("gemma4-e2b", Q4KM, 3_106_738_272),
            ("gemma4-e4b", Q3KM, 4_058_137_728),
            ("gemma4-e4b", Q4KM, 4_977_171_584),
            ("gemma4-e4b", Q8_0, 8_192_953_472),
            ("gemma4-12b", Q4KM, 7_121_861_440),
            ("gemma4-31b", Q4KM, 18_323_733_440),
            ("phi4-14b", Q4KM, 9_053_114_816),
            ("mistral-7b", Q4KM, 4_372_812_000),
            ("mistral-nemo-12b", Q4KM, 7_477_208_192),
        ];
        for &(id, quant, published) in files {
            let ours = registry::find(id).unwrap().weight_bytes(quant).total();
            let error = (ours as f64 / published as f64 - 1.0) * 100.0;
            println!("{id:18} {quant} {error:+.2}%");
            assert!(error.abs() < 2.0, "{id} {quant} is off by {error:.2}%");
        }
    }

    #[test]
    fn custom_matches_registry() {
        let custom = ModelSpec::custom(8.03, 32, 8, 128, None, None).unwrap();
        let known = registry::find("llama3.1-8b").unwrap();
        let (a, b) = (
            custom.weight_bytes(Quant::Q4KM).total() as f64,
            known.weight_bytes(Quant::Q4KM).total() as f64,
        );
        assert!((a / b - 1.0).abs() < 0.01, "{a} {b}");
    }

    #[test]
    fn rejects_bad_custom_models() {
        for params in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            assert!(ModelSpec::custom(params, 32, 8, 128, None, None).is_err());
        }
        assert!(ModelSpec::custom(8.0, 0, 8, 128, None, None).is_err());
        assert!(ModelSpec::custom(0.5, 32, 8, 128, Some(65_536), Some(128_000)).is_err());
        assert!(ModelSpec::custom(0.01, 6, 2, 32, None, None).is_ok());
    }
}
