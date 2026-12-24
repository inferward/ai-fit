use crate::MIB;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quant {
    pub name: &'static str,
    pub bits_per_weight: f64,
}

const QUANTS: &[(&str, f64)] = &[
    ("IQ2_M", 2.9294),
    ("IQ3_M", 3.7628),
    ("IQ4_XS", 4.4597),
    ("Q2_K", 3.1593),
    ("Q3_K_S", 3.6429),
    ("Q3_K_M", 3.9960),
    ("Q3_K_L", 4.2979),
    ("Q4_K_S", 4.6672),
    ("Q4_K_M", 4.8944),
    ("Q5_K_S", 5.5704),
    ("Q5_K_M", 5.7036),
    ("Q6_K", 6.5633),
    ("Q8_0", 8.5008),
    ("F16", 16.0005),
    ("BF16", 16.0005),
    ("F32", 32.0),
];

impl Quant {
    pub fn find(name: &str) -> Option<Self> {
        QUANTS
            .iter()
            .find(|(known, _)| known.eq_ignore_ascii_case(name))
            .map(|&(name, bits_per_weight)| Self {
                name,
                bits_per_weight,
            })
    }

    pub fn names() -> impl Iterator<Item = &'static str> {
        QUANTS.iter().map(|&(name, _)| name)
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    pub params: u64,
    pub quant: Quant,
    pub context: u32,
    pub layers: u32,
    pub kv_width: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    pub weights: u64,
    pub kv_cache: u64,
    pub runtime: u64,
}

impl Footprint {
    pub fn total(&self) -> u64 {
        self.weights + self.kv_cache + self.runtime
    }
}

impl Model {
    pub fn new(params: u64, quant: Quant, context: u32) -> Self {
        let (layers, kv_width) = typical_shape(params);
        Self {
            params,
            quant,
            context,
            layers,
            kv_width,
        }
    }

    pub fn footprint(&self) -> Footprint {
        let weights = (self.params as f64 * self.quant.bits_per_weight / 8.0) as u64;
        let f16_key_and_value = 2 * 2;
        Footprint {
            weights,
            kv_cache: self.layers as u64
                * self.kv_width as u64
                * self.context as u64
                * f16_key_and_value,
            runtime: 512 * MIB + weights / 50,
        }
    }
}

fn typical_shape(params: u64) -> (u32, u32) {
    let layers = match params / 100_000_000 {
        0..=20 => 28,
        21..=100 => 36,
        101..=160 => 48,
        161..=400 => 64,
        401..=800 => 80,
        _ => 126,
    };
    (layers, 1024)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GIB;

    #[test]
    fn llama_31_8b_matches_published_file_size() {
        let model = Model::new(8_030_000_000, Quant::find("q4_k_m").unwrap(), 8192);
        let gib = model.footprint().weights as f64 / GIB as f64;
        assert!((gib - 4.58).abs() < 0.02, "{gib}");
    }

    #[test]
    fn llama_31_8b_kv_cache_is_one_gib_at_8k() {
        let mut model = Model::new(8_030_000_000, Quant::find("Q4_K_M").unwrap(), 8192);
        model.layers = 32;
        assert_eq!(model.footprint().kv_cache, GIB);
    }
}
