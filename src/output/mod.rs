pub mod table;

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::Result;
use crate::hardware::HardwareSnapshot;
use crate::planner::{FitPlanner, FitReport, FitRequest, KvQuant};

pub const SCHEMA_VERSION: &str = "2.0";

#[derive(Debug, Clone, Serialize)]
pub struct Constraints {
    pub ctx_len: Option<u32>,
    pub kv_quant: Option<KvQuant>,
    pub vram_reserve_bytes: u64,
    pub ram_reserve_bytes: u64,
}

impl Constraints {
    pub fn new(planner: &FitPlanner<'_>, request: Option<&FitRequest>) -> Self {
        Self {
            ctx_len: request.map(|r| r.ctx_len),
            kv_quant: request.map(|r| r.kv_quant),
            vram_reserve_bytes: planner.vram_reserve_bytes(),
            ram_reserve_bytes: planner.ram_reserve_bytes(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Document<'a> {
    pub schema_version: &'static str,
    pub tool_version: &'static str,
    pub timestamp_unix: u64,
    pub hardware: &'a HardwareSnapshot,
    pub constraints: Constraints,
    pub results: &'a [FitReport],
}

impl<'a> Document<'a> {
    pub fn new(
        hardware: &'a HardwareSnapshot,
        constraints: Constraints,
        results: &'a [FitReport],
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            tool_version: env!("CARGO_PKG_VERSION"),
            timestamp_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_secs()),
            hardware,
            constraints,
            results,
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HardwareProvider, Quant, SimulatedHardware, registry};

    #[test]
    fn json_schema() {
        let hardware = SimulatedHardware::new(6144, 16_384).snapshot().unwrap();
        let request = FitRequest::default();
        let planner = FitPlanner::new(&hardware, request.clone()).unwrap();
        let results = [planner
            .plan(registry::find("qwen2.5-7b").unwrap(), Quant::Q4KM)
            .unwrap()];
        let constraints = Constraints::new(&planner, Some(&request));
        let json = Document::new(&hardware, constraints, &results)
            .to_json()
            .unwrap();

        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["schema_version"], "2.0");
        assert!(value["timestamp_unix"].as_u64().unwrap() > 1_700_000_000);
        assert_eq!(value["constraints"]["ctx_len"], 8192);
        assert_eq!(value["constraints"]["kv_quant"], "f16");
        assert_eq!(value["hardware"]["simulated"], true);
        let result = &value["results"][0];
        assert_eq!(result["quant"], "Q4_K_M");
        assert_eq!(result["model"]["id"], "qwen2.5-7b");
        for key in ["verdict", "recommended_gpu_layers", "ngl", "gpu", "ram"] {
            assert!(!result[key].is_null(), "{key}");
        }
    }
}
