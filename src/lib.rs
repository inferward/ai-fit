//! Which local LLM fits in the VRAM and RAM that are free right now.
//!
//! ```
//! use ai_fit::{FitPlanner, FitRequest, HardwareProvider, Quant, SimulatedHardware, registry};
//!
//! # fn main() -> ai_fit::Result<()> {
//! let hardware = SimulatedHardware::new(24 * 1024, 32 * 1024).snapshot()?;
//! let planner = FitPlanner::new(&hardware, FitRequest::default())?;
//! let report = planner.plan(registry::find("llama3.1-8b")?, Quant::Q4KM)?;
//! assert_eq!(report.recommended_gpu_layers, 32);
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_code)]

pub mod error;
pub mod hardware;
pub mod models;
pub mod output;
pub mod planner;

pub use error::{Error, Result};
pub use hardware::{
    GpuBackend, GpuInfo, HardwareProvider, HardwareSnapshot, OsKind, RamInfo, SimulatedHardware,
    SystemHardware,
};
pub use models::{ModelSpec, Quant, registry};
pub use planner::{FitPlanner, FitReport, FitRequest, FitVerdict, KvQuant};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;
