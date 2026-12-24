pub mod fit;
pub mod hardware;
pub mod json;
pub mod model;
mod nvml;
mod platform;
mod report;

pub use fit::{Fit, Placement, Policy, Reason, check};
pub use hardware::{Cpu, Gpu, GpuKind, Hardware, Memory, Power, probe};
pub use model::{Model, Quant};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;
