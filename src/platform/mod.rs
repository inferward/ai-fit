#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "windows")]
mod windows;

#[cfg(target_os = "linux")]
pub use linux::{Library, gpus, power, ram};
#[cfg(target_os = "windows")]
pub use windows::{Library, gpus, power, ram};

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
compile_error!("ai-fit supports Windows and Linux");
