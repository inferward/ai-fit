use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::mem::transmute_copy;
use std::ptr::null_mut;

use crate::hardware::{Gpu, GpuKind, Memory};
use crate::platform::Library;

const SUCCESS: c_int = 0;

type Device = *mut c_void;

#[repr(C)]
#[derive(Default)]
struct MemoryInfo {
    total: u64,
    free: u64,
    used: u64,
}

struct Nvml {
    init: unsafe extern "C" fn() -> c_int,
    shutdown: unsafe extern "C" fn() -> c_int,
    count: unsafe extern "C" fn(*mut c_uint) -> c_int,
    handle: unsafe extern "C" fn(c_uint, *mut Device) -> c_int,
    name: unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int,
    memory: unsafe extern "C" fn(Device, *mut MemoryInfo) -> c_int,
    _library: Library,
}

unsafe fn bind<F>(library: &Library, name: &CStr) -> Option<F> {
    let address = library.symbol(name)?;
    Some(unsafe { transmute_copy(&address) })
}

impl Nvml {
    fn load() -> Option<Self> {
        let library = Library::nvml()?;
        unsafe {
            Some(Self {
                init: bind(&library, c"nvmlInit_v2")?,
                shutdown: bind(&library, c"nvmlShutdown")?,
                count: bind(&library, c"nvmlDeviceGetCount_v2")?,
                handle: bind(&library, c"nvmlDeviceGetHandleByIndex_v2")?,
                name: bind(&library, c"nvmlDeviceGetName")?,
                memory: bind(&library, c"nvmlDeviceGetMemoryInfo")?,
                _library: library,
            })
        }
    }

    unsafe fn device(&self, index: c_uint) -> Option<Gpu> {
        let mut device = null_mut();
        if unsafe { (self.handle)(index, &mut device) } != SUCCESS {
            return None;
        }

        let mut buf = [0 as c_char; 96];
        let named = unsafe { (self.name)(device, buf.as_mut_ptr(), buf.len() as c_uint) };
        let name = if named == SUCCESS {
            unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            "NVIDIA GPU".into()
        };

        let mut info = MemoryInfo::default();
        let vram = (unsafe { (self.memory)(device, &mut info) } == SUCCESS).then_some(Memory {
            total: info.total,
            free: info.free,
        });

        Some(Gpu {
            name,
            vendor: "nvidia",
            kind: GpuKind::Discrete,
            source: "nvml",
            vram,
            shared: None,
        })
    }
}

pub fn gpus() -> Vec<Gpu> {
    let Some(nvml) = Nvml::load() else {
        return Vec::new();
    };
    unsafe {
        if (nvml.init)() != SUCCESS {
            return Vec::new();
        }
        let mut count = 0;
        if (nvml.count)(&mut count) != SUCCESS {
            count = 0;
        }
        let gpus = (0..count).filter_map(|i| nvml.device(i)).collect();
        (nvml.shutdown)();
        gpus
    }
}
