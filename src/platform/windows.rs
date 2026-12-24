use std::ffi::{CStr, c_char, c_void};
use std::mem::{size_of, zeroed};
use std::ptr::null_mut;

use crate::MIB;
use crate::hardware::{Gpu, GpuKind, Memory, Power, vendor_name};

const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
const SEGMENT_GROUP_NON_LOCAL: u32 = 1;
const STATISTICS_ADAPTER: u32 = 0;
const STATISTICS_SEGMENT: u32 = 3;
const SMALLEST_DISCRETE_VRAM: u64 = 512 * MIB;

const IID_FACTORY1: Guid = Guid(
    0x770aae78,
    0xf26f,
    0x4dba,
    [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
);
const IID_ADAPTER3: Guid = Guid(
    0x645967a4,
    0x1392,
    0x4310,
    [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
);

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

#[repr(C)]
#[derive(Clone, Copy)]
struct Luid {
    low: u32,
    high: i32,
}

#[repr(C)]
struct MemoryStatus {
    length: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended: u64,
}

#[repr(C)]
struct PowerStatus {
    ac_line: u8,
    battery_flag: u8,
    battery_percent: u8,
    saver: u8,
    life_time: u32,
    full_life_time: u32,
}

#[repr(C)]
struct AdapterDesc {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    subsys_id: u32,
    revision: u32,
    dedicated_video: usize,
    dedicated_system: usize,
    shared_system: usize,
    luid: Luid,
    flags: u32,
}

#[repr(C)]
#[derive(Default)]
struct VideoMemoryInfo {
    budget: u64,
    usage: u64,
    available_for_reservation: u64,
    reservation: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SegmentInfo {
    commit_limit: u64,
    committed: u64,
    resident: u64,
    memory: [u32; 4],
    aperture: u32,
}

#[repr(C)]
union StatisticsResult {
    segment_count: u32,
    segment: SegmentInfo,
    raw: [u64; 97],
}

#[repr(C)]
struct Statistics {
    kind: u32,
    luid: Luid,
    process: *mut c_void,
    result: StatisticsResult,
    segment_id: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Statistics>() == 0x328);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    fn GetSystemPowerStatus(status: *mut PowerStatus) -> i32;
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

#[link(name = "dxgi")]
unsafe extern "system" {
    fn CreateDXGIFactory1(iid: *const Guid, out: *mut *mut c_void) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn D3DKMTQueryStatistics(statistics: *const Statistics) -> i32;
}

pub struct Library(*mut c_void);

impl Library {
    pub fn nvml() -> Option<Self> {
        let name: Vec<u16> = "nvml.dll\0".encode_utf16().collect();
        let module =
            unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        (!module.is_null()).then(|| Self(module))
    }

    pub fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        let address = unsafe { GetProcAddress(self.0, name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { FreeLibrary(self.0) };
    }
}

struct Com(*mut c_void);

impl Com {
    fn from_raw(hr: i32, object: *mut c_void) -> Option<Self> {
        (hr >= 0 && !object.is_null()).then(|| Self(object))
    }

    unsafe fn method<F: Copy>(&self, slot: usize) -> F {
        unsafe {
            let vtable = *(self.0 as *const *const F);
            *vtable.add(slot)
        }
    }

    fn query(&self, iid: &Guid) -> Option<Com> {
        type QueryInterface =
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        let mut out = null_mut();
        let hr = unsafe { self.method::<QueryInterface>(0)(self.0, iid, &mut out) };
        Com::from_raw(hr, out)
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        type Release = unsafe extern "system" fn(*mut c_void) -> u32;
        unsafe { self.method::<Release>(2)(self.0) };
    }
}

fn factory() -> Option<Com> {
    let mut out = null_mut();
    let hr = unsafe { CreateDXGIFactory1(&IID_FACTORY1, &mut out) };
    Com::from_raw(hr, out)
}

fn adapter(factory: &Com, index: u32) -> Option<Com> {
    type EnumAdapters1 = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    let mut out = null_mut();
    let hr = unsafe { factory.method::<EnumAdapters1>(12)(factory.0, index, &mut out) };
    Com::from_raw(hr, out)
}

fn describe(adapter: &Com) -> Option<AdapterDesc> {
    type GetDesc1 = unsafe extern "system" fn(*mut c_void, *mut AdapterDesc) -> i32;
    let mut desc: AdapterDesc = unsafe { zeroed() };
    let hr = unsafe { adapter.method::<GetDesc1>(10)(adapter.0, &mut desc) };
    (hr >= 0).then_some(desc)
}

fn has_unified_memory(adapter: &Com) -> bool {
    type QueryVideoMemoryInfo =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut VideoMemoryInfo) -> i32;
    let Some(adapter) = adapter.query(&IID_ADAPTER3) else {
        return false;
    };
    let mut info = VideoMemoryInfo::default();
    let hr = unsafe {
        adapter.method::<QueryVideoMemoryInfo>(14)(adapter.0, 0, SEGMENT_GROUP_NON_LOCAL, &mut info)
    };
    hr >= 0 && info.budget == 0
}

fn statistics(kind: u32, luid: Luid, segment_id: u32) -> Option<StatisticsResult> {
    let mut query: Statistics = unsafe { zeroed() };
    query.kind = kind;
    query.luid = luid;
    query.segment_id = segment_id;
    let status = unsafe { D3DKMTQueryStatistics(&raw mut query) };
    (status >= 0).then_some(query.result)
}

fn resident_bytes(luid: Luid) -> Option<(u64, u64)> {
    let segments = unsafe { statistics(STATISTICS_ADAPTER, luid, 0)?.segment_count };
    let (mut dedicated, mut shared) = (0, 0);
    for id in 0..segments {
        let segment = unsafe { statistics(STATISTICS_SEGMENT, luid, id)?.segment };
        if segment.aperture == 0 {
            dedicated += segment.resident;
        } else {
            shared += segment.resident;
        }
    }
    Some((dedicated, shared))
}

pub fn gpus() -> Vec<Gpu> {
    let Some(factory) = factory() else {
        return Vec::new();
    };

    let mut gpus = Vec::new();
    for index in 0.. {
        let Some(adapter) = adapter(&factory, index) else {
            break;
        };
        let Some(desc) = describe(&adapter) else {
            continue;
        };
        if desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE != 0 {
            continue;
        }

        let dedicated = desc.dedicated_video as u64;
        let shared = desc.shared_system as u64;
        let integrated = dedicated < SMALLEST_DISCRETE_VRAM || has_unified_memory(&adapter);
        let used = resident_bytes(desc.luid);
        let left = |total: u64, used: u64| Memory {
            total,
            free: total.saturating_sub(used),
        };
        let end = desc.description.iter().position(|&c| c == 0);

        gpus.push(Gpu {
            name: String::from_utf16_lossy(&desc.description[..end.unwrap_or(128)]),
            vendor: vendor_name(desc.vendor_id),
            kind: if integrated {
                GpuKind::Integrated
            } else {
                GpuKind::Discrete
            },
            source: "wddm",
            vram: used.map(|(bytes, _)| left(dedicated, bytes)),
            shared: used.map(|(_, bytes)| left(shared, bytes)),
        });
    }
    gpus
}

pub fn ram() -> Option<Memory> {
    let mut status: MemoryStatus = unsafe { zeroed() };
    status.length = size_of::<MemoryStatus>() as u32;
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(Memory {
        total: status.total_phys,
        free: status.avail_phys,
    })
}

pub fn power() -> Power {
    let mut status: PowerStatus = unsafe { zeroed() };
    if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
        return Power::default();
    }
    Power {
        on_battery: status.ac_line == 0,
        battery_percent: (status.battery_percent <= 100).then_some(status.battery_percent),
        saver: status.saver == 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_statistics_agree_with_nvml() {
        let nvml = crate::nvml::gpus();
        let wddm: Vec<_> = gpus()
            .into_iter()
            .filter(|g| g.vendor == "nvidia")
            .collect();
        let ([a], [b]) = (nvml.as_slice(), wddm.as_slice()) else {
            return;
        };
        let (a, b) = (a.vram.unwrap(), b.vram.unwrap());
        println!("nvml {} MiB, wddm {} MiB", a.free / MIB, b.free / MIB);
        assert!(a.free.abs_diff(b.free) < 512 * MIB);
    }
}
