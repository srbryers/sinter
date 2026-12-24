//! Zero-dependency CUDA Driver API + NVRTC runtime shader compiler for Linux/NVIDIA GPUs.
//!
//! Dynamically loads `libcuda.so.1` and `libnvrtc.so` via `dlopen`/`dlsym` so a single
//! Linux binary runs across CUDA 12.x and 13.x without PyTorch or Python dependencies,
//! mirroring `src/metal4.rs`'s runtime-compiled model-specialized megakernel architecture.

#![cfg(not(target_os = "macos"))]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::OnceLock;

use serde::Serialize;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;
pub type NvrtcProgram = *mut c_void;
pub type NvrtcResult = c_int;

const CUDA_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: NvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DEFAULT: c_uint = 0;
const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;

// CUdevice_attribute constants from cuda.h
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 95;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[allow(non_snake_case)]
struct CudaApi {
    cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemcpyDtoDAsync_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    cuModuleLoadDataEx: unsafe extern "C" fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CUresult,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, CUstream, *mut *mut c_void, *mut *mut c_void,
    ) -> CUresult,
    cuLaunchCooperativeKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, CUstream, *mut *mut c_void,
    ) -> CUresult,
    cuOccupancyMaxActiveBlocksPerMultiprocessor: unsafe extern "C" fn(*mut c_int, CUfunction, c_int, usize) -> CUresult,
    cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
}

#[allow(non_snake_case)]
struct NvrtcApi {
    nvrtcCreateProgram: unsafe extern "C" fn(
        *mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char,
    ) -> NvrtcResult,
    nvrtcCompileProgram: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    nvrtcGetProgramLogSize: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtcGetProgramLog: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtcGetPTXSize: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    nvrtcGetPTX: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    nvrtcDestroyProgram: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}
unsafe impl Send for NvrtcApi {}
unsafe impl Sync for NvrtcApi {}

fn dlopen_any(candidates: &[&str]) -> Result<*mut c_void, String> {
    let mut last_err = String::new();
    for path in candidates {
        let cstr = CString::new(*path)
            .map_err(|e| format!("invalid library path `{path}` (interior NUL): {e}"))?;
        let h = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if !h.is_null() {
            return Ok(h);
        }
        let err_ptr = unsafe { dlerror() };
        if !err_ptr.is_null() {
            last_err = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned();
        }
    }
    Err(format!("failed to load any of {:?}: {}", candidates, last_err))
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cstr = CString::new(name)
        .map_err(|e| format!("invalid symbol name `{name}` (interior NUL): {e}"))?;
    let ptr = unsafe { dlsym(handle, cstr.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol `{name}`"));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

static CUDA_API: OnceLock<Result<CudaApi, String>> = OnceLock::new();
static NVRTC_API: OnceLock<Result<NvrtcApi, String>> = OnceLock::new();

fn cuda_api() -> Result<&'static CudaApi, String> {
    CUDA_API
        .get_or_init(|| {
            let h = dlopen_any(&[
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib64/libcuda.so.1",
            ])?;
            unsafe {
                Ok(CudaApi {
                    cuInit: load_sym(h, "cuInit")?,
                    cuDeviceGetCount: load_sym(h, "cuDeviceGetCount")?,
                    cuDeviceGet: load_sym(h, "cuDeviceGet")?,
                    cuDeviceGetName: load_sym(h, "cuDeviceGetName")?,
                    cuDeviceTotalMem_v2: load_sym(h, "cuDeviceTotalMem_v2")?,
                    cuDeviceGetAttribute: load_sym(h, "cuDeviceGetAttribute")?,
                    cuDevicePrimaryCtxRetain: load_sym(h, "cuDevicePrimaryCtxRetain")?,
                    cuCtxSetCurrent: load_sym(h, "cuCtxSetCurrent")?,
                    cuCtxSynchronize: load_sym(h, "cuCtxSynchronize")?,
                    cuStreamCreate: load_sym(h, "cuStreamCreate")?,
                    cuStreamDestroy_v2: load_sym(h, "cuStreamDestroy_v2")?,
                    cuStreamSynchronize: load_sym(h, "cuStreamSynchronize")?,
                    cuMemAlloc_v2: load_sym(h, "cuMemAlloc_v2")?,
                    cuMemFree_v2: load_sym(h, "cuMemFree_v2")?,
                    cuMemsetD8Async: load_sym(h, "cuMemsetD8Async")?,
                    cuMemcpyHtoD_v2: load_sym(h, "cuMemcpyHtoD_v2")?,
                    cuMemcpyDtoH_v2: load_sym(h, "cuMemcpyDtoH_v2")?,
                    cuMemcpyDtoDAsync_v2: load_sym(h, "cuMemcpyDtoDAsync_v2")?,
                    cuModuleLoadDataEx: load_sym(h, "cuModuleLoadDataEx")?,
                    cuModuleUnload: load_sym(h, "cuModuleUnload")?,
                    cuModuleGetFunction: load_sym(h, "cuModuleGetFunction")?,
                    cuLaunchKernel: load_sym(h, "cuLaunchKernel")?,
                    cuLaunchCooperativeKernel: load_sym(h, "cuLaunchCooperativeKernel")?,
                    cuOccupancyMaxActiveBlocksPerMultiprocessor: load_sym(h, "cuOccupancyMaxActiveBlocksPerMultiprocessor")?,
                    cuEventCreate: load_sym(h, "cuEventCreate")?,
                    cuEventDestroy_v2: load_sym(h, "cuEventDestroy_v2")?,
                    cuEventRecord: load_sym(h, "cuEventRecord")?,
                    cuEventSynchronize: load_sym(h, "cuEventSynchronize")?,
                    cuEventElapsedTime: load_sym(h, "cuEventElapsedTime")?,
                    cuStreamBeginCapture_v2: load_sym(h, "cuStreamBeginCapture_v2")?,
                    cuStreamEndCapture: load_sym(h, "cuStreamEndCapture")?,
                    cuGraphInstantiateWithFlags: load_sym(h, "cuGraphInstantiateWithFlags")?,
                    cuGraphLaunch: load_sym(h, "cuGraphLaunch")?,
                    cuGraphExecDestroy: load_sym(h, "cuGraphExecDestroy")?,
                    cuGraphDestroy: load_sym(h, "cuGraphDestroy")?,
                    cuGetErrorString: load_sym(h, "cuGetErrorString")?,
                })
            }
        })
        .as_ref()
        .map_err(|e| e.clone())
}

fn nvrtc_api() -> Result<&'static NvrtcApi, String> {
    NVRTC_API
        .get_or_init(|| {
            let h = dlopen_any(&[
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "/usr/local/cuda/lib64/libnvrtc.so",
                "/usr/local/cuda-13.0/lib64/libnvrtc.so",
                "/usr/local/cuda-12/lib64/libnvrtc.so",
            ])?;
            unsafe {
                Ok(NvrtcApi {
                    nvrtcCreateProgram: load_sym(h, "nvrtcCreateProgram")?,
                    nvrtcCompileProgram: load_sym(h, "nvrtcCompileProgram")?,
                    nvrtcGetProgramLogSize: load_sym(h, "nvrtcGetProgramLogSize")?,
                    nvrtcGetProgramLog: load_sym(h, "nvrtcGetProgramLog")?,
                    nvrtcGetPTXSize: load_sym(h, "nvrtcGetPTXSize")?,
                    nvrtcGetPTX: load_sym(h, "nvrtcGetPTX")?,
                    nvrtcDestroyProgram: load_sym(h, "nvrtcDestroyProgram")?,
                })
            }
        })
        .as_ref()
        .map_err(|e| e.clone())
}

fn cu_check(api: &CudaApi, code: CUresult, op: &str) -> Result<(), String> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    let mut ptr: *const c_char = ptr::null();
    let msg = unsafe {
        if (api.cuGetErrorString)(code, &mut ptr) == CUDA_SUCCESS && !ptr.is_null() {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        } else {
            format!("CUresult({code})")
        }
    };
    Err(format!("{op} failed: {msg} (code {code})"))
}

#[derive(Debug, Clone, Serialize)]
pub struct CudaDeviceSummary {
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: i32,
    pub total_vram_mb: u64,
    pub max_threads_per_block: i32,
    pub max_shared_mem_per_block: i32,
    pub max_shared_mem_per_sm: i32,
    pub supports_cooperative_launch: bool,
}

pub struct CudaContext {
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub stream: CUstream,
    pub summary: CudaDeviceSummary,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_index: i32) -> Result<Self, String> {
        let api = cuda_api()?;
        cu_check(api, unsafe { (api.cuInit)(0) }, "cuInit")?;
        let mut count: c_int = 0;
        cu_check(api, unsafe { (api.cuDeviceGetCount)(&mut count) }, "cuDeviceGetCount")?;
        if count <= device_index {
            return Err(format!("requested CUDA device {device_index}, found {count}"));
        }
        let mut device: CUdevice = 0;
        cu_check(api, unsafe { (api.cuDeviceGet)(&mut device, device_index) }, "cuDeviceGet")?;

        let mut name_buf = [0i8; 256];
        cu_check(
            api,
            unsafe { (api.cuDeviceGetName)(name_buf.as_mut_ptr(), name_buf.len() as c_int, device) },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }.to_string_lossy().into_owned();

        let mut total_bytes: usize = 0;
        cu_check(api, unsafe { (api.cuDeviceTotalMem_v2)(&mut total_bytes, device) }, "cuDeviceTotalMem")?;

        let attr = |a: c_int| -> Result<i32, String> {
            let mut v: c_int = 0;
            cu_check(api, unsafe { (api.cuDeviceGetAttribute)(&mut v, a, device) }, "cuDeviceGetAttribute")?;
            Ok(v)
        };
        let summary = CudaDeviceSummary {
            name,
            compute_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            sm_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            total_vram_mb: (total_bytes / (1024 * 1024)) as u64,
            max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            max_shared_mem_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
            max_shared_mem_per_sm: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
            supports_cooperative_launch: attr(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)? != 0,
        };

        let mut ctx: CUcontext = ptr::null_mut();
        cu_check(api, unsafe { (api.cuDevicePrimaryCtxRetain)(&mut ctx, device) }, "cuDevicePrimaryCtxRetain")?;
        cu_check(api, unsafe { (api.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent")?;

        let mut stream: CUstream = ptr::null_mut();
        cu_check(api, unsafe { (api.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;

        Ok(Self {
            device,
            ctx,
            stream,
            summary,
        })
    }

    pub fn make_current(&self) -> Result<(), String> {
        let api = cuda_api()?;
        cu_check(api, unsafe { (api.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let api = cuda_api()?;
        cu_check(api, unsafe { (api.cuStreamSynchronize)(self.stream) }, "cuStreamSynchronize")
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let api = cuda_api()?;
        let alloc_len = bytes.max(16);
        let mut ptr_dev: CUdeviceptr = 0;
        cu_check(api, unsafe { (api.cuMemAlloc_v2)(&mut ptr_dev, alloc_len) }, "cuMemAlloc")?;
        Ok(CudaBuffer {
            ptr: ptr_dev,
            len_bytes: bytes,
        })
    }

    pub fn alloc_zeros(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let buf = self.alloc_bytes(bytes)?;
        let api = cuda_api()?;
        if bytes > 0 {
            cu_check(api, unsafe { (api.cuMemsetD8Async)(buf.ptr, 0, bytes, self.stream) }, "cuMemsetD8Async")?;
            self.synchronize()?;
        }
        Ok(buf)
    }

    /// Asynchronously zeroizes the entire GPU VRAM allocation via `cuMemsetD8Async`.
    /// Callers must call `self.synchronize()` before reassigning the slot to another tenant.
    pub fn zero_buffer_async(&self, buf: &CudaBuffer) -> Result<(), String> {
        if buf.len_bytes == 0 || buf.ptr == 0 {
            return Ok(());
        }
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe { (api.cuMemsetD8Async)(buf.ptr, 0, buf.len_bytes, self.stream) },
            "cuMemsetD8Async",
        )
    }

    pub fn alloc_from_slice<T: Copy>(&self, data: &[T]) -> Result<CudaBuffer, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = self.alloc_bytes(bytes)?;
        if bytes > 0 {
            buf.copy_from_slice(data)?;
        }
        Ok(buf)
    }

    pub fn copy_d2d_async(&self, dst: &CudaBuffer, dst_byte_off: usize, src: &CudaBuffer, src_byte_off: usize, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe {
                (api.cuMemcpyDtoDAsync_v2)(
                    dst.ptr + dst_byte_off as u64,
                    src.ptr + src_byte_off as u64,
                    bytes,
                    self.stream,
                )
            },
            "cuMemcpyDtoDAsync",
        )
    }

    pub fn compile_cu(&self, name: &str, source: &str, extra_flags: &[&str]) -> Result<CudaModule, String> {
        let nvrtc = nvrtc_api()?;
        let api = cuda_api()?;

        let c_src = CString::new(source).map_err(|_| "CUDA source contains NUL byte".to_string())?;
        let c_name = CString::new(name).map_err(|_| "module name contains NUL byte".to_string())?;
        let mut prog: NvrtcProgram = ptr::null_mut();
        let rc = unsafe {
            (nvrtc.nvrtcCreateProgram)(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, ptr::null(), ptr::null())
        };
        if rc != NVRTC_SUCCESS {
            return Err(format!("nvrtcCreateProgram failed ({rc})"));
        }

        let arch_flag = format!("--gpu-architecture=compute_{}{}", self.summary.compute_major, self.summary.compute_minor);
        let mut owned_flags = vec![
            arch_flag,
            "-I/usr/local/cuda/include".to_string(),
            "--std=c++17".to_string(),
            "--use_fast_math".to_string(),
        ];
        if std::path::Path::new("/usr/local/cuda/include/cccl").exists() {
            owned_flags.push("-I/usr/local/cuda/include/cccl".to_string());
        }
        for f in extra_flags {
            owned_flags.push((*f).to_string());
        }
        let c_flags: Vec<CString> = owned_flags
            .iter()
            .map(|s| CString::new(s.as_str()).map_err(|e| format!("invalid NVRTC flag `{s}`: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let ptr_flags: Vec<*const c_char> = c_flags.iter().map(|s| s.as_ptr()).collect();

        let compile_rc = unsafe { (nvrtc.nvrtcCompileProgram)(prog, ptr_flags.len() as c_int, ptr_flags.as_ptr()) };
        if compile_rc != NVRTC_SUCCESS {
            let mut log_size: usize = 0;
            unsafe { (nvrtc.nvrtcGetProgramLogSize)(prog, &mut log_size) };
            let mut log_buf = vec![0u8; log_size.max(1)];
            unsafe { (nvrtc.nvrtcGetProgramLog)(prog, log_buf.as_mut_ptr() as *mut c_char) };
            unsafe { (nvrtc.nvrtcDestroyProgram)(&mut prog) };
            let log_str = String::from_utf8_lossy(&log_buf);
            return Err(format!("NVRTC compile failed ({compile_rc}) for `{name}`:\n{log_str}"));
        }

        let mut ptx_size: usize = 0;
        let rc_sz = unsafe { (nvrtc.nvrtcGetPTXSize)(prog, &mut ptx_size) };
        if rc_sz != NVRTC_SUCCESS {
            unsafe { (nvrtc.nvrtcDestroyProgram)(&mut prog) };
            return Err(format!("nvrtcGetPTXSize failed ({rc_sz})"));
        }
        let mut ptx = vec![0u8; ptx_size];
        let rc_ptx = unsafe { (nvrtc.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut c_char) };
        unsafe { (nvrtc.nvrtcDestroyProgram)(&mut prog) };
        if rc_ptx != NVRTC_SUCCESS {
            return Err(format!("nvrtcGetPTX failed ({rc_ptx})"));
        }

        let mut module: CUmodule = ptr::null_mut();
        cu_check(
            api,
            unsafe { (api.cuModuleLoadDataEx)(&mut module, ptx.as_ptr() as *const c_void, 0, ptr::null_mut(), ptr::null_mut()) },
            "cuModuleLoadDataEx",
        )?;
        Ok(CudaModule { module })
    }

    pub fn time_gpu_ms<F>(&self, mut f: F) -> Result<f64, String>
    where
        F: FnMut() -> Result<(), String>,
    {
        let api = cuda_api()?;
        let mut ev_start: CUevent = ptr::null_mut();
        let mut ev_end: CUevent = ptr::null_mut();
        cu_check(api, unsafe { (api.cuEventCreate)(&mut ev_start, CU_EVENT_DEFAULT) }, "cuEventCreate")?;
        cu_check(api, unsafe { (api.cuEventCreate)(&mut ev_end, CU_EVENT_DEFAULT) }, "cuEventCreate")?;

        cu_check(api, unsafe { (api.cuEventRecord)(ev_start, self.stream) }, "cuEventRecord(start)")?;
        let res = f();
        cu_check(api, unsafe { (api.cuEventRecord)(ev_end, self.stream) }, "cuEventRecord(end)")?;
        cu_check(api, unsafe { (api.cuEventSynchronize)(ev_end) }, "cuEventSynchronize")?;
        let mut elapsed_ms: f32 = 0.0;
        cu_check(api, unsafe { (api.cuEventElapsedTime)(&mut elapsed_ms, ev_start, ev_end) }, "cuEventElapsedTime")?;

        unsafe {
            let _ = (api.cuEventDestroy_v2)(ev_start);
            let _ = (api.cuEventDestroy_v2)(ev_end);
        }
        res?;
        Ok(elapsed_ms as f64)
    }

    pub fn capture_graph<F>(&self, mut f: F) -> Result<CudaGraphExec, String>
    where
        F: FnMut() -> Result<(), String>,
    {
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe { (api.cuStreamBeginCapture_v2)(self.stream, CU_STREAM_CAPTURE_MODE_GLOBAL) },
            "cuStreamBeginCapture",
        )?;
        let res = f();
        let mut graph: CUgraph = ptr::null_mut();
        let end_rc = unsafe { (api.cuStreamEndCapture)(self.stream, &mut graph) };
        res?;
        cu_check(api, end_rc, "cuStreamEndCapture")?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let inst_rc = unsafe { (api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        unsafe { let _ = (api.cuGraphDestroy)(graph); }
        cu_check(api, inst_rc, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec { exec })
    }

    pub fn launch_graph(&self, graph: &CudaGraphExec) -> Result<(), String> {
        let api = cuda_api()?;
        cu_check(api, unsafe { (api.cuGraphLaunch)(graph.exec, self.stream) }, "cuGraphLaunch")
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if let Ok(api) = cuda_api() {
            unsafe {
                let _ = (api.cuCtxSynchronize)();
                if !self.stream.is_null() {
                    let _ = (api.cuStreamDestroy_v2)(self.stream);
                }
            }
        }
    }
}

pub struct CudaBuffer {
    pub ptr: CUdeviceptr,
    pub len_bytes: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn copy_from_slice<T: Copy>(&self, data: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.len_bytes {
            return Err(format!("copy_from_slice overflow: {bytes} > {}", self.len_bytes));
        }
        if bytes == 0 {
            return Ok(());
        }
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe { (api.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )
    }

    pub fn copy_to_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>, String> {
        self.copy_range_to_vec(0, count)
    }

    pub fn copy_range_to_vec<T: Copy + Default>(&self, byte_offset: usize, count: usize) -> Result<Vec<T>, String> {
        let bytes = count * std::mem::size_of::<T>();
        if byte_offset.saturating_add(bytes) > self.len_bytes {
            return Err(format!("copy_range_to_vec overflow: {} + {} > {}", byte_offset, bytes, self.len_bytes));
        }
        let mut out = vec![T::default(); count];
        if bytes > 0 {
            let api = cuda_api()?;
            cu_check(
                api,
                unsafe { (api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.ptr + byte_offset as u64, bytes) },
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    pub fn copy_from_slice_at<T: Copy>(&self, byte_offset: usize, data: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if byte_offset.saturating_add(bytes) > self.len_bytes {
            return Err(format!("copy_from_slice_at overflow: {} + {} > {}", byte_offset, bytes, self.len_bytes));
        }
        if bytes == 0 {
            return Ok(());
        }
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe { (api.cuMemcpyHtoD_v2)(self.ptr + byte_offset as u64, data.as_ptr() as *const c_void, bytes) },
            "cuMemcpyHtoD",
        )
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(api) = cuda_api() {
                unsafe {
                    let _ = (api.cuMemFree_v2)(self.ptr);
                }
            }
            self.ptr = 0;
        }
    }
}

pub struct CudaModule {
    module: CUmodule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, String> {
        let api = cuda_api()?;
        let c_name = CString::new(name).map_err(|e| format!("invalid CUDA function name `{name}`: {e}"))?;
        let mut func: CUfunction = ptr::null_mut();
        cu_check(api, unsafe { (api.cuModuleGetFunction)(&mut func, self.module, c_name.as_ptr()) }, name)?;
        Ok(CudaFunction { func })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            if let Ok(api) = cuda_api() {
                unsafe {
                    let _ = (api.cuModuleUnload)(self.module);
                }
            }
            self.module = ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
pub struct CudaFunction {
    func: CUfunction,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    pub fn max_active_blocks_per_sm(&self, block_size: u32, smem_bytes: usize) -> Result<u32, String> {
        let api = cuda_api()?;
        let mut blocks: c_int = 0;
        cu_check(
            api,
            unsafe {
                (api.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut blocks,
                    self.func,
                    block_size as c_int,
                    smem_bytes,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(blocks.max(1) as u32)
    }

    pub unsafe fn launch(
        &self,
        ctx: &CudaContext,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe {
                (api.cuLaunchKernel)(
                    self.func,
                    grid.0, grid.1, grid.2,
                    block.0, block.1, block.2,
                    smem_bytes,
                    ctx.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    pub unsafe fn launch_cooperative(
        &self,
        ctx: &CudaContext,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let api = cuda_api()?;
        cu_check(
            api,
            unsafe {
                (api.cuLaunchCooperativeKernel)(
                    self.func,
                    grid.0, grid.1, grid.2,
                    block.0, block.1, block.2,
                    smem_bytes,
                    ctx.stream,
                    params.as_mut_ptr(),
                )
            },
            "cuLaunchCooperativeKernel",
        )
    }
}

pub struct CudaGraphExec {
    exec: CUgraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            if let Ok(api) = cuda_api() {
                unsafe {
                    let _ = (api.cuGraphExecDestroy)(self.exec);
                }
            }
            self.exec = ptr::null_mut();
        }
    }
}

// ============================================================================
// CUDA Phase-0 Microbenchmark & Parity Verification Suite
// ============================================================================

const CUDA_PHASE0_SRC: &str = include_str!("../shaders/phase0.cu");

#[derive(Debug, Serialize)]
pub struct CudaVerificationCheck {
    pub name: String,
    pub max_abs_err: f64,
    pub cosine_sim: f64,
    pub passed: bool,
}

#[derive(Debug, Serialize)]
pub struct CudaPhase0Report {
    pub device: CudaDeviceSummary,
    pub checks: Vec<CudaVerificationCheck>,
    pub raw_hbm_read_gbps: f64,
    pub q4_matvec_4096x14336_ms: f64,
    pub q4_matvec_achieved_gbps: f64,
    pub dispatch_120_normal_ms: f64,
    pub dispatch_120_graph_ms: f64,
    pub dispatch_120_persistent_coop_ms: f64,
    pub persistent_vs_normal_speedup: f64,
    pub persistent_vs_graph_speedup: f64,
    pub deltanet_30layers_ms: f64,
    pub deltanet_achieved_gbps: f64,
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        let e = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | e | (frac << 13))
    }
}

fn compare_f32(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut max_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        max_err = max_err.max((xf - yf).abs());
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_err, cos)
}

pub fn run_cuda_phase0() -> Result<CudaPhase0Report, String> {
    let ctx = CudaContext::new(0)?;
    let module = ctx.compile_cu("phase0.cu", CUDA_PHASE0_SRC, &[])?;

    let fn_hbm = module.function("bench_hbm_read_u4")?;
    let fn_rms = module.function("verify_rmsnorm_f32")?;
    let fn_q4 = module.function("matvec_q4_mlx_f32")?;
    let fn_nop = module.function("dispatch_step_nop")?;
    let fn_coop = module.function("persistent_grid_barrier_bench")?;
    let fn_dn = module.function("deltanet_step_f32")?;

    let mut checks = Vec::new();

    // Check 1: RMSNorm exact FP32 parity
    {
        let n: u32 = 2048;
        let eps: f32 = 1e-6;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.137).sin()) * 1.5).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.8 + 0.4 * ((i as f32 * 0.071).cos())).collect();
        let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0f32 / (ms + eps).sqrt();
        let cpu_out: Vec<f32> = x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect();

        let d_x = ctx.alloc_from_slice(&x)?;
        let d_w = ctx.alloc_from_slice(&w)?;
        let d_out = ctx.alloc_zeros(n as usize * 4)?;
        let mut p_x = d_x.ptr;
        let mut p_w = d_w.ptr;
        let mut p_o = d_out.ptr;
        let mut p_n = n;
        let mut p_eps = eps;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
        ];
        unsafe { fn_rms.launch(&ctx, (1, 1, 1), (256, 1, 1), 0, &mut params)? };
        ctx.synchronize()?;
        let gpu_out: Vec<f32> = d_out.copy_to_vec(n as usize)?;
        let (max_err, cos) = compare_f32(&cpu_out, &gpu_out);
        checks.push(CudaVerificationCheck {
            name: "rmsnorm_f32_n2048".to_string(),
            max_abs_err: max_err,
            cosine_sim: cos,
            passed: max_err < 1e-5 && cos > 0.999999,
        });
    }

    // Check 2: MLX Q4 matvec exact parity (M=256, K=512)
    {
        let m: u32 = 256;
        let k: u32 = 512;
        let groups = (k / 64) as usize;
        let words_per_row = (k / 8) as usize;
        let mut w_q4 = vec![0u32; m as usize * words_per_row];
        let mut scales = vec![0u16; m as usize * groups];
        let mut biases = vec![0u16; m as usize * groups];
        let mut seed: u32 = 0x1234_5678;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for v in &mut w_q4 {
            *v = next_u32();
        }
        for s in &mut scales {
            let f = 0.01 + ((next_u32() & 255) as f32 / 255.0) * 0.08;
            *s = f32_to_f16_bits(f);
        }
        for b in &mut biases {
            let f = -0.3 + ((next_u32() & 255) as f32 / 255.0) * 0.6;
            *b = f32_to_f16_bits(f);
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.093).sin()) * 0.7).collect();
        let mut cpu_y = vec![0.0f32; m as usize];
        for row in 0..m as usize {
            let mut sum = 0.0f32;
            for g in 0..groups {
                let s = f16_bits_to_f32(scales[row * groups + g]);
                let b = f16_bits_to_f32(biases[row * groups + g]);
                for w_i in 0..8 {
                    let packed = w_q4[row * words_per_row + g * 8 + w_i];
                    for nib in 0..8 {
                        let q = ((packed >> (nib * 4)) & 0xf) as f32;
                        sum += (q * s + b) * x[g * 64 + w_i * 8 + nib];
                    }
                }
            }
            cpu_y[row] = sum;
        }
        let d_w = ctx.alloc_from_slice(&w_q4)?;
        let d_s = ctx.alloc_from_slice(&scales)?;
        let d_b = ctx.alloc_from_slice(&biases)?;
        let d_x = ctx.alloc_from_slice(&x)?;
        let d_y = ctx.alloc_zeros(m as usize * 4)?;
        let mut pw = d_w.ptr;
        let mut ps = d_s.ptr;
        let mut pb = d_b.ptr;
        let mut px = d_x.ptr;
        let mut py = d_y.ptr;
        let mut pm = m;
        let mut pk = k;
        let mut params = [
            &mut pw as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe { fn_q4.launch(&ctx, ((m + 3) / 4, 1, 1), (128, 1, 1), 0, &mut params)? };
        ctx.synchronize()?;
        let gpu_y: Vec<f32> = d_y.copy_to_vec(m as usize)?;
        let (max_err, cos) = compare_f32(&cpu_y, &gpu_y);
        checks.push(CudaVerificationCheck {
            name: "matvec_q4_mlx_256x512".to_string(),
            max_abs_err: max_err,
            cosine_sim: cos,
            passed: max_err < 1e-4 && cos > 0.999999,
        });
    }

    // Check 3: DeltaNet state recurrence parity (32 heads x 128 x 128)
    let deltanet_30layers_ms;
    let deltanet_achieved_gbps;
    {
        let heads: u32 = 32;
        let dim: u32 = 128;
        let state_len = (heads * dim * dim) as usize;
        let mut cpu_state: Vec<f32> = (0..state_len).map(|i| ((i as f32 * 0.013).sin()) * 0.1).collect();
        let q: Vec<f32> = (0..(heads * dim) as usize).map(|i| ((i as f32 * 0.07).cos()) * 0.25).collect();
        let k: Vec<f32> = (0..(heads * dim) as usize).map(|i| ((i as f32 * 0.11).sin()) * 0.25).collect();
        let v: Vec<f32> = (0..(heads * dim) as usize).map(|i| ((i as f32 * 0.05).cos()) * 0.5).collect();
        let decay: Vec<f32> = (0..heads as usize).map(|i| 0.90 + 0.002 * i as f32).collect();
        let beta: Vec<f32> = (0..heads as usize).map(|i| 0.15 + 0.01 * (i % 5) as f32).collect();

        let d_state = ctx.alloc_from_slice(&cpu_state)?;
        let d_q = ctx.alloc_from_slice(&q)?;
        let d_k = ctx.alloc_from_slice(&k)?;
        let d_v = ctx.alloc_from_slice(&v)?;
        let d_dec = ctx.alloc_from_slice(&decay)?;
        let d_beta = ctx.alloc_from_slice(&beta)?;
        let d_out = ctx.alloc_zeros((heads * dim) as usize * 4)?;

        // CPU reference step
        let mut cpu_out = vec![0.0f32; (heads * dim) as usize];
        for h in 0..heads as usize {
            let g = decay[h];
            let b = beta[h];
            let d = dim as usize;
            let sh = &mut cpu_state[h * d * d..(h + 1) * d * d];
            for dv in 0..d {
                let mut sk = 0.0f32;
                for dk in 0..d {
                    sh[dk * d + dv] *= g;
                    sk += sh[dk * d + dv] * k[h * d + dk];
                }
                let delta = (v[h * d + dv] - sk) * b;
                let mut yv = 0.0f32;
                for dk in 0..d {
                    sh[dk * d + dv] += k[h * d + dk] * delta;
                    yv += sh[dk * d + dv] * q[h * d + dk];
                }
                cpu_out[h * d + dv] = yv;
            }
        }

        let mut p_st = d_state.ptr;
        let mut p_q = d_q.ptr;
        let mut p_k = d_k.ptr;
        let mut p_v = d_v.ptr;
        let mut p_dec = d_dec.ptr;
        let mut p_b = d_beta.ptr;
        let mut p_o = d_out.ptr;
        let mut p_h = heads;
        let mut p_d = dim;
        let mut params = [
            &mut p_st as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_dec as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
        ];
        unsafe { fn_dn.launch(&ctx, (heads, 1, 1), (dim, 1, 1), 0, &mut params)? };
        ctx.synchronize()?;
        let gpu_out: Vec<f32> = d_out.copy_to_vec((heads * dim) as usize)?;
        let (max_err, cos) = compare_f32(&cpu_out, &gpu_out);
        checks.push(CudaVerificationCheck {
            name: "deltanet_step_32x128x128".to_string(),
            max_abs_err: max_err,
            cosine_sim: cos,
            passed: max_err < 1e-4 && cos > 0.999999,
        });

        // Benchmark 30 layers of DeltaNet state read+write (Qwen4 has 30 DN layers)
        let ms = ctx.time_gpu_ms(|| {
            for _ in 0..30 {
                unsafe { fn_dn.launch(&ctx, (heads, 1, 1), (dim, 1, 1), 0, &mut params)? };
            }
            Ok(())
        })?;
        deltanet_30layers_ms = ms;
        let bytes_moved = 30.0 * (state_len as f64 * 4.0) * 2.0; // read + write
        deltanet_achieved_gbps = (bytes_moved / 1e9) / (ms / 1000.0);
    }

    // Bench 1: Raw HBM streaming read bandwidth (512 MB buffer)
    let raw_hbm_read_gbps = {
        let bytes = 512 * 1024 * 1024usize;
        let n_u4 = (bytes / 16) as u32;
        let d_buf = ctx.alloc_zeros(bytes)?;
        let d_out = ctx.alloc_zeros(16)?;
        let mut p_d = d_buf.ptr;
        let mut p_n = n_u4;
        let mut p_o = d_out.ptr;
        let mut params = [
            &mut p_d as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
        ];
        let blocks = (ctx.summary.sm_count as u32) * 8;
        // warmup
        unsafe { fn_hbm.launch(&ctx, (blocks, 1, 1), (256, 1, 1), 0, &mut params)? };
        ctx.synchronize()?;
        let iters = 10;
        let ms = ctx.time_gpu_ms(|| {
            for _ in 0..iters {
                unsafe { fn_hbm.launch(&ctx, (blocks, 1, 1), (256, 1, 1), 0, &mut params)? };
            }
            Ok(())
        })?;
        ((bytes as f64 * iters as f64) / 1e9) / (ms / 1000.0)
    };

    // Bench 2: Large MLX 4-bit matvec (M=14336, K=4096 -> ~31.3 MB weights, typical FFN gate/up)
    let (q4_matvec_4096x14336_ms, q4_matvec_achieved_gbps) = {
        let m: u32 = 14336;
        let k: u32 = 4096;
        let groups = (k / 64) as usize;
        let words = (k / 8) as usize;
        let d_w = ctx.alloc_zeros(m as usize * words * 4)?;
        let d_s = ctx.alloc_zeros(m as usize * groups * 2)?;
        let d_b = ctx.alloc_zeros(m as usize * groups * 2)?;
        let d_x = ctx.alloc_zeros(k as usize * 4)?;
        let d_y = ctx.alloc_zeros(m as usize * 4)?;
        let mut pw = d_w.ptr;
        let mut ps = d_s.ptr;
        let mut pb = d_b.ptr;
        let mut px = d_x.ptr;
        let mut py = d_y.ptr;
        let mut pm = m;
        let mut pk = k;
        let mut params = [
            &mut pw as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        let grid = ((m + 3) / 4, 1, 1);
        unsafe { fn_q4.launch(&ctx, grid, (128, 1, 1), 0, &mut params)? };
        ctx.synchronize()?;
        let iters = 20;
        let ms = ctx.time_gpu_ms(|| {
            for _ in 0..iters {
                unsafe { fn_q4.launch(&ctx, grid, (128, 1, 1), 0, &mut params)? };
            }
            Ok(())
        })?;
        let per_call_ms = ms / iters as f64;
        let total_bytes = (m as f64 * words as f64 * 4.0) + (m as f64 * groups as f64 * 4.0);
        let gbps = (total_bytes / 1e9) / (per_call_ms / 1000.0);
        (per_call_ms, gbps)
    };

    // Bench 3: Dispatch tax across 120 layer-barriers: Normal launches vs CUDA Graph vs Cooperative Persistent Megakernel
    let (dispatch_120_normal_ms, dispatch_120_graph_ms, dispatch_120_persistent_coop_ms) = {
        let n: u32 = 4096;
        let num_barriers: u32 = 120;
        let d_buf = ctx.alloc_zeros(n as usize * 4)?;
        let mut p_buf = d_buf.ptr;
        let mut p_n = n;
        let mut p_steps = num_barriers;
        let mut params_nop = [
            &mut p_buf as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        let mut params_coop = [
            &mut p_buf as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_steps as *mut _ as *mut c_void,
        ];
        let iters = 20;

        // Normal 120 kernel launches
        let normal_ms = ctx.time_gpu_ms(|| {
            for _ in 0..iters {
                for _ in 0..num_barriers {
                    unsafe { fn_nop.launch(&ctx, (16, 1, 1), (256, 1, 1), 0, &mut params_nop)? };
                }
            }
            Ok(())
        })? / iters as f64;

        // CUDA Graph capturing 120 launches
        let graph = ctx.capture_graph(|| {
            for _ in 0..num_barriers {
                unsafe { fn_nop.launch(&ctx, (16, 1, 1), (256, 1, 1), 0, &mut params_nop)? };
            }
            Ok(())
        })?;
        ctx.launch_graph(&graph)?;
        ctx.synchronize()?;
        let graph_ms = ctx.time_gpu_ms(|| {
            for _ in 0..iters {
                ctx.launch_graph(&graph)?;
            }
            Ok(())
        })? / iters as f64;

        // Cooperative Groups Persistent Megakernel (1 launch, 120 grid.sync() barriers)
        let max_blk_per_sm = fn_coop.max_active_blocks_per_sm(256, 0)?;
        let coop_blocks = (ctx.summary.sm_count as u32 * max_blk_per_sm).min(108);
        // Verify exact count after 120 barriers!
        let d_verify = ctx.alloc_zeros(n as usize * 4)?;
        let mut pv = d_verify.ptr;
        let mut p_verify = [
            &mut pv as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_steps as *mut _ as *mut c_void,
        ];
        unsafe { fn_coop.launch_cooperative(&ctx, (coop_blocks, 1, 1), (256, 1, 1), 0, &mut p_verify)? };
        ctx.synchronize()?;
        let verify_out: Vec<f32> = d_verify.copy_to_vec(n as usize)?;
        let max_err = verify_out.iter().map(|&v| (v - num_barriers as f32).abs() as f64).fold(0.0f64, f64::max);
        checks.push(CudaVerificationCheck {
            name: format!("cooperative_grid_barrier_{num_barriers}x_{coop_blocks}blocks"),
            max_abs_err: max_err,
            cosine_sim: 1.0,
            passed: max_err == 0.0,
        });

        let coop_ms = ctx.time_gpu_ms(|| {
            for _ in 0..iters {
                unsafe { fn_coop.launch_cooperative(&ctx, (coop_blocks, 1, 1), (256, 1, 1), 0, &mut params_coop)? };
            }
            Ok(())
        })? / iters as f64;

        (normal_ms, graph_ms, coop_ms)
    };

    Ok(CudaPhase0Report {
        device: ctx.summary.clone(),
        checks,
        raw_hbm_read_gbps,
        q4_matvec_4096x14336_ms,
        q4_matvec_achieved_gbps,
        dispatch_120_normal_ms,
        dispatch_120_graph_ms,
        dispatch_120_persistent_coop_ms,
        persistent_vs_normal_speedup: dispatch_120_normal_ms / dispatch_120_persistent_coop_ms.max(1e-6),
        persistent_vs_graph_speedup: dispatch_120_graph_ms / dispatch_120_persistent_coop_ms.max(1e-6),
        deltanet_30layers_ms,
        deltanet_achieved_gbps,
    })
}
