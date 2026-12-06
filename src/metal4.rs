use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::{Bool, ProtocolObject};
use objc2::{msg_send, sel, ClassType};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4Compiler, MTL4CompilerDescriptor,
    MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor, MTL4CounterHeap,
    MTL4CounterHeapDescriptor, MTL4CounterHeapType, MTL4LibraryDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4TimestampGranularity, MTL4TimestampHeapEntry,
    MTL4VisibilityOptions, MTLAllocation, MTLBuffer, MTLCommandBuffer, MTLCommandQueue,
    MTLCompileOptions, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLEvent,
    MTLGPUFamily, MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSharedEvent, MTLSize, MTLStages,
};

pub struct Metal4Context {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue4: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    pub queue3: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    pub compiler: Retained<ProtocolObject<dyn MTL4Compiler>>,
    pub residency_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    pub shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    #[allow(dead_code)]
    pub counter_heap: Retained<ProtocolObject<dyn MTL4CounterHeap>>,
    pub arg_table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    pub timestamp_freq: u64,
    pub persistent_api_supported: bool,
    pub gpu_cores: usize,
    pub persistent_tgs: usize,
    pub mtp_persistent_tgs: usize,
    next_event_val: u64,
}

/// Detect Apple Silicon GPU core count via `ioreg -rc AGXAccelerator` with safe device-name fallback.
pub fn detect_apple_gpu_cores(device_name: &str) -> usize {
    if let Ok(out) = std::process::Command::new("ioreg")
        .args(["-rc", "AGXAccelerator"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some(pos) = line.find("\"gpu-core-count\"") {
                    if let Some(eq) = line[pos..].find('=') {
                        let val_str = line[pos + eq + 1..].trim();
                        if let Ok(n) = val_str.parse::<usize>() {
                            if (8..=256).contains(&n) {
                                return n;
                            }
                        }
                    }
                }
            }
        }
    }
    let lower = device_name.to_ascii_lowercase();
    if lower.contains("ultra") {
        60
    } else if lower.contains("max") {
        32
    } else if lower.contains("pro") {
        16
    } else {
        10
    }
}

/// Compute safe persistent threadgroup counts `(target_tgs, mtp_tgs)` leaving headroom for macOS WindowServer
/// so `grid_barrier` never deadlocks on smaller Apple Silicon Macs while saturating 60-core Ultra (`112 / 108`).
pub fn recommended_persistent_tgs(gpu_cores: usize) -> (usize, usize) {
    let max_slots = gpu_cores.saturating_mul(2);
    let headroom = if gpu_cores >= 48 {
        8
    } else if gpu_cores >= 24 {
        4
    } else {
        2
    };
    let target_tgs = (max_slots.saturating_sub(headroom) & !1).max(16);
    let mtp_tgs = (target_tgs.saturating_sub(4) & !1).max(16);
    (target_tgs, mtp_tgs)
}

#[derive(Debug, Clone)]
pub struct DeviceSummary {
    pub name: String,
    pub supports_apple9: bool,
    pub supports_metal4: bool,
    pub working_set_mb: u64,
    pub timestamp_freq_hz: u64,
    pub persistent_api_supported: bool,
}

impl Metal4Context {
    pub fn new() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "MTLCreateSystemDefaultDevice returned None".to_string())?;

        if !device.supportsFamily(MTLGPUFamily::Metal4) {
            return Err("Device does not support MTLGPUFamily::Metal4".to_string());
        }

        let queue4 = device
            .newMTL4CommandQueue()
            .ok_or_else(|| "newMTL4CommandQueue failed".to_string())?;
        let queue3 = device
            .newCommandQueue()
            .ok_or_else(|| "newCommandQueue (Metal 3 baseline) failed".to_string())?;
        let allocator = device
            .newCommandAllocator()
            .ok_or_else(|| "newCommandAllocator failed".to_string())?;

        let comp_desc = MTL4CompilerDescriptor::new();
        let compiler = device
            .newCompilerWithDescriptor_error(&comp_desc)
            .map_err(|e| format!("newCompilerWithDescriptor failed: {e:?}"))?;

        let rs_desc = MTLResidencySetDescriptor::new();
        unsafe {
            rs_desc.setInitialCapacity(512);
        }
        let residency_set = device
            .newResidencySetWithDescriptor_error(&rs_desc)
            .map_err(|e| format!("newResidencySetWithDescriptor failed: {e:?}"))?;
        queue4.addResidencySet(&residency_set);

        let shared_event = device
            .newSharedEvent()
            .ok_or_else(|| "newSharedEvent failed".to_string())?;

        let ch_desc = MTL4CounterHeapDescriptor::new();
        ch_desc.setType(MTL4CounterHeapType::Timestamp);
        unsafe {
            ch_desc.setCount(8);
        }
        let counter_heap = device
            .newCounterHeapWithDescriptor_error(&ch_desc)
            .map_err(|e| format!("newCounterHeapWithDescriptor failed: {e:?}"))?;

        let at_desc = MTL4ArgumentTableDescriptor::new();
        at_desc.setMaxBufferBindCount(24);
        let arg_table = device
            .newArgumentTableWithDescriptor_error(&at_desc)
            .map_err(|e| format!("newArgumentTableWithDescriptor failed: {e:?}"))?;

        let timestamp_freq = device.queryTimestampFrequency();

        // Probe macOS 27.0 persistent-kernel descriptor selectors
        let probe = MTL4ComputePipelineDescriptor::new();
        let has_persist: Bool = unsafe {
            msg_send![&*probe, respondsToSelector: sel!(setOptimizeForPersistentKernel:)]
        };
        let has_fp: Bool = unsafe {
            msg_send![&*probe, respondsToSelector: sel!(setForwardProgressUsage:)]
        };
        let persistent_api_supported = has_persist.as_bool() && has_fp.as_bool();
        let dev_name = device.name().to_string();
        let gpu_cores = detect_apple_gpu_cores(&dev_name);
        let (mut persistent_tgs, mut mtp_persistent_tgs) = recommended_persistent_tgs(gpu_cores);
        if let Ok(val) = std::env::var("SINTER_PERSISTENT_TGS") {
            if let Ok(n) = val.trim().parse::<usize>() {
                let clamped = (n & !1).max(16);
                persistent_tgs = clamped;
                mtp_persistent_tgs = clamped.saturating_sub(4).max(16);
            }
        }

        Ok(Self {
            device,
            queue4,
            queue3,
            allocator,
            compiler,
            residency_set,
            shared_event,
            counter_heap,
            arg_table,
            timestamp_freq,
            persistent_api_supported,
            gpu_cores,
            persistent_tgs,
            mtp_persistent_tgs,
            next_event_val: 0,
        })
    }

    pub fn summary(&self) -> DeviceSummary {
        DeviceSummary {
            name: self.device.name().to_string(),
            supports_apple9: self.device.supportsFamily(MTLGPUFamily::Apple9),
            supports_metal4: self.device.supportsFamily(MTLGPUFamily::Metal4),
            working_set_mb: self.device.recommendedMaxWorkingSetSize() / (1024 * 1024),
            timestamp_freq_hz: self.timestamp_freq,
            persistent_api_supported: self.persistent_api_supported,
        }
    }

    pub fn compile_library(&self, source: &str) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Fast);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);

        let lib_desc = MTL4LibraryDescriptor::new();
        let ns_src = NSString::from_str(source);
        lib_desc.setSource(Some(&ns_src));
        lib_desc.setOptions(Some(&opts));
        self.compiler
            .newLibraryWithDescriptor_error(&lib_desc)
            .map_err(|e| format!("Shader compile failed: {e:?}"))
    }

    pub fn make_pipeline(
        &self,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
        persistent: bool,
        required_tg_threads: Option<usize>,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let fn_desc = MTL4LibraryFunctionDescriptor::new();
        let ns_name = NSString::from_str(name);
        fn_desc.setLibrary(Some(library));
        fn_desc.setName(Some(&ns_name));

        let pipe_desc = MTL4ComputePipelineDescriptor::new();
        pipe_desc.setComputeFunctionDescriptor(Some(fn_desc.as_super()));
        pipe_desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
        if let Some(t) = required_tg_threads {
            pipe_desc.setRequiredThreadsPerThreadgroup(mtl_size(t, 1, 1));
        }

        if persistent && self.persistent_api_supported {
            unsafe {
                let _: () = msg_send![&*pipe_desc, setOptimizeForPersistentKernel: Bool::YES];
                // MTLForwardProgressUsageSIMDGroupParallel = 2
                let _: () = msg_send![&*pipe_desc, setForwardProgressUsage: 2isize];
                // MTLContentionReliefAutomatic = 0
                let _: () = msg_send![&*pipe_desc, setContentionRelief: 0isize];
            }
        }

        self.compiler
            .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&pipe_desc, None)
            .map_err(|e| format!("Pipeline build failed for `{name}`: {e:?}"))
    }

    pub fn alloc_shared(&self, bytes: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes"))?;
        let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf);
        self.residency_set.addAllocation(alloc);
        Ok(buf)
    }

    pub fn alloc_private(&self, bytes: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes private"))?;
        let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf);
        self.residency_set.addAllocation(alloc);
        Ok(buf)
    }

    pub fn alloc_shared_untracked(&self, bytes: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes staging"))
    }

    pub fn new_residency_set(&self, cap: usize) -> Result<Retained<ProtocolObject<dyn MTLResidencySet>>, String> {
        let rs_desc = MTLResidencySetDescriptor::new();
        unsafe {
            rs_desc.setInitialCapacity(cap);
        }
        self.device
            .newResidencySetWithDescriptor_error(&rs_desc)
            .map_err(|e| format!("newResidencySetWithDescriptor failed: {e:?}"))
    }

    pub fn alloc_shared_zeroed(&self, bytes: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self.alloc_shared(bytes)?;
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
        }
        Ok(buf)
    }

    pub fn commit_residency(&self) {
        self.residency_set.commit();
        self.residency_set.requestResidency();
    }

    pub fn remove_from_residency(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf);
        self.residency_set.removeAllocation(alloc);
    }

    pub fn reset_residency(&self) {
        self.residency_set.removeAllAllocations();
        self.residency_set.commit();
    }

    pub fn new_command_buffer4(&self) -> Result<Retained<ProtocolObject<dyn MTL4CommandBuffer>>, String> {
        self.allocator.reset();
        let cb = self
            .device
            .newCommandBuffer()
            .ok_or_else(|| "newCommandBuffer failed".to_string())?;
        cb.beginCommandBufferWithAllocator(&self.allocator);
        cb.useResidencySet(&self.residency_set);
        Ok(cb)
    }

    pub fn new_command_buffer4_with_extra_residency(
        &self,
        extra_rs: &ProtocolObject<dyn MTLResidencySet>,
    ) -> Result<Retained<ProtocolObject<dyn MTL4CommandBuffer>>, String> {
        self.allocator.reset();
        let cb = self
            .device
            .newCommandBuffer()
            .ok_or_else(|| "newCommandBuffer failed".to_string())?;
        cb.beginCommandBufferWithAllocator(&self.allocator);
        cb.useResidencySet(&self.residency_set);
        cb.useResidencySet(extra_rs);
        Ok(cb)
    }

    pub fn submit_and_wait4(&mut self, cb: &ProtocolObject<dyn MTL4CommandBuffer>) -> Result<(), String> {
        cb.endCommandBuffer();
        let mut ptr = NonNull::from(cb);
        let ptr_ptr = NonNull::from(&mut ptr);
        unsafe {
            self.queue4.commit_count(ptr_ptr, 1);
        }
        self.next_event_val += 1;
        let event_obj: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event);
        self.queue4.signalEvent_value(event_obj, self.next_event_val);
        let ok = self
            .shared_event
            .waitUntilSignaledValue_timeoutMS(self.next_event_val, 15_000);
        if !ok {
            return Err("Timed out waiting on MTLSharedEvent (15s)".to_string());
        }
        Ok(())
    }

    /// Commit command buffer and signal shared event asynchronously, returning the target event value.
    pub fn submit_async4(&mut self, cb: &ProtocolObject<dyn MTL4CommandBuffer>) -> u64 {
        cb.endCommandBuffer();
        let mut ptr = NonNull::from(cb);
        let ptr_ptr = NonNull::from(&mut ptr);
        unsafe {
            self.queue4.commit_count(ptr_ptr, 1);
        }
        self.next_event_val += 1;
        let target = self.next_event_val;
        let event_obj: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event);
        self.queue4.signalEvent_value(event_obj, target);
        target
    }

    pub fn is_event_done(&self, target: u64) -> bool {
        self.shared_event.signaledValue() >= target
    }

    pub fn wait_event4_fast(&self, target: u64) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        while self.shared_event.signaledValue() < target {
            if t0.elapsed().as_millis() >= 8 {
                let ok = self.shared_event.waitUntilSignaledValue_timeoutMS(target, 15_000);
                if !ok {
                    return Err("Timed out waiting on MTLSharedEvent (15s)".to_string());
                }
                break;
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Low-latency submit+wait for short B=1 decode steps: polls MTLSharedEvent for up to 8ms
    /// to avoid macOS Mach kernel wakeup jitter (~0.15-0.30 ms/tok), then sleeps if longer.
    pub fn submit_and_wait4_fast(&mut self, cb: &ProtocolObject<dyn MTL4CommandBuffer>) -> Result<(), String> {
        let target = self.submit_async4(cb);
        self.wait_event4_fast(target)
    }

    pub fn bind_buf(&self, buf: &ProtocolObject<dyn MTLBuffer>, offset_bytes: u64, slot: usize) {
        unsafe {
            self.arg_table
                .setAddress_atIndex(buf.gpuAddress() + offset_bytes, slot);
        }
    }

    pub fn bind_addr(&self, gpu_addr: u64, slot: usize) {
        unsafe {
            self.arg_table.setAddress_atIndex(gpu_addr, slot);
        }
    }

    #[allow(dead_code)]
    pub fn write_timestamp(&self, enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>, index: usize) {
        unsafe {
            enc.writeTimestampWithGranularity_intoHeap_atIndex(
                MTL4TimestampGranularity::Precise,
                &self.counter_heap,
                index,
            );
        }
    }

    #[allow(dead_code)]
    pub fn invalidate_timestamps(&self, count: usize) {
        unsafe {
            self.counter_heap.invalidateCounterRange(NSRange::new(0, count));
        }
    }

    #[allow(dead_code)]
    pub fn gpu_elapsed_ms(&self, start_idx: usize, end_idx: usize) -> Option<f64> {
        let range = NSRange::new(0, end_idx + 1);
        let nsdata = unsafe { self.counter_heap.resolveCounterRange(range) }?;
        let bytes = unsafe { nsdata.as_bytes_unchecked() };
        let entry_sz = std::mem::size_of::<MTL4TimestampHeapEntry>();
        if bytes.len() < (end_idx + 1) * entry_sz || self.timestamp_freq == 0 {
            return None;
        }
        let ptr = bytes.as_ptr() as *const MTL4TimestampHeapEntry;
        let t0 = unsafe { (*ptr.add(start_idx)).timestamp };
        let t1 = unsafe { (*ptr.add(end_idx)).timestamp };
        if t1 <= t0 {
            return None;
        }
        Some(((t1 - t0) as f64) * 1000.0 / (self.timestamp_freq as f64))
    }

    pub fn barrier_dispatch(&self, enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>) {
        enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
            MTLStages::Dispatch,
            MTLStages::Dispatch,
            MTL4VisibilityOptions::Device,
        );
    }

    pub fn new_command_buffer3(&self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        self.queue3
            .commandBuffer()
            .ok_or_else(|| "Metal 3 commandBuffer failed".to_string())
    }
}

pub fn mtl_size(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

pub fn buf_slice_mut<T>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &mut [T] {
    let ptr = buf.contents().as_ptr() as *mut T;
    unsafe { std::slice::from_raw_parts_mut(ptr, count) }
}

pub fn buf_slice<T>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &[T] {
    let ptr = buf.contents().as_ptr() as *const T;
    unsafe { std::slice::from_raw_parts(ptr, count) }
}
