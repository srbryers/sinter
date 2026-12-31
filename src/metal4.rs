use std::cell::RefCell;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use objc2::rc::Retained;
use objc2::runtime::{Bool, ProtocolObject};
use objc2::{msg_send, sel, ClassType, Message};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer,
    MTL4CommandEncoder, MTL4CommandQueue, MTL4Compiler, MTL4CompilerDescriptor,
    MTL4ComputeCommandEncoder, MTL4ComputePipelineDescriptor, MTL4CounterHeap,
    MTL4CounterHeapDescriptor, MTL4CounterHeapType, MTL4LibraryDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4TimestampGranularity, MTL4TimestampHeapEntry,
    MTL4VisibilityOptions, MTLAllocation, MTLBarrierScope, MTLBuffer, MTLCommandBuffer,
    MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLEvent, MTLGPUFamily, MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode,
    MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor, MTLResource, MTLResourceOptions,
    MTLResourceUsage, MTLSharedEvent, MTLSize, MTLStages,
};

pub const MAX_ARG_SLOTS: usize = 24;
pub const DEFAULT_GPU_EVENT_TIMEOUT_MS: u64 = 45_000;
const MIN_GPU_EVENT_TIMEOUT_MS: u64 = 5_000;
const MAX_GPU_EVENT_TIMEOUT_MS: u64 = 300_000;

/// Resolve the `MTLSharedEvent` wait timeout in milliseconds from `SINTER_GPU_TIMEOUT_MS`
/// (defaults to 45s so long prefills / vision passes under memory pressure don't trip
/// spurious timeouts, clamped to `[5s, 300s]`).
pub fn resolve_gpu_event_timeout_ms_from(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(MIN_GPU_EVENT_TIMEOUT_MS, MAX_GPU_EVENT_TIMEOUT_MS))
        .unwrap_or(DEFAULT_GPU_EVENT_TIMEOUT_MS)
}

pub fn resolve_gpu_event_timeout_ms() -> u64 {
    let raw = std::env::var("SINTER_GPU_TIMEOUT_MS").ok();
    resolve_gpu_event_timeout_ms_from(raw.as_deref())
}

static FORCE_METAL3: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalBackend {
    Metal4,
    Metal3,
}

impl MetalBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            MetalBackend::Metal4 => "metal4",
            MetalBackend::Metal3 => "metal3",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            MetalBackend::Metal4 => "Metal 4",
            MetalBackend::Metal3 => "Metal 3 (fallback)",
        }
    }

    #[allow(dead_code)]
    pub fn is_metal3(self) -> bool {
        matches!(self, MetalBackend::Metal3)
    }
}

/// Enable or disable process-wide forced Metal 3 mode (used by `--metal3` CLI flag).
pub fn set_force_metal3(force: bool) {
    FORCE_METAL3.store(force, Ordering::Relaxed);
}

fn env_flag_enabled(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Returns true if Metal 3 fallback was forced via `--metal3` or `SINTER_METAL3=1`.
pub fn is_force_metal3() -> bool {
    FORCE_METAL3.load(Ordering::Relaxed) || env_flag_enabled("SINTER_METAL3")
}

/// Lightweight probe of which Metal backend will be selected on this machine.
pub fn detect_preferred_backend() -> MetalBackend {
    if is_force_metal3() {
        return MetalBackend::Metal3;
    }
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return MetalBackend::Metal3;
    };
    if device_supports_metal4(&device) {
        MetalBackend::Metal4
    } else {
        MetalBackend::Metal3
    }
}

fn device_supports_metal4(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    if !device.supportsFamily(MTLGPUFamily::Metal4) {
        return false;
    }
    let has_q4: Bool =
        unsafe { msg_send![device, respondsToSelector: sel!(newMTL4CommandQueue)] };
    has_q4.as_bool()
}

/// Sorted half-open address range map `[base, base + len) -> T` used by `Metal3BufferRegistry`.
#[derive(Debug, Clone)]
pub struct AddressRangeEntry<T> {
    pub base: u64,
    pub len: u64,
    pub value: T,
}

#[derive(Debug, Clone)]
pub struct AddressRangeMap<T> {
    entries: Vec<AddressRangeEntry<T>>,
}

impl<T> Default for AddressRangeMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> AddressRangeMap<T> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn insert(&mut self, base: u64, len: u64, value: T) {
        match self.entries.binary_search_by_key(&base, |e| e.base) {
            Ok(idx) => {
                self.entries[idx] = AddressRangeEntry { base, len, value };
            }
            Err(idx) => {
                self.entries.insert(idx, AddressRangeEntry { base, len, value });
            }
        }
    }

    pub fn remove_by_base(&mut self, base: u64) -> Option<T> {
        match self.entries.binary_search_by_key(&base, |e| e.base) {
            Ok(idx) => Some(self.entries.remove(idx).value),
            Err(_) => None,
        }
    }

    pub fn resolve(&self, addr: u64) -> Option<(&T, usize)> {
        let idx = self.entries.partition_point(|e| e.base <= addr);
        if idx == 0 {
            return None;
        }
        let e = &self.entries[idx - 1];
        let off = addr - e.base;
        if off < e.len {
            Some((&e.value, off as usize))
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &AddressRangeEntry<T>> {
        self.entries.iter()
    }
}

/// Tracks Metal 3 buffers by sorted `(base_gpu_addr, len)` range so `bind_addr` and indirect
/// dispatches can resolve any GPU address back to `(MTLBuffer, offset)`, and so every resident
/// buffer can be declared on a Metal 3 compute encoder via a single `useResources:count:usage:` call.
pub struct Metal3BufferRegistry {
    map: AddressRangeMap<Retained<ProtocolObject<dyn MTLBuffer>>>,
    resource_ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
}

impl Metal3BufferRegistry {
    pub fn new() -> Self {
        Self {
            map: AddressRangeMap::new(),
            resource_ptrs: Vec::new(),
        }
    }

    fn rebuild_resource_ptrs(&mut self) {
        self.resource_ptrs.clear();
        self.resource_ptrs.reserve(self.map.len());
        for e in self.map.iter() {
            let res: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*e.value);
            self.resource_ptrs.push(NonNull::from(res));
        }
    }

    pub fn insert(&mut self, buf: &ProtocolObject<dyn MTLBuffer>) {
        let base = buf.gpuAddress();
        let len = buf.length() as u64;
        self.map.insert(base, len, buf.retain());
        self.rebuild_resource_ptrs();
    }

    pub fn remove(&mut self, buf: &ProtocolObject<dyn MTLBuffer>) {
        let base = buf.gpuAddress();
        if self.map.remove_by_base(base).is_some() {
            self.rebuild_resource_ptrs();
        }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.resource_ptrs.clear();
    }

    pub fn resolve(&self, gpu_addr: u64) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)> {
        self.map
            .resolve(gpu_addr)
            .map(|(buf, off)| (buf.clone(), off))
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Declare all buffers in this registry as resident for indirect GPU-pointer dereferencing
    /// on a Metal 3 compute encoder (`useResources:count:usage:`).
    pub fn declare_all_on_encoder(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        if !self.resource_ptrs.is_empty() {
            unsafe {
                enc.useResources_count_usage(
                    NonNull::new_unchecked(self.resource_ptrs.as_ptr() as *mut _),
                    self.resource_ptrs.len(),
                    MTLResourceUsage::Read | MTLResourceUsage::Write,
                );
            }
        }
    }
}

/// Backend-agnostic residency set: wraps `MTLResidencySet` on Metal 4 and a `Metal3BufferRegistry`
/// on Metal 3 (never touching `MTLResidencySet` on macOS 14/15).
pub enum ResidencySet {
    Metal4(Retained<ProtocolObject<dyn MTLResidencySet>>),
    Metal3(Rc<RefCell<Metal3BufferRegistry>>),
}

impl ResidencySet {
    pub fn add_buffer(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        match self {
            ResidencySet::Metal4(rs) => {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf);
                rs.addAllocation(alloc);
            }
            ResidencySet::Metal3(reg) => {
                reg.borrow_mut().insert(buf);
            }
        }
    }

    pub fn remove_buffer(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        match self {
            ResidencySet::Metal4(rs) => {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf);
                rs.removeAllocation(alloc);
            }
            ResidencySet::Metal3(reg) => {
                reg.borrow_mut().remove(buf);
            }
        }
    }

    pub fn remove_all(&self) {
        match self {
            ResidencySet::Metal4(rs) => {
                rs.removeAllAllocations();
            }
            ResidencySet::Metal3(reg) => {
                reg.borrow_mut().clear();
            }
        }
    }

    pub fn commit(&self) {
        if let ResidencySet::Metal4(rs) = self {
            rs.commit();
        }
    }

    pub fn request_residency(&self) {
        if let ResidencySet::Metal4(rs) = self {
            rs.requestResidency();
        }
    }

    pub fn end_residency(&self) {
        if let ResidencySet::Metal4(rs) = self {
            rs.endResidency();
        }
    }
}

enum Metal3ArgBinding {
    Buffer(Retained<ProtocolObject<dyn MTLBuffer>>, usize),
    Address(u64),
}

pub struct Metal3ArgTable {
    slots: [Option<Metal3ArgBinding>; MAX_ARG_SLOTS],
    dirty_mask: u32,
}

impl Metal3ArgTable {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            dirty_mask: 0,
        }
    }

    fn set_buffer(&mut self, buf: &ProtocolObject<dyn MTLBuffer>, offset_bytes: u64, slot: usize) {
        debug_assert!(slot < MAX_ARG_SLOTS, "arg slot {slot} >= {MAX_ARG_SLOTS}");
        self.slots[slot] = Some(Metal3ArgBinding::Buffer(buf.retain(), offset_bytes as usize));
        self.dirty_mask |= 1u32 << slot;
    }

    fn set_address(&mut self, gpu_addr: u64, slot: usize) {
        debug_assert!(slot < MAX_ARG_SLOTS, "arg slot {slot} >= {MAX_ARG_SLOTS}");
        self.slots[slot] = Some(Metal3ArgBinding::Address(gpu_addr));
        self.dirty_mask |= 1u32 << slot;
    }

    fn clear(&mut self) {
        for s in &mut self.slots {
            *s = None;
        }
        self.dirty_mask = 0;
    }
}

/// Backend-agnostic argument table: `MTL4ArgumentTable` on Metal 4, dirty-tracked slot table on Metal 3.
pub enum ArgTable {
    Metal4(Retained<ProtocolObject<dyn MTL4ArgumentTable>>),
    Metal3(RefCell<Metal3ArgTable>),
}

impl ArgTable {
    fn clear_metal3(&self) {
        if let ArgTable::Metal3(t) = self {
            t.borrow_mut().clear();
        }
    }
}

pub struct Metal3CommandBuffer {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    residency_sets: RefCell<Vec<Rc<RefCell<Metal3BufferRegistry>>>>,
}

/// Backend-agnostic compute command buffer (`MTL4CommandBuffer` on Metal 4, `MTLCommandBuffer` on Metal 3).
pub enum ComputeCommandBuffer {
    Metal4(Retained<ProtocolObject<dyn MTL4CommandBuffer>>),
    Metal3(Metal3CommandBuffer),
}

impl ComputeCommandBuffer {
    pub fn use_residency_set(&self, rs: &ResidencySet) {
        match (self, rs) {
            (ComputeCommandBuffer::Metal4(cb4), ResidencySet::Metal4(rs4)) => {
                cb4.useResidencySet(rs4);
            }
            (ComputeCommandBuffer::Metal3(cb3), ResidencySet::Metal3(reg)) => {
                cb3.residency_sets.borrow_mut().push(Rc::clone(reg));
            }
            _ => unreachable!("Mismatched Metal backend between ComputeCommandBuffer and ResidencySet"),
        }
    }

    #[allow(non_snake_case)]
    pub fn computeCommandEncoder(&self) -> Option<ComputeEncoder> {
        match self {
            ComputeCommandBuffer::Metal4(cb4) => {
                cb4.computeCommandEncoder().map(ComputeEncoder::Metal4)
            }
            ComputeCommandBuffer::Metal3(cb3) => {
                let enc3 = cb3.cb.computeCommandEncoder()?;
                let sets = cb3.residency_sets.borrow().clone();
                for rs in &sets {
                    rs.borrow().declare_all_on_encoder(&enc3);
                }
                Some(ComputeEncoder::Metal3(Metal3ComputeEncoder {
                    enc: enc3,
                    residency_sets: sets,
                }))
            }
        }
    }
}

pub struct Metal3ComputeEncoder {
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    residency_sets: Vec<Rc<RefCell<Metal3BufferRegistry>>>,
}

impl Metal3ComputeEncoder {
    fn resolve_addr(&self, gpu_addr: u64) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)> {
        // Search in reverse so extra/staging sets (typically smaller and recently attached) are checked first.
        for rs in self.residency_sets.iter().rev() {
            if let Some(hit) = rs.borrow().resolve(gpu_addr) {
                return Some(hit);
            }
        }
        None
    }
}

/// Backend-agnostic compute command encoder matching the exact Sinter dispatch surface.
pub enum ComputeEncoder {
    Metal4(Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>),
    Metal3(Metal3ComputeEncoder),
}

impl ComputeEncoder {
    #[allow(non_snake_case)]
    pub fn setComputePipelineState(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        match self {
            ComputeEncoder::Metal4(enc4) => enc4.setComputePipelineState(pipeline),
            ComputeEncoder::Metal3(enc3) => enc3.enc.setComputePipelineState(pipeline),
        }
    }

    #[allow(non_snake_case)]
    pub fn setArgumentTable(&self, arg_table: Option<&ArgTable>) {
        match (self, arg_table) {
            (ComputeEncoder::Metal4(enc4), Some(ArgTable::Metal4(at4))) => {
                enc4.setArgumentTable(Some(&**at4));
            }
            (ComputeEncoder::Metal4(enc4), None) => {
                enc4.setArgumentTable(None);
            }
            (ComputeEncoder::Metal3(enc3), Some(ArgTable::Metal3(at3))) => {
                let mut table = at3.borrow_mut();
                let mut mask = table.dirty_mask;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    match &table.slots[slot] {
                        Some(Metal3ArgBinding::Buffer(buf, off)) => unsafe {
                            enc3.enc.setBuffer_offset_atIndex(Some(&**buf), *off, slot);
                        },
                        Some(Metal3ArgBinding::Address(addr)) => {
                            if *addr == 0 {
                                unsafe {
                                    enc3.enc.setBuffer_offset_atIndex(None, 0, slot);
                                }
                            } else if let Some((buf, off)) = enc3.resolve_addr(*addr) {
                                unsafe {
                                    enc3.enc.setBuffer_offset_atIndex(Some(&*buf), off, slot);
                                }
                            } else {
                                panic!(
                                    "Metal 3 bind_addr failed: GPU address 0x{addr:x} (slot {slot}) not found in any active ResidencySet"
                                );
                            }
                        }
                        None => {}
                    }
                }
                table.dirty_mask = 0;
            }
            (ComputeEncoder::Metal3(_), None) => {}
            _ => unreachable!("Mismatched Metal backend between ComputeEncoder and ArgTable"),
        }
    }

    #[allow(non_snake_case)]
    pub fn dispatchThreadgroups_threadsPerThreadgroup(
        &self,
        threadgroups_per_grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) {
        match self {
            ComputeEncoder::Metal4(enc4) => {
                enc4.dispatchThreadgroups_threadsPerThreadgroup(
                    threadgroups_per_grid,
                    threads_per_threadgroup,
                );
            }
            ComputeEncoder::Metal3(enc3) => {
                enc3.enc.dispatchThreadgroups_threadsPerThreadgroup(
                    threadgroups_per_grid,
                    threads_per_threadgroup,
                );
            }
        }
    }

    #[allow(non_snake_case)]
    pub unsafe fn dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
        &self,
        indirect_gpu_addr: u64,
        threads_per_threadgroup: MTLSize,
    ) {
        match self {
            ComputeEncoder::Metal4(enc4) => unsafe {
                enc4.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
                    indirect_gpu_addr,
                    threads_per_threadgroup,
                );
            },
            ComputeEncoder::Metal3(enc3) => {
                let (buf, off) = enc3.resolve_addr(indirect_gpu_addr).unwrap_or_else(|| {
                    panic!(
                        "Metal 3 indirect dispatch failed: GPU address 0x{indirect_gpu_addr:x} not found in any active ResidencySet"
                    )
                });
                unsafe {
                    enc3.enc
                        .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &buf,
                            off,
                            threads_per_threadgroup,
                        );
                }
            }
        }
    }

    #[allow(non_snake_case)]
    pub fn endEncoding(&self) {
        match self {
            ComputeEncoder::Metal4(enc4) => enc4.endEncoding(),
            ComputeEncoder::Metal3(enc3) => enc3.enc.endEncoding(),
        }
    }
}

/// Reusable low-overhead command buffer slot for hot B=1 persistent decode loops (`dense.rs`, `moe.rs`).
/// On Metal 4, reuses a pre-allocated `MTL4CommandAllocator` + `MTL4CommandBuffer` (zero regression).
/// On Metal 3, allocates a fresh single-use `MTLCommandBuffer` from `queue3`.
pub enum DecodeCommandSlot {
    Metal4 {
        allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
        cb: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    },
    Metal3,
}

impl DecodeCommandSlot {
    pub fn new(ctx: &Metal4Context, label: &str) -> Result<Self, String> {
        match ctx.backend {
            MetalBackend::Metal4 => {
                let allocator = ctx
                    .device
                    .newCommandAllocator()
                    .ok_or_else(|| format!("{label} decode newCommandAllocator failed"))?;
                let cb = ctx
                    .device
                    .newCommandBuffer()
                    .ok_or_else(|| format!("{label} decode newCommandBuffer failed"))?;
                Ok(DecodeCommandSlot::Metal4 { allocator, cb })
            }
            MetalBackend::Metal3 => Ok(DecodeCommandSlot::Metal3),
        }
    }

    pub fn begin(&self, ctx: &Metal4Context) -> Result<ComputeCommandBuffer, String> {
        if ctx.is_gpu_wedged() {
            return Err("Timed out waiting on MTLSharedEvent: GPU command queue is wedged and awaiting reload".to_string());
        }
        match (self, &ctx.residency_set) {
            (
                DecodeCommandSlot::Metal4 { allocator, cb },
                ResidencySet::Metal4(rs4),
            ) => {
                allocator.reset();
                cb.beginCommandBufferWithAllocator(allocator);
                cb.useResidencySet(rs4);
                Ok(ComputeCommandBuffer::Metal4(cb.clone()))
            }
            (DecodeCommandSlot::Metal3, ResidencySet::Metal3(_)) => ctx.new_command_buffer4(),
            _ => unreachable!("Mismatched Metal backend in DecodeCommandSlot"),
        }
    }
}

struct Metal4Handles {
    queue4: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    compiler: Retained<ProtocolObject<dyn MTL4Compiler>>,
    #[allow(dead_code)]
    counter_heap: Retained<ProtocolObject<dyn MTL4CounterHeap>>,
}

pub struct Metal4Context {
    pub backend: MetalBackend,
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    m4: Option<Metal4Handles>,
    pub queue3: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub residency_set: ResidencySet,
    residency_active: std::cell::Cell<bool>,
    pub shared_event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    pub arg_table: ArgTable,
    pub timestamp_freq: u64,
    pub persistent_api_supported: bool,
    pub profile: crate::device::DeviceProfile,
    pub gpu_cores: usize,
    pub persistent_tgs: usize,
    pub mtp_persistent_tgs: usize,
    next_event_val: u64,
    gpu_event_timeout_ms: u64,
    gpu_wedged: std::cell::Cell<bool>,
}

/// Lightweight Metal device probe used by `sinter --device` and pre-load adaptive planning
/// without allocating command queues, heaps, or residency sets (safe on macOS 14/15 Metal 3).
pub fn probe_device_profile() -> Result<crate::device::DeviceProfile, String> {
    let device = MTLCreateSystemDefaultDevice()
        .ok_or_else(|| "MTLCreateSystemDefaultDevice returned None".to_string())?;
    let supports_metal4 = !is_force_metal3() && device_supports_metal4(&device);
    let persistent_api_supported = if supports_metal4 {
        let probe = MTL4ComputePipelineDescriptor::new();
        let has_persist: Bool = unsafe {
            msg_send![&*probe, respondsToSelector: sel!(setOptimizeForPersistentKernel:)]
        };
        let has_fp: Bool = unsafe {
            msg_send![&*probe, respondsToSelector: sel!(setForwardProgressUsage:)]
        };
        has_persist.as_bool() && has_fp.as_bool()
    } else {
        false
    };
    Ok(crate::device::DeviceProfile::detect(
        &device,
        supports_metal4,
        persistent_api_supported,
    ))
}

#[derive(Debug, Clone)]
pub struct DeviceSummary {
    pub name: String,
    pub backend: MetalBackend,
    pub supports_apple9: bool,
    pub supports_metal4: bool,
    pub working_set_mb: u64,
    pub timestamp_freq_hz: u64,
    pub persistent_api_supported: bool,
}

impl Metal4Context {
    pub fn new() -> Result<Self, String> {
        Self::new_with_mode(is_force_metal3())
    }

    pub fn new_with_mode(force_metal3: bool) -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "MTLCreateSystemDefaultDevice returned None".to_string())?;

        let queue3 = device
            .newCommandQueue()
            .ok_or_else(|| "newCommandQueue (Metal 3 baseline) failed".to_string())?;

        let shared_event = device
            .newSharedEvent()
            .ok_or_else(|| "newSharedEvent failed".to_string())?;

        let supports_metal4 = !force_metal3 && device_supports_metal4(&device);
        let mut profile = crate::device::DeviceProfile::detect(&device, supports_metal4, false);
        let gpu_cores = profile.gpu_cores;
        let mut persistent_tgs = profile.recommended_target_tgs;
        let mut mtp_persistent_tgs = profile.recommended_mtp_tgs;
        if let Ok(val) = std::env::var("SINTER_PERSISTENT_TGS") {
            if let Ok(n) = val.trim().parse::<usize>() {
                let clamped = (n & !1).max(8);
                persistent_tgs = clamped;
                mtp_persistent_tgs = clamped.saturating_sub(4).max(8);
            }
        }

        // Try Metal 4 first unless forced to Metal 3 or Metal 4 is unavailable (macOS 14/15).
        if supports_metal4 {
            if let Some(queue4) = device.newMTL4CommandQueue() {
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

                let ch_desc = MTL4CounterHeapDescriptor::new();
                ch_desc.setType(MTL4CounterHeapType::Timestamp);
                unsafe {
                    ch_desc.setCount(8);
                }
                let counter_heap = device
                    .newCounterHeapWithDescriptor_error(&ch_desc)
                    .map_err(|e| format!("newCounterHeapWithDescriptor failed: {e:?}"))?;

                let at_desc = MTL4ArgumentTableDescriptor::new();
                at_desc.setMaxBufferBindCount(MAX_ARG_SLOTS);
                let arg_table = device
                    .newArgumentTableWithDescriptor_error(&at_desc)
                    .map_err(|e| format!("newArgumentTableWithDescriptor failed: {e:?}"))?;

                let has_ts_freq: Bool = unsafe {
                    msg_send![&*device, respondsToSelector: sel!(queryTimestampFrequency)]
                };
                let timestamp_freq = if has_ts_freq.as_bool() {
                    device.queryTimestampFrequency()
                } else {
                    0
                };

                // Probe macOS 27.0 persistent-kernel descriptor selectors
                let probe = MTL4ComputePipelineDescriptor::new();
                let has_persist: Bool = unsafe {
                    msg_send![&*probe, respondsToSelector: sel!(setOptimizeForPersistentKernel:)]
                };
                let has_fp: Bool = unsafe {
                    msg_send![&*probe, respondsToSelector: sel!(setForwardProgressUsage:)]
                };
                let persistent_api_supported = has_persist.as_bool() && has_fp.as_bool();
                profile.persistent_api_supported = persistent_api_supported;

                return Ok(Self {
                    backend: MetalBackend::Metal4,
                    device,
                    m4: Some(Metal4Handles {
                        queue4,
                        allocator,
                        compiler,
                        counter_heap,
                    }),
                    queue3,
                    residency_set: ResidencySet::Metal4(residency_set),
                    residency_active: std::cell::Cell::new(false),
                    shared_event,
                    arg_table: ArgTable::Metal4(arg_table),
                    timestamp_freq,
                    persistent_api_supported,
                    profile,
                    gpu_cores,
                    persistent_tgs,
                    mtp_persistent_tgs,
                    next_event_val: 0,
                    gpu_event_timeout_ms: resolve_gpu_event_timeout_ms(),
                    gpu_wedged: std::cell::Cell::new(false),
                });
            }
        }

        // Metal 3 automatic fallback (macOS 14/15) or forced `--metal3` / `SINTER_METAL3=1`.
        // Never calls any MTL4* or MTLResidencySet API!
        profile.supports_metal4 = false;
        profile.supports_tensor_ops = false;
        Ok(Self {
            backend: MetalBackend::Metal3,
            device,
            m4: None,
            queue3,
            residency_set: ResidencySet::Metal3(Rc::new(RefCell::new(Metal3BufferRegistry::new()))),
            residency_active: std::cell::Cell::new(false),
            shared_event,
            arg_table: ArgTable::Metal3(RefCell::new(Metal3ArgTable::new())),
            timestamp_freq: 0,
            persistent_api_supported: false,
            profile,
            gpu_cores,
            persistent_tgs,
            mtp_persistent_tgs,
            next_event_val: 0,
            gpu_event_timeout_ms: resolve_gpu_event_timeout_ms(),
            gpu_wedged: std::cell::Cell::new(false),
        })
    }

    pub fn summary(&self) -> DeviceSummary {
        DeviceSummary {
            name: self.device.name().to_string(),
            backend: self.backend,
            supports_apple9: self.device.supportsFamily(MTLGPUFamily::Apple9),
            supports_metal4: device_supports_metal4(&self.device),
            working_set_mb: self.device.recommendedMaxWorkingSetSize() / (1024 * 1024),
            timestamp_freq_hz: self.timestamp_freq,
            persistent_api_supported: self.persistent_api_supported,
        }
    }

    fn make_compile_options() -> Retained<MTLCompileOptions> {
        let opts = MTLCompileOptions::new();
        // `mathMode` / `mathFloatingPointFunctions` were introduced in macOS 15; fall back to
        // `fastMathEnabled` on macOS 14 so we never hit an unrecognized selector.
        let has_math_mode: Bool =
            unsafe { msg_send![&*opts, respondsToSelector: sel!(setMathMode:)] };
        if has_math_mode.as_bool() {
            opts.setMathMode(MTLMathMode::Fast);
            let has_fp_funcs: Bool = unsafe {
                msg_send![&*opts, respondsToSelector: sel!(setMathFloatingPointFunctions:)]
            };
            if has_fp_funcs.as_bool() {
                opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
            }
        } else {
            #[allow(deprecated)]
            opts.setFastMathEnabled(true);
        }
        opts
    }

    pub fn compile_library(
        &self,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
        let opts = Self::make_compile_options();
        let ns_src = NSString::from_str(source);
        if let Some(ref m4) = self.m4 {
            let lib_desc = MTL4LibraryDescriptor::new();
            lib_desc.setSource(Some(&ns_src));
            lib_desc.setOptions(Some(&opts));
            m4.compiler
                .newLibraryWithDescriptor_error(&lib_desc)
                .map_err(|e| format!("Shader compile failed: {e:?}"))
        } else {
            self.device
                .newLibraryWithSource_options_error(&ns_src, Some(&opts))
                .map_err(|e| format!("Shader compile failed (Metal 3): {e:?}"))
        }
    }

    pub fn make_pipeline(
        &self,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
        persistent: bool,
        required_tg_threads: Option<usize>,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let ns_name = NSString::from_str(name);
        if let Some(ref m4) = self.m4 {
            let fn_desc = MTL4LibraryFunctionDescriptor::new();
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

            m4.compiler
                .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&pipe_desc, None)
                .map_err(|e| format!("Pipeline build failed for `{name}`: {e:?}"))
        } else {
            let func = library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| format!("Metal function `{name}` not found in library"))?;
            let pipe_desc = MTLComputePipelineDescriptor::new();
            pipe_desc.setComputeFunction(Some(&func));
            unsafe {
                pipe_desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
            }
            if let Some(t) = required_tg_threads {
                // `requiredThreadsPerThreadgroup` was introduced in macOS 26.
                let has_req: Bool = unsafe {
                    msg_send![&*pipe_desc, respondsToSelector: sel!(setRequiredThreadsPerThreadgroup:)]
                };
                if has_req.as_bool() {
                    pipe_desc.setRequiredThreadsPerThreadgroup(mtl_size(t, 1, 1));
                }
            }
            self.device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &pipe_desc,
                    MTLPipelineOption::None,
                    None,
                )
                .map_err(|e| format!("Pipeline build failed (Metal 3) for `{name}`: {e:?}"))
        }
    }

    #[allow(dead_code)]
    pub fn register_buffer(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.residency_set.add_buffer(buf);
    }

    pub fn alloc_shared(
        &self,
        bytes: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes"))?;
        self.residency_set.add_buffer(&buf);
        Ok(buf)
    }

    pub fn alloc_private(
        &self,
        bytes: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes private"))?;
        self.residency_set.add_buffer(&buf);
        Ok(buf)
    }

    pub fn alloc_shared_untracked(
        &self,
        bytes: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Failed to allocate {bytes} bytes staging"))
    }

    pub fn new_residency_set(&self, cap: usize) -> Result<ResidencySet, String> {
        match self.backend {
            MetalBackend::Metal4 => {
                let rs_desc = MTLResidencySetDescriptor::new();
                unsafe {
                    rs_desc.setInitialCapacity(cap);
                }
                let rs = self
                    .device
                    .newResidencySetWithDescriptor_error(&rs_desc)
                    .map_err(|e| format!("newResidencySetWithDescriptor failed: {e:?}"))?;
                Ok(ResidencySet::Metal4(rs))
            }
            MetalBackend::Metal3 => Ok(ResidencySet::Metal3(Rc::new(RefCell::new(
                Metal3BufferRegistry::new(),
            )))),
        }
    }

    pub fn alloc_shared_zeroed(
        &self,
        bytes: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
        let buf = self.alloc_shared(bytes)?;
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes);
        }
        Ok(buf)
    }

    pub fn commit_residency(&self) {
        self.residency_set.commit();
        if !self.residency_active.replace(true) {
            self.residency_set.request_residency();
        }
    }

    #[allow(dead_code)]
    pub fn remove_from_residency(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.residency_set.remove_buffer(buf);
    }

    pub fn reset_residency(&self) {
        self.residency_set.remove_all();
        self.residency_set.commit();
        if self.residency_active.replace(false) {
            self.residency_set.end_residency();
        }
        self.arg_table.clear_metal3();
    }

    pub fn is_gpu_wedged(&self) -> bool {
        self.gpu_wedged.get()
    }

    fn format_timeout_error(&self) -> String {
        let secs = self.gpu_event_timeout_ms.div_ceil(1000);
        format!("Timed out waiting on MTLSharedEvent ({secs}s)")
    }

    pub fn new_command_buffer4(&self) -> Result<ComputeCommandBuffer, String> {
        if self.is_gpu_wedged() {
            return Err("Timed out waiting on MTLSharedEvent: GPU command queue is wedged and awaiting reload".to_string());
        }
        if let (Some(m4), ResidencySet::Metal4(rs4)) = (&self.m4, &self.residency_set) {
            m4.allocator.reset();
            let cb = self
                .device
                .newCommandBuffer()
                .ok_or_else(|| "newCommandBuffer failed".to_string())?;
            cb.beginCommandBufferWithAllocator(&m4.allocator);
            cb.useResidencySet(rs4);
            Ok(ComputeCommandBuffer::Metal4(cb))
        } else if let ResidencySet::Metal3(ref reg) = self.residency_set {
            let cb = self
                .queue3
                .commandBuffer()
                .ok_or_else(|| "Metal 3 commandBuffer failed".to_string())?;
            Ok(ComputeCommandBuffer::Metal3(Metal3CommandBuffer {
                cb,
                residency_sets: RefCell::new(vec![Rc::clone(reg)]),
            }))
        } else {
            unreachable!("Mismatched Metal backend state in Metal4Context")
        }
    }

    pub fn new_command_buffer4_with_extra_residency(
        &self,
        extra_rs: &ResidencySet,
    ) -> Result<ComputeCommandBuffer, String> {
        let cb = self.new_command_buffer4()?;
        cb.use_residency_set(extra_rs);
        Ok(cb)
    }

    pub fn submit_and_wait4(&mut self, cb: &ComputeCommandBuffer) -> Result<(), String> {
        let target = self.submit_async4(cb);
        let ok = self
            .shared_event
            .waitUntilSignaledValue_timeoutMS(target, self.gpu_event_timeout_ms);
        if !ok {
            self.gpu_wedged.set(true);
            return Err(self.format_timeout_error());
        }
        Ok(())
    }

    /// Commit command buffer and signal shared event asynchronously, returning the target event value.
    pub fn submit_async4(&mut self, cb: &ComputeCommandBuffer) -> u64 {
        self.next_event_val += 1;
        let target = self.next_event_val;
        let event_obj: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event);
        match (cb, &self.m4) {
            (ComputeCommandBuffer::Metal4(cb4), Some(m4)) => {
                cb4.endCommandBuffer();
                let mut ptr = NonNull::from(&**cb4);
                let ptr_ptr = NonNull::from(&mut ptr);
                unsafe {
                    m4.queue4.commit_count(ptr_ptr, 1);
                }
                m4.queue4.signalEvent_value(event_obj, target);
            }
            (ComputeCommandBuffer::Metal3(cb3), None) => {
                cb3.cb.encodeSignalEvent_value(event_obj, target);
                cb3.cb.commit();
                self.arg_table.clear_metal3();
            }
            _ => unreachable!("Mismatched Metal backend in submit_async4"),
        }
        target
    }

    pub fn is_event_done(&self, target: u64) -> bool {
        self.shared_event.signaledValue() >= target
    }

    pub fn wait_event4_fast(&self, target: u64) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        while self.shared_event.signaledValue() < target {
            if t0.elapsed().as_millis() >= 8 {
                let ok = self
                    .shared_event
                    .waitUntilSignaledValue_timeoutMS(target, self.gpu_event_timeout_ms);
                if !ok {
                    self.gpu_wedged.set(true);
                    return Err(self.format_timeout_error());
                }
                break;
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    /// Low-latency submit+wait for short B=1 decode steps: polls MTLSharedEvent for up to 8ms
    /// to avoid macOS Mach kernel wakeup jitter (~0.15-0.30 ms/tok), then sleeps if longer.
    pub fn submit_and_wait4_fast(&mut self, cb: &ComputeCommandBuffer) -> Result<(), String> {
        let target = self.submit_async4(cb);
        self.wait_event4_fast(target)
    }

    pub fn bind_buf(&self, buf: &ProtocolObject<dyn MTLBuffer>, offset_bytes: u64, slot: usize) {
        match &self.arg_table {
            ArgTable::Metal4(at4) => unsafe {
                at4.setAddress_atIndex(buf.gpuAddress() + offset_bytes, slot);
            },
            ArgTable::Metal3(at3) => {
                at3.borrow_mut().set_buffer(buf, offset_bytes, slot);
            }
        }
    }

    pub fn bind_addr(&self, gpu_addr: u64, slot: usize) {
        match &self.arg_table {
            ArgTable::Metal4(at4) => unsafe {
                at4.setAddress_atIndex(gpu_addr, slot);
            },
            ArgTable::Metal3(at3) => {
                at3.borrow_mut().set_address(gpu_addr, slot);
            }
        }
    }

    #[allow(dead_code)]
    pub fn write_timestamp(&self, enc: &ComputeEncoder, index: usize) {
        if let (ComputeEncoder::Metal4(enc4), Some(m4)) = (enc, &self.m4) {
            unsafe {
                enc4.writeTimestampWithGranularity_intoHeap_atIndex(
                    MTL4TimestampGranularity::Precise,
                    &m4.counter_heap,
                    index,
                );
            }
        }
    }

    #[allow(dead_code)]
    pub fn invalidate_timestamps(&self, count: usize) {
        if let Some(ref m4) = self.m4 {
            unsafe {
                m4.counter_heap
                    .invalidateCounterRange(NSRange::new(0, count));
            }
        }
    }

    #[allow(dead_code)]
    pub fn gpu_elapsed_ms(&self, start_idx: usize, end_idx: usize) -> Option<f64> {
        let m4 = self.m4.as_ref()?;
        let range = NSRange::new(0, end_idx + 1);
        let nsdata = unsafe { m4.counter_heap.resolveCounterRange(range) }?;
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

    pub fn barrier_dispatch(&self, enc: &ComputeEncoder) {
        match enc {
            ComputeEncoder::Metal4(enc4) => {
                enc4.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                    MTLStages::Dispatch,
                    MTLStages::Dispatch,
                    MTL4VisibilityOptions::Device,
                );
            }
            ComputeEncoder::Metal3(enc3) => {
                enc3.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }
    }

    pub fn new_command_buffer3(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, String> {
        self.queue3
            .commandBuffer()
            .ok_or_else(|| "Metal 3 commandBuffer failed".to_string())
    }
}

impl Drop for Metal4Context {
    fn drop(&mut self) {
        self.reset_residency();
        if let (Some(m4), ResidencySet::Metal4(rs4)) = (&self.m4, &self.residency_set) {
            m4.queue4.removeResidencySet(rs4);
            if !self.is_gpu_wedged() {
                m4.allocator.reset();
            }
        }
    }
}

pub fn mtl_size(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

#[allow(clippy::mut_from_ref)]
pub fn buf_slice_mut<T>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &mut [T] {
    let ptr = buf.contents().as_ptr() as *mut T;
    unsafe { std::slice::from_raw_parts_mut(ptr, count) }
}

pub fn buf_slice<T>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> &[T] {
    let ptr = buf.contents().as_ptr() as *const T;
    unsafe { std::slice::from_raw_parts(ptr, count) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_range_map_resolves_offsets_and_bounds() {
        let mut map = AddressRangeMap::new();
        assert_eq!(map.resolve(0x1000), None);

        // Insert out-of-order and adjacent ranges to exercise sorting & binary search.
        map.insert(0x3000, 0x400, "buf_c");
        map.insert(0x1000, 0x1000, "buf_a");
        map.insert(0x2000, 0x800, "buf_b"); // adjacent to buf_a

        // Below lowest base
        assert_eq!(map.resolve(0x0FFF), None);

        // Exact base, interior, and last valid byte of buf_a
        assert_eq!(map.resolve(0x1000), Some((&"buf_a", 0)));
        assert_eq!(map.resolve(0x1234), Some((&"buf_a", 0x234)));
        assert_eq!(map.resolve(0x1FFF), Some((&"buf_a", 0xFFF)));

        // Exact boundary belongs to adjacent buf_b (not buf_a)
        assert_eq!(map.resolve(0x2000), Some((&"buf_b", 0)));
        assert_eq!(map.resolve(0x27FF), Some((&"buf_b", 0x7FF)));

        // Gap between buf_b end (0x2800) and buf_c start (0x3000)
        assert_eq!(map.resolve(0x2800), None);
        assert_eq!(map.resolve(0x2FFF), None);

        // buf_c and past end
        assert_eq!(map.resolve(0x3000), Some((&"buf_c", 0)));
        assert_eq!(map.resolve(0x33FF), Some((&"buf_c", 0x3FF)));
        assert_eq!(map.resolve(0x3400), None);

        // Removal & re-lookup
        assert_eq!(map.remove_by_base(0x2000), Some("buf_b"));
        assert_eq!(map.resolve(0x2000), None);
        assert_eq!(map.resolve(0x1FFF), Some((&"buf_a", 0xFFF)));
        assert_eq!(map.resolve(0x3000), Some((&"buf_c", 0)));

        // Replace existing base
        map.insert(0x1000, 0x200, "buf_a_new");
        assert_eq!(map.resolve(0x1100), Some((&"buf_a_new", 0x100)));
        assert_eq!(map.resolve(0x1200), None);

        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.resolve(0x1000), None);
    }

    #[test]
    fn metal3_buffer_registry_resolves_real_metal_buffers() {
        let ctx = Metal4Context::new_with_mode(true).expect("Metal 3 context");
        assert_eq!(ctx.backend, MetalBackend::Metal3);

        let b1 = ctx.alloc_shared(4096).expect("alloc b1");
        let b2 = ctx.alloc_private(8192).expect("alloc b2");
        let b3 = ctx.alloc_shared_untracked(2048).expect("alloc b3");
        ctx.register_buffer(&b3);
        let a1 = b1.gpuAddress();
        let a2 = b2.gpuAddress();
        let a3 = b3.gpuAddress();

        let ResidencySet::Metal3(ref reg) = ctx.residency_set else {
            panic!("Expected Metal3 ResidencySet");
        };
        {
            let r = reg.borrow();
            let (resolved1, off1) = r.resolve(a1 + 256).expect("resolve b1 + 256");
            assert_eq!(resolved1.gpuAddress(), a1);
            assert_eq!(off1, 256);

            let (resolved2, off2) = r.resolve(a2 + 4096).expect("resolve b2 + 4096");
            assert_eq!(resolved2.gpuAddress(), a2);
            assert_eq!(off2, 4096);

            let (resolved3, off3) = r.resolve(a3 + 1024).expect("resolve b3 + 1024");
            assert_eq!(resolved3.gpuAddress(), a3);
            assert_eq!(off3, 1024);

            assert!(r.resolve(a1 + 4096).is_none() || r.resolve(a1 + 4096).unwrap().0.gpuAddress() != a1);
            assert!(r.resolve(0).is_none());
        }

        ctx.remove_from_residency(&b1);
        assert!(reg.borrow().resolve(a1).is_none());
        assert!(reg.borrow().resolve(a2 + 16).is_some());
    }

    #[test]
    fn gpu_event_timeout_parses_and_clamps_bounds() {
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(None),
            DEFAULT_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some("not-a-number")),
            DEFAULT_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some("100")),
            MIN_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some("5000")),
            MIN_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some(" 12000 ")),
            12_000
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some("300000")),
            MAX_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(
            resolve_gpu_event_timeout_ms_from(Some("9999999")),
            MAX_GPU_EVENT_TIMEOUT_MS
        );
        assert_eq!(resolve_gpu_event_timeout_ms_from(Some("60000")), 60_000);
    }

    #[test]
    fn wedged_context_refuses_new_command_buffer_before_allocator_reset() {
        let ctx = Metal4Context::new().expect("Metal context");
        let slot = DecodeCommandSlot::new(&ctx, "test-wedge").expect("DecodeCommandSlot");
        assert!(!ctx.is_gpu_wedged());
        ctx.gpu_wedged.set(true);
        assert!(ctx.is_gpu_wedged());
        let err = ctx
            .new_command_buffer4()
            .err()
            .expect("wedged context must fail closed");
        assert!(err.contains("MTLSharedEvent"), "unexpected error: {err}");
        let slot_err = slot
            .begin(&ctx)
            .err()
            .expect("wedged decode slot must fail closed");
        assert!(
            slot_err.contains("MTLSharedEvent"),
            "unexpected slot error: {slot_err}"
        );
    }
}
