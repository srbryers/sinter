//! Apple Silicon hardware probing and device-adaptive runtime tuning.
//!
//! Probes live Metal 4 capabilities, GPU core count, unified memory size,
//! and recommended GPU working set so `sinter` adapts automatically across
//! Apple Silicon Macs (from 8 GB Base laptops to 512 GB Ultra workstations),
//! while keeping every explicit CLI flag as a strict override.

use std::path::Path;

use objc2::msg_send;
use objc2::runtime::{Bool, ProtocolObject};
use objc2_metal::{MTLDevice, MTLGPUFamily};
use serde::Serialize;

/// Apple Silicon generation inferred from the Metal device name and GPU families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AppleChipGeneration {
    M1,
    M2,
    M3,
    M4,
    M5,
    Unknown,
}

impl AppleChipGeneration {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::M1 => "M1",
            Self::M2 => "M2",
            Self::M3 => "M3",
            Self::M4 => "M4",
            Self::M5 => "M5",
            Self::Unknown => "Apple Silicon",
        }
    }
}

/// Apple Silicon performance tier inferred from device name and GPU core count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AppleChipTier {
    Base,
    Pro,
    Max,
    Ultra,
}

impl AppleChipTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::Pro => "Pro",
            Self::Max => "Max",
            Self::Ultra => "Ultra",
        }
    }
}

/// Complete hardware profile of the host Apple Silicon Mac.
#[derive(Debug, Clone, Serialize)]
pub struct DeviceProfile {
    pub name: String,
    pub generation: AppleChipGeneration,
    pub tier: AppleChipTier,
    pub gpu_cores: usize,
    pub physical_ram_gb: u64,
    pub working_set_mb: u64,
    pub estimated_bandwidth_gb_s: u32,
    pub supports_apple9: bool,
    pub supports_metal4: bool,
    pub supports_tensor_ops: bool,
    pub persistent_api_supported: bool,
    pub recommended_target_tgs: usize,
    pub recommended_mtp_tgs: usize,
    pub recommended_prefill_chunk: usize,
    pub recommended_prefix_cache_max_gb: u64,
    pub recommended_dflash_max_verify_width: usize,
}

/// Explicit user CLI overrides. Any `Some(...)` value strictly overrides auto-tuning.
#[derive(Debug, Clone, Default)]
pub struct AdaptiveOverrides {
    pub kv_int8: Option<bool>,
    pub kv_q4: Option<bool>,
    pub max_batch: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub prefix_cache_max_gb: Option<u64>,
    pub tgs: Option<usize>,
    pub ui_friendly: bool,
}

/// Concrete device-adapted settings resolved for a specific model and context length.
#[derive(Debug, Clone, Serialize)]
pub struct AdaptivePlan {
    pub target_tgs: usize,
    pub mtp_tgs: usize,
    pub kv_int8: bool,
    pub kv_int8_auto: bool,
    pub kv_q4: bool,
    pub max_batch: usize,
    pub max_batch_auto: bool,
    pub prefill_chunk: usize,
    pub prefill_chunk_auto: bool,
    pub prefill_layers_per_cb: usize,
    pub ui_friendly: bool,
    pub prefix_cache_max_gb: u64,
    pub dflash_max_verify_width: usize,
    pub estimated_model_gpu_mb: Option<u64>,
    pub estimated_headroom_mb: Option<u64>,
    pub memory_warning: Option<String>,
}

/// Parse Apple Silicon generation from `MTLDevice::name()` (e.g. `"Apple M3 Ultra"`).
pub fn parse_chip_generation(device_name: &str) -> AppleChipGeneration {
    let upper = device_name.to_ascii_uppercase();
    for token in upper.split(|c: char| !c.is_ascii_alphanumeric()) {
        match token {
            "M1" => return AppleChipGeneration::M1,
            "M2" => return AppleChipGeneration::M2,
            "M3" => return AppleChipGeneration::M3,
            "M4" => return AppleChipGeneration::M4,
            "M5" => return AppleChipGeneration::M5,
            _ => {}
        }
    }
    AppleChipGeneration::Unknown
}

/// Infer Apple Silicon tier from device name with GPU core-count fallback.
pub fn infer_chip_tier(device_name: &str, gpu_cores: usize) -> AppleChipTier {
    let lower = device_name.to_ascii_lowercase();
    if lower.contains("ultra") || gpu_cores >= 48 {
        AppleChipTier::Ultra
    } else if lower.contains("max") || gpu_cores >= 24 {
        AppleChipTier::Max
    } else if lower.contains("pro") || gpu_cores >= 14 {
        AppleChipTier::Pro
    } else {
        AppleChipTier::Base
    }
}

/// Approximate sustained unified memory bandwidth (GB/s) for Apple Silicon tiers.
pub fn estimate_memory_bandwidth_gb_s(generation: AppleChipGeneration, tier: AppleChipTier) -> u32 {
    match (generation, tier) {
        (AppleChipGeneration::M1, AppleChipTier::Base) => 68,
        (AppleChipGeneration::M1, AppleChipTier::Pro) => 200,
        (AppleChipGeneration::M1, AppleChipTier::Max) => 400,
        (AppleChipGeneration::M1, AppleChipTier::Ultra) => 800,
        (AppleChipGeneration::M2, AppleChipTier::Base) => 100,
        (AppleChipGeneration::M2, AppleChipTier::Pro) => 200,
        (AppleChipGeneration::M2, AppleChipTier::Max) => 400,
        (AppleChipGeneration::M2, AppleChipTier::Ultra) => 800,
        (AppleChipGeneration::M3, AppleChipTier::Base) => 100,
        (AppleChipGeneration::M3, AppleChipTier::Pro) => 150,
        (AppleChipGeneration::M3, AppleChipTier::Max) => 400,
        (AppleChipGeneration::M3, AppleChipTier::Ultra) => 800,
        (AppleChipGeneration::M4, AppleChipTier::Base) => 120,
        (AppleChipGeneration::M4, AppleChipTier::Pro) => 273,
        (AppleChipGeneration::M4, AppleChipTier::Max) => 546,
        (AppleChipGeneration::M4, AppleChipTier::Ultra) => 800,
        (AppleChipGeneration::M5, AppleChipTier::Base) => 153,
        (AppleChipGeneration::M5, AppleChipTier::Pro) => 300,
        (AppleChipGeneration::M5, AppleChipTier::Max) => 600,
        (AppleChipGeneration::M5, AppleChipTier::Ultra) => 1000,
        (AppleChipGeneration::Unknown, AppleChipTier::Base) => 100,
        (AppleChipGeneration::Unknown, AppleChipTier::Pro) => 200,
        (AppleChipGeneration::Unknown, AppleChipTier::Max) => 400,
        (AppleChipGeneration::Unknown, AppleChipTier::Ultra) => 800,
    }
}

/// Detect Apple Silicon GPU core count via `/usr/sbin/ioreg -rc AGXAccelerator` with safe device-name fallback.
pub fn detect_apple_gpu_cores(device_name: &str) -> usize {
    for bin in ["/usr/sbin/ioreg", "ioreg"] {
        if let Ok(out) = std::process::Command::new(bin)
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
                                if (4..=256).contains(&n) {
                                    return n;
                                }
                            }
                        }
                    }
                }
            }
            break;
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

/// Detect total physical unified RAM in GiB via `/usr/sbin/sysctl -n hw.memsize`.
pub fn detect_physical_ram_gb(fallback_working_set_mb: u64) -> u64 {
    for bin in ["/usr/sbin/sysctl", "sysctl"] {
        if let Ok(out) = std::process::Command::new(bin)
            .args(["-n", "hw.memsize"])
            .output()
        {
            if out.status.success() {
                if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    let gb = bytes / (1024 * 1024 * 1024);
                    if gb >= 4 {
                        return gb;
                    }
                }
            }
            break;
        }
    }
    // macOS defaults recommendedMaxWorkingSetSize to ~67–75% of physical RAM
    ((fallback_working_set_mb as f64 / 1024.0) / 0.70).round().max(8.0) as u64
}

/// Compute safe persistent threadgroup counts `(target_tgs, mtp_tgs)` leaving headroom for macOS WindowServer
/// so `grid_barrier` never deadlocks on smaller Apple Silicon Macs while saturating 60-core Ultra (`112 / 108`).
pub fn recommended_persistent_tgs(gpu_cores: usize) -> (usize, usize) {
    let max_slots = gpu_cores.saturating_mul(2);
    let headroom = if gpu_cores >= 48 {
        8
    } else if gpu_cores >= 24 {
        4
    } else if gpu_cores >= 12 {
        2
    } else {
        // Leave slightly tighter occupancy headroom on 7–10 core base laptops
        2
    };
    let floor = if gpu_cores <= 8 { 8 } else { 16 };
    let target_tgs = (max_slots.saturating_sub(headroom) & !1).max(floor);
    let mtp_tgs = (target_tgs.saturating_sub(4) & !1).max(floor);
    (target_tgs, mtp_tgs)
}

/// Scale persistent threadgroup counts down by ~25% in `--ui-friendly` mode so macOS WindowServer
/// keeps responsive cursor movement and desktop compositing headroom while Sinter is generating.
pub fn ui_friendly_persistent_tgs(target_tgs: usize, mtp_tgs: usize) -> (usize, usize) {
    let floor = if target_tgs <= 16 { 8 } else { 16 };
    let scaled_target = (((target_tgs.saturating_mul(3)) / 4) & !3).max(floor);
    let scaled_mtp = (((mtp_tgs.saturating_mul(3)) / 4) & !1)
        .min(scaled_target)
        .max(floor);
    (scaled_target, scaled_mtp)
}

/// Recommended prefill chunk size balancing peak MMA throughput against macOS UI responsiveness & scratch RAM.
pub fn recommended_prefill_chunk(gpu_cores: usize, working_set_mb: u64) -> usize {
    if gpu_cores <= 12 || working_set_mb < 16_384 {
        256
    } else if gpu_cores <= 24 || working_set_mb < 32_768 {
        512
    } else {
        1024
    }
}

/// Recommended persistent disk prefix cache budget (GB) scaled to host RAM.
pub fn recommended_prefix_cache_max_gb(physical_ram_gb: u64) -> u64 {
    if physical_ram_gb <= 16 {
        2
    } else if physical_ram_gb <= 36 {
        4
    } else if physical_ram_gb <= 96 {
        8
    } else {
        16
    }
}

/// Recommended maximum DFlash2 verify width for the host's cache/bandwidth tier.
pub fn recommended_dflash_max_verify_width(tier: AppleChipTier) -> usize {
    match tier {
        AppleChipTier::Base => 4,
        AppleChipTier::Pro => 6,
        AppleChipTier::Max | AppleChipTier::Ultra => 8,
    }
}

impl DeviceProfile {
    /// Construct a `DeviceProfile` from raw hardware parameters (used by live detection and unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn from_hardware(
        name: impl Into<String>,
        gpu_cores: usize,
        physical_ram_gb: u64,
        working_set_mb: u64,
        supports_apple9: bool,
        supports_metal4: bool,
        supports_tensor_ops: bool,
        persistent_api_supported: bool,
    ) -> Self {
        let name = name.into();
        let generation = parse_chip_generation(&name);
        let tier = infer_chip_tier(&name, gpu_cores);
        let estimated_bandwidth_gb_s = estimate_memory_bandwidth_gb_s(generation, tier);
        let (recommended_target_tgs, recommended_mtp_tgs) = recommended_persistent_tgs(gpu_cores);
        let recommended_prefill_chunk = recommended_prefill_chunk(gpu_cores, working_set_mb);
        let recommended_prefix_cache_max_gb = recommended_prefix_cache_max_gb(physical_ram_gb);
        let recommended_dflash_max_verify_width = recommended_dflash_max_verify_width(tier);
        Self {
            name,
            generation,
            tier,
            gpu_cores,
            physical_ram_gb,
            working_set_mb,
            estimated_bandwidth_gb_s,
            supports_apple9,
            supports_metal4,
            supports_tensor_ops,
            persistent_api_supported,
            recommended_target_tgs,
            recommended_mtp_tgs,
            recommended_prefill_chunk,
            recommended_prefix_cache_max_gb,
            recommended_dflash_max_verify_width,
        }
    }

    /// Probe the live Apple Silicon Metal device (safe on macOS 14/15 Metal 3 and macOS 26+ Metal 4).
    pub fn detect(
        device: &ProtocolObject<dyn MTLDevice>,
        supports_metal4: bool,
        persistent_api_supported: bool,
    ) -> Self {
        let name = device.name().to_string();
        let gpu_cores = detect_apple_gpu_cores(&name);
        let working_set_mb = device.recommendedMaxWorkingSetSize() / (1024 * 1024);
        let physical_ram_gb = detect_physical_ram_gb(working_set_mb);
        let supports_apple9 = device.supportsFamily(MTLGPUFamily::Apple9);
        // MTLGPUFamilyApple10 raw value is 1010 (M5 neural accelerators / Metal 4 TensorOps).
        let supports_apple10: Bool = unsafe { msg_send![device, supportsFamily: 1010_isize] };
        let supports_tensor_ops = supports_metal4 && supports_apple10.as_bool();
        Self::from_hardware(
            name,
            gpu_cores,
            physical_ram_gb,
            working_set_mb,
            supports_apple9,
            supports_metal4,
            supports_tensor_ops,
            persistent_api_supported,
        )
    }

    /// Resolve concrete runtime settings for a given model size and context length,
    /// honoring any explicit CLI flags as strict overrides.
    pub fn plan_for_model(
        &self,
        estimated_model_gpu_mb: Option<u64>,
        max_seq: usize,
        max_supported_batch: usize,
        overrides: &AdaptiveOverrides,
    ) -> AdaptivePlan {
        let max_supported_batch = max_supported_batch.clamp(1, 8);
        let (target_tgs, mtp_tgs) = if let Some(explicit_tgs) = overrides.tgs {
            let clamped = (explicit_tgs & !1).max(8);
            (clamped, clamped.saturating_sub(4).max(8))
        } else if overrides.ui_friendly {
            ui_friendly_persistent_tgs(self.recommended_target_tgs, self.recommended_mtp_tgs)
        } else {
            (self.recommended_target_tgs, self.recommended_mtp_tgs)
        };

        let estimated_headroom_mb =
            estimated_model_gpu_mb.map(|m| self.working_set_mb.saturating_sub(m));

        let memory_warning = match estimated_model_gpu_mb {
            Some(model_mb) if model_mb > self.working_set_mb => Some(format!(
                "Model weights (~{:.1} GB GPU) exceed this Mac's recommended GPU working set ({:.1} GB of {} GB RAM). Expect swap pressure; consider a smaller quantization or --moe-3bit.",
                model_mb as f64 / 1024.0,
                self.working_set_mb as f64 / 1024.0,
                self.physical_ram_gb
            )),
            Some(model_mb) if self.working_set_mb.saturating_sub(model_mb) < 2_048 => Some(format!(
                "Tight GPU memory headroom: model (~{:.1} GB) leaves only {:.1} GB inside the {:.1} GB working set; auto-enabling compact KV/batch settings.",
                model_mb as f64 / 1024.0,
                self.working_set_mb.saturating_sub(model_mb) as f64 / 1024.0,
                self.working_set_mb as f64 / 1024.0
            )),
            _ => None,
        };

        // 1. KV cache precision: explicit --kv-q4 selects per-group affine 4-bit KV (~69% smaller);
        //    otherwise auto-enable Int8 when memory headroom is tight (<16 GB free) or context >= 64K.
        let kv_q4 = overrides.kv_q4.unwrap_or(false);
        let (kv_int8, kv_int8_auto) = if kv_q4 {
            (false, false)
        } else {
            match overrides.kv_int8 {
                Some(v) => (v, false),
                None => {
                    let tight_mem = estimated_headroom_mb.is_some_and(|h| h < 16_384)
                        || self.working_set_mb < 24_576;
                    let long_ctx = max_seq >= 65_536;
                    (tight_mem || long_ctx, true)
                }
            }
        };

        // 2. Continuous batching concurrency: scale with free GPU headroom and chip tier.
        let (max_batch, max_batch_auto) = match overrides.max_batch {
            Some(v) => (v.clamp(1, max_supported_batch), false),
            None => {
                let mem_cap = match estimated_headroom_mb {
                    Some(h) if h < 6_144 => 1,
                    Some(h) if h < 14_336 => 2,
                    Some(h) if h < 40_960 => 4,
                    Some(_) => 8,
                    None => {
                        if self.working_set_mb < 16_384 {
                            1
                        } else if self.working_set_mb < 32_768 {
                            2
                        } else if self.working_set_mb < 65_536 {
                            4
                        } else {
                            8
                        }
                    }
                };
                let tier_cap = match self.tier {
                    AppleChipTier::Base => 2,
                    AppleChipTier::Pro => 4,
                    AppleChipTier::Max => 4,
                    AppleChipTier::Ultra => 8,
                };
                (mem_cap.min(tier_cap).clamp(1, max_supported_batch), true)
            }
        };

        // 3. Prefill chunk size: protect WindowServer & scratch RAM on smaller Macs (or in --ui-friendly mode).
        let (prefill_chunk, prefill_chunk_auto) = match overrides.prefill_chunk {
            Some(v) => (v.clamp(128, 1024), false),
            None => {
                let mut chunk = self.recommended_prefill_chunk;
                if estimated_headroom_mb.is_some_and(|h| h < 4_096) {
                    chunk = chunk.min(512);
                }
                if overrides.ui_friendly {
                    chunk = chunk.min(256);
                }
                (chunk.clamp(128, 1024), true)
            }
        };
        let prefill_layers_per_cb = if overrides.ui_friendly { 4 } else { 8 };

        let prefix_cache_max_gb = overrides
            .prefix_cache_max_gb
            .unwrap_or(self.recommended_prefix_cache_max_gb);

        AdaptivePlan {
            target_tgs,
            mtp_tgs,
            kv_int8,
            kv_int8_auto,
            kv_q4,
            max_batch,
            max_batch_auto,
            prefill_chunk,
            prefill_chunk_auto,
            prefill_layers_per_cb,
            ui_friendly: overrides.ui_friendly,
            prefix_cache_max_gb,
            dflash_max_verify_width: self.recommended_dflash_max_verify_width,
            estimated_model_gpu_mb,
            estimated_headroom_mb,
            memory_warning,
        }
    }

    /// Concise single-line startup summary for server logs.
    pub fn format_startup_line(&self, plan: &AdaptivePlan) -> String {
        let kv_label = if plan.kv_q4 {
            "q4"
        } else {
            match (plan.kv_int8, plan.kv_int8_auto) {
                (true, true) => "int8(auto)",
                (true, false) => "int8",
                (false, true) => "fp16(auto)",
                (false, false) => "fp16",
            }
        };
        let batch_suffix = if plan.max_batch_auto { "(auto)" } else { "" };
        let chunk_suffix = if plan.prefill_chunk_auto { "(auto)" } else { "" };
        let ui_suffix = if plan.ui_friendly { ", ui_friendly=true" } else { "" };
        format!(
            "{} ({} GPU cores, {} GB RAM, {:.1} GB GPU working set, {} / ~{} GB/s{}) -> tgs={}, max_batch={}{}, prefill_chunk={}{}, kv={}{}",
            self.name,
            self.gpu_cores,
            self.physical_ram_gb,
            self.working_set_mb as f64 / 1024.0,
            self.tier.as_str(),
            self.estimated_bandwidth_gb_s,
            if self.supports_tensor_ops { ", TensorOps" } else { "" },
            plan.target_tgs,
            plan.max_batch,
            batch_suffix,
            plan.prefill_chunk,
            chunk_suffix,
            kv_label,
            ui_suffix,
        )
    }

    /// Compact JSON payload embedded under `sinter.device` in `GET /v1/models`.
    pub fn to_models_json(&self, prefill_chunk: usize, kv_int8: bool, kv_q4: bool) -> serde_json::Value {
        let kv_mode = if kv_q4 {
            "q4"
        } else if kv_int8 {
            "int8"
        } else {
            "fp16"
        };
        serde_json::json!({
            "name": self.name,
            "generation": self.generation.as_str(),
            "tier": self.tier.as_str().to_ascii_lowercase(),
            "gpu_cores": self.gpu_cores,
            "physical_ram_gb": self.physical_ram_gb,
            "working_set_mb": self.working_set_mb,
            "estimated_bandwidth_gb_s": self.estimated_bandwidth_gb_s,
            "supports_apple9": self.supports_apple9,
            "supports_metal4": self.supports_metal4,
            "supports_tensor_ops": self.supports_tensor_ops,
            "prefill_chunk": prefill_chunk,
            "kv_int8": kv_int8,
            "kv_q4": kv_q4,
            "kv_mode": kv_mode,
        })
    }
}

/// Fast, non-allocating estimate of how much GPU weight RAM (MiB) a model directory or `.gguf` file needs.
///
/// For Qwen4 checkpoints, subtracts zero-copy mmap PLE n-gram tables (which remain file-backed
/// rather than consuming GPU private weight buffers).
pub fn estimate_model_gpu_mb(model_path: &Path, is_qwen4: bool) -> Option<u64> {
    let total_bytes: u64 = if model_path.is_file() {
        std::fs::metadata(model_path).ok()?.len()
    } else if model_path.is_dir() {
        let mut sum = 0u64;
        for entry in std::fs::read_dir(model_path).ok()? {
            let entry = entry.ok()?;
            let path = entry.path();
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if lower == "safetensors" || lower == "gguf" {
                    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if fname.contains("vision") || fname.contains("mtp") {
                        continue;
                    }
                    if let Ok(meta) = entry.metadata() {
                        sum = sum.saturating_add(meta.len());
                    }
                }
            }
        }
        sum
    } else {
        return None;
    };

    if total_bytes == 0 {
        return None;
    }

    // Qwen4 checkpoints include ~12 GB of per-layer embedding (PLE) n-gram tables that sinter
    // serves via zero-copy mmap instead of loading into GPU weight buffers.
    let gpu_bytes = if is_qwen4 && total_bytes > 24 * 1024 * 1024 * 1024 {
        total_bytes.saturating_sub(12 * 1024 * 1024 * 1024)
    } else {
        total_bytes
    };
    Some((gpu_bytes / (1024 * 1024)).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_m1_air_7core_8gb_safely() {
        let p = DeviceProfile::from_hardware("Apple M1", 7, 8, 5461, false, true, false, false);
        assert_eq!(p.generation, AppleChipGeneration::M1);
        assert_eq!(p.tier, AppleChipTier::Base);
        assert_eq!(p.estimated_bandwidth_gb_s, 68);
        assert_eq!(p.recommended_target_tgs, 12);
        assert_eq!(p.recommended_prefill_chunk, 256);
        assert_eq!(p.recommended_prefix_cache_max_gb, 2);
        assert_eq!(p.recommended_dflash_max_verify_width, 4);

        let plan = p.plan_for_model(Some(450), 8192, 8, &AdaptiveOverrides::default());
        assert!(plan.kv_int8, "8 GB Mac should auto-enable kv_int8");
        assert!(plan.kv_int8_auto);
        assert_eq!(plan.max_batch, 1);
        assert_eq!(plan.prefill_chunk, 256);
        assert!(plan.memory_warning.is_none());
    }

    #[test]
    fn adapts_36gb_m3_pro_for_qwen4_35b_without_oom() {
        let p = DeviceProfile::from_hardware(
            "Apple M3 Pro",
            18,
            36,
            24_576,
            true,
            true,
            false,
            true,
        );
        assert_eq!(p.generation, AppleChipGeneration::M3);
        assert_eq!(p.tier, AppleChipTier::Pro);
        assert_eq!(p.recommended_prefill_chunk, 512);
        assert_eq!(p.recommended_prefix_cache_max_gb, 4);

        let plan = p.plan_for_model(Some(20_480), 8192, 8, &AdaptiveOverrides::default());
        assert!(plan.kv_int8, "tight headroom on 36 GB M3 Pro must auto-enable kv_int8");
        assert_eq!(plan.max_batch, 1);
        assert_eq!(plan.prefill_chunk, 512);
        assert!(plan.memory_warning.is_none());
    }

    #[test]
    fn adapts_64gb_m4_max_and_enables_kv_int8_for_long_context() {
        let p = DeviceProfile::from_hardware(
            "Apple M4 Max",
            40,
            64,
            49_152,
            true,
            true,
            false,
            true,
        );
        assert_eq!(p.generation, AppleChipGeneration::M4);
        assert_eq!(p.tier, AppleChipTier::Max);
        assert_eq!(p.estimated_bandwidth_gb_s, 546);
        assert_eq!(p.recommended_prefill_chunk, 1024);

        let short_ctx = p.plan_for_model(Some(20_480), 8192, 8, &AdaptiveOverrides::default());
        assert!(!short_ctx.kv_int8);
        assert_eq!(short_ctx.max_batch, 4);
        assert_eq!(short_ctx.prefill_chunk, 1024);

        let long_ctx = p.plan_for_model(Some(20_480), 131_072, 8, &AdaptiveOverrides::default());
        assert!(long_ctx.kv_int8, "long context (>=64K) must auto-enable kv_int8");
    }

    #[test]
    fn preserves_m3_ultra_96gb_full_throughput_defaults() {
        let p = DeviceProfile::from_hardware(
            "Apple M3 Ultra",
            60,
            96,
            65_536,
            true,
            true,
            false,
            true,
        );
        assert_eq!(p.generation, AppleChipGeneration::M3);
        assert_eq!(p.tier, AppleChipTier::Ultra);
        assert_eq!(p.recommended_target_tgs, 112);
        assert_eq!(p.recommended_mtp_tgs, 108);
        assert_eq!(p.recommended_prefill_chunk, 1024);
        assert_eq!(p.recommended_prefix_cache_max_gb, 8);
        assert_eq!(p.recommended_dflash_max_verify_width, 8);

        let plan = p.plan_for_model(Some(20_480), 8192, 8, &AdaptiveOverrides::default());
        assert!(!plan.kv_int8);
        assert_eq!(plan.max_batch, 8);
        assert_eq!(plan.prefill_chunk, 1024);
        assert!(plan.memory_warning.is_none());

        let ctx_1m = p.plan_for_model(Some(20_480), 1_048_576, 8, &AdaptiveOverrides::default());
        assert!(ctx_1m.kv_int8);
    }

    #[test]
    fn detects_m5_ultra_tensor_ops_and_warns_on_oversized_model() {
        let m5 = DeviceProfile::from_hardware(
            "Apple M5 Ultra",
            80,
            256,
            196_608,
            true,
            true,
            true,
            true,
        );
        assert_eq!(m5.generation, AppleChipGeneration::M5);
        assert_eq!(m5.tier, AppleChipTier::Ultra);
        assert!(m5.supports_tensor_ops);
        assert_eq!(m5.recommended_prefix_cache_max_gb, 16);

        let air = DeviceProfile::from_hardware("Apple M3", 10, 16, 10_922, true, true, false, true);
        let warn_plan = air.plan_for_model(Some(20_480), 8192, 8, &AdaptiveOverrides::default());
        assert!(warn_plan.memory_warning.is_some());
        assert!(warn_plan.kv_int8);
        assert_eq!(warn_plan.max_batch, 1);
    }

    #[test]
    fn explicit_cli_flags_strictly_override_auto_tuning() {
        let p = DeviceProfile::from_hardware("Apple M3 Pro", 18, 36, 24_576, true, true, false, true);
        let overrides = AdaptiveOverrides {
            kv_int8: Some(false),
            kv_q4: None,
            max_batch: Some(4),
            prefill_chunk: Some(1024),
            prefix_cache_max_gb: Some(12),
            tgs: Some(24),
            ui_friendly: false,
        };
        let plan = p.plan_for_model(Some(20_480), 131_072, 8, &overrides);
        assert!(!plan.kv_int8);
        assert!(!plan.kv_int8_auto);
        assert!(!plan.kv_q4);
        assert_eq!(plan.max_batch, 4);
        assert!(!plan.max_batch_auto);
        assert_eq!(plan.prefill_chunk, 1024);
        assert!(!plan.prefill_chunk_auto);
        assert_eq!(plan.prefix_cache_max_gb, 12);
        assert_eq!(plan.target_tgs, 24);

        let q4_overrides = AdaptiveOverrides {
            kv_q4: Some(true),
            ..Default::default()
        };
        let q4_plan = p.plan_for_model(Some(20_480), 131_072, 8, &q4_overrides);
        assert!(q4_plan.kv_q4);
        assert!(!q4_plan.kv_int8);
        assert!(p.format_startup_line(&q4_plan).contains("kv=q4"));
    }

    #[test]
    fn ui_friendly_scales_tgs_and_caps_prefill_chunk_while_honoring_cli_overrides() {
        let ultra = DeviceProfile::from_hardware("Apple M3 Ultra", 60, 96, 65_536, true, true, false, true);
        let ui_plan = ultra.plan_for_model(
            Some(20_480),
            8192,
            8,
            &AdaptiveOverrides {
                ui_friendly: true,
                ..Default::default()
            },
        );
        assert!(ui_plan.ui_friendly);
        assert_eq!(ui_plan.target_tgs, 84); // 112 * 3/4 aligned to 4
        assert_eq!(ui_plan.mtp_tgs, 80);    // 108 * 3/4 aligned to 2
        assert_eq!(ui_plan.prefill_chunk, 256);
        assert_eq!(ui_plan.prefill_layers_per_cb, 4);
        assert!(ultra.format_startup_line(&ui_plan).contains("ui_friendly=true"));

        // Explicit --tgs and --prefill-chunk still override --ui-friendly defaults.
        let explicit_plan = ultra.plan_for_model(
            Some(20_480),
            8192,
            8,
            &AdaptiveOverrides {
                tgs: Some(96),
                prefill_chunk: Some(512),
                ui_friendly: true,
                ..Default::default()
            },
        );
        assert_eq!(explicit_plan.target_tgs, 96);
        assert_eq!(explicit_plan.prefill_chunk, 512);
        assert_eq!(explicit_plan.prefill_layers_per_cb, 4);
    }
}
