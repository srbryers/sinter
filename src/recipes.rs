//! Named recipe layer for Sinter image generation.
//!
//! A *recipe* bundles a model checkpoint or preset, LoRA stack, sampler
//! settings, resolution, and default negative prompt into a single friendly
//! name. Callers pass `recipe: "sdxl-generic"` (or any user-defined local
//! recipe name) instead of repeating 7+ individual parameters on every request.
//!
//! # Sources & Precedence
//!
//! 1. **Built-in SFW presets**: `flux3-klein`, `qwen-image-2.1`,
//!    `sdxl-generic`, and `sd15-generic`.
//! 2. **Local user recipes** (loaded dynamically on demand, zero restart
//!    needed):
//!    - If `SINTER_RECIPES_PATH` is set, only that file path is read.
//!    - Otherwise, `~/.config/sinter/recipes.json` and
//!      `/Volumes/Vault/models/recipes.json` are read if present (later files
//!      override earlier ones by recipe name, case-insensitively).
//!    - JSON format: either a top-level array `[ { "name": "...", ... } ]` or
//!      an object `{ "recipes": [ ... ] }`.
//! 3. **Per-request overrides**: explicit caller fields on `ImageGenRequest`
//!    (including explicit LoRA weights for a same-named LoRA) always win over
//!    recipe defaults.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

// ── Recipe definition ────────────────────────────────────────────

/// Where a recipe originated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RecipeSource {
    Builtin,
    Local,
}

impl RecipeSource {
    pub fn as_str(self) -> &'static str {
        match self {
            RecipeSource::Builtin => "builtin",
            RecipeSource::Local => "local",
        }
    }
}

/// A named image-generation recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecipe {
    /// Machine-friendly identifier (e.g. `"sdxl-generic"`).
    pub name: String,
    /// Human-readable description shown in catalog / discover.
    #[serde(default)]
    pub label: String,
    /// Checkpoint or preset name this recipe resolves to (empty = caller supplies model).
    #[serde(default)]
    pub model: String,
    /// LoRA adapters applied on top of the checkpoint.
    #[serde(default)]
    pub loras: Vec<RecipeLora>,
    /// Default output width in pixels (0 = leave unset for model preset default).
    #[serde(default)]
    pub width: u32,
    /// Default output height in pixels (0 = leave unset for model preset default).
    #[serde(default)]
    pub height: u32,
    /// Default sampling steps (0 = leave unset for model preset default).
    #[serde(default)]
    pub steps: u32,
    /// Default CFG guidance scale (0.0 = leave unset for model preset default).
    #[serde(default)]
    pub cfg_scale: f32,
    /// Default sampler method (e.g. `"euler_a"`).
    #[serde(default)]
    pub sampler: String,
    /// Default noise scheduler (e.g. `"karras"`).
    #[serde(default)]
    pub scheduler: String,
    /// Default CLIP skip layers (0 = unset).
    #[serde(default)]
    pub clip_skip: u32,
    /// Default negative prompt baked into the recipe.
    #[serde(default)]
    pub negative_prompt: String,
    /// Optional default ControlNet adapter name/path (e.g. `"controlnet-union-sdxl-1.0-promax"`).
    #[serde(default)]
    pub control_net: String,
    /// Optional default ControlNet conditioning strength (0.0 = unset, defaults to 0.9).
    #[serde(default)]
    pub control_strength: f32,
    /// Optional default ControlNet condition type (e.g. `"canny"`, `"openpose"`, `"depth"`).
    #[serde(default)]
    pub control_type: String,
    /// Whether to run built-in Canny edge preprocessing on `control_image` by default.
    #[serde(default)]
    pub canny_preprocess: bool,
    /// Origin of this recipe (populated by the registry; ignored if absent in JSON).
    #[serde(default = "default_local_source", skip_deserializing)]
    pub source: RecipeSource,
}

fn default_local_source() -> RecipeSource {
    RecipeSource::Local
}

/// A LoRA adapter reference inside a recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeLora {
    pub name: String,
    #[serde(default = "default_recipe_lora_weight")]
    pub weight: f32,
}

fn default_recipe_lora_weight() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LocalRecipeFile {
    List(Vec<ImageRecipe>),
    Wrapped { recipes: Vec<ImageRecipe> },
}

// ── Built-in SFW recipes ─────────────────────────────────────────

/// Fast photoreal/stylized generation via the flux3-klein preset.
pub fn flux3_klein() -> ImageRecipe {
    ImageRecipe {
        name: "flux3-klein".to_string(),
        label: "Fast photoreal & stylized (~20-30s)".to_string(),
        model: "flux3-klein".to_string(),
        loras: vec![],
        width: 1024,
        height: 1024,
        steps: 16,
        cfg_scale: 1.0,
        sampler: "euler".to_string(),
        scheduler: "karras".to_string(),
        clip_skip: 0,
        negative_prompt: String::new(),
        control_net: String::new(),
        control_strength: 0.0,
        control_type: String::new(),
        canny_preprocess: false,
        source: RecipeSource::Builtin,
    }
}

/// Typography and poster generation via qwen-image-2.1 (~3 min).
pub fn qwen_image_2_1() -> ImageRecipe {
    ImageRecipe {
        name: "qwen-image-2.1".to_string(),
        label: "Typography, posters & text-heavy layouts (~3 min)".to_string(),
        model: "qwen-image-2.1".to_string(),
        loras: vec![],
        width: 1024,
        height: 1024,
        steps: 20,
        cfg_scale: 1.0,
        sampler: "euler".to_string(),
        scheduler: "karras".to_string(),
        clip_skip: 0,
        negative_prompt: String::new(),
        control_net: String::new(),
        control_strength: 0.0,
        control_type: String::new(),
        canny_preprocess: false,
        source: RecipeSource::Builtin,
    }
}

/// General-purpose SDXL checkpoint recipe.
pub fn sdxl_generic() -> ImageRecipe {
    ImageRecipe {
        name: "sdxl-generic".to_string(),
        label: "Any SDXL checkpoint with sensible defaults".to_string(),
        model: String::new(),
        loras: vec![],
        width: 1024,
        height: 1024,
        steps: 20,
        cfg_scale: 7.0,
        sampler: "euler_a".to_string(),
        scheduler: "karras".to_string(),
        clip_skip: 2,
        negative_prompt: "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry".to_string(),
        control_net: String::new(),
        control_strength: 0.0,
        control_type: String::new(),
        canny_preprocess: false,
        source: RecipeSource::Builtin,
    }
}

/// General-purpose SD 1.5 checkpoint recipe.
pub fn sd15_generic() -> ImageRecipe {
    ImageRecipe {
        name: "sd15-generic".to_string(),
        label: "Any SD 1.5 checkpoint with sensible defaults".to_string(),
        model: String::new(),
        loras: vec![],
        width: 512,
        height: 512,
        steps: 20,
        cfg_scale: 7.0,
        sampler: "euler_a".to_string(),
        scheduler: "karras".to_string(),
        clip_skip: 2,
        negative_prompt: "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry".to_string(),
        control_net: String::new(),
        control_strength: 0.0,
        control_type: String::new(),
        canny_preprocess: false,
        source: RecipeSource::Builtin,
    }
}

/// Built-in SFW recipes shipped with Sinter.
pub fn builtin_recipes() -> Vec<ImageRecipe> {
    vec![
        flux3_klein(),
        qwen_image_2_1(),
        sdxl_generic(),
        sd15_generic(),
    ]
}

// ── Local user recipe config loader ──────────────────────────────

/// Default filesystem locations searched for user-defined local recipes.
pub fn default_local_recipe_paths() -> Vec<PathBuf> {
    if let Ok(explicit) = std::env::var("SINTER_RECIPES_PATH") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return vec![PathBuf::from(trimmed)];
        }
    }
    let mut paths = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            paths.push(PathBuf::from(trimmed).join(".config/sinter/recipes.json"));
        }
    }
    paths.push(PathBuf::from("/Volumes/Vault/models/recipes.json"));
    paths
}

/// Parse user-defined local recipes from a single JSON file path.
/// Missing files silently return empty; malformed JSON logs a warning and returns empty.
pub fn load_local_recipes_from_file(path: &Path) -> Vec<ImageRecipe> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(err) => {
            eprintln!(
                "[sinter::recipes] Could not read local recipes at {}: {err}",
                path.display()
            );
            return Vec::new();
        }
    };
    let parsed = match serde_json::from_str::<LocalRecipeFile>(&raw) {
        Ok(LocalRecipeFile::List(list)) => list,
        Ok(LocalRecipeFile::Wrapped { recipes }) => recipes,
        Err(err) => {
            eprintln!(
                "[sinter::recipes] Ignoring malformed recipes JSON at {}: {err}",
                path.display()
            );
            return Vec::new();
        }
    };
    parsed
        .into_iter()
        .filter_map(|mut r| {
            r.name = r.name.trim().to_string();
            if r.name.is_empty() {
                return None;
            }
            r.label = r.label.trim().to_string();
            r.model = r.model.trim().to_string();
            r.sampler = r.sampler.trim().to_string();
            r.scheduler = r.scheduler.trim().to_string();
            r.control_net = r.control_net.trim().to_string();
            r.control_type = r.control_type.trim().to_string();
            r.source = RecipeSource::Local;
            Some(r)
        })
        .collect()
}

/// Merge built-in recipes with local recipes loaded from the given paths.
/// Local recipes override built-in or earlier local recipes with the same name
/// (case-insensitive) while preserving stable ordering.
pub fn merge_recipes_with_paths(paths: &[PathBuf]) -> Vec<ImageRecipe> {
    let mut merged = builtin_recipes();
    for path in paths {
        for local in load_local_recipes_from_file(path) {
            if let Some(slot) = merged
                .iter_mut()
                .find(|existing| existing.name.eq_ignore_ascii_case(&local.name))
            {
                *slot = local;
            } else {
                merged.push(local);
            }
        }
    }
    merged
}

/// Return all active recipes (built-in SFW presets + any local user recipes on disk).
pub fn all_recipes() -> Vec<ImageRecipe> {
    let paths = default_local_recipe_paths();
    merge_recipes_with_paths(&paths)
}

/// Look up a recipe by exact name (case-insensitive) using explicit local config paths.
pub fn resolve_recipe_from_paths(name: &str, paths: &[PathBuf]) -> Option<ImageRecipe> {
    let needle = name.trim();
    if needle.is_empty() {
        return None;
    }
    merge_recipes_with_paths(paths)
        .into_iter()
        .find(|r| r.name.eq_ignore_ascii_case(needle))
}

// ── Apply recipe defaults to a request ───────────────────────────

/// Fill in any `None` fields on the request from the recipe.
///
/// Explicit caller values always win — including caller-supplied LoRA weights
/// when a caller specifies a LoRA with the same name as one in the recipe.
pub fn apply_recipe_defaults(recipe: &ImageRecipe, req: &mut crate::media::ImageGenRequest) {
    // Model: only set if caller didn't specify one.
    if req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.model.is_empty()
    {
        req.model = Some(recipe.model.clone());
    }

    // Resolution: only fill if caller provided no width, height, or size.
    if req.width.is_none()
        && req.height.is_none()
        && req.size.is_none()
        && recipe.width > 0
        && recipe.height > 0
    {
        req.width = Some(recipe.width);
        req.height = Some(recipe.height);
    }

    // Sampling params.
    if req.steps.is_none() && recipe.steps > 0 {
        req.steps = Some(recipe.steps);
    }
    if req.cfg_scale.is_none() && recipe.cfg_scale > 0.0 {
        req.cfg_scale = Some(recipe.cfg_scale);
    }
    if req
        .sampler
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.sampler.is_empty()
    {
        req.sampler = Some(recipe.sampler.clone());
    }
    if req
        .scheduler
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.scheduler.is_empty()
    {
        req.scheduler = Some(recipe.scheduler.clone());
    }
    if req.clip_skip.is_none() && recipe.clip_skip > 0 {
        req.clip_skip = Some(recipe.clip_skip as i32);
    }

    // Negative prompt.
    if req
        .negative_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.negative_prompt.is_empty()
    {
        req.negative_prompt = Some(recipe.negative_prompt.clone());
    }

    // ControlNet defaults: only fill when caller didn't specify them.
    if req
        .control_net
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.control_net.is_empty()
    {
        req.control_net = Some(recipe.control_net.clone());
    }
    if req.control_strength.is_none() && recipe.control_strength > 0.0 {
        req.control_strength = Some(recipe.control_strength);
    }
    if req
        .control_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !recipe.control_type.is_empty()
    {
        req.control_type = Some(recipe.control_type.clone());
    }
    if req.canny_preprocess.is_none() && recipe.canny_preprocess {
        req.canny_preprocess = Some(true);
    }

    // LoRAs: merge recipe LoRAs + caller LoRAs (deduplicated case-insensitively by name;
    // explicit caller weight/flags win on collision).
    if !recipe.loras.is_empty() {
        let caller_loras = req.loras.take().unwrap_or_default();
        let mut merged: Vec<crate::media::LoraRequest> = Vec::with_capacity(
            recipe.loras.len() + caller_loras.len(),
        );

        for rl in &recipe.loras {
            if let Some(caller_override) = caller_loras
                .iter()
                .find(|cl| cl.path.eq_ignore_ascii_case(&rl.name))
            {
                merged.push(crate::media::LoraRequest {
                    path: caller_override.path.clone(),
                    multiplier: caller_override.multiplier,
                    is_high_noise: caller_override.is_high_noise,
                });
            } else {
                merged.push(crate::media::LoraRequest {
                    path: rl.name.clone(),
                    multiplier: rl.weight,
                    is_high_noise: false,
                });
            }
        }

        for cl in caller_loras {
            if !merged.iter().any(|m| m.path.eq_ignore_ascii_case(&cl.path)) {
                merged.push(cl);
            }
        }

        req.loras = Some(merged);
    }
}

/// Resolve and apply any recipe referenced by `req` before model/preset lookup.
///
/// - When `req.recipe` is set (non-empty), resolves it against built-in and
///   local recipes, returning an explicit error if unknown.
/// - When `req.recipe` is absent, checks if `req.model` names a user-defined
///   local recipe; if so, expands that recipe transparently (allowing callers
///   to pass local recipe names in either `recipe` or `model`).
///
/// Returns `Ok(Some(canonical_recipe_name))` when a recipe was applied, or
/// `Ok(None)` when no recipe was requested.
pub fn resolve_and_apply_recipe(
    req: &mut crate::media::ImageGenRequest,
) -> Result<Option<String>, String> {
    let paths = default_local_recipe_paths();
    resolve_and_apply_recipe_from_paths(req, &paths)
}

pub fn resolve_and_apply_recipe_from_paths(
    req: &mut crate::media::ImageGenRequest,
    paths: &[PathBuf],
) -> Result<Option<String>, String> {
    if let Some(requested_recipe) = req
        .recipe
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    {
        let Some(recipe) = resolve_recipe_from_paths(&requested_recipe, paths) else {
            let available = merge_recipes_with_paths(paths);
            let names: Vec<&str> = available.iter().map(|r| r.name.as_str()).collect();
            return Err(format!(
                "Unknown image recipe `{requested_recipe}`. Available recipes: {}",
                names.join(", ")
            ));
        };
        apply_recipe_defaults(&recipe, req);
        return Ok(Some(recipe.name));
    }

    // Convenience fallback: if `model` matches a user-defined local recipe,
    // expand it cleanly and replace `req.model` with the recipe's target model.
    if let Some(requested_model) = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    {
        let available = merge_recipes_with_paths(paths);
        if let Some(local_recipe) = available.iter().find(|r| {
            r.source == RecipeSource::Local && r.name.eq_ignore_ascii_case(&requested_model)
        }) {
            req.model = None;
            apply_recipe_defaults(local_recipe, req);
            return Ok(Some(local_recipe.name.clone()));
        }
    }

    Ok(None)
}

// ── Catalog exposure ─────────────────────────────────────────────

/// Convert a recipe to a catalog entry for `/v1/models/catalog`, `/v1/media/models`,
/// `/v1/media/recipes`, and `local_models(action="discover")`.
pub fn recipe_to_catalog_entry(recipe: &ImageRecipe) -> Value {
    json!({
        "kind": "image_recipe",
        "id": recipe.name,
        "name": recipe.name,
        "label": recipe.label,
        "source": recipe.source.as_str(),
        "model": recipe.model,
        "architecture": if recipe.model.is_empty() { "generic" } else { "checkpoint" },
        "runnable": true,
        "width": recipe.width,
        "height": recipe.height,
        "steps": recipe.steps,
        "cfg_scale": recipe.cfg_scale,
        "sampler": recipe.sampler,
        "scheduler": recipe.scheduler,
        "clip_skip": recipe.clip_skip,
        "loras": recipe.loras.iter().map(|l| json!({
            "name": l.name,
            "weight": l.weight,
        })).collect::<Vec<_>>(),
        "control_net": if recipe.control_net.is_empty() { Value::Null } else { Value::String(recipe.control_net.clone()) },
        "control_strength": if recipe.control_strength > 0.0 { json!(recipe.control_strength) } else { Value::Null },
        "control_type": if recipe.control_type.is_empty() { Value::Null } else { Value::String(recipe.control_type.clone()) },
        "canny_preprocess": recipe.canny_preprocess,
        "has_negative_prompt": !recipe.negative_prompt.is_empty(),
    })
}

/// Return all active recipes (built-in + local) as catalog entries.
pub fn recipe_catalog_entries() -> Vec<Value> {
    all_recipes().iter().map(recipe_to_catalog_entry).collect()
}

// ── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_json(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("sinter-recipes-{tag}-{nanos}.json"))
    }

    fn test_recipe_with_lora() -> ImageRecipe {
        ImageRecipe {
            name: "studio-portrait".to_string(),
            label: "Studio portrait with detail LoRA".to_string(),
            model: "majicmix7".to_string(),
            loras: vec![RecipeLora {
                name: "detail_tweaker".to_string(),
                weight: 0.8,
            }],
            width: 768,
            height: 1024,
            steps: 25,
            cfg_scale: 6.5,
            sampler: "dpm++2m".to_string(),
            scheduler: "ays".to_string(),
            clip_skip: 2,
            negative_prompt: "blurry, watermark".to_string(),
            control_net: String::new(),
            control_strength: 0.0,
            control_type: String::new(),
            canny_preprocess: false,
            source: RecipeSource::Local,
        }
    }

    #[test]
    fn test_builtin_recipes_returns_four_sfw_presets() {
        let recipes = builtin_recipes();
        assert_eq!(recipes.len(), 4, "expected 4 built-in SFW recipes");
        assert!(recipes.iter().all(|r| r.source == RecipeSource::Builtin));
        assert!(recipes.iter().any(|r| r.name == "flux3-klein"));
        assert!(recipes.iter().any(|r| r.name == "qwen-image-2.1"));
        assert!(recipes.iter().any(|r| r.name == "sdxl-generic"));
        assert!(recipes.iter().any(|r| r.name == "sd15-generic"));
    }

    #[test]
    fn test_resolve_recipe_exact_case_insensitive_only() {
        let empty: Vec<PathBuf> = vec![];
        let r = resolve_recipe_from_paths("FLUX3-KLEIN", &empty);
        assert_eq!(r.as_ref().map(|x| x.name.as_str()), Some("flux3-klein"));
        // Substrings of label text must NOT accidentally match a recipe.
        assert!(resolve_recipe_from_paths("photoreal", &empty).is_none());
        assert!(resolve_recipe_from_paths(" ", &empty).is_none());
        assert!(resolve_recipe_from_paths("nonexistent", &empty).is_none());
    }

    #[test]
    fn test_local_recipe_json_array_and_wrapped_loading_and_override() {
        let file1 = unique_temp_json("array");
        let file2 = unique_temp_json("wrapped");

        std::fs::write(
            &file1,
            r#"[
              {
                "name": "editorial-photo",
                "label": "Editorial photo preset",
                "model": "Realistic_Vision_V5.1_Hyper_pruned",
                "loras": [{ "name": "film_grain", "weight": 0.6 }],
                "width": 832,
                "height": 1216,
                "steps": 24,
                "cfg_scale": 6.0,
                "sampler": "euler_a",
                "scheduler": "karras",
                "clip_skip": 2,
                "negative_prompt": "lowres, blurry"
              }
            ]"#,
        )
        .unwrap();

        std::fs::write(
            &file2,
            r#"{
              "recipes": [
                {
                  "name": "sdxl-generic",
                  "label": "Custom local SDXL default",
                  "width": 896,
                  "height": 1152,
                  "steps": 28
                }
              ]
            }"#,
        )
        .unwrap();

        let merged = merge_recipes_with_paths(&[file1.clone(), file2.clone()]);
        assert_eq!(merged.len(), 5, "4 built-ins + 1 new local recipe");

        let custom = merged
            .iter()
            .find(|r| r.name == "editorial-photo")
            .expect("local recipe loaded");
        assert_eq!(custom.source, RecipeSource::Local);
        assert_eq!(custom.model, "Realistic_Vision_V5.1_Hyper_pruned");
        assert_eq!(custom.loras.len(), 1);
        assert_eq!(custom.loras[0].name, "film_grain");
        assert_eq!(custom.loras[0].weight, 0.6);

        let overridden = merged
            .iter()
            .find(|r| r.name == "sdxl-generic")
            .expect("overridden built-in present");
        assert_eq!(overridden.source, RecipeSource::Local);
        assert_eq!(overridden.width, 896);
        assert_eq!(overridden.steps, 28);

        let _ = std::fs::remove_file(&file1);
        let _ = std::fs::remove_file(&file2);
    }

    #[test]
    fn test_malformed_and_missing_local_recipe_files_fail_safely() {
        let missing = unique_temp_json("missing");
        let malformed = unique_temp_json("malformed");
        std::fs::write(&malformed, "{ not valid json").unwrap();

        let merged = merge_recipes_with_paths(&[missing, malformed.clone()]);
        assert_eq!(merged.len(), 4, "built-ins unaffected by bad local file");

        let _ = std::fs::remove_file(&malformed);
    }

    #[test]
    fn test_apply_recipe_defaults_fills_empty_request() {
        let recipe = flux3_klein();
        let mut req = crate::media::ImageGenRequest {
            prompt: "test".to_string(),
            ..Default::default()
        };

        apply_recipe_defaults(&recipe, &mut req);

        assert_eq!(req.model, Some("flux3-klein".to_string()));
        assert_eq!(req.width, Some(1024));
        assert_eq!(req.height, Some(1024));
        assert_eq!(req.steps, Some(16));
        assert_eq!(req.cfg_scale, Some(1.0));
        assert_eq!(req.sampler, Some("euler".to_string()));
        assert_eq!(req.scheduler, Some("karras".to_string()));
        assert_eq!(req.clip_skip, None, "clip_skip=0 leaves field unset");
    }

    #[test]
    fn test_apply_recipe_defaults_preserves_explicit_values() {
        let recipe = sdxl_generic();
        let mut req = crate::media::ImageGenRequest {
            prompt: "test".to_string(),
            model: Some("custom-checkpoint".to_string()),
            width: Some(768),
            height: Some(768),
            steps: Some(30),
            cfg_scale: Some(5.0),
            sampler: Some("dpm++2m".to_string()),
            scheduler: Some("ays".to_string()),
            clip_skip: Some(4),
            negative_prompt: Some("my negative".to_string()),
            ..Default::default()
        };

        apply_recipe_defaults(&recipe, &mut req);

        assert_eq!(req.model, Some("custom-checkpoint".to_string()));
        assert_eq!(req.width, Some(768));
        assert_eq!(req.height, Some(768));
        assert_eq!(req.steps, Some(30));
        assert_eq!(req.cfg_scale, Some(5.0));
        assert_eq!(req.sampler, Some("dpm++2m".to_string()));
        assert_eq!(req.scheduler, Some("ays".to_string()));
        assert_eq!(req.clip_skip, Some(4));
        assert_eq!(req.negative_prompt, Some("my negative".to_string()));
    }

    #[test]
    fn test_apply_recipe_defaults_merges_loras_with_caller_weight_winning() {
        let mut req = crate::media::ImageGenRequest {
            prompt: "test".to_string(),
            loras: Some(vec![
                crate::media::LoraRequest {
                    path: "DETAIL_TWEAKER".to_string(),
                    multiplier: 0.45,
                    is_high_noise: false,
                },
                crate::media::LoraRequest {
                    path: "extra_style".to_string(),
                    multiplier: 0.3,
                    is_high_noise: false,
                },
            ]),
            ..Default::default()
        };

        apply_recipe_defaults(&test_recipe_with_lora(), &mut req);

        let loras = req.loras.unwrap();
        assert_eq!(loras.len(), 2, "deduplicated case-insensitively");
        assert_eq!(loras[0].path, "DETAIL_TWEAKER");
        assert_eq!(loras[0].multiplier, 0.45, "explicit caller weight wins");
        assert_eq!(loras[1].path, "extra_style");
        assert_eq!(loras[1].multiplier, 0.3);
    }

    #[test]
    fn test_resolve_and_apply_recipe_explicit_and_unknown_error() {
        let empty: Vec<PathBuf> = vec![];

        let mut req = crate::media::ImageGenRequest {
            prompt: "mountain sunrise".to_string(),
            recipe: Some("sdxl-generic".to_string()),
            model: Some("PonyRealism_v2.2_VAE".to_string()),
            ..Default::default()
        };
        let applied = resolve_and_apply_recipe_from_paths(&mut req, &empty).unwrap();
        assert_eq!(applied.as_deref(), Some("sdxl-generic"));
        assert_eq!(req.model.as_deref(), Some("PonyRealism_v2.2_VAE"));
        assert_eq!(req.steps, Some(20));
        assert_eq!(req.clip_skip, Some(2));

        let mut bad_req = crate::media::ImageGenRequest {
            prompt: "mountain sunrise".to_string(),
            recipe: Some("does-not-exist".to_string()),
            ..Default::default()
        };
        let err = resolve_and_apply_recipe_from_paths(&mut bad_req, &empty).unwrap_err();
        assert!(err.contains("Unknown image recipe `does-not-exist`"));
        assert!(err.contains("flux3-klein"));
    }

    #[test]
    fn test_resolve_and_apply_local_recipe_passed_in_model_field() {
        let file = unique_temp_json("model-fallback");
        std::fs::write(
            &file,
            r#"[{
                "name": "studio-portrait",
                "model": "majicmix7",
                "loras": [{ "name": "detail_tweaker", "weight": 0.75 }],
                "width": 768,
                "height": 1024,
                "steps": 24
            }]"#,
        )
        .unwrap();

        let mut req = crate::media::ImageGenRequest {
            prompt: "portrait".to_string(),
            model: Some("studio-portrait".to_string()),
            ..Default::default()
        };
        let applied = resolve_and_apply_recipe_from_paths(&mut req, &[file.clone()]).unwrap();
        assert_eq!(applied.as_deref(), Some("studio-portrait"));
        assert_eq!(req.model.as_deref(), Some("majicmix7"));
        assert_eq!(req.width, Some(768));
        assert_eq!(req.height, Some(1024));
        assert_eq!(req.loras.as_ref().map(Vec::len), Some(1));

        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn test_recipe_to_catalog_entry_includes_source() {
        let entry = recipe_to_catalog_entry(&flux3_klein());
        assert_eq!(entry["kind"], "image_recipe");
        assert_eq!(entry["id"], "flux3-klein");
        assert_eq!(entry["source"], "builtin");
        assert_eq!(entry["runnable"], true);
        assert_eq!(entry["width"], 1024);

        let local_entry = recipe_to_catalog_entry(&test_recipe_with_lora());
        assert_eq!(local_entry["source"], "local");
        assert_eq!(local_entry["loras"][0]["name"], "detail_tweaker");
    }

    #[test]
    fn test_recipe_controlnet_defaults_and_caller_override() {
        let file = unique_temp_json("controlnet-recipe");
        std::fs::write(
            &file,
            r#"[{
                "name": "sdxl-canny-pose",
                "model": "PonyRealism_v2.2_VAE",
                "control_net": "controlnet-union-sdxl-1.0-promax",
                "control_strength": 0.85,
                "control_type": "canny",
                "canny_preprocess": true
            }]"#,
        )
        .unwrap();

        let mut req = crate::media::ImageGenRequest {
            prompt: "editorial portrait".to_string(),
            recipe: Some("sdxl-canny-pose".to_string()),
            control_image: Some("/tmp/ref.png".to_string()),
            ..Default::default()
        };
        resolve_and_apply_recipe_from_paths(&mut req, &[file.clone()]).unwrap();
        assert_eq!(req.control_net.as_deref(), Some("controlnet-union-sdxl-1.0-promax"));
        assert_eq!(req.control_strength, Some(0.85));
        assert_eq!(req.control_type.as_deref(), Some("canny"));
        assert_eq!(req.canny_preprocess, Some(true));

        // Caller overrides win
        let mut req2 = crate::media::ImageGenRequest {
            prompt: "editorial portrait".to_string(),
            recipe: Some("sdxl-canny-pose".to_string()),
            control_image: Some("/tmp/ref.png".to_string()),
            control_strength: Some(0.5),
            control_type: Some("openpose".to_string()),
            canny_preprocess: Some(false),
            ..Default::default()
        };
        resolve_and_apply_recipe_from_paths(&mut req2, &[file.clone()]).unwrap();
        assert_eq!(req2.control_strength, Some(0.5));
        assert_eq!(req2.control_type.as_deref(), Some("openpose"));
        assert_eq!(req2.canny_preprocess, Some(false));

        let _ = std::fs::remove_file(&file);
    }
}
