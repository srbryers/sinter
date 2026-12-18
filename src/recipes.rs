//! Formal named recipe layer for Sinter image generation.
//!
//! A *recipe* bundles a model checkpoint, LoRA stack, sampler settings,
//! resolution, and default negative prompt into a single friendly name.
//! Callers pass `recipe: "pony-cheerleader"` instead of specifying 7+
//! individual parameters every time.
//!
//! # Design
//!
//! - Recipes are resolved **before** preset/checkpoint resolution in
//!   `run_image_generation`.  A recipe fills in any `None` fields on the
//!   `ImageGenRequest`; explicit caller values always win.
//! - The registry is **SFW-only**.  Non-SFW combos (e.g. the cheerleader
//!   recipe) live as documented consts but are excluded from `all_recipes()`
//!   and the catalog — they're for local/ad-hoc use.
//! - Each recipe maps to an existing `ImagePreset` or checkpoint name, so
//!   no new model-loading code is needed.
//! - Recipes are exposed in the media catalog via `recipe_catalog_entries()`
//!   so `local_models(action="discover")` can list them.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ── Recipe definition ────────────────────────────────────────────

/// A named image-generation recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRecipe {
    /// Machine-friendly identifier (e.g. `"pony-cheerleader"`).
    pub name: String,
    /// Human-readable description shown in catalog / discover.
    pub label: String,
    /// Checkpoint or preset name this recipe resolves to.
    pub model: String,
    /// LoRA adapters applied on top of the checkpoint.
    pub loras: Vec<RecipeLora>,
    /// Default output width in pixels.
    pub width: u32,
    /// Default output height in pixels.
    pub height: u32,
    /// Default sampling steps.
    pub steps: u32,
    /// Default CFG guidance scale.
    pub cfg_scale: f32,
    /// Default sampler method (e.g. `"euler_a"`).
    pub sampler: String,
    /// Default noise scheduler (e.g. `"karras"`).
    pub scheduler: String,
    /// Default CLIP skip layers.
    pub clip_skip: u32,
    /// Default negative prompt baked into the recipe.
    pub negative_prompt: String,
}

/// A LoRA adapter reference inside a recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeLora {
    pub name: String,
    pub weight: f32,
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
    }
}

// ── Local-only recipes (not in the SFW registry) ─────────────────

/// The winning cheerleader combo: PonyRealism_v2.2_VAE + psize_slider LoRA.
///
/// **Local-only** — excluded from `all_recipes()` and the catalog per the
/// SFW-only registry policy.  Available as a documented function for ad-hoc
/// use; callers can reference its parameters directly.
#[allow(dead_code)]
pub fn pony_cheerleader() -> ImageRecipe {
    ImageRecipe {
        name: "pony-cheerleader".to_string(),
        label: "PonyRealism XL + psize_slider — nude/figure art with clean anatomy".to_string(),
        model: "PonyRealism_v2.2_VAE".to_string(),
        loras: vec![RecipeLora {
            name: "psize_slider".to_string(),
            weight: 1.0,
        }],
        width: 832,
        height: 1216,
        steps: 20,
        cfg_scale: 7.0,
        sampler: "euler_a".to_string(),
        scheduler: "karras".to_string(),
        clip_skip: 2,
        negative_prompt: "clothing, shirt, top, skirt, dress, pants, shorts, bra, underwear, socks, shoes, sneakers, boots, gloves, hat, jacket, coat, scarf, belt, jewelry, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, extra limbs, deformed, disfigured, mutated, ugly, poorly drawn face, poorly drawn hands, poorly drawn feet, out of frame, extra arms, extra legs".to_string(),
    }
}

// ── Registry ─────────────────────────────────────────────────────

/// Return all **SFW** built-in recipes.
///
/// Non-SFW combos (like `pony_cheerleader()`) are intentionally excluded —
/// they live as documented functions for local/ad-hoc use only.
pub fn all_recipes() -> Vec<ImageRecipe> {
    vec![
        flux3_klein(),
        qwen_image_2_1(),
        sdxl_generic(),
        sd15_generic(),
    ]
}

/// Look up a recipe by name (case-insensitive).
pub fn resolve_recipe(name: &str) -> Option<ImageRecipe> {
    let needle = name.trim().to_lowercase();
    all_recipes()
        .into_iter()
        .find(|r| r.name.eq_ignore_ascii_case(&needle) || r.label.to_lowercase().contains(&needle))
}

// ── Apply recipe defaults to a request ───────────────────────────

/// Fill in any `None` fields on the request from the recipe.
///
/// Explicit caller values always win — the recipe only provides defaults.
/// LoRAs are merged: recipe LoRAs are added first, then any caller-supplied
/// LoRAs (no duplicates by name).
pub fn apply_recipe_defaults(
    recipe: &ImageRecipe,
    req: &mut crate::media::ImageGenRequest,
) {
    // Model: only set if caller didn't specify one.
    if req.model.is_none() && !recipe.model.is_empty() {
        req.model = Some(recipe.model.clone());
    }

    // Resolution.
    if req.width.is_none() && req.height.is_none() && req.size.is_none() {
        req.width = Some(recipe.width);
        req.height = Some(recipe.height);
    }

    // Sampling params.
    if req.steps.is_none() {
        req.steps = Some(recipe.steps);
    }
    if req.cfg_scale.is_none() {
        req.cfg_scale = Some(recipe.cfg_scale);
    }
    if req.sampler.is_none() {
        req.sampler = Some(recipe.sampler.clone());
    }
    if req.scheduler.is_none() {
        req.scheduler = Some(recipe.scheduler.clone());
    }
    if req.clip_skip.is_none() {
        req.clip_skip = Some(recipe.clip_skip as i32);
    }

    // Negative prompt.
    if req.negative_prompt.is_none() && !recipe.negative_prompt.is_empty() {
        req.negative_prompt = Some(recipe.negative_prompt.clone());
    }

    // LoRAs: merge recipe LoRAs + caller LoRAs (no duplicates by name).
    if !recipe.loras.is_empty() {
        let mut merged: Vec<crate::media::LoraRequest> = recipe
            .loras
            .iter()
            .map(|rl| crate::media::LoraRequest {
                path: rl.name.clone(),
                multiplier: rl.weight,
                is_high_noise: false,
            })
            .collect();

        if let Some(ref caller_loras) = req.loras {
            for cl in caller_loras {
                if !merged.iter().any(|m| m.path == cl.path) {
                    merged.push(crate::media::LoraRequest {
                        path: cl.path.clone(),
                        multiplier: cl.multiplier,
                        is_high_noise: cl.is_high_noise,
                    });
                }
            }
        }

        req.loras = Some(merged);
    }
}

// ── Catalog exposure ─────────────────────────────────────────────

/// Convert a recipe to a catalog entry for `local_models(action="discover")`.
pub fn recipe_to_catalog_entry(recipe: &ImageRecipe) -> Value {
    json!({
        "kind": "image_recipe",
        "id": recipe.name,
        "name": recipe.name,
        "label": recipe.label,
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
        "has_negative_prompt": !recipe.negative_prompt.is_empty(),
    })
}

/// Return all SFW recipes as catalog entries.
pub fn recipe_catalog_entries() -> Vec<Value> {
    all_recipes()
        .iter()
        .map(recipe_to_catalog_entry)
        .collect()
}

// ── Tests (SFW-only) ─────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Test-only SFW recipe with a LoRA, used to verify merge behavior
    /// without putting the cheerleader recipe into the test surface.
    fn test_sfw_with_lora() -> ImageRecipe {
        ImageRecipe {
            name: "test-sfw-lora".to_string(),
            label: "Test SFW recipe with LoRA".to_string(),
            model: "majicmix7".to_string(),
            loras: vec![RecipeLora {
                name: "psize_slider".to_string(),
                weight: 0.8,
            }],
            width: 512,
            height: 768,
            steps: 25,
            cfg_scale: 6.5,
            sampler: "dpm++2m".to_string(),
            scheduler: "ays".to_string(),
            clip_skip: 1,
            negative_prompt: "test negative".to_string(),
        }
    }

    #[test]
    fn test_all_recipes_returns_sfw_only() {
        let recipes = all_recipes();
        assert_eq!(recipes.len(), 4, "expected 4 SFW recipes");
        // Cheerleader must NOT be in the registry.
        assert!(
            !recipes.iter().any(|r| r.name == "pony-cheerleader"),
            "pony-cheerleader should be local-only, not in registry"
        );
        // All four SFW recipes present.
        assert!(recipes.iter().any(|r| r.name == "flux3-klein"));
        assert!(recipes.iter().any(|r| r.name == "qwen-image-2.1"));
        assert!(recipes.iter().any(|r| r.name == "sdxl-generic"));
        assert!(recipes.iter().any(|r| r.name == "sd15-generic"));
    }

    #[test]
    fn test_resolve_recipe_by_name() {
        let r = resolve_recipe("flux3-klein");
        assert!(r.is_some());
        assert_eq!(r.unwrap().name, "flux3-klein");
    }

    #[test]
    fn test_resolve_recipe_case_insensitive() {
        let r = resolve_recipe("FLUX3-KLEIN");
        assert!(r.is_some());
        assert_eq!(r.unwrap().name, "flux3-klein");
    }

    #[test]
    fn test_resolve_recipe_unknown() {
        assert!(resolve_recipe("nonexistent").is_none());
    }

    #[test]
    fn test_pony_cheerleader_exists_but_not_in_registry() {
        // The function is documented and available for local use…
        let r = pony_cheerleader();
        assert_eq!(r.name, "pony-cheerleader");
        assert_eq!(r.model, "PonyRealism_v2.2_VAE");
        assert_eq!(r.loras.len(), 1);
        assert_eq!(r.loras[0].name, "psize_slider");
        assert_eq!(r.loras[0].weight, 1.0);
        // …but it's NOT in the SFW registry.
        assert!(
            resolve_recipe("pony-cheerleader").is_none(),
            "pony-cheerleader should not resolve via registry (local-only)"
        );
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
        assert_eq!(req.clip_skip, Some(0));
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

        // All explicit values should be preserved.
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
    fn test_apply_recipe_defaults_merges_loras_no_duplicates() {
        // Use the test-only SFW recipe with a LoRA.
        let mut req = crate::media::ImageGenRequest {
            prompt: "test".to_string(),
            loras: Some(vec![
                crate::media::LoraRequest {
                    path: "psize_slider".to_string(), // same name as recipe — should NOT duplicate
                    multiplier: 0.5,
                    is_high_noise: false,
                },
                crate::media::LoraRequest {
                    path: "other_lora".to_string(), // different — should be added
                    multiplier: 0.3,
                    is_high_noise: false,
                },
            ]),
            ..Default::default()
        };

        apply_recipe_defaults(&test_sfw_with_lora(), &mut req);

        let loras = req.loras.unwrap();
        assert_eq!(loras.len(), 2, "should be exactly 2 LoRAs (no duplicate)");
        // Recipe LoRA comes first with recipe weight (0.8), not caller weight (0.5).
        assert_eq!(loras[0].path, "psize_slider");
        assert_eq!(loras[0].multiplier, 0.8);
        // Caller's extra LoRA is appended.
        assert_eq!(loras[1].path, "other_lora");
        assert_eq!(loras[1].multiplier, 0.3);
    }

    #[test]
    fn test_apply_recipe_defaults_sets_negative_prompt() {
        let recipe = sd15_generic();
        let mut req = crate::media::ImageGenRequest {
            prompt: "test".to_string(),
            ..Default::default()
        };

        apply_recipe_defaults(&recipe, &mut req);

        assert!(req.negative_prompt.is_some());
        assert!(req.negative_prompt.unwrap().contains("bad anatomy"));
    }

    #[test]
    fn test_recipe_to_catalog_entry() {
        let entry = recipe_to_catalog_entry(&flux3_klein());
        assert_eq!(entry["kind"], "image_recipe");
        assert_eq!(entry["id"], "flux3-klein");
        assert_eq!(entry["runnable"], true);
        assert_eq!(entry["width"], 1024);
    }

    #[test]
    fn test_recipe_catalog_entries_count() {
        let entries = recipe_catalog_entries();
        assert_eq!(entries.len(), 4, "expected 4 SFW catalog entries");
    }

    #[test]
    fn test_sdxl_generic_has_clip_skip_2() {
        assert_eq!(sdxl_generic().clip_skip, 2);
        assert_eq!(sd15_generic().clip_skip, 2);
    }

    #[test]
    fn test_generic_recipes_have_empty_model() {
        // Generic recipes let the caller specify the checkpoint.
        assert!(sdxl_generic().model.is_empty());
        assert!(sd15_generic().model.is_empty());
    }
}
