# Sinter Declarative ModelSpecs (`~/.config/sinter/models/`)

Sinter supports adding, customizing, and optimizing new **LLM** (Dense, Gemma, MoE, and Hybrid SSM/Linear-Attention) and **image/video diffusion** architectures through declarative `.toml` or `.json` spec files—no Rust rebuild required.

All parsing, validation, hybrid layer expansion, field aliasing, tensor-name compilation, and Metal 4 / CUDA shader specialization happen **once at model load time** (`SL-07`), leaving GPU decode/prefill megakernels at zero runtime overhead.

## Quick Start

```bash
# List active built-in and user specs
sinter specs list

# Generate a starter template (llm-dense | llm-moe | llm-hybrid | llm-gemma | diffusion)
sinter specs init llm-dense ~/.config/sinter/models/my-dense.toml
sinter specs init llm-gemma ~/.config/sinter/models/gemma.toml
sinter specs init llm-moe ~/.config/sinter/models/my-moe.toml
sinter specs init llm-hybrid ~/.config/sinter/models/my-hybrid.toml
sinter specs init diffusion ~/.config/sinter/models/my-diffusion.toml

# Validate a file or directory fail-closed before serving
sinter specs validate ~/.config/sinter/models/

# Inspect the compiled execution plan for any local model directory
sinter specs plan /path/to/model --json

# GPU-autotune a local model on your exact hardware and emit an optimized spec
sinter specs tune /path/to/model --out ~/.config/sinter/models/my-model.toml
```

## Search Paths & Precedence

1. Built-in Sinter specs (lowest precedence).
2. `~/.config/sinter/models/*.{toml,json}` (lexicographical order).
3. `/Volumes/Vault/models/sinter-models/*.{toml,json}` (lexicographical order).
   - Set `SINTER_MODELS_DIR=/path/a:/path/b` to scan only explicit directories.

Valid user specs always override built-in specs. Invalid spec files, out-of-bounds TG-SRAM configs, invalid softcaps, and mismatched hybrid patterns are rejected fail-closed (formally verified in `specs/sinter_model_spec_compiler.spock`).

## Supported Families & Capabilities

| Kind | Target Family / Media Kind | What Can Be Configured |
|---|---|---|
| `llm` | `dense`, `standard_moe` | `match_model_types`, `config.json` `field_aliases` & dim overrides, custom safetensors tensor prefixes/projection names, compile-time FFN activations (`swiglu`, `geglu`, `relu2`), Gemma primitives (`rms_norm_unit_offset`, `attn_logit_softcap`, `final_logit_softcap`), TG-SRAM tuning (`use_tg_x`, `use_tg_x_f32`, `use_tg_q`, `inter_tile_groups` clamped to 32 KB hardware budget), `kv_mode` (`auto`/`fp16`/`int8`/`q4`) |
| `llm` | `nemotron_h`, `hybrid_moe`, `qwen4_moe`, `nemochonk` | Declarative `[llm.layers]` (`hybrid_pattern`, `repeat_pattern` auto-tiled to `num_hidden_layers`, `layer_types`, `full_attention_interval`), Mamba-2 / DeltaNet / MoE `field_aliases` & overrides, `kv_mode` |
| `diffusion` | `image`, `video` | `match_arch`, `match_filename_all`/`any`, `match_tensor_prefixes` (safetensors header fingerprinting for brand-new architectures), `sd_recipe`, `required_category`, `primary_slot`, dynamic `companions` (`llm`, `vae`, `t5xxl`, `audio_vae`, etc.), default `width`/`height`/`steps`/`cfg_scale`/`sampler`/`cache_mode`/`frames`/`fps` |
