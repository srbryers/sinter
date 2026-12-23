# Sinter Declarative ModelSpecs (`~/.config/sinter/models/`)

Sinter supports adding, customizing, and optimizing new **LLM** and **image/video diffusion** architectures through declarative `.toml` or `.json` spec files—no Rust rebuild required.

All parsing, validation, field aliasing, tensor-name compilation, and optimization profile lowering happen **once at model load time** (`SL-07`), leaving Sinter's Metal 4 and CUDA GPU decode/prefill megakernels at zero runtime overhead.

## Quick Start

```bash
# List active built-in and user specs
sinter specs list

# Generate a starter template (llm-dense | llm-moe | diffusion)
sinter specs init llm-dense ~/.config/sinter/models/my-dense.toml
sinter specs init llm-moe ~/.config/sinter/models/my-moe.toml
sinter specs init diffusion ~/.config/sinter/models/my-diffusion.toml

# Validate a file or directory fail-closed before serving
sinter specs validate ~/.config/sinter/models/
```

## Search Paths & Precedence

1. Built-in Sinter specs (lowest precedence).
2. `~/.config/sinter/models/*.{toml,json}` (lexicographical order).
3. `/Volumes/Vault/models/sinter-models/*.{toml,json}` (lexicographical order).
   - Set `SINTER_MODELS_DIR=/path/a:/path/b` to scan only explicit directories.

Valid user specs always override built-in specs. Invalid spec files are rejected fail-closed and skipped without poisoning other valid specs (formally verified in `specs/sinter_model_spec_compiler.spock`).

## Supported Families

| Kind | Target Family / Media Kind | What Can Be Configured |
|---|---|---|
| `llm` | `dense`, `standard_moe`, `hybrid_moe`, `qwen4_moe`, `nemochonk`, `nemotron_h` | `match_model_types`, `config.json` `field_aliases` & dim overrides, custom safetensors tensor prefixes/projection names, `kv_mode` (`auto`/`fp16`/`int8`/`q4`), `fuse_gate_up`, `prefill_chunk_size`, `dflash_block`, `thinking_capable`, `supports_vision` |
| `diffusion` | `image`, `video` | `match_arch`, `match_filename_all`/`any`, `match_tensor_prefixes` (safetensors header fingerprinting for brand-new architectures), `sd_recipe`, `required_category`, `primary_slot`, dynamic `companions` (`llm`, `vae`, `t5xxl`, `audio_vae`, etc.), default `width`/`height`/`steps`/`cfg_scale`/`sampler`/`cache_mode`/`frames`/`fps` |
