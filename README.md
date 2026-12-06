# sinter

A pure Rust + hand-fused **Metal 4** persistent LLM inference engine for Apple Silicon, supporting **Qwen4 (`qwen4_moe` with Hyper-Connections, zero-copy mmap PLE n-gram tables, QSA, and native MTP)**, **Qwen3.5 / Qwen3.6 / Qwen3-Next MoE**, **Standard MoE**, and **Dense GQA Transformers** (`Qwen3`, `Llama 3`, `Mistral`, `Qwen2`) with lossless speculative decoding and one-command Hugging Face downloads.

`sinter` reads `config.json` at load time, injects model-specific constants into hand-tuned Metal 4 shaders, fuses all transformer layers into a single persistent GPU kernel, packs 4-bit weights into unified GPU-private buffers, and serves an OpenAI-compatible HTTP API with zero quality loss by default.

## Supported Models

### Qwen4 Hybrid MoE (`qwen4_moe`) — MLX & GGUF (`qwen4exp`)

Native Metal 4 persistent kernels for Qwen4's 4-stream Hyper-Connections, zero-copy mmap PLE n-gram tables (saves ~12 GB GPU RAM), **Zero-Spill Hardware-MMA GQA-8 FlashAttention-2 + Sparse QSA Prefill (`32x` KV reuse, `max_threads_per_tg=1024`, `13.9 KB` TG-SRAM, fused Q-norm + `simd_shuffle` RoPE + parallel QSA indexer prefill `q4_fa_idx_raw_batch` + `q4_fa_idx_blk_batch` + zero-barrier `float4` DeltaNet RMSNorm `7.8x` faster + full FP16 prefill activations (`HALF_X` across all 40 layers' MMA GEMMs, Hyper-Connections, Full Attention `o_proj`, and MoE buckets `-18 MB` RAM) + group-level `K=64` software-pipelined GEMM & MoE Gate+Up MMA + vectorized `float4` `q4_moe_reduce_inject_batch` `3.0x` faster + O(N) radix top-512 block selection for `pos >= 3072`: `1,796.1 tok/s` at 19.7K tokens / `11.02s` vs `26.41s` in `v0.15.0` = `2.40x` faster, `1,669.4 tok/s` at 37.6K tokens / `22.55s`, `1,544.2 tok/s` at 65.8K tokens / `42.64s`, linear O(N) scaling with exact needle retrieval)**, **strict token-level `response_format: json_schema`, streaming typed `<tool_call>` grammar enforcement with XML entity decoding (`src/schema_guard.rs` & `src/server.rs`), hard `thinking_budget` cap + universal post-think EOS guard (`thinking_budget` / `chat_template_kwargs.thinking_budget` / Anthropic `thinking.budget_tokens`, blocks empty post-think turns across both base and DFlash2 speculative decode), live `/v1/models` capability metadata, and OpenAI `presence_penalty` anti-loop sampling**, **1M-token context-ready QSA sparse attention (lazy 256-token CoW paged QSA indexers + O(N) 4-pass radix top-512 block selector, verified at `--max-seq 1048576` in 29.45 GB physical RAM and exact 19.7K/37.6K needle retrieval)**, **native Metal 4 Qwen4 Vision with multi-turn multimodal prefix caching (27-layer ViT + 2x2 PatchMerger + 3D interleaved M-RoPE, OpenAI `image_url` & Anthropic `image` base64/file/URL support, auto-discovers `model-vision.safetensors` or `--vision <path-or-repo>`, 257 ms multimodal TTFT + 175 tok/s DFlash2 decode, 0 ms ViT re-encode on Turn 2+)**, **256-token Copy-on-Write (CoW) Shared GPU Paged KV** (`Arc` page-table sharing across prefix cache snapshots and all 8 batch slots with free-list page reuse), **per-64-group symmetric Int8 KV cache (`--kv-int8`, ~47–49% KV RAM reduction across all 4 engines, `0.042` max logit diff and 100% lossless DFlash2 parity on Qwen4)**, **multi-breakpoint `cache_control` prefix caching with persistent disk snapshots (`--prefix-cache-dir`, default `~/.cache/sinter/prefixes`)** surviving `--idle-unload-secs` and restarts (**`5.46x`** faster cold-restart first request, **`28.4x`** warm RAM), **indirect compact-tile MoE prefill with `1024`-token chunks (`1,777.0 tok/s` `pp1024`, `+31.3%`)**, fused single-dispatch 248K LM head, **Hybrid MMA+Sparse `B = 1..8` speculative verifier with hardware indirect MoE dispatch**, **single-CB fused commit + next-draft Adaptive DFlash2 block-diffusion drafter (`--dflash RadixArk/Qwen4-35B-A3B-Dflash2`, compact 65K + 512-token dynamic supplement draft head `-42%` draft time, `--dflash-full-head` opt-out, Cost-Model Prompt Lookup hybrid reaching `362.1 tok/s` on file edits, dynamic `B = 2..8` solo + Multi-Slot Batched DFlash2 for `S = 2..3` concurrent streams)**, **`B = 1..8` continuous batching (`218.5 tok/s` at `S = 4`)**, 2-branch speculative trees (`RootSplit` / `Depth1Split`), official MTP neural drafter (MLX or GGUF sidecar), **surgical 6-matrix Heretic-style abliteration (`sinter abliterate --surgical`)**, native **mixed-precision (`8-bit / 5-bit / 4-bit`, mixed `group_size` 32/64/128)** MLX weights, **PEFT 3D MoE `target_parameters` LoRA fusion** (0.00 ms runtime overhead), and native **`qwen4exp` GGUF** loading:

| Model | Layers | Experts | Precision | Vocab | Status |
|---|---|---|---|---|---|
| `mlx-community/Qwen4-35B-A3B-4bit-text` (+ Adaptive DFlash2+Lookup + Vision) | 40 (30 DN + 10 FA, PLE L1) | 256 + 1 (Top-8) | 4-bit uniform | 248,320 | Verified M3 Ultra (**`162.3`** Adaptive DFlash2 avg / **`271.4`** JSON / **`239.5`** Math / **`200.0`** `S=2` / **`218.5`** `S=4` / **`1,777`** `pp1024` / Vision **`257 ms` TTFT**) |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` (+ MTP or DFlash2) | 40 (30 DN + 10 FA, PLE L1) | 256 + 1 (Top-8) | Mixed 8b NE / 4b GU / 5b down | 248,320 | Verified M3 Ultra (`23.03 GB`, **`216.3`** DFlash2 JSON, `112.6` DFlash2 avg, `1,026.8` `pp256`) |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` + `--lora OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA` | 40 (30 DN + 10 FA, PLE L1) | 256 + 1 (Top-8) | Mixed 8b/4b/5b + 78/78 PEFT MoE LoRA | 248,320 | Verified M3 Ultra (`14.3s` fuse, `93.3` MTP avg, `1,020.5` `pp256`, 0 ms overhead) |
| `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` (`qwen4exp` + GGUF MTP) | 40 (30 DN + 10 FA, PLE L1) | 256 + 1 (Top-8) | Native GGUF (`Q4_K`/`Q5_0`/`Q6_K`/`BF16`) | 248,320 | Native `qwen4exp` GGUF + zero-copy mmap PLE + GGUF MTP loader |

### Hybrid MoE Models (`qwen3_5_moe`, `qwen3_next`)

Any 4-bit MLX affine (`group_size=64`) checkpoint with `H=2048`, `I=512`, 16/2 GQA, 16/32 DeltaNet, any layer count, vocab size, 256 or 512 experts, and top-8 or top-10 routing:

| Model | Layers | Experts | Routing | Vocab | Status |
|---|---|---|---|---|---|
| `mlx-community/Qwen3.6-35B-A3B-4bit` (+ `MTP-4bit`) | 40 (30 DN + 10 FA) | 256 + 1 | Top-8 | 248,320 | Verified exact parity + M3 Ultra benchmarks |
| `mlx-community/Qwen3.5-35B-A3B-4bit` | 40 (30 DN + 10 FA) | 256 + 1 | Top-8 | 248,320 | Config-driven (`qwen3_5_moe`) |
| `lmstudio-community/Qwen3-Coder-Next-MLX-4bit` | 48 (36 DN + 12 FA) | 512 + 1 | Top-10 | 151,936 | Config-driven (`qwen3_next`) |
| `mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit` | 48 (36 DN + 12 FA) | 512 + 1 | Top-10 | 151,936 | Config-driven (`qwen3_next`) |

### Dense GQA Transformers (`qwen3`, `llama`, `mistral`, `qwen2`) — MLX & GGUF

Supports both 4-bit MLX affine (`group_size=64`, `BF16` or `F16`) checkpoints **and single-file GGUF v2/v3 checkpoints** (`Q4_K_M`, `Q4_K_S`, `Q5_K`, `Q6_K`, **native 8-bit `Q8_0`**, `Q4_0`, `Q4_1`, `F16`, `BF16`, `F32`) with embedded GGUF tokenizer loading and automatic Llama/Mistral interleaved-RoPE conversion. `Q8_0` / `F16` / `BF16` / `F32` dense **and Standard MoE** GGUFs (`qwen3moe`, `qwen2moe`, `mixtral`, `olmoe`) run on **native 8-bit Metal 4 kernels** (`68 B / 64 weights`, zero 4-bit down-quantization); `Q4_K_M` / `Q5_K` / `Q6_K` and Hybrid MoE GGUFs (`qwen35moe`, `qwen3next`) pack in parallel into 4-bit Metal 4 arenas (including full-projection QK-norm and Tulu chat templates for `OLMoE-1B-7B`):

| Model | Geometry | `mlx_lm` Decode | `sinter` 1-Step (`B=1`) | `sinter` GPU-Burst (Live Stream) | Prefill (`pp256`) | Parity / Live Notes |
|---|---|---|---|---|---|---|
| `mlx-community/Qwen3-0.6B-4bit` | 28L, H=1024, I=3072, GQA 16/8, QK-norm (`BF16`) | 179.9 tok/s | **301.5–446.3 tok/s** | **457.4 tok/s** (peak **507.3**, **2.54x–2.82x**) | 1,056 tok/s | Exact (`prefill` + `spec B=4` + `burst` exact; step-1 18.5/18.5 tie) |
| `mlx-community/Llama-3.2-1B-Instruct-4bit` | 16L, H=2048, I=8192, GQA 32/8, Llama 3 RoPE (`F16`) | 218.5 tok/s | **320.9–383.9 tok/s** | **423.7 tok/s** (peak **449.4**, **417.5** live HTTP, **1.94x–2.06x**) | 778 tok/s | **32/32 exact** + live HTTP chat verified |
| `mlx-community/Qwen3-4B-4bit` | 36L, H=2560, I=9728, GQA 32/8, 40-group TG-SRAM (`BF16`) | — | **155.0 tok/s** | **174.9 tok/s** | **1,177.2 tok/s** | Exact (`prefill` + `spec B=4` + `burst` exact) |
| `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` | 16L, H=2048, I=1024, E=64 top-8, full QK-norm (`Q4_K`) | — | **174–179 tok/s** | **56.5 ms** TTFT (2.80s GGUF load, 3.90 GB weights) | — | Live HF MoE GGUF verified end-to-end via `sinter serve` |

## Verified M3 Ultra Benchmarks

### Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit-text`)

Measured on an **Apple M3 Ultra (60-core GPU, 96 GB unified memory)** against `mlx-lm 0.32.3.dev26` on the same 4-bit checkpoint using the Hybrid MMA+Sparse speculative verifier with hardware indirect MoE dispatch and 256-token GPU Paged KV (MTP column uses the 484 MB official Qwen4 MTP head with `B=4` 2-branch trees; Adaptive DFlash2 column uses `RadixArk/Qwen4-35B-A3B-Dflash2` 539.9 MB Q8 block-diffusion drafter with confidence-calibrated dynamic `B=2..8` verify width and 65K draft vocab trim, 100% lossless exact greedy parity vs `B=1`):

| Metric | Apple `mlx-lm 0.32.3.dev26` | `sinter` Base (`B=1`) | `sinter` MTP (`B=4`, Lossless) | `sinter` Adaptive DFlash2+Lookup (`B=2..8`, Lossless) | Peak vs `mlx-lm` |
|---|---|---|---|---|---|
| **Decode (4-task avg / tg128)** | 21.88 tok/s | **119.59 tok/s** (`8.36 ms/tok`) | **127.59 tok/s** (508 tok) | **162.32 tok/s** (fused commit+draft, `65K+512supp`) | **7.42x** |
| **JSON (128 tok)** | 21.88 tok/s | 119.59 tok/s | 147.03 tok/s | **271.36 tok/s** | **12.40x** |
| **Math (128 tok)** | 21.88 tok/s | 119.59 tok/s | 139.81 tok/s | **239.47 tok/s** | **10.94x** |
| **Code (128 tok)** | 21.88 tok/s | 119.59 tok/s | 109.39 tok/s | **116.47 tok/s** (**362.1 tok/s** CodeEdit with Lookup) | **5.32x–16.55x** |
| **Prose (128 tok)** | 21.88 tok/s | 119.59 tok/s | 121.14 tok/s | **122.02 tok/s** | **5.58x** |
| **Concurrent HTTP (`S=2` / `S=3` / `S=4` / `S=8`, `--kv-int8`)** | — | — | — | **200.0** (`S=2`) / **203.0** (`S=3`) / **218.5** (`S=4`) / **186.1** (`S=8`) tok/s agg | **9.99x** |
| **Prompt prefill (`pp256` / `pp512` / `pp1024`)** | 578.3 tok/s (`pp256`) | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **2.37x–3.07x** |
| **GPU weight RAM** | 31.50 GB | **19.75 GB** | **20.23 GB** | **20.29 GB** | **36% less RAM** |

> **Per-64-Group `--kv-int8`, Compact 65K+512supp DFlash2 Head + Cost-Model Prompt Lookup, Multi-Slot Batched DFlash2, & Persistent Disk Prefix Cache:** `--kv-int8` uses 4 independent `f32` scales per 256-dim head (`group_size=64`) on Qwen4, cutting `max_logit_diff` vs FP16 **26x** (`1.090` -> **`0.04185`**, `8/8` argmax, 100% lossless 32-token DFlash2 greedy parity). DFlash2 defaults to an SLC-resident **65K base head + 512-token dynamic per-sequence supplement** (EOS, Qwen4 control tokens, prompt tokens, and newly generated rare tokens; opt out via `--dflash-full-head`), cutting draft latency **-42%** (`3.50 -> 2.03 ms/step`) while matching full-248K acceptance (`AL=2.89–2.90`). A **Cost-Model Prompt Lookup** drafter (`[8, 4, 2]` suffix windows, up to 7 drafts at ~0 ms GPU draft cost) arbitrates against DFlash2's live `tok/ms` EMA, boosting a 320-token Rust file-edit benchmark **+8.3%** (`205.6 -> 222.6 tok/s`, bit-exact greedy match) with zero false triggers on Prose/Math/Code/JSON. For `S = 2..3` concurrent Qwen4 streams with `--dflash`, **Multi-Slot Batched DFlash2** splits the `B = 8` zero-spill Hybrid MMA+Sparse verifier across active streams (`[4, 4]` at `S = 2`, `[3, 3, 2]` at `S = 3`), delivering **199.2 tok/s (`1.48x`)** at `S = 2` and **205.3 tok/s (`1.16x`)** at `S = 3` over plain batching (automatically switching to plain `B = 4..8` batching at `S >= 4`). Multi-breakpoint `cache_control: {"type": "ephemeral"}` pins snapshots in RAM (CoW zero-copy `Arc<MTLBuffer>` KV pages across all 8 slots) **and persists them atomically to `--prefix-cache-dir`** (`~/.cache/sinter/prefixes`, LRU-capped at 8 GB): on a 1,462-token system prompt, cold restart restores from disk in **375.2 ms** (**5.46x** faster than 2,050.2 ms cold prefill) and warm RAM hits take **72.2 ms** (**28.4x** faster). On `unsloth/Qwen4-35B-A3B-MLX-4bit` (`8b/4b/5b` mixed), DFlash2 reaches **216.29 tok/s JSON** (`AL=6.68`) with `max_logit_diff = 0.01583` (`8/8` argmax, 100% lossless greedy match).

> **Live streaming comparison (`stream_generate`):** On the exact same 114-token structured JSON prompt (`temperature=0`, uncontended sequential runs, zero prefix cache), `sinter serve` completes 367 tokens in **4.40s (96.8 tok/s decode, 20.2 GB GPU RAM)** vs Apple `mlx-lm 0.32.3.dev26` `stream_generate` at **12.28s (31.2 tok/s decode, 31.3 GB active / 31.6 GB peak GPU RAM)** — **3.1x faster decode, 2.8x faster wall-clock, 35% less GPU RAM**. ([1x real-time 60 FPS video](https://x.com/srbryers/status/2128926575663972442))

#### Looped Qwen4 Recurrent-Depth (`--loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B`)

Supports the 24 MB MIT-licensed recurrent-depth adapter (`HCWorkspaceEntry` + `HCCrossPassMixer` with exact `v4` `delta_rms_match`, thinking-only outlier-guarded `LoopCD-Hidden`, and optional **EchoLock** adaptive `T=2/T=3` halting via `--echolock-thresh`), looping `L12..L27` inside the same single persistent Metal 4 dispatch with **0 GB extra base weights** and full compatibility with prefill, `B = 1..4` multi-slot batching, and lossless 2-branch MTP speculative decoding:

| Mode | Exec Layers | Weight Footprint | Direct MTP 4-Task Avg (`B=1` Base) | Notes |
|---|---:|---:|---:|---|
| **Stock `T = 1`** | 40 | 20.23 GB | **121.93 tok/s** (`107.13 tok/s`) | Fused single-dispatch LM head + 2-branch MTP trees |
| **Looped `T = 2`** | 56 (`1.40x`) | 20.26 GB | **70.0 tok/s** (HTTP) | 3.2x faster than `mlx-lm` stock `T = 1` (`21.88 tok/s`) |
| **Looped `T = 3` + EchoLock 0.25 + LoopCD 0.15** | 72 (`1.80x`) | 20.26 GB | **71.70 tok/s** (`73.96 tok/s` `B=1` EchoLock) | Math **76.67** (77.0% acc), JSON **76.68**; thinking-only LoopCD |

### Qwen3.6-35B-A3B (`mlx-community/Qwen3.6-35B-A3B-4bit`)

Measured cold-first over live OpenAI-compatible HTTP streaming (`temperature=0`, default lossless 4-bit mode) on an **Apple M3 Ultra (60-core GPU, 96 GB unified memory)** against `mlx_lm` serving the exact same `mlx-community/Qwen3.6-35B-A3B-4bit` weights:

| Workload | `mlx_lm` HTTP | `sinter` Base (`B=1`) | `sinter` Speculative (Lossless) | Speedup vs `mlx_lm` | Exact Match vs `mlx_lm` |
|---|---|---|---|---|---|
| **Cold Prose** | 48.7 tok/s | 109.4 tok/s | **138.3 tok/s** (146.8 direct) | **2.84x** | Floating-point tie-break near argmax |
| **Math Reasoning (`<think>`)** | 48.4 tok/s | 108.9 tok/s | **165.0 tok/s** | **3.41x** | **Exact** |
| **Code Edit** | 48.4 tok/s | 105.8 tok/s | **187.3 tok/s** | **3.87x** | **Exact** |
| **Structured JSON** | 48.7 tok/s | 107.9 tok/s | **204.9 tok/s** | **4.21x** | **Exact** |

- **Prompt prefill (`pp512`):** ~905 tok/s via batched Metal 4 MMA kernels.
- **Weight footprint:** ~20.1 GB GPU-private packed 4-bit weights (plus ~480 MB MTP draft head); drops below 1 GB when idle via `--idle-unload-secs` or `POST /v1/unload`.
- **Optional `--moe-budget <N>` (MoE-Spec turbo mode):** Caps unique routed experts per layer during speculative verification while keeping token 0 100% exact (`--moe-budget 16` pushes direct Code Edit to **198.7 tok/s** and JSON to **214.0 tok/s**, at a small accuracy tradeoff on open-ended reasoning). Default is `0` (100% exact lossless).

## Architecture Highlights

- **Single-Dispatch Persistent Megakernels + GPU-Resident Streaming Bursts:** Uses Metal 4 `MTL4CommandQueue`, residency sets, argument tables, and 128-byte cache-line-padded device-coherent grid barriers to run all layers (plus Final RMSNorm, LM Head, and Argmax on dense models) inside a single GPU launch. Greedy dense requests stream up to 32 tokens per launch directly through a unified-memory atomic counter, eliminating per-token macOS command-queue scheduling jitter.
- **Bank-Conflict-Free Threadgroup SRAM & Half-SIMD Packing:** Pads 64-element activation groups to 68 elements (`17 x float4/half4`) to eliminate 32-way Apple9 TG-SRAM bank conflicts, tiles wide MLP layers (`I > 4096`) to stay under 9 KB per threadgroup, and packs 2 rows per SIMD group (16 lanes/row) when `H=1024` or `I_GROUPS % 32 == 16`.
- **Auto-Scaled Apple Silicon Residency:** Reads `gpu-core-count` from `AGXAccelerator` and reserves headroom for macOS WindowServer so persistent grid barriers stay safe on 10-core to 80-core Macs (overridable via `--tgs`).
- **Packed 1-Buffer Q4 & Native Apple9 `half4` Dot Products:** Repacks MLX 3-buffer `(weight, scales, biases)` into contiguous GPU-private `StorageModePrivate` row blocks and unpacks nibbles once across batched tokens in threadgroup SRAM.
- **Hybrid Speculative Decoding (`B = 1..6` + 2-Branch Trees):**
  - Tier 1: zero-cost exact 6-gram prompt/output match (`B = 6` verification at 22.7 ms).
  - Tier 2: official `Qwen3.6-35B-A3B-MTP-4bit` neural draft head running in a single Metal 4 command buffer with **hardware indirect-dispatch early stop** (`dispatchThreadgroupsWithIndirectBuffer`), skipping low-confidence draft steps with zero launched threadgroups.
  - Supports linear chains (`B = 2..6`), Root-Split (`[0 -> {1 -> 2, 3}]`), and Depth-1-Split (`[0 -> 1 -> {2, 3}]`) trees compiled via `template<bool>` + `if constexpr` pipelines for zero runtime overhead on linear paths.
  - Zero-copy DeltaNet double-buffered state swap on full accept, and deferred single-CB GPU DeltaNet replay commit (`deltanet_commit_all30`) on partial or tree accept.
- **EcoSpec Online Expert-Overlap Feedback:** Accumulates active unique switch experts across all 40 layers on GPU and feeds a rolling overlap estimate into the expected-throughput planner so batch depth adapts automatically to MoE routing density.
- **Single-Pass GPU-Batched Continuous Batching (`--max-batch 1..8`, default 4):** Serves up to **8 concurrent HTTP streams** simultaneously in **one GPU weight-read pass per step** on `Qwen4`, `Dense`, and `StandardMoE` (and up to 4 on `Qwen3.6 / Hybrid`), with 256-token GPU Paged KV on Qwen4 (free-list page reuse across all 8 slots) and independent per-slot KV, DeltaNet, QSA, and PLE caches allocated lazily on demand (zero extra RAM when running solo). On `Qwen4-35B-A3B` (`--max-batch 8 --kv-int8`), 8 simultaneous streams deliver **186.06 tok/s aggregate** in `30.46 GB` total physical footprint while keeping the zero-overhead solo fast path (Adaptive DFlash2 / MTP / N-gram speculative decode and GPU greedy burst) when 1 request is active.
- **Universal `--kv-int8` + Prefix Snapshot Cache:** Compact FP16 or symmetric Int8 (`--kv-int8`, ~49% smaller KV across all 4 engines) KV caches plus LRU prefix snapshots for instant multi-turn TTFT.

## Requirements

- Apple Silicon Mac with **Metal 4** support (macOS 26 / Metal 4 runtime).
- At least **32 GB unified memory** for 35B MoE models (48 GB+ recommended; 0.6B–1B dense models run on any 8 GB+ Apple Silicon Mac).
- Building from source only: Rust toolchain (`rustup` / `cargo`, Rust 2024 edition). Prebuilt binaries need zero dependencies.

## Quick Start

1. **Install prebuilt Apple Silicon binary (zero dependencies):**

```bash
# Homebrew
brew install srbryers/tap/sinter

# Or one-line installer
curl -fsSL https://raw.githubusercontent.com/srbryers/sinter/main/scripts/install.sh | sh
```

Or build from source:

```bash
cargo build --release
```

2. **Pull or serve any supported Hugging Face model in one command** (downloads into `$HF_HOME/hub` or `~/.cache/huggingface/hub` using `hf` if installed, or macOS built-in `curl` with resumable transfers):

```bash
# Serve Qwen4-35B-A3B with one-command MTP (auto-extracts ONLY the 484 MB MTP head via HTTP Range!)
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --port 8089

# Or serve Qwen4-35B-A3B with Native Metal 4 DFlash2 (block=8 parallel drafting, up to 202–216 tok/s JSON) + Int8 KV cache (~49% less KV RAM)
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \
  --kv-int8 \
  --port 8089

# Or serve Looped Qwen4-35B-A3B (auto-downloads the 24 MB recurrent-depth adapter, T=2 or T=3)
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B \
  --loop-depth 3 \
  --port 8089

# Or pre-pull just the 484 MB Qwen4 MTP head once (auto-discovered on future Qwen4 runs)
sinter pull --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp
sinter --bench-qwen4 --model mlx-community/Qwen4-35B-A3B-4bit-text

# Optional: pull the Qwen3.6 MTP draft head for 3-4x speculative decode speed on Qwen3.6
sinter pull mlx-community/Qwen3.6-35B-A3B-MTP-4bit

# Start the OpenAI-compatible HTTP server for Qwen3.6 (auto-downloads if not yet cached)
sinter serve mlx-community/Qwen3.6-35B-A3B-4bit \
  --host 127.0.0.1 \
  --port 8089 \
  --idle-unload-secs 300 \
  --lazy
```

You can also serve other supported checkpoints directly by repo ID (for example `sinter serve mlx-community/Llama-3.2-1B-Instruct-4bit`, `sinter serve mlx-community/Qwen3-0.6B-4bit`, or `sinter serve lmstudio-community/Qwen3-Coder-Next-MLX-4bit`), pass a local `.gguf` file (`sinter serve /path/to/model.gguf`), or pull-and-serve a single GGUF file directly from Hugging Face:

```bash
# Serve Unsloth high-accuracy mixed-precision Qwen4 (8-bit non-expert / 4-bit gate+up / 5-bit down_proj)
sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \
  --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --port 8089

# Fuse an uncensored PEFT MoE LoRA (including 3D expert target_parameters) at load time (0.00 ms runtime overhead)
sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \
  --lora OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --port 8089

# Or abliterate any local MLX model directly on Metal 4 (no Python/PyTorch needed, 0.00 ms runtime overhead)
# Use --surgical on Qwen4-35B-A3B to edit only 6 DeltaNet out_proj matrices (2 of 7 shards, minimal drift)
sinter abliterate --model mlx-community/Qwen4-35B-A3B-4bit-text --out ./Qwen4-surgical --surgical --hardlink
sinter serve mlx-community/Qwen3-4B-4bit --abliterate --port 8089

# Or serve Dense, Standard MoE, Hybrid MoE, or Qwen4 (`qwen4exp`) GGUFs directly from Hugging Face
sinter serve unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf --port 8089
sinter serve bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q8_0.gguf --port 8089
sinter serve bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --port 8089
sinter serve unsloth/Qwen3-30B-A3B-GGUF:Qwen3-30B-A3B-Q4_K_M.gguf --port 8089
sinter serve unsloth/Qwen3.5-35B-A3B-GGUF:Qwen3.5-35B-A3B-Q4_K_M.gguf --port 8089
sinter serve OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --port 8089
```

3. **Send a streaming chat completion request:**

```bash
curl http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen4-35B-A3B-4bit-text",
    "messages": [{"role": "user", "content": "Explain why ocean tides happen twice a day."}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": true
  }'
```

## Client Recipes

`sinter serve` exposes both an OpenAI-compatible API (`http://127.0.0.1:8089/v1/chat/completions`) and a native **Anthropic Messages API** (`http://127.0.0.1:8089/v1/messages` + `/v1/messages/count_tokens`) with streaming thinking blocks and tool calls (`tool_calls` / `tool_use`). `GET /health` returns HTTP `503` (`{"status":"loading"}`) while initial weights load and HTTP `200` (`{"status":"ok","loaded":true}`) as soon as the server is ready.

### Claude Code (Direct, Zero Proxy)

Verified live against **Claude Code 2.1.296** (`Read` tool call + `tool_result` round-trip over native `POST /v1/messages`, 32 MB body limit, and `cache_read_input_tokens` prefix-cache reporting):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 \
ANTHROPIC_API_KEY=sinter \
claude --model mlx-community/Qwen4-35B-A3B-4bit-text
```

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="sinter")
stream = client.chat.completions.create(
    model="mlx-community/Qwen4-35B-A3B-4bit-text",
    messages=[{"role": "user", "content": "Write a haiku about unified memory."}],
    extra_body={"enable_thinking": False},  # omit to keep reasoning traces
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### Continue (`~/.continue/config.yaml`)

```yaml
models:
  - name: Qwen4-35B-A3B (sinter)
    provider: openai
    model: mlx-community/Qwen4-35B-A3B-4bit-text
    apiBase: http://127.0.0.1:8089/v1
    apiKey: sinter
```

### Cline / Roo Code (VS Code)

- **API Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:8089/v1`
- **API Key:** `sinter`
- **Model ID:** `mlx-community/Qwen4-35B-A3B-4bit-text`

### Open WebUI

In **Settings -> Connections -> OpenAI API**:

- **URL:** `http://127.0.0.1:8089/v1` (or `http://host.docker.internal:8089/v1` when running Open WebUI in Docker with `sinter serve --host 0.0.0.0`)
- **API Key:** `sinter`

## CLI Options

```text
sinter pull <org/repo>                   Download a Hugging Face model into the local HF cache
sinter pull --mtp [org/repo]             Extract & cache only the ~484 MB Qwen4 MTP head via HTTP Range
sinter merge-lora --model <base> --lora <adapter> --out <dir>
                                         Fuse a PEFT (2D linear + 3D MoE target_parameters) or MLX LoRA adapter permanently into an MLX directory
sinter abliterate --model <base> --out <dir> [--strength <f>] [--include-experts]
                                         Local Metal 4 biprojected refusal-direction abliteration (0.00 ms runtime overhead)
sinter serve [model-or-repo] [OPTIONS]   Start OpenAI/Anthropic HTTP server (auto-downloads repo IDs; supports assistant prefill)
sinter --bench-autoresearch              Run 4-workload speculative benchmark
sinter --xray                            Stage-by-stage GPU timing X-ray
sinter --ref <dir> [--out <path>]        Run MLX layer/token parity & latency suite
sinter --phase0 [--out <path>]           Run Metal 4 microbenchmark suite
```

Key server flags:

| Flag | Default | Description |
|---|---|---|
| `--host <addr>` | `127.0.0.1` | Bind address |
| `--port <port>` | `8089` | Bind port |
| `--model <path-or-repo>` | `mlx-community/Qwen3.6-35B-A3B-4bit` | Local snapshot directory or HF repo ID (auto-downloads if needed) |
| `--lora <path-or-repo>` | off | PEFT (including 3D MoE `target_parameters`) or MLX LoRA adapter dir/repo (load-time fused & cached, 0.00 ms runtime overhead) |
| `--abliterate` | off | Run local Metal 4 biprojected refusal-direction abliteration and cache the modified checkpoint (0.00 ms runtime overhead) |
| `--abliterate-strength <f>` | `1.0` | Refusal orthogonalization strength when `--abliterate` is enabled |
| `--abliterate-experts` | off | Also orthogonalize 3D MoE expert `down_proj` weights during abliteration |
| `--system-prompt <text>` | off | Default system prompt injected when a request omits a system message |
| `--mtp <path-or-repo>` | HF cache auto | Local snapshot or HF repo ID for MTP draft head |
| `--dflash <path-or-repo>` | off | Native Metal 4 DFlash2 block-diffusion drafter dir or HF repo (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`, block width 8) |
| `--kv-int8` | off | Symmetric per-token Int8 KV cache for Qwen4 Full Attention (~49.2% KV memory & attention bandwidth reduction) |
| `--model-id <name>` | repo ID / folder name | Model name returned by `/v1/models` |
| `--max-seq <n>` | `8192` | Maximum context length |
| `--max-batch <n>` | `4` | Max concurrent requests for continuous batching (`1..=4`) |
| `--idle-unload-secs <n>` | `300` | Unload GPU weights after idle seconds (`0` disables) |
| `--lazy` | off | Defer loading weights until first request |
| `--no-mtp` | off | Disable MTP neural drafter (keep n-gram drafter) |
| `--no-speculative` | off | Disable speculative decoding (`B = 1` persistent only) |
| `--moe-budget <n>` | `0` (exact) | Optional MoE-Spec max unique switch experts/layer during verification (e.g. `16`) |
| `--moe-3bit` | off | Opt-in 3-bit MoE weight compression |
| `--loop-adapter <path-or-repo>` | off | Qwen4 recurrent-depth loop adapter dir or HF repo (e.g. `sliderforthewin/Looped-Qwen4-35B-A3B`) |
| `--loop-depth <n>` | `3` | Recurrent loop depth `T` (`2` or `3`) when `--loop-adapter` is set |
| `--loopcd-omega <f>` | `0.0` | Optional thinking-only `LoopCD-Hidden` extrapolation weight (e.g. `0.15`) |
| `--echolock-thresh <f>` | `0.0` | Optional EchoLock adaptive `T=2/T=3` loop halting threshold (e.g. `0.25`) |
| `--tgs <n>` | auto | Override auto-scaled persistent threadgroup count |

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/unload`.

## Reproducing Benchmarks

Run the portable HTTP benchmark against `mlx_lm` (or standalone with `--mlx-url none`):

```bash
python3 scripts/bench_vs_mlx.py \
  --sinter-url http://127.0.0.1:8089 \
  --mlx-url http://127.0.0.1:8088 \
  --out bench_results.json
```

Run the direct engine 4-workload benchmark (with strict exact-match gate in lossless mode):

```bash
./target/release/sinter --bench-autoresearch
```

## Roadmap

- **Higher-concurrency batching (`B = 8..16`) & paged KV caches:** Scale continuous batching past 4 concurrent slots with paged block tables for multi-agent coding workloads.
- **Int8 KV cache across Qwen3.6 / Dense / Standard MoE & FP8/Q4 KV options:** Extend `--kv-int8` beyond Qwen4 Full Attention to all engine families for ultra-long contexts.
- **Apple M5 / Metal 4 TensorOps (`MTLTensor` / neural accelerators):** Add a TensorOps matmul path for prefill and `B >= 4` verification once M5 hardware is available.

## License

MIT — see [LICENSE](LICENSE).
