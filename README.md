# sinter

**Pure Rust + hand-fused persistent GPU megakernel LLM inference engine for Apple Silicon (Metal 4) and NVIDIA GPUs (CUDA).**

[![Release](https://img.shields.io/badge/release-v0.34.0-blue)](https://github.com/srbryers/sinter/releases)
[![CI](https://github.com/srbryers/sinter/actions/workflows/ci.yml/badge.svg)](https://github.com/srbryers/sinter/actions/workflows/ci.yml)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204-black)](https://developer.apple.com/metal/)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA-CUDA%20sm__75%2B-76B900)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Supported Models](#supported-models) · [Clients](#clients) · [Architecture](#architecture) · [CLI](#cli-reference)

---

`sinter` reads `config.json` at load time, compiles model-specific constants into hand-tuned **Metal 4** or **CUDA (NVRTC)** shaders, fuses transformer layers into a persistent GPU megakernel, and serves **OpenAI Chat**, **OpenAI Responses**, and **Anthropic Messages** APIs from a single zero-dependency Rust binary.

### Highlights

- **Apple Silicon (`M3 Ultra`, Metal 4):** **162.3 tok/s avg (271.4 tok/s JSON, 362.1 tok/s code edits)** on Qwen4-35B-A3B with lossless Adaptive DFlash2 + Prompt Lookup speculative decoding — **35% less GPU RAM** than `mlx-lm` (**20.2 GB** vs 31.5 GB).
- **NVIDIA GPUs (`L4 24 GB`, CUDA):** Native zero-dependency CUDA backend (`libcuda.so` + `libnvrtc.so` loaded dynamically at runtime) running Qwen4-35B-A3B 4-bit in **19.75 GB VRAM** at **87.3–90.8 tok/s** baseline (`B=1`), **91.5–95.1 tok/s** prose & **140.2 tok/s** code with Adaptive DFlash2, **197.2 tok/s** multi-slot (`B=4`), and **919 tok/s** Tensor Core WMMA prefill.
- **100% lossless greedy parity** by default across base decode, MTP, DFlash2, Prompt Lookup, and continuous batching (`B = 1..8` on Metal, `B = 1..4` on CUDA).
- **Ready for coding agents:** direct **Claude Code** (`/v1/messages`) and **Codex / OpenCode** (`/v1/responses`) support, streaming `<tool_call>` grammar validation, `json_schema` enforcement, `thinking_budget` caps, automatic prefix caching, and instant SSE disconnect abort.
- **Native Metal 4 Qwen4 Vision** (`257 ms` multimodal TTFT, `0 ms` ViT re-encode on turn 2+) and **1M-token context** (`--max-seq 1048576` in `29.45 GB` RAM).

> **Live side-by-side streaming (`stream_generate`, 367-token JSON, `temp=0`):** `sinter serve` finishes in **4.40s (96.8 tok/s decode, 20.2 GB GPU RAM)** vs Apple `mlx-lm 0.32.3.dev26` at **12.28s (31.2 tok/s decode, 31.3 GB active / 31.6 GB peak)** — **3.1x faster decode, 2.8x faster wall-clock, 35% less RAM**. [Watch 1x real-time 60 FPS video](https://x.com/srbryers/status/2128926575663972442)

---

## Quick Start

### 1. Install

```bash
# macOS Apple Silicon (Homebrew, recommended)
brew install srbryers/tap/sinter

# macOS Apple Silicon OR Linux x86_64 (NVIDIA CUDA) — one-line prebuilt installer
curl -fsSL https://raw.githubusercontent.com/srbryers/sinter/main/scripts/install.sh | sh
```

Or build from source (requires Rust 2024 edition):

```bash
cargo build --release
```

### 2. Serve a model

`sinter serve` downloads Hugging Face checkpoints automatically into `$HF_HOME/hub` (or `~/.cache/huggingface/hub`).

```bash
# Apple Silicon (Metal 4): Qwen4-35B-A3B with Adaptive DFlash2 + Int8 KV cache
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \
  --kv-int8 \
  --port 8089

# Linux NVIDIA GPU (CUDA, fits on a single 24 GB GPU like L4 / RTX 3090 / RTX 4090):
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \
  --max-batch 4 \
  --port 8089
```

<details>
<summary>More launch recipes (MTP, Unsloth mixed-precision, LoRA, GGUF, Looped Qwen4, Abliteration)</summary>

```bash
# Qwen4-35B-A3B with official MTP head (auto-extracts only the 484 MB MTP head via HTTP Range)
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --port 8089

# Unsloth mixed-precision Qwen4 (8-bit non-expert / 4-bit gate+up / 5-bit down_proj)
sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \
  --kv-int8 \
  --port 8089

# Load-time fused PEFT 3D MoE LoRA (0.00 ms runtime overhead)
sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \
  --lora OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --mtp mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --port 8089

# Looped Qwen4 recurrent-depth adapter (24 MB, T=2 or T=3, 0 GB extra base weights)
sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \
  --loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B \
  --loop-depth 3 \
  --port 8089

# Qwen3.6-35B-A3B with lazy load + 5-minute idle unload
sinter pull mlx-community/Qwen3.6-35B-A3B-MTP-4bit
sinter serve mlx-community/Qwen3.6-35B-A3B-4bit \
  --host 127.0.0.1 --port 8089 --idle-unload-secs 300 --lazy

# Single-file GGUF directly from Hugging Face (Dense, Standard MoE, Hybrid MoE, or Qwen4)
sinter serve unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf --port 8089
sinter serve bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q8_0.gguf --port 8089
sinter serve bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --port 8089
sinter serve OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --port 8089

# Surgical Metal 4 abliteration (no Python/PyTorch; edits 6 DeltaNet out_proj matrices on Qwen4)
sinter abliterate --model mlx-community/Qwen4-35B-A3B-4bit-text --out ./Qwen4-surgical --surgical --hardlink
```

</details>

### 3. Send a request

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

---

## Benchmarks

All numbers below were measured on an **Apple M3 Ultra (60-core GPU, 96 GB unified memory)** against Apple `mlx-lm 0.32.3.dev26` on the identical 4-bit checkpoint with exact greedy parity verified (`temperature=0`).

### Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit-text`)

| Workload / Metric | `mlx-lm 0.32.3` | `sinter` Base (`B=1`) | `sinter` MTP (`B=4`) | `sinter` Adaptive DFlash2 + Lookup | Peak vs `mlx-lm` |
|---|---:|---:|---:|---:|---:|
| **4-Task Average (`tg128`)** | 21.88 tok/s | **119.59 tok/s** | **127.59 tok/s** | **162.32 tok/s** | **7.42x** |
| **Structured JSON** | 21.88 tok/s | 119.59 tok/s | 147.03 tok/s | **271.36 tok/s** | **12.40x** |
| **Math Reasoning** | 21.88 tok/s | 119.59 tok/s | 139.81 tok/s | **239.47 tok/s** | **10.94x** |
| **Code Generation / Edit** | 21.88 tok/s | 119.59 tok/s | 109.39 tok/s | **116.47** (**362.1** CodeEdit) | **5.32x–16.55x** |
| **Prose** | 21.88 tok/s | 119.59 tok/s | 121.14 tok/s | **122.02 tok/s** | **5.58x** |
| **Concurrent HTTP (`S=2 / 3 / 4 / 8`)** | — | — | — | **200.0 / 203.0 / 218.5 / 186.1 tok/s** | **9.99x** |
| **Prefill (`pp256 / pp512 / pp1024`)** | 578.3 tok/s (`pp256`) | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **1,370.5 / 1,600.2 / 1,777.0 tok/s** | **2.37x–3.07x** |
| **GPU Weight RAM** | 31.50 GB | **19.75 GB** | **20.23 GB** | **20.29 GB** | **36% less RAM** |

*Notes:* Adaptive DFlash2 uses `RadixArk/Qwen4-35B-A3B-Dflash2` (539.9 MB Q8 drafter) with a compact SLC-resident 65K + 512-token dynamic supplement draft head (`-42%` draft latency, opt out via `--dflash-full-head`) and dynamic `B = 2..8` verification. On `unsloth/Qwen4-35B-A3B-MLX-4bit` (mixed `8b/4b/5b`), DFlash2 reaches **216.29 tok/s JSON** (`112.6 tok/s` avg, `23.03 GB` RAM, `max_logit_diff = 0.01583`).

### Live Multi-Turn Agentic & Concurrency Benchmark (`sinter bench`)

Measured live over HTTP SSE (`sinter bench --concurrency 1,4,8 --prompt-tokens 4096 --max-tokens 128`) on **Apple M3 Ultra** serving `unsloth/Qwen4-35B-A3B-MLX-4bit` (`Metal 4`, `--kv-int8`, `--dflash RadixArk/Qwen4-35B-A3B-Dflash2`) with **zero manual `cache_control` flags**:

| Workload | Prompt tok | Cached tok | Cache Hit | TTFT (ms) | TTFT Speedup | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **Agentic Turn 1 (cold, 4 tools)** | 6,218 | 0 | 0.0% | 4,502.2 | 1.0x | 114.3 |
| **Agentic Turn 2 (auto prefix cache)** | 6,381 | 6,182 | **96.9%** | **713.9** | **6.3x** | **165.2** |
| **Agentic Turn 3 (auto cache + JSON)** | 6,545 | 6,214 | **94.9%** | **494.3** | **9.1x** | **170.5** |
| **Structured JSON Decode (`tg128`)** | 59 | 0 | 0.0% | 155.6 | — | **180.7** |

| Concurrent Clients (6.2K shared prefix) | Success | Aggregate tok/s | Avg Client tok/s | p50 TTFT (ms) | p95 TTFT (ms) | Avg Cache Hit |
|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | **1/1** | 108.4 | 131.9 | **218.0** | 218.0 | **98.8%** |
| **`B = 4`** | **4/4** | **134.2** | 39.1 | **444.8** | 717.9 | **99.1%** |
| **`B = 8`** | **8/8** | **196.8** | 28.4 | **730.2** | 1,106.7 | **99.4%** |

### NVIDIA CUDA Benchmarks (`NVIDIA L4 24 GB`, `sm_89`)

Measured on a single **NVIDIA L4 (24 GB VRAM, 300 GB/s)** running `mlx-community/Qwen4-35B-A3B-4bit-text` (19.75 GB VRAM, host-mmapped PLE tables = 0 GB VRAM) + `RadixArk/Qwen4-35B-A3B-Dflash2` (514.8 MB VRAM):

| Workload | Measured Throughput (L4) | Speedup / Details |
|---|---:|---|
| **Baseline Decode (`B = 1` persistent cooperative megakernel)** | **87.3–90.8 tok/s** | 11.0–11.45 ms/tok |
| **Adaptive DFlash2 Prose (`B = 2..8` + cooldown)** | **91.5–95.1 tok/s** | **1.05x–1.11x** vs `B=1` (`draft = 2.64 ms`, `avgB = 4.3`) |
| **Adaptive DFlash2 + N-gram Code** | **140.2 tok/s** | **1.61x** vs `B=1` (`AL = 3.62–4.00`) |
| **Multi-Slot Continuous Batching (`B = 2`)** | **112.6–116.9 tok/s** | 56.3–58.4 tok/s/user (`17.1–17.8 ms/step`) |
| **Multi-Slot Continuous Batching (`B = 4`)** | **192.3–197.2 tok/s** | 48.1–49.3 tok/s/user (`20.3–20.8 ms/step`) |
| **Long Prefill (`2,560 tokens`, `QSA=true`)** | **899–919 tok/s** | Tensor Core WMMA prefill + grouped MoE |
| **Live Multi-Turn Prefix Cache (`sinter serve`)** | **89.6% cache hit** | **11.9x** TTFT speedup across turns |
| **Dense GQA (`Qwen3-4B-4bit`, `2.27 GB` VRAM)** | **1,089.7 tok/s** prefill, **91.2 tok/s** decode | **`11.4 ms` max decode gap** during concurrent 4,366-tok prefill |

<details>
<summary><strong>Long-Context Prefill, 1M Context, Prefix Cache & Vision</strong></summary>

- **QSA Sparse Prefill (Zero-Spill Hardware-MMA FlashAttention-2 + FP16 activations + 4-chunk tiled-MMA block scoring + 3-pass radix top-512 selection):**
  - `19.7K` tokens: **1,796.1 tok/s** (`11.02s`, `2.40x` faster than `v0.15.0`)
  - `37.6K` tokens: **1,669.4 tok/s** (`22.55s`)
  - `65.8K` tokens: **1,544.2 tok/s** (`42.64s`) with exact needle retrieval
  - `v0.32.0` QSA block selection speeds up **21.9–26.2%** from 65K (`1.83 -> 1.43 ms`) to 1M context (`27.13 -> 20.01 ms`), with **2.02x** faster 1M single-token radix top-512 (`2.812 -> 1.392 ms`).
  - Attention per token is constant (top-512 blocks + local block). The indexer still scores **every** earlier 4-token block for each new token, so that part grows with prompt length; with 4-chunk tiled-MMA scoring it stays compact as context grows.
- **1M-token context:** Verified at `--max-seq 1048576` in **29.45 GB** physical RAM via lazy 256-token CoW paged QSA indexers.
- **Realistic long-prompt TTFT (cold, no prefix-cache hit):** measured on a 60-core M3 Ultra with `--kv-int8` + DFlash2, needle at 75% depth, greedy; all needles recovered:

  | Prompt tokens | TTFT | Effective prefill |
  |---:|---:|---:|
  | 32K | 24 s | ~1,330 tok/s |
  | 114K | 87 s | ~1,310 tok/s |
  | 229K | 179 s | ~1,280 tok/s |
  | 526K | 398 s (~6.6 min) | ~1,320 tok/s |

  Scale roughly with GPU core count on other chips. Set client/proxy timeouts accordingly (a 300 s timeout is too short for 500K-token cold prompts). Repeat prompts hit the prefix cache (`cache_control` / `--prefix-cache-dir`) and skip this cost.
- **Persistent Disk Prefix Cache (`cache_control`):** On a 1,462-token system prompt, warm RAM hits take **72.2 ms** (**28.4x** faster than 2,050.2 ms cold prefill) and cold restarts restore from `--prefix-cache-dir` in **375.2 ms** (**5.46x** faster).
- **Per-64-group `--kv-int8` & Per-32-group `--kv-q4` (all 4 engine families):** `--kv-int8` cuts KV memory ~47–49% across Dense, Standard MoE, Hybrid MoE, and Qwen4 (`0.04185` max logit diff vs FP16, lossless DFlash2 parity). `--kv-q4` packs 4-bit affine KV caches across all 4 families for **68.75% less KV RAM** than FP16 (**41.2%** less than Int8), delivering **1,903 tok/s** `pp1024` and **166.2 tok/s** 4-workload MTP speculative decode on Qwen4-35B-A3B.
- **Qwen4 Vision:** 27-layer ViT + 2x2 PatchMerger + 3D M-RoPE runs natively on Metal 4 with **257 ms** multimodal TTFT, **175 tok/s** DFlash2 decode, and **0 ms** ViT re-encode on subsequent turns.

</details>

<details>
<summary><strong>Qwen3.6-35B-A3B Benchmarks</strong> (live HTTP streaming vs <code>mlx_lm</code>)</summary>

| Workload | `mlx_lm` HTTP | `sinter` Base (`B=1`) | `sinter` Speculative (Lossless) | Speedup | Parity |
|---|---:|---:|---:|---:|---|
| **Cold Prose** | 48.7 tok/s | 109.4 tok/s | **138.3 tok/s** (146.8 direct) | **2.84x** | FP tie-break near argmax |
| **Math Reasoning (`<think>`)** | 48.4 tok/s | 108.9 tok/s | **165.0 tok/s** | **3.41x** | Exact |
| **Code Edit** | 48.4 tok/s | 105.8 tok/s | **187.3 tok/s** | **3.87x** | Exact |
| **Structured JSON** | 48.7 tok/s | 107.9 tok/s | **204.9 tok/s** | **4.21x** | Exact |

Prefill (`pp512`): ~905 tok/s. Weight footprint: ~20.1 GB (+480 MB MTP head); drops below 1 GB when idle via `--idle-unload-secs` or `POST /v1/unload`. Optional `--moe-budget 16` pushes direct Code Edit to **198.7 tok/s** and JSON to **214.0 tok/s** (default `0` = 100% exact).

</details>

<details>
<summary><strong>Dense &amp; Standard MoE Benchmarks</strong> (Qwen3, Llama 3.2, OLMoE)</summary>

| Model | Geometry | `mlx_lm` Decode | `sinter` (`B=1`) | `sinter` GPU-Burst | Prefill (`pp256`) |
|---|---|---:|---:|---:|---:|
| `mlx-community/Qwen3-0.6B-4bit` | 28L, H=1024, GQA 16/8 | 179.9 tok/s | **301.5–446.3 tok/s** | **457.4 tok/s** (peak **507.3**, **2.82x**) | 1,056 tok/s |
| `mlx-community/Llama-3.2-1B-Instruct-4bit` | 16L, H=2048, GQA 32/8 | 218.5 tok/s | **320.9–383.9 tok/s** | **423.7 tok/s** (peak **449.4**, **2.06x**) | 778 tok/s |
| `mlx-community/Qwen3-4B-4bit` | 36L, H=2560, GQA 32/8 | — | **155.0 tok/s** | **174.9 tok/s** | **1,177.2 tok/s** |
| `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF` (`Q4_K_M`) | 16L, H=2048, 64E top-8 | — | **174–179 tok/s** | 56.5 ms TTFT (3.90 GB) | — |

</details>

<details>
<summary><strong>Looped Qwen4 Recurrent-Depth Benchmarks</strong> (<code>--loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B</code>)</summary>

| Mode | Exec Layers | Weight Footprint | Direct MTP 4-Task Avg (`B=1`) | Notes |
|---|---:|---:|---:|---|
| **Stock `T = 1`** | 40 | 20.23 GB | **121.93 tok/s** (`107.13`) | Single-dispatch LM head + 2-branch MTP trees |
| **Looped `T = 2`** | 56 (`1.40x`) | 20.26 GB | **70.0 tok/s** (HTTP) | 3.2x faster than `mlx-lm` stock `T = 1` |
| **Looped `T = 3` + EchoLock 0.25 + LoopCD 0.15** | 72 (`1.80x`) | 20.26 GB | **71.70 tok/s** (`73.96` EchoLock) | Math 76.67, JSON 76.68; thinking-only LoopCD |

</details>

---

## Supported Models

| Family | Formats | Example Checkpoints | Notes |
|---|---|---|---|
| **Qwen4 Hybrid MoE** (`qwen4_moe`) | MLX (4-bit, mixed 8b/5b/4b), GGUF (`qwen4exp`) | `mlx-community/Qwen4-35B-A3B-4bit-text`, `unsloth/Qwen4-35B-A3B-MLX-4bit`, `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` | 4-stream Hyper-Connections, mmap PLE tables, QSA 1M context, native Vision, DFlash2, MTP, PEFT MoE LoRA, Looped Qwen4 |
| **Qwen3.6 / Qwen3.5 / Qwen3-Next** (`qwen3_5_moe`, `qwen3_next`) | MLX 4-bit, GGUF (`Q4_K`–`Q6_K`) | `mlx-community/Qwen3.6-35B-A3B-4bit`, `mlx-community/Qwen3.5-35B-A3B-4bit`, `lmstudio-community/Qwen3-Coder-Next-MLX-4bit`, `mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit` | Config-driven 40–48L DeltaNet + Full Attention, 256/512 experts, top-8/10 routing, MTP speculative decode |
| **Standard MoE** (`qwen3moe`, `qwen2moe`, `mixtral`, `olmoe`) | MLX 4-bit, GGUF (`Q4_K`–`Q8_0`, `F16`/`BF16`) | `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF`, `unsloth/Qwen3-30B-A3B-GGUF` | Native 8-bit Metal 4 kernels for `Q8_0`/`F16`/`BF16`/`F32`; full QK-norm support |
| **Dense GQA** (`qwen3`, `llama`, `mistral`, `qwen2`) | MLX 4-bit, GGUF (`Q4_0`–`Q8_0`, `F16`/`BF16`/`F32`) | `mlx-community/Qwen3-0.6B-4bit`, `mlx-community/Qwen3-4B-4bit`, `mlx-community/Llama-3.2-1B-Instruct-4bit` | Single-dispatch GPU-burst streaming (up to 32 tokens per GPU launch), automatic Llama/Mistral interleaved-RoPE conversion |

---

## Clients

`sinter serve` exposes both **OpenAI** (`/v1/chat/completions`, `/v1/completions`) and **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) APIs with streaming thinking blocks, tool calls, vision inputs, and prefix-cache accounting.

### Claude Code (Direct, Zero Proxy)

Verified live against **Claude Code 2.1.296** (`Read` tool call + `tool_result` round-trip, 32 MB body limit, `cache_read_input_tokens` reporting):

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

### Editors & Web UIs

| Client | Configuration |
|---|---|
| **Continue** (`~/.continue/config.yaml`) | `provider: openai`, `apiBase: http://127.0.0.1:8089/v1`, `apiKey: sinter`, `model: mlx-community/Qwen4-35B-A3B-4bit-text` |
| **Cline / Roo Code** | API Provider: `OpenAI Compatible`, Base URL: `http://127.0.0.1:8089/v1`, API Key: `sinter` |
| **Open WebUI** | OpenAI API URL: `http://127.0.0.1:8089/v1` (or `http://host.docker.internal:8089/v1` in Docker with `--host 0.0.0.0`) |

**HTTP Endpoints:** `GET /health` (`503` while loading, `200` when ready), `GET /v1/models` (includes live capability metadata), `POST /v1/responses` (OpenAI Responses API with streaming SSE lifecycle, `reasoning.effort`, tools, and `text.format` JSON schema), `POST /v1/chat/completions` (supports `reasoning_effort`), `POST /v1/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/score` (packed tree-masked prefix-shared `yes`/`no` GPU scorer on Dense + GPU-blit rewind on Qwen4, or dedicated `--judge-model` sidecar), `POST /v1/compact` (stateless constraint-pinning + Ranked Recall prompt compactor aligned on `cache_control` breakpoints), `POST /v1/embeddings` (OpenAI-compatible normalized Dense embeddings on main Dense model or `--embed-model` sidecar), `POST /v1/warmup`, `POST /v1/unload`.

---

## Architecture

- **Persistent Metal 4 & CUDA Megakernels:** On Apple Silicon, uses `MTL4CommandQueue`, residency sets, argument tables, and 128-byte cache-line-padded grid barriers to run all layers inside one persistent GPU dispatch (dense greedy decoding streams up to 32 tokens per launch). On NVIDIA GPUs, loads `libcuda.so.1` and `libnvrtc.so` dynamically at runtime (zero C/C++ build dependencies), launching cooperative persistent megakernels for `B = 1` decode, Tensor Core WMMA prefill, GPU-side penalty + exact Top-256 radix extraction (`2 KB/row` D2H instead of transferring full `248K`-vocab logits), and pre-captured CUDA Graphs (`1 cuGraphLaunch/step`) with 2-warp Tensor Core `mma.sync.aligned.m16n8k16` kernels for speculative verification (`B = 2..8`), DFlash2 drafting, and continuous multi-slot batching (`B = 1..4`).
- **Apple Silicon Device-Adaptive Tuning:** Probes GPU core count (`AGXAccelerator`), unified RAM, GPU working set (`recommendedMaxWorkingSetSize`), and GPU family (`Apple8` / `Apple9` / `Apple10+` TensorOps) at startup to auto-scale persistent threadgroups, prefill chunk size (`128..=1024`), continuous batching slots (`1..=8`), disk prefix cache size, and `--kv-int8` (auto-enabled when GPU headroom is tight or context `>= 64K`), while keeping every CLI flag as a strict override. Inspect your Mac anytime with `sinter --device`.
- **Apple9 Memory & SRAM Layout:** Packs 4-bit MLX weights into contiguous `StorageModePrivate` blocks (and native 8-bit blocks for `Q8_0`), pads 64-element activation groups to 68 elements to eliminate 32-way threadgroup SRAM bank conflicts, and leaves WindowServer headroom across 7-core laptops through 80-core Ultra workstations.
- **Adaptive Speculative Decoding:** Combines zero-cost prompt-lookup n-gram drafting, single-command-buffer fused commit+draft **DFlash2** block diffusion (`B = 2..8`, emitting the first target token immediately on TTFT before asynchronous draft commit), official **MTP** 2-branch trees (`RootSplit` / `Depth1Split`) with hardware indirect-dispatch early stop, and EcoSpec online expert-overlap feedback.
- **Continuous Batching, Chunked Prefill Interleaving & CoW Paged KV:** Serves up to `8` concurrent streams in a single GPU weight-read pass (`--max-batch 1..8`), backed by 256-token `Arc`-shared Copy-on-Write paged KV tables, multi-slot batched DFlash2 for `S = 2..3`, chunk-interleaved prefill across Metal 4 and CUDA (cutting concurrent decode max pause **17x** on M3 Ultra during 9.4K prefill and keeping L4 decode `max_gap` at **11.4 ms** during 4.3K prefill), and zero-overhead solo fast paths when 1 stream is active.
- **Zero-Allocation Grammar Guard, Ranked Recall Compaction & Agent Reliability:** Enforces `response_format: json_schema`, typed streaming `<tool_call>` grammars with O(1) free-string validation, and compaction-derived denied-target guards (`leave .bin untouched` -> token-level blocking on mutating tool calls), XML entity decoding, hard `thinking_budget` caps with a universal post-think EOS guard, OpenAI `presence_penalty`, interruptible chunked prefill, instant SSE client-disconnect abort, tree-masked batched `yes`/`no` GPU scoring (`POST /v1/score`), normalized Dense embeddings (`POST /v1/embeddings`), dedicated `--judge-model` / `--embed-model` sidecars, Qwen4 QSA attention salience readout, and opt-in Ranked Recall Compaction (`POST /v1/compact` + `--ranked-compaction`).
- **Load-Time Weight Transforms:** Fuses PEFT 2D linear + 3D MoE LoRAs and runs surgical Metal 4 refusal-direction abliteration at load time with `0.00 ms` runtime overhead.

---

## CLI Reference

```text
sinter serve [model-or-repo] [OPTIONS]   Start OpenAI & Anthropic HTTP server
sinter bench [--url <http://...>] [--concurrency 1,4,8] [--markdown|--json]
                                         Benchmark any live OpenAI-compatible server (cold/warm TTFT, prefix cache, JSON, concurrency)
sinter update [--check] [--version vX.Y.Z]
                                         Self-update from GitHub Releases (verifies SHA256SUMS)
sinter --device [--json]                 Print detected Apple Silicon profile and adaptive defaults
sinter pull <org/repo>                   Download a Hugging Face model into the local HF cache
sinter pull --mtp [org/repo]             Extract & cache only the ~484 MB Qwen4 MTP head via HTTP Range
sinter merge-lora --model <base> --lora <adapter> --out <dir>
                                         Permanently fuse a PEFT/MLX LoRA into an MLX checkpoint
sinter abliterate --model <base> --out <dir> [--surgical] [--strength <f>] [--include-experts] [--hardlink]
                                         Run Metal 4 refusal-direction abliteration locally
sinter --version                         Print version
```

### Common Server Flags

| Flag | Default | Description |
|---|---|---|
| `--host <addr>` / `--port <port>` | `127.0.0.1` / `8089` | Bind address and port |
| `--model <path-or-repo>` | `mlx-community/Qwen3.6-35B-A3B-4bit` | Local directory, `.gguf` file, or HF repo ID |
| `--dflash <path-or-repo>` | off | Native Metal 4 DFlash2 drafter (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`) |
| `--mtp <path-or-repo>` | HF cache auto | MTP neural draft head (disable with `--no-mtp`) |
| `--kv-int8` / `--kv-q4` / `--kv-fp16` | auto | KV cache precision across all 4 engine families: Int8 (`-47%` RAM, auto when RAM tight or ctx `>= 64K`), affine Q4 (`-68.75%` RAM), or FP16 |
| `--max-seq <n>` | `8192` | Maximum context length (up to `1048576` on Qwen4 QSA; cold 500K-token prompts take several minutes to prefill, see Long-Context Prefill) |
| `--max-batch <n>` | auto (`1..=8`) | Max concurrent continuous-batching slots (auto-scaled by RAM and chip tier) |
| `--prefill-chunk <n>` | auto (`128..=1024`) | GPU prefill chunk size (auto-scaled by GPU cores for smooth UI and concurrent decode interleaving) |
| `--ui-friendly` | off | Reserve ~25% GPU headroom and split prefill/decode slices for smooth macOS cursor & UI during generation |
| `--idle-unload-secs <n>` | `300` | Unload GPU weights after idle seconds (`0` disables) |
| `--lazy` | off | Defer loading weights until first request (or `/v1/warmup`) |
| `--vision <path-or-repo>` | auto | Explicit Qwen4 Vision weights (disable with `--no-vision`) |
| `--presence-penalty <f>` | `1.5` (Qwen think, `T>0`) / `0.0` | Server default `presence_penalty` when omitted (`0` disables Qwen thinking auto-default; `T=0` stays `0.0`) |
| `--thinking-budget <n>` | off | Server default thinking-token cap when omitted (closes cleanly via `</think>`) |
| `--prefix-cache-dir <dir>` | `~/.cache/sinter/prefixes` | Disk prefix cache directory (disable with `--no-disk-prefix-cache`) |

<details>
<summary>Advanced server &amp; benchmark flags</summary>

| Flag | Default | Description |
|---|---|---|
| `--model-id <name>` | repo / folder name | Model ID reported by `/v1/models` |
| `--system-prompt <text>` | off | Default system prompt when omitted by client |
| `--dflash-full-head` | off | Use full 248K DFlash2 draft head instead of 65K + 512 supplement |
| `--prefix-cache-max-gb <n>` | `8` | Max disk budget for persistent prefix cache snapshots |
| `--ranked-compaction` | off | Opt-in stateless Ranked Recall Compaction: pins negative/invariant rules verbatim, enforces denied targets in `ToolCallGuard`, recalls relevant older turns via BM25 + optional dense cosine & Qwen4 QSA salience, and aligns `cache_control` ahead of recalled slices |
| `--ranked-compaction-judge` | off | Enable Stage-2 GPU `yes`/`no` logprob rescoring (shortlisted to top 12 candidates) during `--ranked-compaction` (implies `--ranked-compaction`) |
| `--compact-at <n>` | ~85% of `--max-seq` | Token threshold triggering `--ranked-compaction` |
| `--judge-model <repo>` | off | Dedicated 4-bit MLX Dense sidecar model (Metal 4 & CUDA) for `/v1/score` and Stage-2 compaction judging (e.g. `mlx-community/Qwen3-Reranker-0.6B-4bit`) |
| `--embed-model <repo>` | off | Dedicated 4-bit MLX Dense sidecar model (Metal 4 & CUDA) for `/v1/embeddings` and hybrid semantic compaction recall (e.g. `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`) |
| `--no-speculative` | off | Disable all speculative decoding (`B = 1` persistent only) |
| `--moe-budget <n>` | `0` (exact) | Optional MoE-Spec max unique experts/layer during verification |
| `--moe-3bit` | off | Opt-in 3-bit MoE weight compression |
| `--lora <path-or-repo>` | off | Load-time fused PEFT/MLX LoRA adapter (cached) |
| `--abliterate` | off | Load-time Metal 4 abliteration (`--abliterate-strength`, `--abliterate-surgical`, `--abliterate-experts`) |
| `--loop-adapter <path-or-repo>` | off | Qwen4 recurrent-depth adapter (`--loop-depth`, `--loopcd-omega`, `--echolock-thresh`) |
| `--tgs <n>` | auto | Override auto-scaled persistent threadgroup count |
| `--metal3` | auto | Force Metal 3 fallback backend (auto-enabled on macOS 14/15; or `SINTER_METAL3=1`) |
| `--bench-qwen4` / `--bench-autoresearch` | — | Run built-in 4-workload exact-match benchmark suites |
| `--xray` / `--phase0` / `--ref <dir>` | — | Stage-by-stage GPU timing X-ray, Metal 4 microbenchmarks, or MLX parity test |

</details>

### Qwen4 Thinking-Mode Sampling & Long Output

Qwen4 / Qwen3.5 / Qwen3.6 thinking models can enter self-reinforcing `<think>` repetition loops when sampled at `temperature > 0` with `presence_penalty = 0` (the default in many OpenAI/Anthropic clients that do not expose `presence_penalty`).

- **Automatic Qwen thinking default:** When a thinking-mode request on Qwen4 / Qwen3.5 / Qwen3.6 uses `temperature > 0` and omits both `presence_penalty` and `repetition_penalty`, `sinter` applies Alibaba's recommended `presence_penalty = 1.5` (O(1) zero-allocation even at 128K output with DFlash2). Pass `--presence-penalty 0` on the CLI or `"presence_penalty": 0.0` per request to opt out. Greedy `temperature = 0` always stays strictly `0.0` (100% lossless parity).
- **Hard thinking cap & loop escape:** Pass `--thinking-budget <n>` (e.g. `--thinking-budget 8192`) to set a server-wide default cap when clients omit `thinking_budget`. At `temperature > 0`, `sinter` also detects deterministic degenerate repetition loops inside `<think>` (4 consecutive identical 16–128 token blocks) and cleanly closes `</think>` so the model proceeds to its final answer.

---

## Requirements

- **Apple Silicon Mac:** **Metal 4** (macOS 26+) or automatic **Metal 3 fallback** (macOS 14/15; pass `--metal3` or `SINTER_METAL3=1` to force). 32 GB+ unified memory for 35B MoE models (48 GB+ recommended); 8 GB+ for 0.6B–4B dense models.
- **Linux + NVIDIA GPU (CUDA):** `x86_64` Linux (glibc 2.35+, e.g. Ubuntu 22.04+, Debian 12+, Colab/RunPod/Lambda) with an NVIDIA GPU (`sm_75+` Turing/Ampere/Ada/Hopper/Blackwell; Tensor Core MMA paths active on `sm_80+`) and runtime NVIDIA driver + NVRTC (`libcuda.so.1` + `libnvrtc.so`). 24 GB+ VRAM fits Qwen4-35B-A3B 4-bit + DFlash2 (`19.75 GB` base + `0.5 GB` drafter, PLE mmapped on host RAM).
- **Build Dependencies:** None for prebuilt binaries; Rust 2024 toolchain only when building from source (no CUDA toolkit or `nvcc` required to compile).

## Reproducing Benchmarks

```bash
# Built-in one-command live agentic + concurrency benchmark (works against Sinter, oMLX, mlx_lm, llama-server)
sinter bench --url http://127.0.0.1:8089 --concurrency 1,4,8 --markdown

# HTTP streaming benchmark against mlx_lm (or standalone with --mlx-url none)
python3 scripts/bench_vs_mlx.py \
  --sinter-url http://127.0.0.1:8089 \
  --mlx-url http://127.0.0.1:8088 \
  --out bench_results.json

# Direct engine 4-workload benchmark with exact-match parity gate
./target/release/sinter --bench-qwen4 --model mlx-community/Qwen4-35B-A3B-4bit-text
```

## Roadmap

- **Apple M5 / Metal 4 TensorOps (`MTLTensor`):** TensorOps matmul path for prefill and `B >= 4` verification once M5 hardware is available.
- **Qwen4 125B-A6B (`Qwen3.8-Flash-Next`) real-weight validation & MTP/DFlash2 drafters:** Core Metal 4 prefill, persistent decode, and speculative verifier kernels are parameterized and GPU-parity tested for `H=2560, 48L, 512E top-10, I=640, GQA-12, 48V/16K` in `v0.28.0`; next is live checkpoint validation and 125B drafter support.
- **Broader Vision & multimodal checkpoints:** Extend native Metal 4 ViT support beyond Qwen4 Vision.

## License

Apache-2.0, see [LICENSE](LICENSE).
