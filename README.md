# sinter

A pure Rust + hand-fused **Metal 4** persistent LLM inference engine for Apple Silicon, supporting **Qwen4 (`qwen4_moe` with Hyper-Connections, zero-copy mmap PLE n-gram tables, QSA, and native MTP)**, **Qwen3.5 / Qwen3.6 / Qwen3-Next MoE**, **Standard MoE**, and **Dense GQA Transformers** (`Qwen3`, `Llama 3`, `Mistral`, `Qwen2`) with lossless speculative decoding and one-command Hugging Face downloads.

`sinter` reads `config.json` at load time, injects model-specific constants into hand-tuned Metal 4 shaders, fuses all transformer layers into a single persistent GPU kernel, packs 4-bit weights into unified GPU-private buffers, and serves an OpenAI-compatible HTTP API with zero quality loss by default.

## Supported Models

### Qwen4 Hybrid MoE (`qwen4_moe`)

Native Metal 4 persistent kernels for Qwen4's 4-stream Hyper-Connections, zero-copy mmap PLE n-gram tables (saves ~12 GB GPU RAM), QSA sparse attention, and official MTP neural drafter with trimmed 65K draft vocabulary:

| Model | Layers | Experts | Routing | Vocab | Status |
|---|---|---|---|---|---|
| `mlx-community/Qwen4-35B-A3B-4bit-text` (+ Qwen4 MTP 4-bit) | 40 (30 DN + 10 FA, PLE L1) | 256 + 1 | Top-8 | 248,320 | Verified M3 Ultra benchmarks + HTTP serve |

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
| `bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` | 16L, H=2048, I=1024, E=64 top-8, full QK-norm (`Q4_K`) | — | **174–179 tok/s** | **56.5 ms** TTFT (2.80s GGUF load, 3.90 GB weights) | — | Live HF MoE GGUF verified end-to-end via `sinter serve` |

## Verified M3 Ultra Benchmarks

### Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit-text`)

Measured on an **Apple M3 Ultra (60-core GPU, 96 GB unified memory)** against `mlx-lm 0.32.3.dev26` on the same 4-bit checkpoint (speculative column uses the 484 MB official Qwen4 MTP head auto-extracted via HTTP Range from `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` with trimmed 65K draft vocab):

| Metric | Apple `mlx-lm 0.32.3.dev26` | `sinter` Base (`B=1`) | `sinter` MTP Speculative (Lossless) | Delta vs `mlx-lm` |
|---|---|---|---|---|
| **Decode (4-task avg / tg128)** | 21.88 tok/s | **81.7–83.6 tok/s** | **92.14 tok/s** (508 tok) | **3.8x raw / 4.21x spec** |
| **JSON (128 tok)** | 21.88 tok/s | 83.62 tok/s | **107.25 tok/s** (71.9% acc) | **4.90x** |
| **Math (128 tok)** | 21.88 tok/s | 83.62 tok/s | **105.39 tok/s** (72.0% acc) | **4.82x** |
| **Code (128 tok)** | 21.88 tok/s | 83.62 tok/s | **82.43–88.72 tok/s** | **3.8x–4.05x** |
| **Prose (128 tok)** | 21.88 tok/s | 83.62 tok/s | **80.21 tok/s** (65.9% acc) | **3.67x** |
| **Prompt prefill (`pp256`)** | 578.3 tok/s | **811.5–879.2 tok/s** | **811.5–879.2 tok/s** | **+40% to +52%** |
| **GPU weight RAM** | 31.50 GB | **19.75 GB** | **20.23 GB** | **36% less RAM** |

> **Live streaming comparison (`stream_generate`):** On the exact same 114-token structured JSON prompt (`temperature=0`, uncontended sequential runs, zero prefix cache), `sinter serve` completes 367 tokens in **4.40s (96.8 tok/s decode, 20.2 GB GPU RAM)** vs Apple `mlx-lm 0.32.3.dev26` `stream_generate` at **12.28s (31.2 tok/s decode, 31.3 GB active / 31.6 GB peak GPU RAM)** — **3.1x faster decode, 2.8x faster wall-clock, 35% less GPU RAM**. ([1x real-time 60 FPS video](https://x.com/srbryers/status/2128926575663972442))

#### Looped Qwen4 Recurrent-Depth (`--loop-adapter sliderforthewin/Looped-Qwen4-35B-A3B`)

Supports the 24 MB MIT-licensed recurrent-depth adapter (`HCWorkspaceEntry` + `HCCrossPassMixer` with exact `v4` `delta_rms_match` + optional outlier-guarded `LoopCD-Hidden`), looping `L12..L27` inside the same single persistent Metal 4 dispatch with **0 GB extra base weights** and full compatibility with prefill, `B = 1..4` multi-slot batching, and lossless MTP speculative decoding:

| Mode | Exec Layers | Weight Footprint | Live HTTP Decode (MTP) | Notes |
|---|---:|---:|---:|---|
| **Stock `T = 1`** | 40 | 20.23 GB | **93.3 tok/s** (`86.6–97.6`) | Unchanged stock pipeline |
| **Looped `T = 2`** | 56 (`1.40x`) | 20.26 GB | **70.0 tok/s** (`67.0–74.0`) | 3.2x faster than `mlx-lm` stock `T = 1` (`21.88 tok/s`) |
| **Looped `T = 3`** | 72 (`1.80x`) | 20.26 GB | **56.3 tok/s** (`54.0–59.6`) | Base `48.25 tok/s`; stock MTP `67.5–73.9%` acc (`lossless_vs_b1=true`, `55.4 tok/s` 4-task avg) |
| **Looped `T = 3` + `LoopCD 0.15`** | 72 (`1.80x`) | 20.26 GB | **51.3 tok/s** (`46.6–57.4`) | Per-stream `8 * rms` outlier-guarded extrapolation |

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
- **Single-Pass GPU-Batched Continuous Batching (`--max-batch 1..4`, default 4):** Serves up to 4 concurrent HTTP streams simultaneously in **one GPU weight-read pass per step across all 4 engine families** (`Dense`, `StandardMoE`, `Qwen3.6 / Hybrid`, and `Qwen4`), with independent per-slot KV, DeltaNet, QSA, and PLE caches allocated lazily on demand (zero extra RAM when running solo) and zero state-snapshot/restore thrashing. Dense models fuse Embedding + all layers + Final RMSNorm + Batched LM Head + Per-Slot Argmax into one persistent Metal 4 megakernel with TG-SRAM activation caching (**1.52x** wall / **1.63x** decode scaling on `Llama-3.2-1B-Q8_0`, **1.30x** on `Qwen3-0.6B-Q4_K_M`, bit-exact parity vs `B = 1`). Qwen4 and Qwen3.6 run 40-layer persistent multi-slot kernels with expert deduplication and parallel per-slot PLE/DeltaNet/GQA updates (**1.69x–1.71x** wall on `Qwen4-35B-A3B`, **1.49x–1.67x** wall / **1.90x–1.95x** pure decode on `Qwen3.6-35B-A3B`) while keeping the zero-overhead solo fast path (MTP / N-gram speculative decode and GPU greedy burst) when 1 request is active.
- **FP16 KV Cache + Prefix Snapshot Cache:** Compact FP16 KV caches across all 10 Full Attention layers and the MTP layer, plus LRU prefix snapshots for instant multi-turn TTFT.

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
# Serve Dense, Standard MoE, or Hybrid MoE GGUFs directly from Hugging Face (no sidecar files needed)
sinter serve unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf --port 8089
sinter serve bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q8_0.gguf --port 8089
sinter serve bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --port 8089
sinter serve unsloth/Qwen3-30B-A3B-GGUF:Qwen3-30B-A3B-Q4_K_M.gguf --port 8089
sinter serve unsloth/Qwen3.5-35B-A3B-GGUF:Qwen3.5-35B-A3B-Q4_K_M.gguf --port 8089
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
sinter serve [model-or-repo] [OPTIONS]   Start OpenAI-compatible HTTP server (auto-downloads repo IDs)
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
| `--mtp <path-or-repo>` | HF cache auto | Local snapshot or HF repo ID for MTP draft head |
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
| `--loopcd-omega <f>` | `0.0` | Optional `LoopCD-Hidden` extrapolation weight (e.g. `0.15`) |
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

- **Qwen4 GGUF support & native 8-bit Hybrid MoE kernels:** Add GGUF loading for `qwen4_moe` once upstream Qwen4 GGUF exports stabilize, and extend native 8-bit (`Q8_0`) kernels to Hybrid MoE (`qwen3_5_moe` / `qwen3_next`).
- **Higher-concurrency batching (`B = 8..16`) & paged KV caches:** Scale continuous batching past 4 concurrent slots with paged block tables for multi-agent coding workloads.
- **Apple M5 / Metal 4 TensorOps (`MTLTensor` / neural accelerators):** Add a TensorOps matmul path for prefill and `B >= 4` verification once M5 hardware is available.

## License

MIT — see [LICENSE](LICENSE).
