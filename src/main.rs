#[cfg(target_os = "macos")]
mod abliterate;
mod audio;
#[cfg(target_os = "macos")]
mod bench;
mod bench_cli;
#[cfg(target_os = "macos")]
mod catalog;
mod compact;
mod config;
#[cfg(not(target_os = "macos"))]
mod cuda;
#[cfg(not(target_os = "macos"))]
mod cuda_dense;
#[cfg(not(target_os = "macos"))]
mod cuda_dflash2;
#[cfg(not(target_os = "macos"))]
mod cuda_qwen4;
#[cfg(not(target_os = "macos"))]
mod cuda_server;
#[cfg(target_os = "macos")]
mod dense;
#[cfg(target_os = "macos")]
mod device;
#[cfg(target_os = "macos")]
mod dflash2;
mod trellis_spec;
mod download;
mod e2ee;
mod gguf;
#[cfg(target_os = "macos")]
mod lora;
mod media;
mod model_spec;
mod recipes;
#[cfg(target_os = "macos")]
mod metal4;
#[cfg(target_os = "macos")]
mod model;
#[cfg(target_os = "macos")]
mod moe;
#[cfg(target_os = "macos")]
mod mtp;
#[cfg(target_os = "macos")]
mod nemochonk;
#[cfg(target_os = "macos")]
mod nemotron_h;
mod output_contract;
mod qwen3_asr;
#[cfg(target_os = "macos")]
mod qwen4;
#[cfg(target_os = "macos")]
mod qwen4_mtp;
mod sampler;
mod schema_guard;
#[cfg(target_os = "macos")]
mod server;
mod speculate;
mod tekken;
mod tokenizer;
#[cfg(target_os = "macos")]
mod vision;
#[cfg(target_os = "macos")]
mod weights;

#[cfg(target_os = "macos")]
use std::path::PathBuf;

fn flag_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_ranked_compaction_flags(args: &[String]) -> compact::RankedCompactionConfig {
    let mut cfg = compact::RankedCompactionConfig::default();
    cfg.enabled = args.iter().any(|a| a == "--ranked-compaction");
    cfg.use_gpu_judge = args.iter().any(|a| a == "--ranked-compaction-judge");
    cfg.compact_at_tokens = flag_val(args, "--compact-at").and_then(|s| s.parse::<usize>().ok());
    if cfg.use_gpu_judge {
        cfg.enabled = true;
    }
    cfg
}

fn resolve_optional_model_flag(args: &[String], flag: &str) -> (Option<std::path::PathBuf>, Option<String>) {
    let Some(spec) = flag_val(args, flag) else {
        return (None, None);
    };
    let p = std::path::PathBuf::from(&spec);
    let path = if p.exists() {
        p
    } else {
        download::resolve_or_download_model(&spec).unwrap_or_else(|e| {
            eprintln!("Error resolving {flag} `{spec}`: {e}");
            std::process::exit(1);
        })
    };
    (Some(path), Some(spec))
}

#[cfg(not(target_os = "macos"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("sinter {} (CUDA)", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("update") {
        let check_only = args.iter().any(|a| a == "--check");
        let requested = flag_val(&args, "--version");
        match download::self_update(requested.as_deref(), check_only) {
            Ok(msg) => {
                println!("{msg}");
                return;
            }
            Err(e) => {
                eprintln!("sinter update failed: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.get(1).map(|s| s.as_str()) == Some("pull") {
        let repo = args.get(2).cloned().unwrap_or_else(|| {
            eprintln!("Usage: sinter pull <org/repo>");
            std::process::exit(1);
        });
        match download::resolve_or_download_model(&repo) {
            Ok(path) => {
                println!("Downloaded `{repo}` -> {}", path.display());
                return;
            }
            Err(e) => {
                eprintln!("sinter pull failed: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.get(1).map(|s| s.as_str()) == Some("specs") {
        if let Err(e) = model_spec::run_specs_cli(&args) {
            eprintln!("sinter specs failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("bench") {
        let mut opts = bench_cli::BenchCliOptions::default();
        if let Some(u) = flag_val(&args, "--url") { opts.base_url = u; }
        if let Some(m) = flag_val(&args, "--model") { opts.model = Some(m); }
        if let Some(k) = flag_val(&args, "--api-key") { opts.api_key = Some(k); }
        if let Some(v) = flag_val(&args, "--max-tokens").and_then(|s| s.parse::<usize>().ok()) {
            opts.max_tokens = v.clamp(16, 4096);
        }
        if let Some(v) = flag_val(&args, "--prompt-tokens").and_then(|s| s.parse::<usize>().ok()) {
            opts.prompt_tokens = v.clamp(256, 65_536);
        }
        if let Some(csv) = flag_val(&args, "--concurrency") {
            let parsed: Vec<usize> = csv.split(',').filter_map(|p| p.trim().parse::<usize>().ok()).filter(|&n| n >= 1 && n <= 32).collect();
            if !parsed.is_empty() { opts.concurrencies = parsed; }
        }
        opts.enable_thinking = args.iter().any(|a| a == "--thinking");
        opts.output_json = args.iter().any(|a| a == "--json");
        opts.output_markdown = args.iter().any(|a| a == "--markdown");
        opts.out_path = flag_val(&args, "--out");
        if let Err(e) = bench_cli::run_bench_cli(opts) {
            eprintln!("sinter bench failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("device") || args.iter().any(|a| a == "--device") {
        match cuda::CudaContext::new(0) {
            Ok(ctx) => {
                if args.iter().any(|a| a == "--json") {
                    println!("{}", serde_json::to_string_pretty(&ctx.summary).unwrap_or_default());
                } else {
                    println!("sinter {} CUDA device profile", env!("CARGO_PKG_VERSION"));
                    println!("  Device:            {}", ctx.summary.name);
                    println!("  Compute Cap:       sm_{}{}", ctx.summary.compute_major, ctx.summary.compute_minor);
                    println!("  SMs:               {}", ctx.summary.sm_count);
                    println!("  VRAM:              {} MB", ctx.summary.total_vram_mb);
                    println!("  Cooperative Launch:{}", ctx.summary.supports_cooperative_launch);
                }
            }
            Err(e) => {
                eprintln!("sinter --device failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        let spec = flag_val(&args, "--model")
            .or_else(|| args.get(2).filter(|s| !s.starts_with('-')).cloned())
            .unwrap_or_else(|| "mlx-community/Qwen3-0.6B-4bit".to_string());
        let model_path = match download::resolve_or_download_model(&spec) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error resolving model `{spec}`: {e}");
                std::process::exit(1);
            }
        };
        let model_id = flag_val(&args, "--model-id").unwrap_or(spec);
        let host = flag_val(&args, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
        let port = flag_val(&args, "--port")
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(8089);
        let max_seq = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192);
        let max_batch = flag_val(&args, "--max-batch")
            .and_then(|s| s.parse::<usize>().ok());
        let privacy_enclave = e2ee::PrivacyEnclaveConfig::from_flag(args.iter().any(|a| a == "--privacy-enclave"));
        let dflash_path = flag_val(&args, "--dflash").map(|df_spec| {
            match download::resolve_or_download_model(&df_spec) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error resolving DFlash2 model `{df_spec}`: {e}");
                    std::process::exit(1);
                }
            }
        });
        let ranked_compaction = parse_ranked_compaction_flags(&args);
        let (judge_model_dir, judge_model_id) = resolve_optional_model_flag(&args, "--judge-model");
        let (embed_model_dir, embed_model_id) = resolve_optional_model_flag(&args, "--embed-model");
        if flag_val(&args, "--dictation-model").is_some() {
            eprintln!("[sinter] Note: --dictation-model Metal 4 Qwen3-ASR sidecar is macOS Apple Silicon only; ignoring on CUDA.");
        }
        if let Err(e) = cuda_server::run_cuda_server(
            model_path,
            model_id,
            host,
            port,
            max_seq,
            dflash_path,
            max_batch,
            privacy_enclave,
            ranked_compaction,
            judge_model_dir,
            judge_model_id,
            embed_model_dir,
            embed_model_id,
        ) {
            eprintln!("sinter serve (CUDA) failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--bench-dense") {
        let spec = flag_val(&args, "--model")
            .unwrap_or_else(|| "mlx-community/Qwen3-0.6B-4bit".to_string());
        let model_path = match download::resolve_or_download_model(&spec) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error resolving model `{spec}`: {e}");
                std::process::exit(1);
            }
        };
        let max_seq = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096);
        if let Err(e) = cuda_server::run_cuda_bench_dense(model_path, max_seq) {
            eprintln!("sinter --bench-dense (CUDA) failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--bench-qwen4") {
        let model_path = flag_val(&args, "--model").map(|spec| {
            match download::resolve_or_download_model(&spec) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error resolving model `{spec}`: {e}");
                    std::process::exit(1);
                }
            }
        });
        let dflash_path = flag_val(&args, "--dflash").map(|df_spec| {
            match download::resolve_or_download_model(&df_spec) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error resolving DFlash2 model `{df_spec}`: {e}");
                    std::process::exit(1);
                }
            }
        });
        let max_seq = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096);
        if let Err(e) = cuda_server::run_cuda_bench_qwen4(model_path, dflash_path, max_seq) {
            eprintln!("sinter --bench-qwen4 (CUDA) failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--phase0") {
        match cuda::run_cuda_phase0() {
            Ok(report) => {
                println!("=== sinter CUDA Phase 0 ({}, sm_{}{}, {} SMs, {} MB VRAM) ===",
                    report.device.name, report.device.compute_major, report.device.compute_minor,
                    report.device.sm_count, report.device.total_vram_mb);
                for c in &report.checks {
                    println!("  [{}] {:44} max_err={:.3e} cos={:.7}",
                        if c.passed { "PASS" } else { "FAIL" }, c.name, c.max_abs_err, c.cosine_sim);
                }
                println!("  Raw HBM Read Bandwidth:            {:.1} GB/s", report.raw_hbm_read_gbps);
                println!("  MLX Q4 Matvec (14336x4096):        {:.3} ms ({:.1} GB/s)", report.q4_matvec_4096x14336_ms, report.q4_matvec_achieved_gbps);
                println!("  120-Barrier Dispatch Tax:");
                println!("    Normal launches:                 {:.3} ms", report.dispatch_120_normal_ms);
                println!("    CUDA Graph:                      {:.3} ms", report.dispatch_120_graph_ms);
                println!("    Persistent Cooperative Megakern: {:.3} ms ({:.2}x vs normal, {:.2}x vs graph)",
                    report.dispatch_120_persistent_coop_ms, report.persistent_vs_normal_speedup, report.persistent_vs_graph_speedup);
                println!("  DeltaNet 30-Layer Recurrence:      {:.3} ms ({:.1} GB/s)", report.deltanet_30layers_ms, report.deltanet_achieved_gbps);
                if let Some(out_path) = flag_val(&args, "--out") {
                    match serde_json::to_string_pretty(&report) {
                        Ok(json) => {
                            if let Err(e) = std::fs::write(&out_path, json) {
                                eprintln!("Failed to write CUDA Phase 0 JSON to {out_path}: {e}");
                                std::process::exit(1);
                            }
                            println!("Saved JSON: {out_path}");
                        }
                        Err(e) => {
                            eprintln!("Failed to serialize CUDA Phase 0 report: {e}");
                            std::process::exit(1);
                        }
                    }
                }
                if !report.checks.iter().all(|c| c.passed) {
                    std::process::exit(2);
                }
            }
            Err(e) => {
                eprintln!("CUDA Phase 0 failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    println!("sinter {} (CUDA)\nUSAGE:\n  sinter serve <model-or-repo> [--host 127.0.0.1] [--port 8089] [--max-seq 8192] [--max-batch 1..=32] [--dflash <repo-or-dir>] [--privacy-enclave]\n  sinter --bench-dense --model <repo-or-gguf>\n  sinter --bench-qwen4 [--model <repo-or-path>] [--dflash <repo-or-dir>]\n  sinter --device [--json]\n  sinter --phase0 [--out <path>]\n  sinter pull <org/repo>\n  sinter bench [--url <http://...>]\n  sinter update [--check] [--version vX.Y.Z]", env!("CARGO_PKG_VERSION"));
}

#[cfg(target_os = "macos")]
fn serve_positional_model(args: &[String]) -> Option<String> {
    let start = if args.get(1).map(|s| s.as_str()) == Some("serve") {
        2
    } else {
        return None;
    };
    let cand = args.get(start)?;
    if cand.starts_with('-') {
        None
    } else {
        Some(cand.clone())
    }
}

#[cfg(target_os = "macos")]
fn apply_lora_if_requested(args: &[String], mut base_dir: PathBuf, default_id: String) -> (PathBuf, String) {
    if let Some(lora_spec) = flag_val(args, "--lora") {
        match lora::resolve_or_cache_merged_lora(&base_dir, &lora_spec) {
            Ok(merged_dir) => base_dir = merged_dir,
            Err(e) => {
                eprintln!("Error fusing --lora `{lora_spec}`: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.iter().any(|a| a == "--abliterate") {
        let opts = abliterate::AbliterateOptions {
            strength: flag_val(args, "--abliterate-strength")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0),
            layer_start: flag_val(args, "--abliterate-layer-start").and_then(|s| s.parse().ok()),
            layer_end: flag_val(args, "--abliterate-layer-end").and_then(|s| s.parse().ok()),
            include_experts: args.iter().any(|a| a == "--abliterate-experts"),
            norm_preserve: !args.iter().any(|a| a == "--no-norm-preserve"),
            hardlink_unchanged: true,
            surgical: args.iter().any(|a| a == "--abliterate-surgical" || a == "--surgical"),
        };
        match abliterate::resolve_or_cache_abliterated(&base_dir, &opts) {
            Ok(abl_dir) => base_dir = abl_dir,
            Err(e) => {
                eprintln!("Error applying --abliterate: {e}");
                std::process::exit(1);
            }
        }
    }
    (base_dir, default_id)
}

#[cfg(target_os = "macos")]
fn resolve_model_dir(args: &[String], allow_auto_download: bool) -> (PathBuf, String) {
    let explicit_spec = flag_val(args, "--model").or_else(|| serve_positional_model(args));
    if let Some(spec) = explicit_spec {
        match download::resolve_or_download_model(&spec) {
            Ok(dir) => {
                let default_id = if download::looks_like_repo_id(&spec) {
                    spec
                } else {
                    dir.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(weights::DEFAULT_MODEL_REPO)
                        .to_string()
                };
                return apply_lora_if_requested(args, dir, default_id);
            }
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Some(p) = download::find_cached_snapshot(weights::DEFAULT_MODEL_REPO) {
        return apply_lora_if_requested(args, p, weights::DEFAULT_MODEL_REPO.to_string());
    }
    if allow_auto_download {
        match download::ensure_hf_repo(weights::DEFAULT_MODEL_REPO) {
            Ok(p) => return apply_lora_if_requested(args, p, weights::DEFAULT_MODEL_REPO.to_string()),
            Err(e) => {
                eprintln!("Failed to download default model `{}`: {e}", weights::DEFAULT_MODEL_REPO);
                std::process::exit(1);
            }
        }
    }
    eprintln!(
        "Could not find `{}` in Hugging Face cache ($HF_HOME/hub or ~/.cache/huggingface/hub).\n\
         Run `sinter pull {}` or pass `--model <path-or-repo>`.",
        weights::DEFAULT_MODEL_REPO,
        weights::DEFAULT_MODEL_REPO
    );
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn resolve_mtp_dir(args: &[String], is_qwen4: bool) -> (Option<PathBuf>, bool) {
    if let Some(spec) = flag_val(args, "--mtp") {
        let res = if is_qwen4 {
            download::resolve_or_download_qwen4_mtp(&spec)
        } else {
            download::resolve_or_download_model(&spec)
        };
        match res {
            Ok(p) => return (Some(p), true),
            Err(e) => {
                eprintln!("Error resolving --mtp `{spec}`: {e}");
                std::process::exit(1);
            }
        }
    }
    if is_qwen4 {
        return (
            download::find_cached_qwen4_mtp(download::DEFAULT_QWEN4_MTP_REPO),
            false,
        );
    }
    let auto = download::find_cached_snapshot(weights::DEFAULT_MTP_REPO)
        .filter(|p| p.join("model.safetensors").exists());
    (auto, false)
}

#[cfg(target_os = "macos")]
fn print_usage() {
    println!(
        "sinter — Metal 4 persistent LLM inference engine for Apple Silicon\n\
         Supports 4-bit MLX Qwen4 (HC+PLE+QSA+MTP), Qwen3.5 / Qwen3.6 / Qwen3-Next Hybrid MoE, Standard MoE, AND Dense Qwen3 / Llama 3 / Mistral models.\n\n\
         USAGE:\n\
         \tsinter --version | -V                  Print the sinter version and exit\n\
         \tsinter update [--check] [--version vX.Y.Z]\n\
         \t                                         Update sinter from GitHub Releases (verifies SHA256SUMS)\n\
         \tsinter bench [--url <http://...>] [--concurrency 1,4,8] [--prompt-tokens 4096] [--markdown|--json]\n\
         \t                                         Benchmark any live OpenAI-compatible server (cold/warm TTFT, prefix cache, JSON, concurrency)\n\
         \tsinter pull <org/repo>                   Download a Hugging Face model into the local HF cache\n\
         \tsinter pull --mtp [org/repo]             Extract & cache only the ~484 MB Qwen4 MTP head via HTTP Range\n\
         \tsinter merge-lora --model <base> --lora <adapter> --out <dir>\n\
         \t                                         Fuse a PEFT or MLX LoRA adapter permanently into an MLX directory\n\
         \tsinter abliterate --model <base> --out <dir> [--surgical] [--strength <f>] [--include-experts]\n\
         \t                                         Local Metal 4 biprojected refusal-direction abliteration (0 ms overhead)\n\
         \tsinter serve [model-or-repo] [OPTIONS]   Start OpenAI/Anthropic HTTP server (auto-downloads repo IDs)\n\
         \tsinter --device [--json]                 Print detected Apple Silicon profile and adaptive defaults\n\
         \tsinter --bench-qwen4 --model <repo>      Verify & benchmark Qwen4-35B-A3B (pass --mtp <repo-or-dir>)\n\
         \tsinter --bench-dense --model <repo>      Verify & benchmark a dense model (persistent B=1 + prefill + spec)\n\
         \tsinter --bench-moe --model <repo>        Verify & benchmark a standard MoE model (persistent B=1 + prefill)\n\
         \tsinter --bench-autoresearch              Run 4-workload speculative benchmark\n\
         \tsinter --xray                            Stage-by-stage GPU timing X-ray\n\
         \tsinter --ref <dir> [--out <path>]        Run MLX layer/token parity & latency suite\n\
         \tsinter --phase0 [--out <path>]           Run Metal 4 microbenchmark suite\n\n\
         SERVER OPTIONS:\n\
         \t--host <addr>            Bind address (default: 127.0.0.1)\n\
         \t--port <port>            Bind port (default: 8089)\n\
         \t--model <path-or-repo>   Local snapshot directory or HF repo ID (default: {})\n\
         \t--lora <path-or-repo>    PEFT or MLX LoRA adapter dir/repo (load-time fused, 0 ms runtime overhead)\n\
         \t--abliterate             Auto-abliterate MLX model on Metal 4 & cache (0 ms runtime overhead)\n\
         \t--abliterate-surgical    Surgical 6-matrix Qwen4 Heretic abliteration (minimal KL drift)\n\
         \t--abliterate-strength <f> Refusal orthogonalization strength (default: 1.0)\n\
         \t--abliterate-experts     Also orthogonalize 3D MoE expert down_proj weights during abliteration\n\
         \t--system-prompt <text>   Default system prompt injected when a request omits a system message\n\
         \t--presence-penalty <f>   Default presence_penalty when request omits it (Qwen4/3.5/3.6 default 1.5 at temp>0; pass 0 to disable)\n\
         \t--frequency-penalty <f>  Default frequency_penalty when request omits it (default: 0.0; greedy temp=0 stays 0.0)\n\
         \t--thinking-budget <n>    Default thinking token cap when request omits thinking_budget (closes cleanly via </think>)\n\
         \t--mtp <path-or-repo>     MTP draft head directory or HF repo ID (auto-extracts Qwen4 MTP via Range)\n\
         \t--dflash <path-or-repo>  DFlash2 block-diffusion drafter dir or HF repo (e.g. RadixArk/Qwen4-35B-A3B-Dflash2)\n\
         \t--dflash-full-head       Use full 248K DFlash2 draft head instead of compact 65K + 512-tok supplement\n\
         \t--vision <path-or-repo>  Qwen4 Vision encoder file/dir or HF repo (auto-discovered if cached)\n\
         \t--no-vision              Disable Qwen4 Vision encoder auto-discovery\n\
         \t--model-id <name>        Model name returned by /v1/models\n\
         \t--max-seq <n>            Max context length (default: 8192)\n\
         \t--max-batch <n>          Max concurrent requests for continuous batching, 1..=8 (default: auto by RAM/tier)\n\
         \t--prefill-chunk <n>      Override adaptive GPU prefill chunk size, 128..=1024 (default: auto by GPU cores)\n\
         \t--idle-unload-secs <n>   Unload GPU weights after idle seconds; 0 disables (default: 300)\n\
         \t--prefix-cache-dir <dir> Persistent disk prefix cache dir (default: ~/.cache/sinter/prefixes; 'none' disables)\n\
         \t--prefix-cache-max-gb <n> Max disk prefix cache size in GB (default: auto by RAM)\n\
         \t--no-disk-prefix-cache   Disable persistent disk prefix cache\n\
         \t--ranked-compaction      Opt-in stateless Ranked Recall Compaction (pins constraints, BM25 recalls across /v1/chat/completions, /v1/messages, /v1/responses)\n\
         \t--privacy-enclave        Confidential Enclave mode: enables PQ-E2EE /v1/e2ee/chat/completions + /v1/attestation, disables disk prefix cache & prompt logs, and scrubs GPU KV slots on eviction\n\
         \t--ranked-compaction-judge Also run Stage-2 GPU yes/no logprob rescoring during --ranked-compaction (implies --ranked-compaction)\n\
         \t--compact-at <n>         Token threshold triggering --ranked-compaction (default: ~85% of --max-seq)\n\
         \t--judge-model <repo>     Dedicated Dense sidecar model for /v1/score and Stage-2 compaction judging (e.g. Qwen/Qwen3-Reranker-0.6B)\n\
         \t--embed-model <repo>     Dedicated Dense sidecar model for /v1/embeddings and hybrid recall (e.g. Qwen/Qwen3-Embedding-0.6B)\n\
         \t--dictation-model <repo> Dedicated <1.5 GB resident Metal 4 Qwen3-ASR sidecar for /v1/audio/transcriptions & /v1/audio/stream (e.g. Qwen/Qwen3-ASR-0.6B)\n\
         \t--dictation-lora <path>  Optional PEFT/MLX LoRA adapter fused into --dictation-model prior to 4-bit packing\n\
         \t--transcribe <audio>     One-shot CLI Metal 4 Qwen3-ASR transcription benchmark (requires --dictation-model)\n\
         \t--lazy                   Defer weight load until first request\n\
         \t--no-mtp                 Disable MTP neural drafter\n\
         \t--no-speculative         Disable speculative decoding (B=1 persistent only)\n\
         \t--moe-budget <n>         Optional MoE-Spec max unique experts/layer (0 = 100% exact lossless; e.g. 16)\n\
         \t--moe-3bit               Opt-in 3-bit MoE weight compression\n\
         \t--kv-int8                Force symmetric Int8 KV cache (~47% smaller KV; auto-enabled when RAM tight or ctx >= 64K)\n\
         \t--kv-q4                  Enable per-32-group affine 4-bit KV cache across all engines (~68.75% smaller KV than FP16)\n\
         \t--kv-fp16                Force FP16 KV cache (disables auto --kv-int8)\n\
         \t--loop-adapter <repo>    Qwen4 recurrent-depth loop adapter dir or HF repo (e.g. sliderforthewin/Looped-Qwen4-35B-A3B)\n\
         \t--loop-depth <n>         Recurrent loop depth T for --loop-adapter: 2 or 3 (default: 3)\n\
         \t--loopcd-omega <f>       Optional LoopCD-Hidden extrapolation weight (default: 0.0; e.g. 0.15)\n\
         \t--echolock-thresh <f>    Optional EchoLock adaptive T=2/T=3 halting threshold (default: 0.0; e.g. 0.25)\n\
         \t--tgs <n>                Override auto-scaled persistent threadgroup count\n\
         \t--ui-friendly            Reserve ~25% GPU headroom and split prefill/decode slices for smooth macOS UI & cursor\n\
         \t--metal3                 Force Metal 3 fallback backend (auto-enabled on macOS 14/15; or SINTER_METAL3=1)",
        weights::DEFAULT_MODEL_REPO
    );
}

#[cfg(target_os = "macos")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return;
    }

    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("sinter {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }

    if args.get(1).map(|s| s.as_str()) == Some("update") {
        let check_only = args.iter().any(|a| a == "--check");
        let requested_tag = flag_val(&args, "--version");
        match download::self_update(requested_tag.as_deref(), check_only) {
            Ok(msg) => {
                println!("{msg}");
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("sinter update failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if args.get(1).map(|s| s.as_str()) == Some("specs") {
        if let Err(e) = model_spec::run_specs_cli(&args) {
            eprintln!("sinter specs failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.get(1).map(|s| s.as_str()) == Some("bench") {
        let mut opts = bench_cli::BenchCliOptions::default();
        if let Some(u) = flag_val(&args, "--url") {
            opts.base_url = u;
        }
        if let Some(m) = flag_val(&args, "--model") {
            opts.model = Some(m);
        }
        if let Some(k) = flag_val(&args, "--api-key") {
            opts.api_key = Some(k);
        }
        if let Some(v) = flag_val(&args, "--max-tokens").and_then(|s| s.parse::<usize>().ok()) {
            opts.max_tokens = v.clamp(16, 4096);
        }
        if let Some(v) = flag_val(&args, "--prompt-tokens").and_then(|s| s.parse::<usize>().ok()) {
            opts.prompt_tokens = v.clamp(256, 65_536);
        }
        if let Some(csv) = flag_val(&args, "--concurrency") {
            let parsed: Vec<usize> = csv
                .split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .filter(|&n| n >= 1 && n <= 32)
                .collect();
            if !parsed.is_empty() {
                opts.concurrencies = parsed;
            }
        }
        if args.iter().any(|a| a == "--thinking") {
            opts.enable_thinking = true;
        }
        if args.iter().any(|a| a == "--json") {
            opts.output_json = true;
        }
        if args.iter().any(|a| a == "--markdown") {
            opts.output_markdown = true;
        }
        opts.out_path = flag_val(&args, "--out");
        if let Err(e) = bench_cli::run_bench_cli(opts) {
            eprintln!("sinter bench failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.get(1).map(|s| s.as_str()) == Some("device")
        || args.iter().any(|a| a == "--device")
    {
        let as_json = args.iter().any(|a| a == "--json");
        match metal4::probe_device_profile() {
            Ok(profile) => {
                let sample_plan = profile.plan_for_model(
                    None,
                    8192,
                    8,
                    &device::AdaptiveOverrides::default(),
                );
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "version": env!("CARGO_PKG_VERSION"),
                            "device": profile,
                            "default_plan_8k": sample_plan,
                        }))
                        .unwrap_or_else(|_| "{}".to_string())
                    );
                } else {
                    println!("sinter {} device profile", env!("CARGO_PKG_VERSION"));
                    println!("  Device:           {}", profile.name);
                    println!(
                        "  Chip / Tier:      {} {} (~{} GB/s unified memory)",
                        profile.generation.as_str(),
                        profile.tier.as_str(),
                        profile.estimated_bandwidth_gb_s
                    );
                    println!("  GPU Cores:        {}", profile.gpu_cores);
                    println!(
                        "  Unified RAM:      {} GB (recommended GPU working set: {:.1} GB)",
                        profile.physical_ram_gb,
                        profile.working_set_mb as f64 / 1024.0
                    );
                    println!(
                        "  Metal 4 / Apple9: {} / {} (TensorOps: {}, Persistent API: {})",
                        profile.supports_metal4,
                        profile.supports_apple9,
                        profile.supports_tensor_ops,
                        profile.persistent_api_supported
                    );
                    println!("  Adaptive defaults:");
                    println!(
                        "    persistent_tgs: {} (mtp: {})",
                        profile.recommended_target_tgs, profile.recommended_mtp_tgs
                    );
                    println!("    prefill_chunk:  {}", profile.recommended_prefill_chunk);
                    println!("    max_batch:      {}", sample_plan.max_batch);
                    println!(
                        "    kv_cache:       {}",
                        if sample_plan.kv_int8 { "int8" } else { "fp16 (auto int8 on tight RAM or ctx >= 64K)" }
                    );
                    println!(
                        "    prefix_cache:   {} GB",
                        profile.recommended_prefix_cache_max_gb
                    );
                    println!(
                        "    dflash_width:   <= {}",
                        profile.recommended_dflash_max_verify_width
                    );
                }
            }
            Err(e) => {
                eprintln!("sinter --device failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--metal3") {
        metal4::set_force_metal3(true);
    }

    if args.get(1).map(|s| s.as_str()) == Some("pull") {
        if args.get(2).map(|s| s.as_str()) == Some("--mtp") {
            let repo = args
                .get(3)
                .map(|s| s.as_str())
                .unwrap_or(download::DEFAULT_QWEN4_MTP_REPO);
            if !download::looks_like_repo_id(repo) {
                eprintln!("Expected a Hugging Face repo ID in `org/repo` format, got `{repo}`.");
                std::process::exit(1);
            }
            match download::ensure_qwen4_mtp_repo(repo) {
                Ok(dir) => println!("Cached Qwen4 MTP head from `{repo}` at {}", dir.display()),
                Err(e) => {
                    eprintln!("sinter pull --mtp failed: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        let Some(repo) = args.get(2) else {
            eprintln!("Usage: sinter pull <org/repo>  OR  sinter pull --mtp [org/repo]");
            std::process::exit(1);
        };
        if !download::looks_like_repo_id(repo) {
            eprintln!("Expected a Hugging Face repo ID in `org/repo` format, got `{repo}`.");
            std::process::exit(1);
        }
        match download::ensure_hf_repo(repo) {
            Ok(dir) => {
                println!("Cached `{repo}` at {}", dir.display());
                if let Ok(fam) = config::detect_model_family(&dir) {
                    match fam {
                        config::ModelFamily::HybridMoe(c) => println!("Config: {}", c.summary_line()),
                        config::ModelFamily::Qwen4Moe(c) => println!("Config: {}", c.summary_line()),
                        config::ModelFamily::StandardMoe(c) => println!("Config: {}", c.summary_line()),
                        config::ModelFamily::Dense(c) => println!("Config: {}", c.summary_line()),
                        config::ModelFamily::NemoChonk(c) => println!("Config: {}", c.summary()),
                        config::ModelFamily::NemotronH(c) => println!(
                            "Config: nemotron_h ({}L: {}M + {}E + {}*, H={}, V={})",
                            c.num_hidden_layers,
                            c.num_mamba_layers,
                            c.layers.iter().filter(|l| l.kind == config::NemotronHLayerKind::Moe).count(),
                            c.num_attn_layers,
                            c.hidden_size,
                            c.vocab_size
                        ),
                    }
                }
            }
            Err(e) => {
                eprintln!("sinter pull failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.get(1).map(|s| s.as_str()) == Some("merge-lora") {
        let Some(base_spec) = flag_val(&args, "--model") else {
            eprintln!("Usage: sinter merge-lora --model <base-dir-or-repo> --lora <adapter-dir-or-repo> --out <out-dir>");
            std::process::exit(1);
        };
        let Some(lora_spec) = flag_val(&args, "--lora") else {
            eprintln!("Usage: sinter merge-lora --model <base-dir-or-repo> --lora <adapter-dir-or-repo> --out <out-dir>");
            std::process::exit(1);
        };
        let Some(out_dir_str) = flag_val(&args, "--out") else {
            eprintln!("Usage: sinter merge-lora --model <base-dir-or-repo> --lora <adapter-dir-or-repo> --out <out-dir>");
            std::process::exit(1);
        };
        let base_dir = match download::resolve_or_download_model(&base_spec) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error resolving --model `{base_spec}`: {e}");
                std::process::exit(1);
            }
        };
        let lora_dir = match download::resolve_or_download_model(&lora_spec) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error resolving --lora `{lora_spec}`: {e}");
                std::process::exit(1);
            }
        };
        let out_dir = PathBuf::from(&out_dir_str);
        match lora::merge_lora_to_dir(&base_dir, &lora_dir, &out_dir, false) {
            Ok(st) => {
                println!(
                    "Merged LoRA into {} ({}/{} modules fused, {} shard(s) rewritten, {} copied in {:.2}s)",
                    out_dir.display(),
                    st.fused_modules,
                    st.total_adapter_modules,
                    st.rewritten_shards,
                    st.linked_shards,
                    st.elapsed_secs
                );
            }
            Err(e) => {
                eprintln!("sinter merge-lora failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.get(1).map(|s| s.as_str()) == Some("abliterate") {
        let Some(base_spec) = flag_val(&args, "--model") else {
            eprintln!("Usage: sinter abliterate --model <base-dir-or-repo> --out <out-dir> [--strength 1.0] [--include-experts]");
            std::process::exit(1);
        };
        let Some(out_dir_str) = flag_val(&args, "--out") else {
            eprintln!("Usage: sinter abliterate --model <base-dir-or-repo> --out <out-dir> [--strength 1.0] [--include-experts]");
            std::process::exit(1);
        };
        let base_dir = match download::resolve_or_download_model(&base_spec) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error resolving --model `{base_spec}`: {e}");
                std::process::exit(1);
            }
        };
        let opts = abliterate::AbliterateOptions {
            strength: flag_val(&args, "--strength")
                .or_else(|| flag_val(&args, "--abliterate-strength"))
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.0),
            layer_start: flag_val(&args, "--layer-start").and_then(|s| s.parse().ok()),
            layer_end: flag_val(&args, "--layer-end").and_then(|s| s.parse().ok()),
            include_experts: args.iter().any(|a| a == "--include-experts" || a == "--abliterate-experts"),
            norm_preserve: !args.iter().any(|a| a == "--no-norm-preserve"),
            hardlink_unchanged: args.iter().any(|a| a == "--hardlink"),
            surgical: args.iter().any(|a| a == "--surgical" || a == "--abliterate-surgical"),
        };
        let out_dir = PathBuf::from(&out_dir_str);
        match abliterate::abliterate_model_to_dir(&base_dir, &out_dir, &opts) {
            Ok(st) => {
                println!(
                    "Abliterated model written to {} ({} tensors in layers {}..{}, H={}, sep={:.2}, {} shard(s) rewritten, {} copied in {:.2}s)",
                    out_dir.display(),
                    st.modified_tensors,
                    st.layer_start,
                    st.layer_end,
                    st.hidden_size,
                    st.refusal_separation,
                    st.rewritten_shards,
                    st.linked_shards,
                    st.elapsed_secs
                );
            }
            Err(e) => {
                eprintln!("sinter abliterate failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if args.get(1).map(|s| s.as_str()) == Some("serve") || args.iter().any(|a| a == "--serve") {
        let host = flag_val(&args, "--host").unwrap_or_else(|| "127.0.0.1".into());
        let port: u16 = flag_val(&args, "--port")
            .and_then(|s| s.parse().ok())
            .unwrap_or(8089);
        let (model_dir, default_model_id) = resolve_model_dir(&args, true);
        let model_id = flag_val(&args, "--model-id").unwrap_or(default_model_id);
        let max_seq: usize = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let explicit_max_batch: Option<usize> = flag_val(&args, "--max-batch")
            .and_then(|s| s.parse().ok());
        let explicit_prefill_chunk: Option<usize> = flag_val(&args, "--prefill-chunk")
            .and_then(|s| s.parse().ok());
        let idle_unload_secs: u64 = flag_val(&args, "--idle-unload-secs")
            .and_then(|s| s.parse().ok())
            .unwrap_or(300);
        let lazy_load = args.iter().any(|a| a == "--lazy");
        let speculative = !args.iter().any(|a| a == "--no-speculative");
        let moe_3bit = args.iter().any(|a| a == "--moe-3bit");
        let moe_budget: u32 = flag_val(&args, "--moe-budget")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let tgs_override: Option<usize> = flag_val(&args, "--tgs").and_then(|s| s.parse().ok());
        let explicit_kv_q4 = args.iter().any(|a| a == "--kv-q4");
        let explicit_kv_int8: Option<bool> = if args.iter().any(|a| a == "--kv-int8") {
            Some(true)
        } else if args.iter().any(|a| a == "--kv-fp16") {
            Some(false)
        } else {
            None
        };
        let no_mtp = args.iter().any(|a| a == "--no-mtp");
        let is_qwen4 = matches!(
            config::detect_model_family(&model_dir),
            Ok(config::ModelFamily::Qwen4Moe(_))
        );
        let is_dense = matches!(
            config::detect_model_family(&model_dir),
            Ok(config::ModelFamily::Dense(_))
        );
        let dflash_dir = if !speculative || (!is_qwen4 && !is_dense) {
            None
        } else {
            flag_val(&args, "--dflash").map(|spec| {
                download::resolve_or_download_model(&spec).unwrap_or_else(|e| {
                    eprintln!("Error resolving --dflash `{spec}`: {e}");
                    std::process::exit(1);
                })
            })
        };
        let (mtp_dir, mtp_explicit) = if no_mtp || !speculative || dflash_dir.is_some() {
            (None, false)
        } else {
            resolve_mtp_dir(&args, is_qwen4)
        };
        let qwen4_loop = flag_val(&args, "--loop-adapter").map(|spec| {
            let depth: usize = flag_val(&args, "--loop-depth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3)
                .clamp(1, 3);
            let cd_omega: f32 = flag_val(&args, "--loopcd-omega")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let echolock_thresh: f32 = flag_val(&args, "--echolock-thresh")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let adapter_dir = match download::resolve_or_download_qwen4_loop_adapter(&spec, depth.max(2)) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error resolving --loop-adapter `{spec}`: {e}");
                    std::process::exit(1);
                }
            };
            qwen4::Qwen4LoopOptions {
                adapter_dir,
                depth,
                cd_omega,
                echolock_thresh,
            }
        });

        let default_system_prompt = flag_val(&args, "--system-prompt");
        let default_presence_penalty: Option<f32> = flag_val(&args, "--presence-penalty")
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite());
        let default_frequency_penalty: Option<f32> = flag_val(&args, "--frequency-penalty")
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite());
        let default_thinking_budget: Option<usize> = flag_val(&args, "--thinking-budget")
            .and_then(|s| s.parse::<usize>().ok());
        let no_disk_prefix_cache = args.iter().any(|a| a == "--no-disk-prefix-cache");
        let prefix_cache_dir = if no_disk_prefix_cache {
            None
        } else {
            match flag_val(&args, "--prefix-cache-dir") {
                Some(s) if s.eq_ignore_ascii_case("none") || s.is_empty() => None,
                Some(s) => Some(PathBuf::from(s)),
                None => std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join(".cache/sinter/prefixes")),
            }
        };
        let explicit_prefix_cache_max_gb: Option<u64> = flag_val(&args, "--prefix-cache-max-gb")
            .and_then(|s| s.parse().ok());

        let ui_friendly = args.iter().any(|a| a == "--ui-friendly");
        let max_supported_batch = server::max_supported_batch_for_dir(&model_dir);
        let device_profile = metal4::probe_device_profile().ok();
        let (max_batch, prefill_chunk, kv_int8, kv_q4, prefix_cache_max_gb) =
            if let Some(ref profile) = device_profile {
                let model_gpu_mb = device::estimate_model_gpu_mb(&model_dir, is_qwen4);
                let overrides = device::AdaptiveOverrides {
                    kv_int8: explicit_kv_int8,
                    kv_q4: Some(explicit_kv_q4),
                    max_batch: explicit_max_batch,
                    prefill_chunk: explicit_prefill_chunk,
                    prefix_cache_max_gb: explicit_prefix_cache_max_gb,
                    tgs: tgs_override,
                    ui_friendly,
                };
                let plan = profile.plan_for_model(
                    model_gpu_mb,
                    max_seq,
                    max_supported_batch,
                    &overrides,
                );
                eprintln!("[sinter] Device: {}", profile.format_startup_line(&plan));
                if let Some(ref warn) = plan.memory_warning {
                    eprintln!("[sinter] Warning: {warn}");
                }
                (
                    plan.max_batch,
                    plan.prefill_chunk,
                    plan.kv_int8,
                    plan.kv_q4,
                    plan.prefix_cache_max_gb,
                )
            } else {
                let default_chunk = if ui_friendly { 256 } else { 1024 };
                (
                    explicit_max_batch.unwrap_or(4).clamp(1, max_supported_batch),
                    explicit_prefill_chunk.unwrap_or(default_chunk).clamp(128, 1024),
                    explicit_kv_int8.unwrap_or(false) && !explicit_kv_q4,
                    explicit_kv_q4,
                    explicit_prefix_cache_max_gb.unwrap_or(8),
                )
            };

        let dflash_full_head = args.iter().any(|a| a == "--dflash-full-head");
        let no_vision = args.iter().any(|a| a == "--no-vision");
        let vision_dir = if no_vision {
            None
        } else {
            flag_val(&args, "--vision").map(|spec| {
                let p = PathBuf::from(&spec);
                if p.exists() {
                    p
                } else {
                    download::resolve_or_download_model(&spec).unwrap_or_else(|e| {
                        eprintln!("Error resolving --vision `{spec}`: {e}");
                        std::process::exit(1);
                    })
                }
            })
        };
        let ranked_compaction = parse_ranked_compaction_flags(&args);
        let (judge_model_dir, judge_model_id) = resolve_optional_model_flag(&args, "--judge-model");
        let (embed_model_dir, embed_model_id) = resolve_optional_model_flag(&args, "--embed-model");
        let (dictation_model_dir, dictation_model_id) = resolve_optional_model_flag(&args, "--dictation-model");
        let (dictation_lora_dir, _) = resolve_optional_model_flag(&args, "--dictation-lora");
        let media_backend = flag_val(&args, "--media-url").map(|base_url| {
            let out_dir = flag_val(&args, "--media-out-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/Volumes/Vault/media/generated"));
            media::MediaBackendConfig { base_url, out_dir }
        });
        let mut alt_models: Vec<server::AltModelSpec> = Vec::new();
        for w in args.windows(2) {
            if w[0] == "--alt-model" {
                let raw = w[1].trim();
                let (alt_id, alt_spec) = if let Some((id, spec)) = raw.split_once('=') {
                    (id.trim().to_string(), spec.trim().to_string())
                } else {
                    (raw.to_string(), raw.to_string())
                };
                let alt_dir = {
                    let p = PathBuf::from(&alt_spec);
                    if p.exists() {
                        p
                    } else {
                        download::resolve_or_download_model(&alt_spec).unwrap_or_else(|e| {
                            eprintln!("Error resolving --alt-model `{alt_spec}`: {e}");
                            std::process::exit(1);
                        })
                    }
                };
                alt_models.push(server::AltModelSpec {
                    model_id: alt_id,
                    model_dir: alt_dir,
                });
            }
        }
        let privacy_enclave = e2ee::PrivacyEnclaveConfig::from_flag(args.iter().any(|a| a == "--privacy-enclave"));
        let prefix_cache_dir = if privacy_enclave.allow_disk_prefix_cache() {
            prefix_cache_dir
        } else {
            None
        };
        let cfg = server::ServerConfig {
            host,
            port,
            model_dir,
            mtp_dir,
            mtp_explicit,
            dflash_dir,
            dflash_full_head,
            vision_dir,
            no_vision,
            model_id,
            max_seq,
            max_batch,
            prefill_chunk,
            idle_unload_secs,
            lazy_load,
            speculative,
            moe_3bit,
            moe_budget,
            tgs_override,
            ui_friendly,
            kv_int8,
            kv_q4,
            qwen4_loop,
            default_system_prompt,
            default_presence_penalty,
            default_frequency_penalty,
            default_thinking_budget,
            prefix_cache_dir,
            prefix_cache_max_gb,
            device_profile,
            ranked_compaction,
            judge_model_dir,
            judge_model_id,
            embed_model_dir,
            embed_model_id,
            dictation_model_dir,
            dictation_model_id,
            dictation_lora_dir,
            media_backend,
            alt_models,
            privacy_enclave,
        };
        if let Err(e) = server::run_server(cfg) {
            eprintln!("sinter serve failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(audio_path_str) = flag_val(&args, "--transcribe") {
        let (dictation_dir, dictation_id) = resolve_optional_model_flag(&args, "--dictation-model");
        let model_dir = dictation_dir.unwrap_or_else(|| {
            let (d, _) = resolve_model_dir(&args, true);
            d
        });
        let (lora_dir, _) = resolve_optional_model_flag(&args, "--dictation-lora");
        let mode_raw = flag_val(&args, "--mode");
        let explicit_mode = mode_raw.is_some();
        let mode = qwen3_asr::DictationMode::parse(mode_raw.as_deref());
        let language = flag_val(&args, "--language");
        let prompt = flag_val(&args, "--prompt");
        let space_vocab: Vec<String> = flag_val(&args, "--space-vocab")
            .map(|s| {
                s.split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let repeats: usize = flag_val(&args, "--repeats")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .clamp(1, 20);
        let decoded = audio::decode_audio_file(std::path::Path::new(&audio_path_str))
            .unwrap_or_else(|e| {
                eprintln!("Audio decode failed for `{audio_path_str}`: {e}");
                std::process::exit(1);
            });
        let mut engine = qwen3_asr::Qwen3AsrEngine::load(
            &model_dir,
            lora_dir.as_deref(),
            qwen3_asr::DEFAULT_DICTATION_MAX_SEQ,
        )
        .unwrap_or_else(|e| {
            eprintln!("Qwen3AsrEngine::load failed: {e}");
            std::process::exit(1);
        });
        let req = qwen3_asr::TranscriptionRequest {
            prompt,
            language,
            mode,
            explicit_mode,
            space_vocab,
            max_new_tokens: flag_val(&args, "--gen").and_then(|s| s.parse().ok()),
            prefix_text: None,
        };
        let phys_bytes_after_load = server::current_phys_footprint_bytes();
        let mut last_res = None;
        for run in 0..repeats {
            let res = engine
                .transcribe_pcm16k(&decoded.samples, &req, None)
                .unwrap_or_else(|e| {
                    eprintln!("Transcription failed: {e}");
                    std::process::exit(1);
                });
            eprintln!(
                "[sinter/transcribe] run={}/{repeats} total={:.1}ms (audio_enc={:.1}ms prefill={:.1}ms decode={:.1}ms) audio_tok={} gen_tok={} lang={:?} text={:?}",
                run + 1,
                res.total_ms,
                res.audio_encode_ms,
                res.prefill_ms,
                res.decode_ms,
                res.audio_tokens,
                res.generated_tokens,
                res.language,
                res.text,
            );
            last_res = Some(res);
        }
        let phys_bytes = server::current_phys_footprint_bytes();
        if let Some(res) = last_res {
            let out = serde_json::json!({
                "model": dictation_id.unwrap_or_else(|| model_dir.display().to_string()),
                "text": res.text,
                "language": res.language,
                "duration_secs": res.duration_secs,
                "audio_tokens": res.audio_tokens,
                "generated_tokens": res.generated_tokens,
                "audio_encode_ms": res.audio_encode_ms,
                "prefill_ms": res.prefill_ms,
                "decode_ms": res.decode_ms,
                "total_ms": res.total_ms,
                "weight_bytes": engine.total_weight_bytes(),
                "phys_footprint_after_load_bytes": phys_bytes_after_load,
                "phys_footprint_bytes": phys_bytes,
                "lora_loaded": engine.lora_loaded,
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        }
        return;
    }

    let mode_phase0 = args.iter().any(|a| a == "--phase0");
    let mode_xray = args.iter().any(|a| a == "--xray");
    let mode_test_mtp = args.iter().any(|a| a == "--test-mtp");
    let mode_bench_auto = args.iter().any(|a| a == "--bench-autoresearch");
    let mode_bench_dense = args.iter().any(|a| a == "--bench-dense");
    let mode_bench_moe = args.iter().any(|a| a == "--bench-moe");
    let mode_bench_nemochonk = args.iter().any(|a| a == "--bench-nemochonk");
    let mode_bench_nemotron_h = args.iter().any(|a| a == "--bench-nemotron-h");

    if mode_bench_nemotron_h {
        let (model_dir, model_id) = resolve_model_dir(&args, true);
        let max_seq: usize = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let gen_len: usize = flag_val(&args, "--gen")
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let use_chat = args.iter().any(|a| a == "--chat");
        let enable_thinking = args.iter().any(|a| a == "--thinking");
        let raw_prompt = flag_val(&args, "--prompt")
            .unwrap_or_else(|| "Write a concise Python function to check if a number is prime, and explain its time complexity.".to_string());
        let tok = tokenizer::QwenTokenizer::load(&model_dir).expect("load tokenizer");
        let prompt_text = if use_chat {
            let msgs = vec![tokenizer::ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String(raw_prompt)),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            }];
            let opts = tokenizer::ChatTemplateOptions {
                enable_thinking,
                preserve_thinking: false,
                add_generation_prompt: true,
                continue_final_message: false,
                reasoning_effort: None,
            };
            tokenizer::apply_chat_template(
                tokenizer::detect_chat_format(&model_dir),
                &msgs,
                None,
                &opts,
            )
            .expect("apply chat template")
        } else {
            raw_prompt
        };
        let prompt_ids = tok.encode(&prompt_text).expect("encode prompt");
        let mut engine = nemotron_h::NemotronHEngine::load(&model_dir, max_seq)
            .unwrap_or_else(|e| {
                eprintln!("NemotronHEngine::load failed: {e}");
                std::process::exit(1);
            });
        println!(
            "Model={} | Backend: {} | {} | weights={:.2} GB ({:.2}s) | prompt_toks={}",
            model_id,
            engine.ctx.backend.display_label(),
            engine.cfg.summary(),
            engine.total_weight_bytes as f64 / 1e9,
            engine.load_seconds,
            prompt_ids.len(),
        );
        let t_pp = std::time::Instant::now();
        let (first_tok, _) = engine
            .prefill_tokens_slot(0, &prompt_ids, true)
            .expect("prefill");
        let pp_secs = t_pp.elapsed().as_secs_f64();
        let mut out_ids = vec![first_tok];
        let mut cur = first_tok;
        let t_dec = std::time::Instant::now();
        for _ in 1..gen_len {
            if engine.cfg.eos_token_ids.contains(&cur) {
                break;
            }
            let (nxt, _) = engine.step_decode(cur).expect("step_decode");
            out_ids.push(nxt);
            cur = nxt;
        }
        let dec_secs = t_dec.elapsed().as_secs_f64();
        let dec_toks = out_ids.len().saturating_sub(1).max(1);
        let decoded = tok.decode(&out_ids, false).unwrap_or_default();
        println!("--- OUTPUT ({} tokens) ---\n{}\n--- END ---", out_ids.len(), decoded);
        println!(
            "Prefill: {} tok in {:.2}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.2} tok/s)",
            prompt_ids.len(),
            pp_secs,
            prompt_ids.len() as f64 / pp_secs.max(1e-6),
            dec_toks,
            dec_secs,
            dec_toks as f64 / dec_secs.max(1e-6),
        );
        return;
    }

    if mode_bench_nemochonk {
        let (model_dir, model_id) = resolve_model_dir(&args, true);
        let max_seq: usize = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let gen_len: usize = flag_val(&args, "--gen")
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let use_chat = args.iter().any(|a| a == "--chat");
        let enable_thinking = args.iter().any(|a| a == "--thinking");
        let raw_prompt = flag_val(&args, "--prompt")
            .unwrap_or_else(|| "Write a concise Python function to check if a number is prime, and explain its time complexity.".to_string());
        let tok = tokenizer::QwenTokenizer::load(&model_dir).expect("load tokenizer");
        let prompt_text = if use_chat {
            let msgs = vec![tokenizer::ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String(raw_prompt)),
                reasoning_content: None,
                tool_calls: None,
                cache_control: None,
            }];
            let opts = tokenizer::ChatTemplateOptions {
                enable_thinking,
                preserve_thinking: false,
                add_generation_prompt: true,
                continue_final_message: false,
                reasoning_effort: None,
            };
            tokenizer::apply_chat_template(
                tokenizer::detect_chat_format(&model_dir),
                &msgs,
                None,
                &opts,
            )
            .expect("apply chat template")
        } else {
            raw_prompt
        };
        let prompt_ids = tok.encode(&prompt_text).expect("encode prompt");
        let mut engine = nemochonk::NemoChonkEngine::load(&model_dir, max_seq)
            .unwrap_or_else(|e| {
                eprintln!("NemoChonkEngine::load failed: {e}");
                std::process::exit(1);
            });
        println!(
            "Model={} | Backend: {} | {} | weights={:.2} GB ({:.2}s) | prompt_toks={}",
            model_id,
            engine.ctx.backend.display_label(),
            engine.cfg.summary(),
            engine.total_weight_bytes as f64 / 1e9,
            engine.load_seconds,
            prompt_ids.len(),
        );
        let t_pp = std::time::Instant::now();
        let (first_tok, _) = engine
            .prefill_tokens_slot(0, &prompt_ids, true)
            .expect("prefill");
        let pp_secs = t_pp.elapsed().as_secs_f64();
        let mut out_ids = vec![first_tok];
        let mut cur = first_tok;
        let t_dec = std::time::Instant::now();
        for _ in 1..gen_len {
            if engine.cfg.eos_token_ids.contains(&cur) {
                break;
            }
            let (nxt, _) = engine.step_decode(cur).expect("step_decode");
            out_ids.push(nxt);
            cur = nxt;
        }
        let dec_secs = t_dec.elapsed().as_secs_f64();
        let dec_toks = out_ids.len().saturating_sub(1).max(1);
        let decoded = tok.decode(&out_ids, false).unwrap_or_default();
        println!("--- OUTPUT ({} tokens) ---\n{}\n--- END ---", out_ids.len(), decoded);
        println!(
            "Prefill: {} tok in {:.2}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.2} tok/s)",
            prompt_ids.len(),
            pp_secs,
            prompt_ids.len() as f64 / pp_secs.max(1e-6),
            dec_toks,
            dec_secs,
            dec_toks as f64 / dec_secs.max(1e-6),
        );
        return;
    }

    if mode_bench_moe {
        let (model_dir, model_id) = resolve_model_dir(&args, true);
        let gen_len: usize = flag_val(&args, "--gen")
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let prompt_str = flag_val(&args, "--prompt")
            .unwrap_or_else(|| "The capital of France is".to_string());
        let tok = tokenizer::QwenTokenizer::load(&model_dir).expect("load tokenizer");
        let prompt_ids: Vec<u32> = tok.encode(&prompt_str).expect("encode prompt");

        let mut engine = moe::MoeEngine::load(&model_dir, 2048).expect("MoeEngine::load failed");
        println!(
            "Model={} | Backend: {} | {} | weights={:.3} GB ({:.2}s) | {} GPU cores ({} TGs)",
            model_id,
            engine.ctx.backend.display_label(),
            engine.cfg.summary_line(),
            engine.total_weight_bytes() as f64 / 1e9,
            engine.weights.load_seconds,
            engine.ctx.gpu_cores,
            engine.ctx.persistent_tgs,
        );
        engine.reset_state();
        for i in 0..8usize {
            let _ = engine.step_persistent_greedy(prompt_ids[i % prompt_ids.len()]).expect("warmup");
        }
        engine.reset_state();
        let mut step_first = 0u32;
        for &pid in &prompt_ids {
            step_first = engine.step_persistent_greedy(pid).expect("step").0;
        }
        let mut step_out = vec![step_first];
        let t_step = std::time::Instant::now();
        for _ in 1..gen_len {
            let last_tok = *step_out.last().expect("step_out seeded with first token");
            let nxt = engine.step_persistent_greedy(last_tok).expect("step").0;
            step_out.push(nxt);
        }
        let step_tps = (gen_len.saturating_sub(1).max(1)) as f64 / t_step.elapsed().as_secs_f64();

        engine.reset_state();
        let pf_first = engine.prefill_tokens(&prompt_ids, true).expect("prefill").0;
        let mut burst_out = vec![pf_first];
        let t_burst = std::time::Instant::now();
        let _ = engine
            .step_persistent_burst(pf_first, gen_len.saturating_sub(1), &[], |t| {
                burst_out.push(t);
                true
            })
            .expect("burst");
        let burst_tps = (burst_out.len().saturating_sub(1).max(1)) as f64 / t_burst.elapsed().as_secs_f64();

        let dummy_256: Vec<u32> = (0..256).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
        engine.reset_state();
        let _ = engine.prefill_tokens(&dummy_256[..64], false).expect("warmup pp");
        engine.reset_state();
        let t_pp = std::time::Instant::now();
        let _ = engine.prefill_tokens(&dummy_256, true).expect("pp256");
        let pp_tps = 256.0 / t_pp.elapsed().as_secs_f64();

        let decoded = tok.decode(&step_out, true).unwrap_or_default();
        println!("decoded={decoded:?}");
        println!(
            "B=1 persistent: {:.1} tok/s | GPU-burst: {:.1} tok/s | pp256: {:.1} tok/s | burst_exact={}",
            step_tps,
            burst_tps,
            pp_tps,
            burst_out == step_out
        );
        return;
    }

    if args.iter().any(|a| a == "--bench-qwen4") {
        let (model_dir, _model_id) = resolve_model_dir(&args, true);
        let max_seq: usize = flag_val(&args, "--max-seq")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let ref_json = flag_val(&args, "--ref-json").map(PathBuf::from);
        let mut cfg = match config::detect_model_family(&model_dir) {
            Ok(config::ModelFamily::Qwen4Moe(c)) => c,
            Ok(_) => {
                eprintln!("--bench-qwen4 requires a Qwen4 model (MLX or qwen4exp GGUF)");
                std::process::exit(1);
            }
            Err(e) => {
                eprintln!("Qwen4Config error: {e}");
                std::process::exit(1);
            }
        };
        cfg.kv_q4 = args.iter().any(|a| a == "--kv-q4");
        cfg.kv_int8 = !cfg.kv_q4 && args.iter().any(|a| a == "--kv-int8");
        let qwen4_loop = flag_val(&args, "--loop-adapter").map(|spec| {
            let depth: usize = flag_val(&args, "--loop-depth")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3)
                .clamp(1, 3);
            let cd_omega: f32 = flag_val(&args, "--loopcd-omega")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let echolock_thresh: f32 = flag_val(&args, "--echolock-thresh")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let adapter_dir = download::resolve_or_download_qwen4_loop_adapter(&spec, depth.max(2))
                .unwrap_or_else(|e| {
                    eprintln!("Error resolving --loop-adapter `{spec}`: {e}");
                    std::process::exit(1);
                });
            qwen4::Qwen4LoopOptions {
                adapter_dir,
                depth,
                cd_omega,
                echolock_thresh,
            }
        });
        let ctx = metal4::Metal4Context::new().expect("Metal4Context");
        println!("Backend: {}", ctx.backend.display_label());
        let mut eng = qwen4::Qwen4Engine::new_with_loop(ctx, &model_dir, cfg, max_seq, qwen4_loop.as_ref())
            .unwrap_or_else(|e| {
                eprintln!("Qwen4Engine::new_with_loop failed: {e}");
                std::process::exit(1);
            });
        if let Some(tgs) = flag_val(&args, "--tgs").and_then(|s| s.parse::<usize>().ok()) {
            eng.ctx.persistent_tgs = (tgs & !1).max(16);
        }
        if let Some(df_spec) = flag_val(&args, "--dflash") {
            let df_dir = download::resolve_or_download_model(&df_spec).unwrap_or_else(|e| {
                eprintln!("Error resolving --dflash `{df_spec}`: {e}");
                std::process::exit(1);
            });
            if let Err(e) = eng.attach_dflash2(&df_dir) {
                eprintln!("Qwen4 attach_dflash2 failed: {e}");
                std::process::exit(1);
            }
            if args.iter().any(|a| a == "--dflash-full-head") {
                eng.set_dflash2_full_head(true);
            }
        } else if !args.iter().any(|a| a == "--no-mtp") {
            let (mtp_opt, _) = resolve_mtp_dir(&args, true);
            if let Some(mtp_p) = mtp_opt {
                if let Err(e) = eng.attach_mtp(&mtp_p) {
                    eprintln!("Qwen4 attach_mtp failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        if args.iter().any(|a| a == "--xray") {
            if let Err(e) = eng.xray_qwen4() {
                eprintln!("xray_qwen4 failed: {e}");
                std::process::exit(1);
            }
            return;
        }
        if let Err(e) = eng.bench_qwen4(&model_dir, ref_json.as_deref()) {
            eprintln!("bench_qwen4 failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    if mode_bench_dense {
        let (model_dir, model_id) = resolve_model_dir(&args, true);
        let gen_len: usize = flag_val(&args, "--gen")
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let prompt_str = flag_val(&args, "--prompt")
            .unwrap_or_else(|| "The capital of France is".to_string());
        let tok = tokenizer::QwenTokenizer::load(&model_dir).expect("load tokenizer");
        let prompt_ids: Vec<u32> = if let Some(csv) = flag_val(&args, "--prompt-ids") {
            csv.split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.trim().parse::<u32>().expect("invalid token id"))
                .collect()
        } else {
            tok.encode(&prompt_str).expect("encode prompt")
        };

        let mut engine = dense::DenseEngine::load(&model_dir, 2048).expect("DenseEngine::load failed");
        if args.iter().any(|a| a == "--xray") {
            engine.xray_dense().expect("xray_dense failed");
            return;
        }
        println!(
            "Model={} | Backend: {} | {} | weights={:.3} GB ({:.2}s) | {} GPU cores ({} TGs)",
            model_id,
            engine.ctx.backend.display_label(),
            engine.cfg.summary_line(),
            engine.total_weight_bytes() as f64 / 1e9,
            engine.weights.load_seconds,
            engine.ctx.gpu_cores,
            engine.optimal_dense_tgs(),
        );

        // Warm up GPU DVFS clocks (~30 ms) before timed decode
        engine.reset_state();
        for i in 0..12u32 {
            let _ = engine.step_decode(prompt_ids[(i as usize) % prompt_ids.len()]).expect("warmup");
        }

        // 1. Step-by-step persistent B=1 reference
        engine.reset_state();
        let mut step_first = 0u32;
        for &pid in &prompt_ids {
            let (nxt, _) = engine.step_decode(pid).expect("step_decode");
            step_first = nxt;
        }
        let mut step_out = vec![step_first];
        let mut cur = step_first;
        let t0 = std::time::Instant::now();
        for _ in 1..gen_len {
            let (nxt, _) = engine.step_decode(cur).expect("step_decode");
            step_out.push(nxt);
            cur = nxt;
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let step_tps = (gen_len.saturating_sub(1)) as f64 / (step_ms / 1000.0);

        // 1b. GPU-resident streaming burst parity & speed against step-by-step
        engine.reset_state();
        let (burst_first, _) = engine.prefill_tokens(&prompt_ids, true).expect("prefill_tokens");
        let mut burst_out = vec![burst_first];
        let t_burst = std::time::Instant::now();
        let _ = engine
            .step_decode_greedy_burst(burst_first, gen_len.saturating_sub(1), &[], |tok| {
                burst_out.push(tok);
                true
            })
            .expect("step_decode_greedy_burst");
        let burst_ms = t_burst.elapsed().as_secs_f64() * 1000.0;
        let burst_tps = (burst_out.len().saturating_sub(1)) as f64 / (burst_ms / 1000.0);
        let burst_exact = burst_out == step_out;

        // 2. Batched prefill parity against step-by-step
        engine.reset_state();
        let (pf_first, _) = engine.prefill_tokens(&prompt_ids, true).expect("prefill_tokens");
        let mut pf_out = vec![pf_first];
        let mut cur = pf_first;
        for _ in 1..gen_len.min(16) {
            let (nxt, _) = engine.step_decode(cur).expect("step_decode");
            pf_out.push(nxt);
            cur = nxt;
        }
        let pf_exact = pf_out == step_out[..pf_out.len()];

        // 3. Speculative B=4 verify parity against step-by-step
        engine.reset_state();
        engine.prefill_tokens(&prompt_ids, false).expect("prefill");
        let spec_in = &step_out[..4.min(step_out.len())];
        let spec_res = engine.verify_spec_batch(spec_in).expect("verify_spec_batch");
        let spec_ids: Vec<u32> = spec_res.iter().map(|&(id, _)| id).collect();
        let spec_exact = spec_ids == step_out[1..1 + spec_ids.len()];

        // 4. pp256 prefill speed
        let dummy_256: Vec<u32> = (0..256).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
        engine.reset_state();
        let _ = engine.prefill_tokens(&dummy_256[..64], false).expect("warmup");
        engine.reset_state();
        let t_pp = std::time::Instant::now();
        let _ = engine.prefill_tokens(&dummy_256, true).expect("pp256");
        let pp_tps = 256.0 / t_pp.elapsed().as_secs_f64();

        let decoded = tok.decode(&step_out, true).unwrap_or_default();
        println!("prompt_ids={prompt_ids:?}");
        println!("gen_ids={:?}", &step_out[..step_out.len().min(32)]);
        println!("decoded={decoded:?}");

        if let Some(df_spec) = flag_val(&args, "--dflash") {
            let df_dir = std::path::PathBuf::from(&df_spec);
            engine.attach_dflash2(&df_dir).expect("attach_dflash2 failed");
            if args.iter().any(|a| a == "--dflash-full-head") {
                engine.set_dflash2_full_head(true);
            }
            let max_gen: usize = flag_val(&args, "--gen")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);

            // Measure persistent B=4 megakernel latency vs staged B=4..16 + DFlash2 draft/commit latency!
            println!("\n=== Hardware Verify Curve (Muse Glimmer 1.5 on M3 Ultra) ===");
            {
                let dummy4: Vec<u32> = (0..4).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
                engine.reset_state();
                let _ = engine.prefill_tokens(&prompt_ids, false).expect("prefill");
                let _ = engine.verify_spec_batch(&dummy4).expect("warmup persist b4");
                let mut best_p4 = f64::INFINITY;
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    let _ = engine.verify_spec_batch(&dummy4).expect("timed persist b4");
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    if ms < best_p4 { best_p4 = ms; }
                }
                let (d_ms, c_ms) = {
                    let df = engine.dflash2.as_mut().expect("df");
                    let _ = df.draft_trellis(&mut engine.ctx, dummy4[0], engine.pos, Some(dflash2::DEFAULT_DFLASH2_VOCAB_LIMIT)).expect("draft");
                    (df.last_draft_ms, df.last_commit_ms)
                };
                println!("  PERSISTENT B= 4: verify={best_p4:.2} ms ({:.2} ms/slot) | DFlash2 draft={d_ms:.2} ms commit={c_ms:.2} ms", best_p4 / 4.0);
            }
            let mut verify_curve = [0.0f64; 4];
            for (ci, &bv) in [4usize, 8, 12, 16].iter().enumerate() {
                let dummy: Vec<u32> = (0..bv).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
                let plan = trellis_spec::TreeVerifyPlan::linear(dummy[0], &dummy[1..], &vec![0.8; bv - 1], false);
                engine.reset_state();
                let _ = engine.prefill_tokens(&prompt_ids, false).expect("prefill");
                let _ = engine.verify_spec_tree(&plan).expect("warmup verify");
                let mut best_ms = f64::INFINITY;
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    let _ = engine.verify_spec_tree(&plan).expect("timed verify");
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    if ms < best_ms { best_ms = ms; }
                }
                verify_curve[ci] = best_ms;
                println!("  B={bv:2}: verify={best_ms:.2} ms ({:.2} ms/slot)", best_ms / bv as f64);
            }

            let workloads: Vec<(&str, String)> = vec![
                (
                    "Structured JSON",
                    "Return a JSON object with keys \"engine\", \"version\", \"layers\", \"features\" (array of 6 strings), and \"benchmarks\" (array of 4 objects with \"name\", \"tok_per_sec\", \"memory_gb\", \"lossless\"). Output valid JSON only:\n```json\n".to_string(),
                ),
                (
                    "Rust Code Gen",
                    "Write a complete, idiomatic Rust implementation of a lock-free single-producer single-consumer ring buffer `SpscRing<T, const N: usize>` using `AtomicUsize` with `push`, `pop`, `len`, and `is_empty`, plus unit tests:\n```rust\n".to_string(),
                ),
                (
                    "Code Edit (Repeat)",
                    "Refactor the following Rust struct by adding a `#[derive(Clone, Debug, PartialEq)]`, renaming `max_slots` to `capacity`, and keeping every method signature and doc comment intact:\n```rust\npub struct CacheSlotConfig {\n    pub max_slots: usize,\n    pub window_tokens: usize,\n    pub group_size: usize,\n    pub head_dim: usize,\n    pub enable_quantized_kv: bool,\n}\n\nimpl CacheSlotConfig {\n    pub fn new(max_slots: usize, window_tokens: usize) -> Self {\n        Self {\n            max_slots,\n            window_tokens,\n            group_size: 64,\n            head_dim: 128,\n            enable_quantized_kv: true,\n        }\n    }\n    pub fn total_elements(&self) -> usize {\n        self.max_slots * self.window_tokens * self.head_dim\n    }\n}\n```\nRefactored code:\n```rust\n".to_string(),
                ),
                (
                    "Technical Prose",
                    "Explain from first principles why a 28-billion-parameter dense transformer with 4-bit weights is memory-bandwidth bound at batch size 1 on Apple Silicon, and how speculative verification trees turn unused GPU compute FLOPS into higher token throughput without changing the output distribution:\n".to_string(),
                ),
            ];

            let chat_fmt = tokenizer::detect_chat_format(&model_dir);
            let use_chat_tpl = std::env::var("SINTER_BENCH_RAW").ok().as_deref() != Some("1")
                && chat_fmt == tokenizer::ChatFormat::MuseGlimmer;
            println!(
                "\n=== 4-Workload Head-to-Head Benchmark (max_gen={max_gen}, greedy temp=0, chat_tpl={use_chat_tpl}) ==="
            );
            println!("| Workload | B=1 tok/s | Linear DFlash2 tok/s (AL) | Trellis-Tree tok/s (AL) | Tree vs Lin | TAGE / Branch / B1 | Parity |");
            println!("|---|---:|---:|---:|---:|---:|---|");

            let mut sum_b1 = 0.0f64;
            let mut sum_lin = 0.0f64;
            let mut sum_tree = 0.0f64;

            for (wname, wprompt) in &workloads {
                let prompt_str = if use_chat_tpl {
                    let msgs = vec![tokenizer::ChatMessage {
                        role: "user".into(),
                        content: Some(serde_json::Value::String(wprompt.clone())),
                        reasoning_content: None,
                        tool_calls: None,
                        cache_control: None,
                    }];
                    let opts = tokenizer::ChatTemplateOptions {
                        enable_thinking: false,
                        preserve_thinking: false,
                        add_generation_prompt: true,
                        continue_final_message: false,
                        reasoning_effort: None,
                    };
                    tokenizer::apply_chat_template(chat_fmt, &msgs, None, &opts).unwrap_or_else(|_| wprompt.clone())
                } else {
                    wprompt.clone()
                };
                let w_ids = tok.encode(&prompt_str).expect("encode workload");
                let eos_ids = engine.cfg.eos_token_ids.clone();

                // A. Ground-truth B=1 baseline (temporarily detach dflash2 so B=1 uses raw persistent kernel!)
                let saved_df = engine.dflash2.take();
                engine.reset_state();
                let (b1_first, _) = engine.prefill_tokens(&w_ids, true).expect("b1 prefill");
                let mut ref_toks = vec![b1_first];
                let mut cur = b1_first;
                let t_b1 = std::time::Instant::now();
                for _ in 1..max_gen {
                    if eos_ids.contains(&cur) { break; }
                    let (nxt, _) = engine.step_decode(cur).expect("b1 step");
                    ref_toks.push(nxt);
                    cur = nxt;
                }
                let b1_s = t_b1.elapsed().as_secs_f64();
                let b1_gen = ref_toks.len().saturating_sub(1);
                let b1_tps = b1_gen as f64 / b1_s.max(1e-6);
                let b1_ms_est = (b1_s * 1000.0 / b1_gen.max(1) as f64) as f32;
                engine.dflash2 = saved_df;

                // B. Standard Linear DFlash-2 (block_size = 16, greedy bilinear selector)
                engine.reset_state();
                engine.prepare_dflash2_vocab(&w_ids, &eos_ids);
                let (lin_first, _) = engine.prefill_tokens(&w_ids, true).expect("lin prefill");
                let mut lin_toks = vec![lin_first];
                let mut lin_cur = lin_first;
                let mut lin_steps = 0usize;
                let t_lin = std::time::Instant::now();
                while lin_toks.len() < ref_toks.len() && !eos_ids.contains(&lin_cur) {
                    let pos = engine.pos;
                    let (draft, confs) = {
                        let df = engine.dflash2.as_mut().expect("dflash2");
                        df.draft_with_conf(&mut engine.ctx, lin_cur, pos, Some(dflash2::DEFAULT_DFLASH2_VOCAB_LIMIT))
                            .expect("draft_with_conf")
                    };
                    let rem = ref_toks.len() - lin_toks.len();
                    let take = draft.len().min(rem.saturating_sub(1));
                    let plan = trellis_spec::TreeVerifyPlan::linear(lin_cur, &draft[..take], &confs[..take], false);
                    let ver = engine.verify_spec_tree(&plan).expect("verify linear");
                    let argmax: Vec<u32> = ver.iter().map(|&(id, _)| id).collect();
                    let outcome = trellis_spec::walk_verified_tree_path(&plan, &argmax);
                    engine.commit_spec_tree(&outcome).expect("commit linear");
                    engine.observe_dflash2_tokens(&outcome.emitted_tokens);
                    lin_steps += 1;
                    for &t in &outcome.emitted_tokens {
                        if lin_toks.len() >= ref_toks.len() { break; }
                        lin_toks.push(t);
                        lin_cur = t;
                        if eos_ids.contains(&t) { break; }
                    }
                }
                let lin_s = t_lin.elapsed().as_secs_f64();
                let lin_gen = lin_toks.len().saturating_sub(1);
                let lin_tps = lin_gen as f64 / lin_s.max(1e-6);
                let lin_al = lin_gen as f64 / lin_steps.max(1) as f64;
                let lin_exact = lin_toks == ref_toks;

                // C. Sinter Trellis-Tree (Factor-Graph Trellis + Optimal Expected-Length Tree + TAGE Suffix + Bellman {1,4,8,12,16})
                engine.reset_state();
                engine.prepare_dflash2_vocab(&w_ids, &eos_ids);
                let mut tage = trellis_spec::TageSuffixBank::default();
                tage.observe(&w_ids);
                let mut ctrl = trellis_spec::BellmanTreeController {
                    t_b1_ms: b1_ms_est + 0.5,
                    t_verify_b4_ms: verify_curve[0] as f32,
                    t_verify_b8_ms: verify_curve[1] as f32,
                    t_verify_b12_ms: verify_curve[2] as f32,
                    t_verify_b16_ms: verify_curve[3] as f32,
                    ..Default::default()
                };
                let (tree_first, _) = engine.prefill_tokens(&w_ids, true).expect("tree prefill");
                tage.observe(&[tree_first]);
                let mut tree_toks = vec![tree_first];
                let mut tree_cur = tree_first;
                let mut tree_steps = 0usize;
                let t_tree = std::time::Instant::now();
                while tree_toks.len() < ref_toks.len() && !eos_ids.contains(&tree_cur) {
                    let rem = ref_toks.len() - tree_toks.len();
                    let max_b = rem.min(trellis_spec::TRELLIS_MAX_NODES).max(1);
                    let pos = engine.pos;
                    let tage_hit = tage.try_fast_bypass(max_b.saturating_sub(1));
                    if tage_hit.is_none() && (max_b <= 1 || ctrl.should_run_b1_cooldown()) {
                        let tb = std::time::Instant::now();
                        let (nxt, _) = engine.step_decode(tree_cur).expect("bellman b1 step");
                        let b1_ms = tb.elapsed().as_secs_f64() as f32 * 1000.0;
                        ctrl.observe_b1_step(b1_ms, false);
                        tage.observe(&[nxt]);
                        engine.observe_dflash2_tokens(&[nxt]);
                        tree_steps += 1;
                        tree_toks.push(nxt);
                        tree_cur = nxt;
                        continue;
                    }
                    let t_d = std::time::Instant::now();
                    let full_plan = if let Some((tage_draft, tage_confs)) = tage_hit {
                        trellis_spec::TreeVerifyPlan::linear(tree_cur, &tage_draft, &tage_confs, true)
                    } else {
                        let (top16_idx, trellis, _, _) = {
                            let df = engine.dflash2.as_mut().expect("dflash2");
                            df.draft_trellis(&mut engine.ctx, tree_cur, pos, Some(dflash2::DEFAULT_DFLASH2_VOCAB_LIMIT))
                                .expect("draft_trellis")
                        };
                        let d1 = engine.dflash2.as_ref().expect("dflash2").cfg.block_size - 1;
                        let splice = tage.tree_splice_hint(d1);
                        let splice_ref = splice.as_ref().map(|(v, p)| (v.as_slice(), *p));
                        trellis_spec::build_optimal_trellis_tree(
                            tree_cur,
                            d1,
                            &top16_idx,
                            &trellis,
                            max_b,
                            ctrl.cal_scale,
                            splice_ref,
                        )
                    };
                    let draft_ms = t_d.elapsed().as_secs_f64() as f32 * 1000.0;
                    let b_opt = ctrl.choose_optimal_budget(&full_plan).min(max_b);
                    if b_opt <= 1 {
                        let tb = std::time::Instant::now();
                        let (nxt, _) = engine.step_decode(tree_cur).expect("bellman b1 fallback");
                        let b1_ms = tb.elapsed().as_secs_f64() as f32 * 1000.0;
                        ctrl.observe_b1_step(b1_ms, true);
                        tage.observe(&[nxt]);
                        engine.observe_dflash2_tokens(&[nxt]);
                        tree_steps += 1;
                        tree_toks.push(nxt);
                        tree_cur = nxt;
                        continue;
                    }
                    let plan = trellis_spec::BellmanTreeController::truncate_plan(&full_plan, b_opt);

                    let t_v = std::time::Instant::now();
                    let ver = engine.verify_spec_tree(&plan).expect("verify tree");
                    let argmax: Vec<u32> = ver.iter().map(|&(id, _)| id).collect();
                    let outcome = trellis_spec::walk_verified_tree_path(&plan, &argmax);
                    engine.commit_spec_tree(&outcome).expect("commit tree");
                    let verify_ms = t_v.elapsed().as_secs_f64() as f32 * 1000.0;

                    ctrl.observe_round(&plan, &outcome, draft_ms, verify_ms);
                    tage.observe(&outcome.emitted_tokens);
                    engine.observe_dflash2_tokens(&outcome.emitted_tokens);
                    tree_steps += 1;
                    for &t in &outcome.emitted_tokens {
                        if tree_toks.len() >= ref_toks.len() { break; }
                        tree_toks.push(t);
                        tree_cur = t;
                        if eos_ids.contains(&t) { break; }
                    }
                }
                let tree_s = t_tree.elapsed().as_secs_f64();
                let tree_gen = tree_toks.len().saturating_sub(1);
                let tree_tps = tree_gen as f64 / tree_s.max(1e-6);
                let tree_al = tree_gen as f64 / tree_steps.max(1) as f64;
                let tree_exact = tree_toks == ref_toks;
                let ratio = tree_tps / lin_tps.max(1e-6);

                sum_b1 += b1_tps;
                sum_lin += lin_tps;
                sum_tree += tree_tps;
                println!(
                    "| {wname} | {b1_tps:.1} | {lin_tps:.1} ({lin_al:.2}) | {tree_tps:.1} ({tree_al:.2}) | {ratio:.2}x | {} / {} / {} | lin={lin_exact} tree={tree_exact} |",
                    ctrl.total_tage_bypasses,
                    ctrl.total_tree_branch_wins,
                    ctrl.total_b1_fallbacks,
                );
            }
            let nw = workloads.len() as f64;
            println!(
                "| **4-Task Avg** | **{:.1}** | **{:.1}** ({:.2}x) | **{:.1}** ({:.2}x) | **{:.2}x** | — | — |",
                sum_b1 / nw,
                sum_lin / nw,
                (sum_lin / nw) / (sum_b1 / nw),
                sum_tree / nw,
                (sum_tree / nw) / (sum_b1 / nw),
                (sum_tree / nw) / (sum_lin / nw).max(1e-6),
            );
            return;
        }
        println!(
            "B=1 persistent: {:.1} tok/s ({:.2} ms/tok) | GPU-burst: {:.1} tok/s ({:.2} ms/tok) | pp256: {:.1} tok/s | prefill_exact={} | spec_b4_exact={} | burst_exact={}",
            step_tps,
            step_ms / (gen_len.saturating_sub(1).max(1)) as f64,
            burst_tps,
            burst_ms / (burst_out.len().saturating_sub(1).max(1)) as f64,
            pp_tps,
            pf_exact,
            spec_exact,
            burst_exact,
        );
        if !pf_exact || !spec_exact || !burst_exact {
            eprintln!("Dense internal parity check FAILED! pf_exact={pf_exact} spec_exact={spec_exact} burst_exact={burst_exact}");
            eprintln!("  step_out[..16]  = {:?}", &step_out[..step_out.len().min(16)]);
            eprintln!("  pf_out  [..16]  = {:?}", &pf_out);
            eprintln!("  burst_out[..16] = {:?}", &burst_out[..burst_out.len().min(16)]);
            eprintln!("  spec_ids        = {:?}", &spec_ids);
            std::process::exit(2);
        }
        return;
    }

    if mode_bench_auto {
        let (model_dir, _) = resolve_model_dir(&args, false);
        let (mtp_opt, _) = resolve_mtp_dir(&args, false);
        let mtp_dir = mtp_opt.unwrap_or_else(|| {
            eprintln!(
                "Could not find MTP draft head `{}`. Run `sinter pull {}` or pass `--mtp <path-or-repo>`.",
                weights::DEFAULT_MTP_REPO,
                weights::DEFAULT_MTP_REPO
            );
            std::process::exit(1);
        });
        let moe_budget: u32 = flag_val(&args, "--moe-budget")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let mut engine = model::Qwen36Engine::load(&model_dir, 2048).expect("load failed");
        engine.moe_budget = moe_budget;
        if let Some(tgs) = flag_val(&args, "--tgs").and_then(|s| s.parse::<usize>().ok()) {
            let clamped = (tgs & !1).max(16);
            engine.ctx.persistent_tgs = clamped;
            engine.ctx.mtp_persistent_tgs = clamped.saturating_sub(4).max(16);
        }
        engine.load_mtp(&mtp_dir).expect("load_mtp failed");
        if let Err(e) = engine.bench_autoresearch(&model_dir) {
            eprintln!("bench-autoresearch failed: {e}");
            std::process::exit(2);
        }
        return;
    }

    if mode_test_mtp {
        let (model_dir, _) = resolve_model_dir(&args, false);
        let (mtp_opt, _) = resolve_mtp_dir(&args, false);
        let mtp_dir = mtp_opt.unwrap_or_else(|| {
            eprintln!("MTP model not found; run `sinter pull {}` or pass `--mtp <path-or-repo>`.", weights::DEFAULT_MTP_REPO);
            std::process::exit(1);
        });
        let moe_3bit = args.iter().any(|a| a == "--moe-3bit");
        let mut engine = model::Qwen36Engine::load_with_opts(&model_dir, 2048, moe_3bit).expect("load failed");
        engine.load_mtp(&mtp_dir).expect("load_mtp failed");
        let m = engine
            .mtp
            .as_ref()
            .expect("MTP weights loaded by load_mtp immediately above");
        println!(
            "Mode={} | Base weights={:.3} GB (load {:.2}s) | MTP={:.1} MB ({:.2}s) | Total={:.3} GB",
            if moe_3bit { "3-bit MoE (opt-in)" } else { "4-bit lossless" },
            engine.weights.total_weight_bytes as f64 / 1e9,
            engine.weights.load_seconds,
            m.weights.total_weight_bytes as f64 / 1e6,
            m.weights.load_seconds,
            engine.total_weight_bytes() as f64 / 1e9
        );
        engine.test_mtp_parity_and_speed(&model_dir).expect("test_mtp failed");
        return;
    }

    if mode_xray {
        let (model_dir, _) = resolve_model_dir(&args, false);
        let mut engine = model::Qwen36Engine::load(&model_dir, 512).expect("load failed");
        let tgs = flag_val(&args, "--tgs")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(engine.ctx.persistent_tgs);
        engine.xray_persistent_and_spec(tgs).expect("xray failed");
        engine.profile_stages().expect("profile_stages failed");
        return;
    }

    if mode_phase0 {
        let out_path = flag_val(&args, "--out")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("phase0_results.json"));
        run_phase0_cli(out_path);
        return;
    }

    let (model_dir, _) = resolve_model_dir(&args, false);
    let ref_dir = flag_val(&args, "--ref")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("ref"));
    let out_path = flag_val(&args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("parity_and_bench.json"));

    match model::run_phase1_verify_and_bench(&model_dir, &ref_dir) {
        Ok(report) => {
            if let Some(parent) = out_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let json = serde_json::to_string_pretty(&report).expect("serialize phase1 report");
            std::fs::write(&out_path, json).expect("write phase1 report");
            println!("\nSaved Phase 1 report: {}", out_path.display());

            if !report.exact_token_match || !report.all_9_steps_exact_argmax {
                eprintln!("Parity check failed: token mismatch against MLX!");
                std::process::exit(2);
            }
        }
        Err(err) => {
            eprintln!("Phase 1 failed: {err}");
            std::process::exit(1);
        }
    }
}

#[cfg(target_os = "macos")]
fn run_phase0_cli(out_path: PathBuf) {
    match bench::run_phase0() {
        Ok(report) => {
            println!("=== Sinter Phase 0 (All-Out): Metal 4 Persistent + Pre-Scaled Shiftless Q4 ===");
            println!(
                "Device: {} | Backend: {} | Apple9={} | Metal4={} | PersistentAPI={} | WorkingSet={} MB",
                report.device_name,
                report.backend,
                report.supports_apple9,
                report.supports_metal4,
                report.persistent_api_supported,
                report.working_set_mb
            );

            println!("\n[Numerical Verification vs f64 CPU]");
            for c in &report.checks {
                println!(
                    "  {:<26} pass={:<5} cos={:.8} max_err={:.3e} ({})",
                    c.name, c.passed, c.cosine_sim, c.max_abs_err, c.detail
                );
            }
            println!("  failure_control            pass={}", report.failure_control_passed);

            println!(
                "\n[Q4 Pre-Scaled Bandwidth @ {:.3} GB Working Set — Differential 3x-1x Timing]",
                report.bandwidth_mlx_shared.working_set_bytes as f64 / 1e9
            );
            println!(
                "  Raw uint4 4x-unrolled:     {:.1} GB/s Shared | {:.1} GB/s Private",
                report.raw_dram_shared_gbps, report.raw_dram_private_gbps
            );
            println!(
                "  MLX 3-buf Shared:          {:.1} GB/s diff ({:.1} GB/s 1x wall, {:.2} ms diff / {:.2} ms wall)",
                report.bandwidth_mlx_shared.diff_gbps,
                report.bandwidth_mlx_shared.wall_1x_gbps,
                report.bandwidth_mlx_shared.diff_ms,
                report.bandwidth_mlx_shared.wall_1x_ms
            );
            println!(
                "  Packed 1-buf Shared:       {:.1} GB/s diff ({:.1} GB/s 1x wall, {:.2} ms diff / {:.2} ms wall)",
                report.bandwidth_packed_shared.diff_gbps,
                report.bandwidth_packed_shared.wall_1x_gbps,
                report.bandwidth_packed_shared.diff_ms,
                report.bandwidth_packed_shared.wall_1x_ms
            );
            println!(
                "  Packed 1-buf Private:      {:.1} GB/s diff ({:.1} GB/s 1x wall, {:.2} ms diff / {:.2} ms wall)",
                report.bandwidth_packed_private.diff_gbps,
                report.bandwidth_packed_private.wall_1x_gbps,
                report.bandwidth_packed_private.diff_ms,
                report.bandwidth_packed_private.wall_1x_ms
            );
            println!(
                "  Speculative Batch=4:       {:.2} ms diff ({:.2}x vs B=1 => {:.2}x @ 3 accepted, {:.0} GB/s eff)",
                report.speculative_batch4.diff_ms,
                report.speculative_batch4.batch4_vs_batch1_time_ratio,
                report.speculative_batch4.speedup_at_3_accepted,
                report.speculative_batch4.effective_weight_gbps
            );

            println!("\n[Dispatch & Barrier Tax — Differential Timing]");
            println!(
                "  Metal 3 (800 dispatches):          {:.3} ms",
                report.dispatch_tax.m3_800_dispatches_ms
            );
            println!(
                "  Metal 4 (80 encoder barriers):     {:.3} ms",
                report.dispatch_tax.m4_80_encoder_barriers_ms
            );
            println!(
                "  Metal 4 (120 encoder barriers):    {:.3} ms",
                report.dispatch_tax.m4_120_encoder_barriers_ms
            );
            println!(
                "  Persistent (80 grid barriers):     {:.3} ms | {:.1}x vs M4 enc | {:.1}x vs M3",
                report.dispatch_tax.persistent_80_grid_barriers_ms,
                report.dispatch_tax.persistent_vs_m4_encoder_speedup,
                report.dispatch_tax.persistent_vs_m3_speedup
            );
            println!(
                "  Persistent (120 grid barriers):    {:.3} ms",
                report.dispatch_tax.persistent_120_grid_barriers_ms
            );

            println!("\n[Persistent 40-Layer MoE ({} TGs = 960 SGs, 9 Experts) & DeltaNet]", report.persistent_moe_mlx.num_tgs);
            println!(
                "  Persistent MoE MLX (1 disp):       {:.2} ms diff ({:.1} us/layer, {:.1} GB/s)",
                report.persistent_moe_mlx.diff_ms,
                report.persistent_moe_mlx.us_per_layer,
                report.persistent_moe_mlx.achieved_gbps
            );
            println!(
                "  Persistent MoE Packed (1 disp):    {:.2} ms diff ({:.1} us/layer, {:.1} GB/s)",
                report.persistent_moe_packed.diff_ms,
                report.persistent_moe_packed.us_per_layer,
                report.persistent_moe_packed.achieved_gbps
            );
            println!(
                "  Non-Persist MoE Packed (80 disp):  {:.2} ms diff ({:.1} us/layer, {:.1} GB/s)",
                report.nonpersist_moe_packed.diff_ms,
                report.nonpersist_moe_packed.us_per_layer,
                report.nonpersist_moe_packed.achieved_gbps
            );
            println!(
                "  DeltaNet (30 layers, 1-disp/l):    {:.2} ms diff ({:.1} us/layer, {:.1} GB/s)",
                report.deltanet.diff_ms,
                report.deltanet.us_per_layer,
                report.deltanet.achieved_gbps
            );

            println!("\n[Projected Qwen3.6-35B-A3B Decode — Zero Double-Counting]");
            println!(
                "  MLX in-place mmap + Persistent:    {:.2} ms/tok => {:.1} tok/s",
                report.projected_mlx_token_ms, report.projected_mlx_tok_s
            );
            println!(
                "  Packed 1-buf + Persistent MoE:     {:.2} ms/tok => {:.1} tok/s",
                report.projected_packed_token_ms, report.projected_packed_tok_s
            );
            println!(
                "  Best Single-Token Decode:          {:.2} ms/tok => {:.1} tok/s",
                report.projected_best_single_ms, report.projected_best_single_tok_s
            );
            println!(
                "  Best + Speculative (3 acc/step):   {:.1} tok/s effective",
                report.projected_speculative_3tok_s
            );

            if let Some(parent) = out_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let json = serde_json::to_string_pretty(&report).expect("serialize report");
            std::fs::write(&out_path, json).expect("write report");
            println!("\nSaved JSON: {}", out_path.display());

            let all_passed = report.failure_control_passed && report.checks.iter().all(|c| c.passed);
            if !all_passed {
                eprintln!("Verification failure detected!");
                std::process::exit(2);
            }
        }
        Err(err) => {
            eprintln!("Phase 0 failed: {err}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod architecture_integrity_tests {
    #[test]
    fn spock_witness_architecture_integrity() {
        // spock_witness binding for `specs/sinter_architecture_integrity.spock`
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "specs/sinter_architecture_integrity.spock",
            "specs/sinter_server_batch_and_slots.spock",
            "specs/sinter_prefix_cache_lifecycle.spock",
            "specs/sinter_ranked_compaction.spock",
            "specs/sinter_speculative_decode.spock",
            "specs/sinter_model_residency.spock",
            "specs/sinter_schema_and_tool_guards.spock",
            "specs/sinter_sse_protocol_translators.spock",
            "docs/SINTER-LAWS.md",
            "scripts/sinter-laws-gate.mjs",
            "docs/formal-coverage-baseline.json",
            "docs/formal-obligations.json",
            "docs/state-machine-registry.json",
        ] {
            let full = root.join(rel);
            assert!(full.exists(), "missing required Sinter integrity artifact: {}", full.display());
        }
    }
}
