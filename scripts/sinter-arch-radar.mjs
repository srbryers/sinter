#!/usr/bin/env node
/**
 * sinter-arch-radar.mjs — Cross-platform model architecture monitor & autonomous
 * self-extension Draft PR generator for Sinter (Metal 4 + CUDA).
 *
 * Usage:
 *   node scripts/sinter-arch-radar.mjs [--hf-repo nvidia/Nemotron-Labs-Cascade-3-30B-A3B]
 *                                      [--trending 12]
 *                                      [--sinter-url http://127.0.0.1:8089]
 *                                      [--json]
 *                                      [--out /path/to/report.md]
 *                                      [--auto-pr --target nemotron_h [--dry-run]]
 */

import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
export const SINTER_REPO_ROOT = resolve(__dirname, '..');

/**
 * Parse Sinter's canonical `SUPPORTED_ARCHITECTURES` from `src/config.rs` when
 * Sinter HTTP server is offline, keeping a single source of truth.
 */
export function parseSupportedArchitecturesFromSource(configRsText) {
  const results = [];
  const blockRe = /ArchitectureCapability\s*\{([\s\S]*?)\}/g;
  let match;
  while ((match = blockRe.exec(configRsText)) !== null) {
    const body = match[1];
    const family = body.match(/family:\s*"([^"]+)"/)?.[1] ?? null;
    const mtBlock = body.match(/model_types:\s*&\[([\s\S]*?)\]/)?.[1] ?? '';
    const model_types = [...mtBlock.matchAll(/"([^"]+)"/g)].map(m => m[1].toLowerCase());
    const metal4 = /metal4:\s*true/.test(body);
    const cuda = /cuda:\s*true/.test(body);
    const supports_gguf = /supports_gguf:\s*true/.test(body);
    const supports_vision = /supports_vision:\s*true/.test(body);
    const notes = body.match(/notes:\s*"([^"]+)"/)?.[1] ?? '';
    if (family && model_types.length > 0) {
      results.push({
        family,
        model_types,
        backends: { metal4, cuda },
        supports_gguf,
        supports_vision,
        notes,
      });
    }
  }
  return results;
}

export function loadLocalSupportedArchitectures(repoRoot = SINTER_REPO_ROOT) {
  const cfgPath = join(repoRoot, 'src', 'config.rs');
  if (!existsSync(cfgPath)) return [];
  return parseSupportedArchitecturesFromSource(readFileSync(cfgPath, 'utf8'));
}

export function buildArchitectureIndex(supportedArchitectures) {
  const byModelType = new Map();
  for (const cap of supportedArchitectures || []) {
    for (const mt of cap.model_types || []) {
      byModelType.set(String(mt).trim().toLowerCase(), cap);
    }
  }
  return byModelType;
}

/**
 * Extract architectural primitives from a Hugging Face `config.json` and classify
 * what Sinter needs to support it across Metal 4 + CUDA.
 */
export function analyzeModelConfig(repoId, configJson, archIndex) {
  const root = configJson && typeof configJson === 'object' ? configJson : {};
  const tc = root.text_config && typeof root.text_config === 'object' ? root.text_config : root;
  const rawModelType = String(root.model_type ?? tc.model_type ?? '').trim().toLowerCase();
  const architectures = Array.isArray(root.architectures)
    ? root.architectures.filter(x => typeof x === 'string')
    : [];

  const cap = rawModelType ? archIndex.get(rawModelType) ?? null : null;
  const primitives = [];

  const hybridPattern = typeof root.hybrid_override_pattern === 'string'
    ? root.hybrid_override_pattern
    : typeof tc.hybrid_override_pattern === 'string'
      ? tc.hybrid_override_pattern
      : null;

  const hasMamba =
    Boolean(root.mamba_num_heads || tc.mamba_num_heads || root.ssm_state_size || tc.ssm_state_size) ||
    rawModelType.includes('mamba') ||
    rawModelType.includes('nemotron_h') ||
    Boolean(hybridPattern && hybridPattern.includes('M'));
  if (hasMamba) primitives.push('mamba2_ssm');

  const hasDeltaNet =
    rawModelType.includes('qwen3_next') ||
    rawModelType.includes('qwen3_5') ||
    Boolean(tc.linear_num_key_heads || root.linear_num_key_heads);
  if (hasDeltaNet) primitives.push('deltanet_linear_attn');

  const hasMla =
    Boolean(root.kv_lora_rank || tc.kv_lora_rank || root.q_lora_rank || tc.q_lora_rank) ||
    rawModelType.includes('deepseek');
  if (hasMla) primitives.push('mla_latent_attention');

  const routedExperts = Number(
    root.n_routed_experts ?? tc.n_routed_experts ?? root.num_local_experts ?? tc.num_local_experts ?? 0,
  );
  const sharedExperts = Number(root.n_shared_experts ?? tc.n_shared_experts ?? 0);
  if (routedExperts > 0) {
    primitives.push(sharedExperts > 0 ? 'moe_routed_plus_shared' : 'moe_routed');
  }

  const mlpAct = String(root.mlp_hidden_act ?? tc.mlp_hidden_act ?? root.hidden_act ?? tc.hidden_act ?? '').toLowerCase();
  if (mlpAct === 'relu2' || mlpAct === 'squared_relu') {
    primitives.push('relu2_activation');
  }

  const hasVision = Boolean(root.vision_config);
  if (hasVision) primitives.push('vision_tower');

  const contextLength = Number(root.max_position_embeddings ?? tc.max_position_embeddings ?? 0) || null;
  const numLayers = Number(root.num_hidden_layers ?? tc.num_hidden_layers ?? 0) || null;
  const hiddenSize = Number(root.hidden_size ?? tc.hidden_size ?? 0) || null;

  let status = 'supported_all';
  let tier = 'none';
  let missingBackends = [];

  if (cap) {
    if (!cap.backends.metal4) missingBackends.push('metal4');
    if (!cap.backends.cuda) missingBackends.push('cuda');
    if (missingBackends.length > 0) {
      status = 'platform_parity_gap';
      tier = 'tier3_platform_parity';
    }
  } else {
    missingBackends = ['metal4', 'cuda'];
    const needsNewKernel =
      hasMamba ||
      hasMla ||
      primitives.includes('relu2_activation') ||
      Boolean(hybridPattern) ||
      !rawModelType;
    status = 'unsupported_architecture';
    tier = needsNewKernel ? 'tier2_new_kernel' : 'tier1_config_variant';
  }

  return {
    repo_id: repoId,
    model_type: rawModelType || 'unknown',
    architectures,
    matched_family: cap?.family ?? null,
    status,
    tier,
    missing_backends: missingBackends,
    primitives,
    context_length: contextLength,
    num_layers: numLayers,
    hidden_size: hiddenSize,
    routed_experts: routedExperts || null,
    shared_experts: sharedExperts || null,
    mlp_act: mlpAct || null,
    hybrid_pattern: hybridPattern,
    vision: hasVision,
  };
}

export function buildImplementationBrief(analysis, quants = []) {
  const quantList = quants.length > 0
    ? quants.map(q => `- \`${q.id}\` (${q.downloads ?? 0} downloads)`).join('\n')
    : '- None detected yet (check Hugging Face for MLX 4-bit/8-bit or GGUF conversions)';

  const backendList = analysis.missing_backends.length > 0
    ? analysis.missing_backends.join(', ')
    : 'none (already supported)';

  return [
    `# Sinter Architecture Support Brief: \`${analysis.model_type}\``,
    '',
    `- **Reference model:** \`${analysis.repo_id}\``,
    `- **HF Architectures:** ${analysis.architectures.join(', ') || 'unknown'}`,
    `- **Classification:** \`${analysis.status}\` (\`${analysis.tier}\`)`,
    `- **Missing platform backends:** ${backendList}`,
    `- **Detected primitives:** ${analysis.primitives.join(', ') || 'standard_gqa_transformer'}`,
    `- **Dimensions:** layers=${analysis.num_layers ?? '?'}, hidden=${analysis.hidden_size ?? '?'}, context=${analysis.context_length ?? '?'}, routed_experts=${analysis.routed_experts ?? 0}, shared_experts=${analysis.shared_experts ?? 0}, act=${analysis.mlp_act ?? 'silu'}`,
    ...(analysis.hybrid_pattern ? [`- **Hybrid layer pattern:** \`${analysis.hybrid_pattern}\``] : []),
    '',
    '## Available Quantized Checkpoints',
    quantList,
    '',
    '## Cross-Platform Implementation Checklist',
    '1. **Config & Registry (`src/config.rs`, `src/catalog.rs`):**',
    `   - Register \`${analysis.model_type}\` in \`SUPPORTED_ARCHITECTURES\` with honest \`BackendSupport { metal4, cuda }\` flags.`,
    '   - Add config parser + unit test covering real Hugging Face `config.json` fields.',
    '2. **Metal 4 Kernel & Engine (`src/`):**',
    '   - Implement fused Metal 4 forward + KV/SSM state caching with zero per-token CPU sync.',
    '   - Support 4-bit / 8-bit MLX quantized projections and prefix caching where applicable.',
    '3. **CUDA Backend Parity (`src/cuda*.rs`):**',
    '   - Implement matching CUDA engine & dispatch in `src/cuda_server.rs` (or keep `cuda: false` explicitly until CUDA kernels pass parity).',
    '4. **Verification Gates (Required before PR ready):**',
    '   - `cargo test` passes with zero regressions.',
    '   - Numerical logit parity vs. MLX/PyTorch reference (`max_abs_diff` & top-1/top-5 token match across >= 32 decode tokens).',
    '   - Throughput & memory benchmark recorded in PR description (`tok/s` prompt + decode, peak RSS).',
    '   - Auto-discovery verified: `/v1/models/catalog` reports `sinter_loadable: true` and Mahi Model Picker surfaces it automatically.',
    '',
  ].join('\n');
}

async function fetchJson(url, timeoutMs = 10_000) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      headers: { Accept: 'application/json', 'User-Agent': 'sinter-arch-radar/1.0' },
      signal: ac.signal,
    });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function probeSinterCatalog(sinterUrl) {
  const clean = String(sinterUrl || 'http://127.0.0.1:8089').replace(/\/+$/, '');
  return await fetchJson(`${clean}/v1/models/catalog`, 3_000);
}

async function fetchHfTrendingRepos(limit = 10) {
  const url = `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=${encodeURIComponent(limit)}`;
  const list = await fetchJson(url, 10_000);
  if (!Array.isArray(list)) return [];
  return list
    .filter(m => m && typeof m.id === 'string' && !m.gated && !m.private)
    .map(m => m.id);
}

async function fetchHfQuantVariants(repoId) {
  const baseName = repoId.split('/').pop() || repoId;
  const url = `https://huggingface.co/api/models?search=${encodeURIComponent(baseName)}&limit=10`;
  const list = await fetchJson(url, 8_000);
  if (!Array.isArray(list)) return [];
  return list
    .filter(m => m && typeof m.id === 'string' && /mlx|gguf|4bit|8bit|mxfp4/i.test(m.id))
    .slice(0, 6)
    .map(m => ({ id: m.id, downloads: Number(m.downloads || 0) }));
}

export function renderMarkdownReport(report) {
  const lines = [
    '# Sinter Architecture Radar Report',
    '',
    `- **Generated:** ${report.generated_at}`,
    `- **Capability source:** ${report.capability_source}`,
    `- **Supported families:** ${report.supported_architectures.map(a => `${a.family} (Metal4=${a.backends.metal4 ? 'yes' : 'no'}, CUDA=${a.backends.cuda ? 'yes' : 'no'})`).join(' · ')}`,
    '',
  ];

  if (report.local_unsupported_llms.length > 0) {
    lines.push('## Local Unsupported Models on Disk');
    lines.push('| Model | `model_type` | Reason | Size |');
    lines.push('|---|---|---|---|');
    for (const m of report.local_unsupported_llms) {
      const gb = m.size_bytes ? `${(m.size_bytes / 1e9).toFixed(1)} GB` : '?';
      lines.push(`| \`${m.id}\` | \`${m.model_type || 'unknown'}\` | \`${m.unsupported_reason || 'unsupported'}\` | ${gb} |`);
    }
    lines.push('');
  }

  lines.push('## Probed Hugging Face Models');
  lines.push('| Repo | `model_type` | Status | Tier | Missing Backends | Primitives |');
  lines.push('|---|---|---|---|---|---|');
  for (const a of report.probed_models) {
    lines.push(
      `| \`${a.repo_id}\` | \`${a.model_type}\` | \`${a.status}\` | \`${a.tier}\` | ${a.missing_backends.join(', ') || '—'} | ${a.primitives.join(', ') || 'dense_gqa'} |`,
    );
  }
  lines.push('');

  if (report.platform_parity_gaps.length > 0) {
    lines.push('## Cross-Platform Parity Gaps (Metal 4 vs CUDA)');
    for (const gap of report.platform_parity_gaps) {
      lines.push(`- **\`${gap.family}\`** (\`${gap.model_types.join('`, `')}\`): missing ${gap.missing_backends.join(', ')}`);
    }
    lines.push('');
  }

  return lines.join('\n');
}

function parseCliArgs(argv) {
  const opts = {
    hfRepos: [],
    trending: 0,
    sinterUrl: process.env.SINTER_URL || 'http://127.0.0.1:8089',
    json: false,
    outPath: null,
    autoPr: false,
    target: null,
    dryRun: false,
    model: 'gemini-4-neon-high',
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--hf-repo' && argv[i + 1]) opts.hfRepos.push(argv[++i]);
    else if (a === '--trending' && argv[i + 1]) opts.trending = Math.max(0, Number(argv[++i]) || 0);
    else if (a === '--sinter-url' && argv[i + 1]) opts.sinterUrl = argv[++i];
    else if (a === '--json') opts.json = true;
    else if (a === '--out' && argv[i + 1]) opts.outPath = argv[++i];
    else if (a === '--auto-pr') opts.autoPr = true;
    else if (a === '--target' && argv[i + 1]) opts.target = argv[++i].trim().toLowerCase();
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--model' && argv[i + 1]) opts.model = argv[++i];
  }
  if (opts.hfRepos.length === 0 && opts.trending === 0) {
    opts.trending = 8;
  }
  return opts;
}

function runAutoPrPipeline(targetAnalysis, quants, opts) {
  const slug = targetAnalysis.model_type.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase();
  const artifactsDir = `/Users/sebastianbryers/Development/_artifacts/sinter/arch-radar/${slug}`;
  mkdirSync(artifactsDir, { recursive: true });
  const briefPath = join(artifactsDir, 'ARCHITECTURE-BRIEF.md');
  const brief = buildImplementationBrief(targetAnalysis, quants);
  writeFileSync(briefPath, brief);

  const worktreePath = `/Users/sebastianbryers/Development/_checkouts/sinter/auto-arch-${slug}`;
  const branchName = `sinter/auto-arch-${slug}`;

  if (opts.dryRun) {
    return {
      ok: true,
      dry_run: true,
      brief_path: briefPath,
      planned_worktree: worktreePath,
      planned_branch: branchName,
      model: opts.model,
    };
  }

  // Create isolated worktree off origin/main (never mutates canonical repo or main)
  execFileSync('git', ['-C', SINTER_REPO_ROOT, 'fetch', 'origin', 'main'], { stdio: 'inherit' });
  if (!existsSync(worktreePath)) {
    execFileSync(
      'git',
      ['-C', SINTER_REPO_ROOT, 'worktree', 'add', '-b', branchName, worktreePath, 'origin/main'],
      { stdio: 'inherit' },
    );
  }

  const prompt = [
    `Implement native Sinter support for model_type="${targetAnalysis.model_type}" (reference: ${targetAnalysis.repo_id}) in isolated worktree ${worktreePath}.`,
    `Read the full architecture brief at ${briefPath}.`,
    'Requirements:',
    '1. Update src/config.rs SUPPORTED_ARCHITECTURES and src/catalog.rs honestly for every backend implemented (Metal 4 + CUDA).',
    '2. Implement fused kernels with maximum throughput and memory efficiency; zero hacks or dummy stubs.',
    '3. Run `cargo test` and verify numerical parity against reference logits.',
    '4. Commit and open a DRAFT PR (`gh pr create --draft`) on srbryers/sinter with exact test + benchmark receipts. Never merge to main directly.',
  ].join('\n');

  const res = spawnSync('agy', ['--model', opts.model, '-p', prompt], {
    cwd: worktreePath,
    encoding: 'utf8',
    timeout: 45 * 60 * 1000,
  });

  return {
    ok: res.status === 0,
    exit_code: res.status,
    brief_path: briefPath,
    worktree: worktreePath,
    branch: branchName,
    stdout_tail: (res.stdout || '').slice(-1500),
    stderr_tail: (res.stderr || '').slice(-1500),
  };
}

export async function runRadar(argv = process.argv.slice(2)) {
  const opts = parseCliArgs(argv);
  const catalog = await probeSinterCatalog(opts.sinterUrl);
  const supportedArchitectures =
    Array.isArray(catalog?.supported_architectures) && catalog.supported_architectures.length > 0
      ? catalog.supported_architectures
      : loadLocalSupportedArchitectures(SINTER_REPO_ROOT);
  const capabilitySource =
    Array.isArray(catalog?.supported_architectures) && catalog.supported_architectures.length > 0
      ? `${opts.sinterUrl}/v1/models/catalog`
      : 'src/config.rs';

  const archIndex = buildArchitectureIndex(supportedArchitectures);
  const localUnsupported = Array.isArray(catalog?.models)
    ? catalog.models.filter(
        m => m && (m.kind === 'llm_mlx' || m.kind === 'llm_gguf') && !m.sinter_loadable,
      )
    : [];

  const repoSet = new Set(opts.hfRepos);
  if (opts.trending > 0) {
    const trending = await fetchHfTrendingRepos(opts.trending);
    for (const id of trending) repoSet.add(id);
  }

  const probedModels = [];
  const quantsByRepo = new Map();
  for (const repoId of repoSet) {
    const cfg = await fetchJson(`https://huggingface.co/${repoId}/raw/main/config.json`, 8_000);
    if (!cfg) continue;
    const analysis = analyzeModelConfig(repoId, cfg, archIndex);
    probedModels.push(analysis);
    if (analysis.status !== 'supported_all') {
      quantsByRepo.set(repoId, await fetchHfQuantVariants(repoId));
    }
  }

  const platformParityGaps = supportedArchitectures
    .filter(a => !a.backends.metal4 || !a.backends.cuda)
    .map(a => ({
      family: a.family,
      model_types: a.model_types,
      missing_backends: [
        ...(!a.backends.metal4 ? ['metal4'] : []),
        ...(!a.backends.cuda ? ['cuda'] : []),
      ],
    }));

  const report = {
    generated_at: new Date().toISOString(),
    capability_source: capabilitySource,
    supported_architectures: supportedArchitectures,
    local_unsupported_llms: localUnsupported.map(m => ({
      id: m.id,
      model_type: m.model_type ?? null,
      unsupported_reason: m.unsupported_reason ?? null,
      size_bytes: m.size_bytes ?? 0,
    })),
    probed_models: probedModels,
    platform_parity_gaps: platformParityGaps,
    auto_pr: null,
  };

  if (opts.autoPr) {
    const targetCandidate =
      (opts.target
        ? probedModels.find(m => m.model_type === opts.target)
        : probedModels.find(m => m.status === 'unsupported_architecture')) ?? null;
    if (!targetCandidate) {
      report.auto_pr = { ok: false, error: 'no_matching_unsupported_target' };
    } else {
      report.auto_pr = runAutoPrPipeline(
        targetCandidate,
        quantsByRepo.get(targetCandidate.repo_id) || [],
        opts,
      );
    }
  }

  if (opts.outPath) {
    mkdirSync(dirname(opts.outPath), { recursive: true });
    writeFileSync(
      opts.outPath,
      opts.json ? JSON.stringify(report, null, 2) + '\n' : renderMarkdownReport(report),
    );
  }

  if (opts.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(renderMarkdownReport(report));
    if (report.auto_pr) {
      console.log('Auto-PR result:', JSON.stringify(report.auto_pr, null, 2));
    }
  }
  return report;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runRadar().catch(err => {
    console.error('[sinter-arch-radar] error:', err?.message || err);
    process.exit(1);
  });
}
