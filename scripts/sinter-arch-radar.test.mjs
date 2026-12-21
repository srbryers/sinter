import test from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeModelConfig,
  buildArchitectureIndex,
  buildImplementationBrief,
  loadLocalSupportedArchitectures,
  parseSupportedArchitecturesFromSource,
  renderMarkdownReport,
} from './sinter-arch-radar.mjs';

test('parses Sinter canonical SUPPORTED_ARCHITECTURES from src/config.rs', () => {
  const caps = loadLocalSupportedArchitectures();
  assert.ok(caps.length >= 6, `expected >= 6 families, got ${caps.length}`);
  const idx = buildArchitectureIndex(caps);
  assert.equal(idx.get('qwen3')?.family, 'dense');
  assert.equal(idx.get('qwen3')?.backends.metal4, true);
  assert.equal(idx.get('qwen3')?.backends.cuda, true);
  assert.equal(idx.get('qwen4_moe')?.family, 'qwen4_moe');
  assert.equal(idx.get('qwen4_moe')?.backends.cuda, true);
  assert.equal(idx.get('nemochonk')?.family, 'nemochonk');
  assert.equal(idx.get('nemochonk')?.backends.cuda, false);
  assert.equal(idx.get('nemotron_h')?.family, 'nemotron_h');
  assert.equal(idx.get('nemotron_h')?.backends.metal4, true);
  assert.equal(idx.get('nemotron_h')?.backends.cuda, false);
  assert.equal(idx.get('glm5_next'), undefined);
});

test('classifies nemotron_h as Metal-4 supported with CUDA parity gap and detects Mamba-2 + ReLU2 MoE primitives', () => {
  const idx = buildArchitectureIndex(loadLocalSupportedArchitectures());
  const nemotronConfig = {
    architectures: ['NemotronHForCausalLM'],
    model_type: 'nemotron_h',
    hybrid_override_pattern: 'MEMEM*EMEMEM*EMEMEM*',
    mamba_num_heads: 64,
    mamba_head_dim: 64,
    ssm_state_size: 128,
    n_routed_experts: 128,
    n_shared_experts: 1,
    mlp_hidden_act: 'relu2',
    num_hidden_layers: 52,
    hidden_size: 2688,
    max_position_embeddings: 1048576,
  };

  const analysis = analyzeModelConfig('nvidia/Nemotron-Labs-Cascade-3-30B-A3B', nemotronConfig, idx);
  assert.equal(analysis.model_type, 'nemotron_h');
  assert.equal(analysis.matched_family, 'nemotron_h');
  assert.equal(analysis.status, 'platform_parity_gap');
  assert.equal(analysis.tier, 'tier3_platform_parity');
  assert.deepEqual(analysis.missing_backends, ['cuda']);
  assert.ok(analysis.primitives.includes('mamba2_ssm'));
  assert.ok(analysis.primitives.includes('moe_routed_plus_shared'));
  assert.ok(analysis.primitives.includes('relu2_activation'));
  assert.equal(analysis.context_length, 1048576);

  const brief = buildImplementationBrief(analysis, [
    { id: 'dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit', downloads: 699 },
  ]);
  assert.match(brief, /nemotron_h/);
  assert.match(brief, /mamba2_ssm/);
  assert.match(brief, /MLX-4bit/);
});

test('flags cross-platform parity gaps for Metal-4-only families (e.g. qwen3_moe missing CUDA)', () => {
  const idx = buildArchitectureIndex(loadLocalSupportedArchitectures());
  const analysis = analyzeModelConfig(
    'Qwen/Qwen3-30B-A3B',
    { model_type: 'qwen3_moe', architectures: ['Qwen3MoeForCausalLM'], num_local_experts: 128 },
    idx,
  );
  assert.equal(analysis.matched_family, 'standard_moe');
  assert.equal(analysis.status, 'platform_parity_gap');
  assert.equal(analysis.tier, 'tier3_platform_parity');
  assert.deepEqual(analysis.missing_backends, ['cuda']);

  const md = renderMarkdownReport({
    generated_at: '2026-12-21T11:20:00Z',
    capability_source: 'src/config.rs',
    supported_architectures: parseSupportedArchitecturesFromSource(
      'ArchitectureCapability { family: "dense", model_types: &["qwen3"], backends: BackendSupport { metal4: true, cuda: true }, supports_gguf: true, supports_vision: false, notes: "Dense" }',
    ),
    local_unsupported_llms: [],
    probed_models: [analysis],
    platform_parity_gaps: [{ family: 'standard_moe', model_types: ['qwen3_moe'], missing_backends: ['cuda'] }],
  });
  assert.match(md, /Cross-Platform Parity Gaps/);
  assert.match(md, /qwen3_moe/);
});
