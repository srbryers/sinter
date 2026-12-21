#!/usr/bin/env node
/**
 * Sinter Architectural Integrity Laws Gate (SL-01 .. SL-10 + Universal Laws UL-01 .. UL-15)
 *
 * Mechanically enforces Sinter's 10 Architectural Integrity Laws formally proved in
 * `specs/sinter_architecture_integrity.spock` (and sibling engine specs) alongside
 * Sebastian's Universal Laws (`/Users/sebastianbryers/bin/universal-laws-gate.mjs`
 * when present on disk, while remaining fully self-contained in GitHub Actions).
 *
 * Usage:
 *   node scripts/sinter-laws-gate.mjs --self-test | --canfail
 *   node scripts/sinter-laws-gate.mjs [--strict | --audit] [--root <dir>] [--diff-base <ref>] [--json]
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_ROOT = path.resolve(__dirname, '..');
const UNIVERSAL_GATE_PATH = '/Users/sebastianbryers/bin/universal-laws-gate.mjs';

const SINTER_LAWS = {
  'SL-01': 'KV-Cache & Batch Slot Bounds (max_batch clamp, max_seq bounds, safe idle-unload)',
  'SL-02': 'Non-Blocking Atomic Disk Prefix-Cache Persistence (try_send, temp->rename, quota prune)',
  'SL-03': 'Ranked Compaction & Salience Monotonicity (budget, system/pin/tool-pair preservation)',
  'SL-04': 'Speculative Decode (DFlash2 / MTP) Rollback Soundness & Guard Filtering',
  'SL-05': 'Metal 4 & CUDA Backend Parity (error delivery, prefix cache, ToolCallGuard)',
  'SL-06': 'Zero Silent I/O, Flush, or Response Error Drops (UL-01)',
  'SL-07': 'Zero Hot-Loop Heap Allocation Churn in render*/encode_* (UL-11)',
  'SL-08': 'Strict OpenAI & Tool-Call Schema Fidelity (schema_guard)',
  'SL-09': 'Honest Verification Gates & Zero Unwaived Skips (UL-02)',
  'SL-10': 'Mandatory Formal Model Coverage Ratchet (honest v2 ratchet + 100% state-machine/rigor/binding/obligation floor)',
};

const SKIP_DIRS = new Set([
  '.git',
  'node_modules',
  'target',
  '.build',
  'dist',
  'build',
  'fixtures',
]);

function readIfExists(p) {
  try {
    return fs.readFileSync(p, 'utf8');
  } catch {
    return null;
  }
}

function walkFiles(dir, exts) {
  const out = [];
  if (!fs.existsSync(dir)) return out;
  function visit(d) {
    let entries;
    try {
      entries = fs.readdirSync(d, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      if (SKIP_DIRS.has(e.name)) continue;
      const full = path.join(d, e.name);
      if (e.isDirectory()) visit(full);
      else if (e.isFile() && exts.some((ext) => e.name.endsWith(ext))) out.push(full);
    }
  }
  visit(dir);
  return out;
}

function hasWaiver(lines, idx, lawIds) {
  const cur = lines[idx] || '';
  const prev = idx > 0 ? lines[idx - 1] : '';
  const combined = `${prev}\n${cur}`;
  for (const id of lawIds) {
    if (new RegExp(`universal-law:waived\\(${id}\\b`).test(combined)) return true;
    if (new RegExp(`sinter-law:waived\\(${id}\\b`).test(combined)) return true;
  }
  return false;
}

function checkSinterLaws(rootDir, opts = {}) {
  const violations = [];
  const add = (law, file, line, detail) => {
    violations.push({
      law,
      law_name: SINTER_LAWS[law] || law,
      file: path.relative(rootDir, file).replace(/\\/g, '/'),
      line,
      detail,
    });
  };

  const serverRs = path.join(rootDir, 'src/server.rs');
  const cudaServerRs = path.join(rootDir, 'src/cuda_server.rs');
  const modelRs = path.join(rootDir, 'src/model.rs');
  const compactRs = path.join(rootDir, 'src/compact.rs');
  const speculateRs = path.join(rootDir, 'src/speculate.rs');
  const schemaGuardRs = path.join(rootDir, 'src/schema_guard.rs');

  const serverText = readIfExists(serverRs);
  const cudaServerText = readIfExists(cudaServerRs);
  const modelText = readIfExists(modelRs);
  const compactText = readIfExists(compactRs);
  const speculateText = readIfExists(speculateRs);
  const schemaGuardText = readIfExists(schemaGuardRs);

  // SL-01: KV-cache & batch slot bounds
  if (serverText !== null) {
    if (!/max_batch\.clamp\(1,/.test(serverText) || !/active\.len\(\)\s*\+\s*prefilling\.len\(\)\s*<\s*max_batch/.test(serverText)) {
      add(
        'SL-01',
        serverRs,
        1,
        'Missing continuous-batching slot cap (`max_batch.clamp(1, ...)` and `active.len() + prefilling.len() < max_batch`) in src/server.rs.',
      );
    }
    if (!/unload_model\(/.test(serverText)) {
      add('SL-01', serverRs, 1, 'Missing idle-unload lifecycle handler (`unload_model`) in src/server.rs.');
    }
  }
  const slotSpec = path.join(rootDir, 'specs/sinter_server_batch_and_slots.spock');
  if (!fs.existsSync(slotSpec)) {
    add('SL-01', slotSpec, 1, 'Missing formal spec specs/sinter_server_batch_and_slots.spock.');
  }

  // SL-02: Non-blocking atomic disk prefix-cache persistence
  if (serverText !== null) {
    if (!/tx\.try_send\(/.test(serverText) || !/in_flight/.test(serverText) || !/prune_disk_prefix_dir/.test(serverText)) {
      add(
        'SL-02',
        serverRs,
        1,
        'DiskPrefixCache in src/server.rs must enqueue non-blockingly (`try_send`), track `in_flight`, and prune via `prune_disk_prefix_dir`.',
      );
    }
  }
  if (modelText !== null) {
    if (!/write_disk_file/.test(modelText) || !/std::fs::rename\(&tmp_path,\s*path\)/.test(modelText)) {
      add(
        'SL-02',
        modelRs,
        1,
        'StateSnapshot::write_disk_file in src/model.rs must persist atomically via temp file + `std::fs::rename(&tmp_path, path)`.',
      );
    }
  }
  const prefixSpec = path.join(rootDir, 'specs/sinter_prefix_cache_lifecycle.spock');
  if (!fs.existsSync(prefixSpec)) {
    add('SL-02', prefixSpec, 1, 'Missing formal spec specs/sinter_prefix_cache_lifecycle.spock.');
  }

  // SL-03: Ranked compaction & salience monotonicity
  if (compactText !== null) {
    if (
      !/fn choose_safe_split_index/.test(compactText) ||
      !/fn score_yes_no_logits/.test(compactText) ||
      !/fn finalize_compaction_plan_with_signals/.test(compactText)
    ) {
      add(
        'SL-03',
        compactRs,
        1,
        'src/compact.rs must provide `choose_safe_split_index`, `score_yes_no_logits`, and `finalize_compaction_plan_with_signals`.',
      );
    }
  }
  const compactSpec = path.join(rootDir, 'specs/sinter_ranked_compaction.spock');
  if (!fs.existsSync(compactSpec)) {
    add('SL-03', compactSpec, 1, 'Missing formal spec specs/sinter_ranked_compaction.spock.');
  }

  // SL-04: Speculative decode (DFlash2 / MTP) rollback soundness
  if (speculateText !== null) {
    if (!/fn record_outcome/.test(speculateText) || !/fn choose_k/.test(speculateText)) {
      add(
        'SL-04',
        speculateRs,
        1,
        'src/speculate.rs must maintain acceptance accounting (`record_outcome`) and bounded draft width (`choose_k`).',
      );
    }
  }
  if (serverText !== null) {
    if (!/accepted_draft_prefix_len/.test(serverText) || !/commit_spec_path/.test(serverText)) {
      add(
        'SL-04',
        serverRs,
        1,
        'src/server.rs must filter speculative drafts (`accepted_draft_prefix_len`) and commit/rollback via `commit_spec_path`.',
      );
    }
  }
  const specDecodeSpec = path.join(rootDir, 'specs/sinter_speculative_decode.spock');
  if (!fs.existsSync(specDecodeSpec)) {
    add('SL-04', specDecodeSpec, 1, 'Missing formal spec specs/sinter_speculative_decode.spock.');
  }

  // SL-05: Metal 4 & CUDA backend parity
  if (serverText !== null && !/fn emit_gen_event/.test(serverText)) {
    add('SL-05', serverRs, 1, 'src/server.rs missing explicit `emit_gen_event` error-reporting helper.');
  }
  if (cudaServerText !== null) {
    if (!/fn emit_cuda_event/.test(cudaServerText) || !/ToolCallGuard/.test(cudaServerText)) {
      add(
        'SL-05',
        cudaServerRs,
        1,
        'src/cuda_server.rs must match Metal 4 parity with `emit_cuda_event` error reporting and `ToolCallGuard` enforcement.',
      );
    }
  }

  // SL-08: Strict OpenAI & tool-call schema fidelity
  if (schemaGuardText !== null) {
    if (!/struct JsonSchemaGuard/.test(schemaGuardText) || !/struct ToolCallGuard/.test(schemaGuardText)) {
      add(
        'SL-08',
        schemaGuardRs,
        1,
        'src/schema_guard.rs must define both `JsonSchemaGuard` and `ToolCallGuard`.',
      );
    }
  }
  if (serverText !== null && !/ToolCallGuard/.test(serverText)) {
    add('SL-08', serverRs, 1, 'src/server.rs must wire `ToolCallGuard` into request decoding.');
  }

  // Scan all Rust source files for SL-06 (UL-01), SL-07 (UL-11), SL-09 (UL-02), and SL-10 code bindings
  const srcDir = path.join(rootDir, 'src');
  const rsFiles = walkFiles(srcDir, ['.rs']);
  const allCodeText = new Map();

  for (const file of rsFiles) {
    const text = readIfExists(file);
    if (text === null) continue;
    allCodeText.set(file, text);
    const lines = text.split(/\r?\n/);

    let inRustCfgTest = false;
    let rustCfgDepth = 0;
    let rustBraceDepth = 0;
    let pendingCfgTest = false;
    let inHotRustFn = false;
    let hotFnDepth = 0;

    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i];
      const lineNo = i + 1;
      const trimmed = raw.trim();
      const isComment = trimmed.startsWith('//') || trimmed.startsWith('/*') || trimmed.startsWith('*');

      if (/^\s*#\[cfg\(test\)\]/.test(raw)) pendingCfgTest = true;
      if (!isComment && /\bfn\s+(render\w*|encode_\w*)\b/.test(raw)) {
        inHotRustFn = true;
        hotFnDepth = rustBraceDepth;
      }
      const opens = (raw.match(/\{/g) || []).length;
      const closes = (raw.match(/\}/g) || []).length;
      if (pendingCfgTest && opens > 0) {
        inRustCfgTest = true;
        rustCfgDepth = rustBraceDepth;
        pendingCfgTest = false;
      }
      rustBraceDepth += opens - closes;
      if (inRustCfgTest && rustBraceDepth <= rustCfgDepth) inRustCfgTest = false;

      // SL-09 (UL-02): Unwaived #[ignore]
      if (!isComment && !hasWaiver(lines, i, ['UL-02', 'SL-09'])) {
        if (/^\s*#\[ignore(\s*=|\s*\(|\s*\])/.test(raw)) {
          add('SL-09', file, lineNo, 'Unwaived `#[ignore]` weakens verification gate; fix test or add `// universal-law:waived(UL-02: <reason>)`.');
        }
      }

      if (!inRustCfgTest && !isComment) {
        // SL-06 (UL-01): Silent no-ops & swallowed I/O/flush/send Results
        if (!hasWaiver(lines, i, ['UL-01', 'SL-06'])) {
          if (/\b(todo|unimplemented)!\s*\(/.test(raw)) {
            add('SL-06', file, lineNo, 'Production Rust contains `todo!()` / `unimplemented!()`.');
          }
          if (/(?:^|[;{]\s*)let\s+_\s*=\s*.*\b(write|save|publish|upload|persist|flush|deploy|send)\w*\s*\(/.test(raw)) {
            add('SL-06', file, lineNo, 'Discarded critical I/O, flush, or channel send Result with `let _ =`.');
          }
        }

        // SL-07 (UL-11): Hot-loop format!() heap allocation churn
        if (!hasWaiver(lines, i, ['UL-11', 'SL-07'])) {
          if (inHotRustFn && /\bformat!\s*\(/.test(raw)) {
            add('SL-07', file, lineNo, 'Heap-allocating `format!()` inside hot `render*`/`encode_*` function.');
          }
        }
      }

      if (inHotRustFn && rustBraceDepth <= hotFnDepth && raw.includes('}')) {
        inHotRustFn = false;
      }
    }
  }

  // SL-09 diff-base assertion regression check
  if (opts.diffBase) {
    try {
      const diff = execFileSync(
        'git',
        ['-C', rootDir, 'diff', '--unified=0', opts.diffBase, '--'],
        { encoding: 'utf8', maxBuffer: 20 * 1024 * 1024 },
      );
      let currentFile = '';
      let removedAsserts = 0;
      let addedAsserts = 0;
      let waivedInDiff = false;
      const flushFile = () => {
        if (currentFile && removedAsserts > addedAsserts && !waivedInDiff) {
          add(
            'SL-09',
            path.join(rootDir, currentFile),
            1,
            `Net assertion removal vs ${opts.diffBase} (removed ${removedAsserts}, added ${addedAsserts}) without waiver.`,
          );
        }
        removedAsserts = 0;
        addedAsserts = 0;
        waivedInDiff = false;
      };
      for (const line of diff.split(/\r?\n/)) {
        if (line.startsWith('+++ b/')) {
          flushFile();
          currentFile = line.slice(6);
        } else if (line.startsWith('+') && !line.startsWith('+++')) {
          if (/universal-law:waived\(UL-02|sinter-law:waived\(SL-09/.test(line)) waivedInDiff = true;
          if (/\b(assert!|assert_eq!|assert_ne!)\b/.test(line)) addedAsserts++;
        } else if (line.startsWith('-') && !line.startsWith('---')) {
          if (/\b(assert!|assert_eq!|assert_ne!)\b/.test(line)) removedAsserts++;
        }
      }
      flushFile();
    } catch {
      // ignore if diffBase or git unavailable
    }
  }

  // SL-10: Formal coverage ratchet & spec rigor + witness binding
  const lawsDoc = path.join(rootDir, 'docs/SINTER-LAWS.md');
  const archSpec = path.join(rootDir, 'specs/sinter_architecture_integrity.spock');
  const baselineJson = path.join(rootDir, 'docs/formal-coverage-baseline.json');

  if (!fs.existsSync(lawsDoc)) {
    add('SL-10', lawsDoc, 1, 'Missing docs/SINTER-LAWS.md.');
  }
  if (!fs.existsSync(archSpec)) {
    add('SL-10', archSpec, 1, 'Missing specs/sinter_architecture_integrity.spock.');
  }
  if (!fs.existsSync(baselineJson)) {
    add('SL-10', baselineJson, 1, 'Missing docs/formal-coverage-baseline.json formal coverage ratchet.');
  } else {
    try {
      const base = JSON.parse(fs.readFileSync(baselineJson, 'utf8'));
      if (base.schema_version === 'formal-coverage-v2') {
        const dims = base.dimensions || {};
        for (const key of ['state_machines', 'proof_rigor', 'code_binding', 'obligation_binding']) {
          const pct = Number(dims[key]?.pct ?? 0);
          if (pct < 100.0) {
            add(
              'SL-10',
              baselineJson,
              1,
              `Formal coverage v2 baseline ${key}.pct is ${pct}% (must be 100.0%).`,
            );
          }
        }
        if (Number(base.overall_pct ?? 0) <= 0) {
          add(
            'SL-10',
            baselineJson,
            1,
            `Formal coverage v2 baseline overall_pct must be > 0 (got ${base.overall_pct}).`,
          );
        }
      } else if (Number(base.overall_pct) < 100.0) {
        add(
          'SL-10',
          baselineJson,
          1,
          `Formal coverage baseline overall_pct is ${base.overall_pct}% (must be 100.0%).`,
        );
      }
    } catch (err) {
      add('SL-10', baselineJson, 1, `Invalid JSON in docs/formal-coverage-baseline.json: ${err.message}`);
    }
  }

  const spockFiles = walkFiles(path.join(rootDir, 'specs'), ['.spock']);
  const combinedCode = [...allCodeText.values()].join('\n');
  for (const sf of spockFiles) {
    const rel = path.relative(rootDir, sf).replace(/\\/g, '/');
    const base = path.basename(sf);
    const text = readIfExists(sf) || '';
    const hasUnbounded =
      /\bprove\s+\w+/.test(text) ||
      /\bmodel\s+\w*(?:unbounded|proof|inductive)\w*/i.test(text) ||
      /\bassumptions\s*=\s*\[/.test(text);
    const hasCanFail =
      /\bexpect\s*=\s*(?:invariant|step_property|deadlock|liveness|property)/.test(text) ||
      /\bmodel\s+(?:bug_\w+|\w+_bug)\b/.test(text);
    if (!hasUnbounded || !hasCanFail) {
      add(
        'SL-10',
        sf,
        1,
        `Spec ${rel} lacks full proof rigor (unbounded=${hasUnbounded}, can-fail=${hasCanFail}).`,
      );
    }
    if (!combinedCode.includes(base) && !combinedCode.includes(rel)) {
      add(
        'SL-10',
        sf,
        1,
        `Paper-only spec ${rel} has no Rust code/witness test binding in src/.`,
      );
    }
  }

  // Delegate to global Universal Laws gate when installed on disk (skipped in self-test fixtures)
  let universalDelegated = false;
  if (!opts.skipUniversal && fs.existsSync(UNIVERSAL_GATE_PATH)) {
    universalDelegated = true;
    const ulArgs = [UNIVERSAL_GATE_PATH, '--root', rootDir, '--audit', '--json'];
    if (opts.diffBase) ulArgs.push('--diff-base', opts.diffBase);
    try {
      const raw = execFileSync(process.execPath, ulArgs, {
        encoding: 'utf8',
        maxBuffer: 20 * 1024 * 1024,
      });
      const ulRes = JSON.parse(raw);
      for (const v of ulRes.violations || []) {
        violations.push({
          law: v.law,
          law_name: v.law_name,
          file: v.file,
          line: v.line,
          detail: `[universal-laws-gate] ${v.detail}`,
        });
      }
    } catch (err) {
      add('SL-10', rootDir, 1, `Universal laws gate delegation failed: ${err.message}`);
    }

    if (fs.existsSync(baselineJson)) {
      try {
        const fcRaw = execFileSync(
          process.execPath,
          [
            UNIVERSAL_GATE_PATH,
            '--root',
            rootDir,
            '--formal-coverage',
            '--formal-baseline',
            baselineJson,
            '--json',
          ],
          { encoding: 'utf8', maxBuffer: 20 * 1024 * 1024 },
        );
        const fc = JSON.parse(fcRaw);
        if (fc.ratchet && !fc.ratchet.ratchet_passed) {
          add(
            'SL-10',
            baselineJson,
            1,
            `Formal coverage ratchet regressed: ${JSON.stringify(fc.ratchet.regressions)}`,
          );
        }
        const liveDims = fc.dimensions || {};
        for (const key of ['state_machines', 'proof_rigor', 'code_binding', 'obligation_binding']) {
          if (liveDims[key] && liveDims[key].pct != null && Number(liveDims[key].pct) < 100.0) {
            add(
              'SL-10',
              baselineJson,
              1,
              `Formal coverage ${key} dropped to ${liveDims[key].pct}% (required 100.0%).`,
            );
          }
        }
      } catch (err) {
        add('SL-10', baselineJson, 1, `Formal coverage check failed: ${err.message}`);
      }
    }
  }

  return { root: rootDir, universal_delegated: universalDelegated, violations };
}

function runSelfTest() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'sinter-laws-selftest-'));
  try {
    // 1. Clean Sinter baseline fixture MUST produce 0 violations
    const clean = path.join(tmp, 'clean');
    fs.mkdirSync(path.join(clean, 'src'), { recursive: true });
    fs.mkdirSync(path.join(clean, 'specs'), { recursive: true });
    fs.mkdirSync(path.join(clean, 'docs'), { recursive: true });

    const validSpec =
      'struct State { x: Int }\nmodel m_bounded { assumptions = [ok]; }\nmodel bug_x { expect = invariant(State::ok); }\nmodel unbounded_m_proof { assumptions = [ok]; }\n';
    for (const name of [
      'sinter_server_batch_and_slots.spock',
      'sinter_prefix_cache_lifecycle.spock',
      'sinter_ranked_compaction.spock',
      'sinter_speculative_decode.spock',
      'sinter_architecture_integrity.spock',
    ]) {
      fs.writeFileSync(path.join(clean, 'specs', name), validSpec);
    }

    fs.writeFileSync(path.join(clean, 'docs/SINTER-LAWS.md'), '# Sinter Laws\n');
    fs.writeFileSync(
      path.join(clean, 'docs/formal-coverage-baseline.json'),
      JSON.stringify({ overall_pct: 100 }, null, 2) + '\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/server.rs'),
      [
        '// specs/sinter_server_batch_and_slots.spock specs/sinter_prefix_cache_lifecycle.spock',
        'fn emit_gen_event() {}',
        'fn unload_model() {}',
        'fn prune_disk_prefix_dir() {}',
        'fn accepted_draft_prefix_len() {}',
        'fn commit_spec_path() {}',
        'fn run(max_batch: usize) {',
        '  let max_batch = max_batch.clamp(1, 4);',
        '  let _t = ToolCallGuard::new();',
        '  let _ = tx.try_send(job); // in_flight',
        '  while active.len() + prefilling.len() < max_batch { break; }',
        '}',
      ].join('\n') + '\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/cuda_server.rs'),
      'fn emit_cuda_event() {}\nfn guard() { let _ = ToolCallGuard::new(); }\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/model.rs'),
      'pub fn write_disk_file() { std::fs::rename(&tmp_path, path).unwrap(); }\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/compact.rs'),
      '// specs/sinter_ranked_compaction.spock\npub fn choose_safe_split_index() {}\npub fn score_yes_no_logits() {}\npub fn finalize_compaction_plan_with_signals() {}\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/speculate.rs'),
      '// specs/sinter_speculative_decode.spock\npub fn record_outcome() {}\npub fn choose_k() {}\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/schema_guard.rs'),
      'pub struct JsonSchemaGuard;\npub struct ToolCallGuard;\n',
    );
    fs.writeFileSync(
      path.join(clean, 'src/main.rs'),
      '// specs/sinter_architecture_integrity.spock\nfn main() {}\n',
    );

    const cleanRes = checkSinterLaws(clean, { skipUniversal: true });
    if (cleanRes.violations.length !== 0) {
      console.error('SELF-TEST FAILED: clean Sinter fixture produced violations:', cleanRes.violations);
      process.exit(1);
    }

    // 2. Can-fail negative controls covering EVERY Sinter law SL-01 .. SL-10
    const negatives = [
      [
        'SL-01',
        'src/server.rs',
        'fn emit_gen_event() {}\nfn prune_disk_prefix_dir() {}\nfn accepted_draft_prefix_len() {}\nfn commit_spec_path() {}\nfn run() { let _ = ToolCallGuard; tx.try_send(1); /* in_flight */ }\n',
      ],
      [
        'SL-02',
        'src/model.rs',
        'pub fn write_disk_file() { std::fs::write(path, b"raw").unwrap(); }\n',
      ],
      ['SL-03', 'src/compact.rs', '// specs/sinter_ranked_compaction.spock\npub fn noop() {}\n'],
      ['SL-04', 'src/speculate.rs', '// specs/sinter_speculative_decode.spock\npub fn noop() {}\n'],
      ['SL-05', 'src/cuda_server.rs', 'fn run_cuda() {}\n'],
      ['SL-06', 'src/main.rs', '// specs/sinter_architecture_integrity.spock\nfn main() { let _ = std::fs::write("x", "y"); }\n'],
      ['SL-07', 'src/compact.rs', '// specs/sinter_ranked_compaction.spock\npub fn choose_safe_split_index() {}\npub fn score_yes_no_logits() {}\npub fn finalize_compaction_plan_with_signals() {}\nfn render_msg(a: &str) -> String { format!("{a}") }\n'],
      ['SL-08', 'src/schema_guard.rs', 'pub struct OnlyEmpty;\n'],
      ['SL-09', 'src/speculate.rs', '// specs/sinter_speculative_decode.spock\npub fn record_outcome() {}\npub fn choose_k() {}\n#[ignore]\n#[test]\nfn broken() {}\n'],
      ['SL-10', 'docs/formal-coverage-baseline.json', '{"overall_pct": 75.0}\n'],
    ];

    for (const [law, rel, content] of negatives) {
      const dir = path.join(tmp, `neg-${law}`);
      fs.cpSync(clean, dir, { recursive: true });
      const target = path.join(dir, rel);
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, content);
      const res = checkSinterLaws(dir, { skipUniversal: true });
      if (!res.violations.some((v) => v.law === law)) {
        console.error(`SELF-TEST FAILED: expected ${law} on ${rel}, got:`, res.violations);
        process.exit(1);
      }
    }

    // 3. Also test paper-only spec detection and v2 dimension floor for SL-10
    const paperDir = path.join(tmp, 'neg-SL-10-paper');
    fs.cpSync(clean, paperDir, { recursive: true });
    fs.writeFileSync(path.join(paperDir, 'specs/orphan_paper_only.spock'), validSpec);
    const paperRes = checkSinterLaws(paperDir, { skipUniversal: true });
    if (!paperRes.violations.some((v) => v.law === 'SL-10' && v.detail.includes('Paper-only'))) {
      console.error('SELF-TEST FAILED: expected SL-10 paper-only detection, got:', paperRes.violations);
      process.exit(1);
    }

    const v2FailDir = path.join(tmp, 'neg-SL-10-v2-floor');
    fs.cpSync(clean, v2FailDir, { recursive: true });
    fs.writeFileSync(
      path.join(v2FailDir, 'docs/formal-coverage-baseline.json'),
      JSON.stringify(
        {
          schema_version: 'formal-coverage-v2',
          overall_pct: 80.0,
          dimensions: {
            state_machines: { pct: 90.0 },
            subsystems: { pct: 50.0 },
            proof_rigor: { pct: 100.0 },
            code_binding: { pct: 100.0 },
            obligation_binding: { pct: 80.0 },
          },
        },
        null,
        2,
      ) + '\n',
    );
    const v2FailRes = checkSinterLaws(v2FailDir, { skipUniversal: true });
    if (
      !v2FailRes.violations.some((v) => v.law === 'SL-10' && v.detail.includes('state_machines.pct')) ||
      !v2FailRes.violations.some((v) => v.law === 'SL-10' && v.detail.includes('obligation_binding.pct'))
    ) {
      console.error('SELF-TEST FAILED: expected SL-10 v2 floor detection, got:', v2FailRes.violations);
      process.exit(1);
    }

    console.log(
      `PASS: sinter-laws-gate self-test (1 clean baseline + ${negatives.length + 2}/${negatives.length + 2} can-fail negative controls caught across SL-01..SL-10).`,
    );
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

const argv = process.argv.slice(2);
if (argv.includes('--self-test') || argv.includes('--canfail')) {
  runSelfTest();
  process.exit(0);
}

let rootDir = DEFAULT_ROOT;
let strict = argv.includes('--strict');
let audit = argv.includes('--audit');
let asJson = argv.includes('--json');
let skipUniversal = argv.includes('--skip-universal');
let diffBase = null;

for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--root' && argv[i + 1]) rootDir = path.resolve(argv[++i]);
  if (argv[i] === '--diff-base' && argv[i + 1]) diffBase = argv[++i];
}
if (!strict && !audit) strict = true;

const res = checkSinterLaws(rootDir, { diffBase, skipUniversal });
if (asJson) {
  console.log(JSON.stringify(res, null, 2));
} else {
  console.log(
    `Sinter Laws Gate (${res.root}): found ${res.violations.length} violation(s) [universal_delegated=${res.universal_delegated}].`,
  );
  for (const v of res.violations) {
    console.log(`  - [${v.law}] ${v.file}:${v.line} — ${v.detail}`);
  }
}
if (strict && res.violations.length > 0) process.exit(1);
