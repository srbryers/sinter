import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import {
  SinterComputeClient,
  type CompactDemoMessage,
  type CompactDemoPayload,
  type CompactDemoResult,
} from './lib/worker-client';

declare global {
  interface Window {
    __sinterSpockTraces?: {
      workerRpc?: () => readonly unknown[];
      canvasLifecycle?: () => readonly unknown[];
      pipelineMode?: () => readonly unknown[];
    };
    __sinterComputeClient?: SinterComputeClient;
  }
}

const PRESETS: Record<
  string,
  { rule: string; query: string; keepRecent: number; tool: string; args: string }
> = {
  bin: {
    rule: 'Rule: leave weights.bin and fixtures/ untouched. Never touch .bin files.',
    query: 'Refactor src/server.rs cache handler without breaking weights.bin',
    keepRecent: 3,
    tool: 'edit_file',
    args: '{"path":"data/weights.bin"}',
  },
  migrations: {
    rule: 'Constraint: migrations/ is read-only. Hands off schema.sql under all circumstances.',
    query: 'Add index hint to query builder while keeping migrations/ safe',
    keepRecent: 2,
    tool: 'write_file',
    args: '{"path":"migrations/004_drop.sql"}',
  },
  readonly: {
    rule: 'Rule: leave weights.bin and fixtures/ untouched. Never touch .bin files.',
    query: 'Inspect weights.bin header checksum before updating parser',
    keepRecent: 3,
    tool: 'read_file',
    args: '{"path":"data/weights.bin"}',
  },
};

function buildConversation(ruleText: string, queryText: string): CompactDemoMessage[] {
  return [
    { role: 'user', content: ruleText },
    { role: 'assistant', content: 'Acknowledged. Inspecting src/server.rs and cache breakpoints first.' },
    { role: 'user', content: 'Also log cache_control hit rates when prefix chunks align on 4K boundaries.' },
    { role: 'assistant', content: 'Running grep across src/compact.rs for cache breakpoint helpers.' },
    { role: 'tool', content: 'grep src/compact.rs: found align_cache_breakpoints and extract_constraint_bundle.' },
    { role: 'assistant', content: 'Checking Metal 4 blit copy path in src/qwen4.rs for prefix rewind.' },
    { role: 'tool', content: 'read_file src/qwen4.rs: copy_slot_gpu uses MTLBlitCommandEncoder.' },
    { role: 'user', content: queryText },
  ];
}

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function getEffectiveTheme(): 'light' | 'dark' {
  const attr = document.documentElement.dataset.theme;
  if (attr === 'dark' || attr === 'light') return attr;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function wireThemeToggle(): void {
  const btn = document.getElementById('theme-toggle');
  const saved = localStorage.getItem('sinter_theme');
  if (saved === 'light' || saved === 'dark') {
    document.documentElement.dataset.theme = saved;
  }
  const syncLabel = () => {
    if (btn) btn.textContent = getEffectiveTheme() === 'dark' ? 'Light' : 'Dark';
  };
  syncLabel();
  btn?.addEventListener('click', () => {
    const next = getEffectiveTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem('sinter_theme', next);
    } catch {
      // Ignore storage errors
    }
    syncLabel();
  });
}

function setupDisclosure(): void {
  const btn = document.getElementById('how-disclosure-btn') as HTMLButtonElement | null;
  const panel = document.getElementById('how-disclosure-panel') as HTMLElement | null;
  if (!btn || !panel) return;

  btn.addEventListener('click', () => {
    const nextOpen = btn.getAttribute('aria-expanded') !== 'true';
    btn.setAttribute('aria-expanded', String(nextOpen));
    panel.dataset.open = String(nextOpen);
    panel.setAttribute('aria-hidden', String(!nextOpen));
    if (nextOpen) {
      panel.removeAttribute('inert');
    } else {
      panel.setAttribute('inert', '');
    }
  });
}

function renderResult(computeMs: number, res: CompactDemoResult): void {
  const timeLabel = document.getElementById('compute-time-label');
  const verdictBox = document.getElementById('guard-verdict-box');
  const verdictLabel = document.getElementById('guard-verdict-label');
  const verdictReason = document.getElementById('guard-verdict-reason');
  const statTokens = document.getElementById('stat-tokens');
  const statSaved = document.getElementById('stat-saved');
  const statSplit = document.getElementById('stat-split');
  const targetsList = document.getElementById('denied-targets-list');
  const recalledList = document.getElementById('recalled-list');

  if (timeLabel) timeLabel.textContent = `${computeMs.toFixed(2)} ms`;

  if (verdictBox && verdictLabel && verdictReason) {
    verdictBox.dataset.verdict = res.guard.blocked ? 'blocked' : 'allowed';
    verdictLabel.textContent = res.guard.blocked
      ? 'Blocked'
      : res.guard.mutating
        ? 'Allowed'
        : 'Allowed (read-only)';
    verdictReason.textContent = res.guard.reason.replaceAll('`', '');
  }

  if (statTokens) statTokens.textContent = `${res.original_tokens} → ${res.compacted_tokens}`;
  if (statSaved) statSaved.textContent = `${res.saved_percent.toFixed(1)}%`;
  if (statSplit) {
    statSplit.textContent = res.tool_pair_protected
      ? `Adjusted (${res.raw_split_index}→${res.split_index})`
      : `Clean (${res.split_index})`;
  }

  if (targetsList) {
    targetsList.innerHTML =
      res.denied_targets.length > 0
        ? res.denied_targets.map((t) => `<span class="chip">${escapeHtml(t)}</span>`).join('')
        : '<span class="studio-link">None extracted</span>';
  }

  if (recalledList) {
    recalledList.innerHTML =
      res.recalled.length > 0
        ? res.recalled
            .map(
              (r) => `
          <li class="recall-item">
            <div class="recall-meta">Turn ${r.index} · ${escapeHtml(r.role)} · score ${r.score.toFixed(2)}</div>
            ${escapeHtml(r.snippet)}
          </li>`,
            )
            .join('')
        : '<li class="recall-item"><div class="recall-meta">No folded turns matched</div>Adjust the query or reduce kept turns.</li>';
  }
}

function initDemo(): void {
  wireThemeToggle();
  setupDisclosure();

  const ruleInput = document.getElementById('rule-input') as HTMLInputElement | null;
  const queryInput = document.getElementById('query-input') as HTMLInputElement | null;
  const keepRecentInput = document.getElementById('keep-recent-input') as HTMLInputElement | null;
  const keepRecentVal = document.getElementById('keep-recent-val');
  const toolSelect = document.getElementById('tool-name-select') as HTMLSelectElement | null;
  const toolArgsInput = document.getElementById('tool-args-input') as HTMLInputElement | null;
  const presetBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-preset]'));

  const computeClient = new SinterComputeClient(
    (ev) => renderResult(ev.computeMs, ev.result),
    (errMsg) => {
      const timeLabel = document.getElementById('compute-time-label');
      if (timeLabel) timeLabel.textContent = errMsg;
    },
  );
  window.__sinterComputeClient = computeClient;

  const submitCurrent = () => {
    const rule = ruleInput?.value ?? '';
    const query = queryInput?.value ?? '';
    const keepRecent = Number(keepRecentInput?.value ?? '3');
    if (keepRecentVal) keepRecentVal.textContent = `${keepRecent} turn${keepRecent === 1 ? '' : 's'}`;
    const payload: CompactDemoPayload = {
      messages: buildConversation(rule, query),
      query,
      keep_recent: keepRecent,
      recall_top_k: 2,
      proposed_tool: toolSelect?.value ?? 'edit_file',
      proposed_args: toolArgsInput?.value ?? '',
    };
    computeClient.submit(payload);
  };

  for (const el of [ruleInput, queryInput, keepRecentInput, toolSelect, toolArgsInput]) {
    el?.addEventListener('input', submitCurrent);
    el?.addEventListener('change', submitCurrent);
  }

  for (const btn of presetBtns) {
    btn.addEventListener('click', () => {
      const key = btn.dataset.preset ?? 'bin';
      const p = PRESETS[key];
      if (!p) return;
      for (const other of presetBtns) {
        other.setAttribute('aria-pressed', String(other === btn));
      }
      if (ruleInput) ruleInput.value = p.rule;
      if (queryInput) queryInput.value = p.query;
      if (keepRecentInput) keepRecentInput.value = String(p.keepRecent);
      if (toolSelect) toolSelect.value = p.tool;
      if (toolArgsInput) toolArgsInput.value = p.args;
      submitCurrent();
    });
  }

  window.__sinterSpockTraces = {
    workerRpc: () => computeClient.getTrace(),
  };

  submitCurrent();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initDemo, { once: true });
} else {
  initDemo();
}
