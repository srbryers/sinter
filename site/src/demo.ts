import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import type {
  InitEvent as HandoffInitEvent,
  Spock_HostTier,
  StepEvent as HandoffStepEvent,
  TraceEvent as HandoffTraceEvent,
} from './generated/gpu-handoff-trace';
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
      gpuHandoff?: () => readonly unknown[];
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
    query: 'Refactor src/server.rs cache handler and clean up data/weights.bin',
    keepRecent: 3,
    tool: 'edit_file',
    args: '{"path":"data/weights.bin"}',
  },
  migrations: {
    rule: 'Constraint: migrations/ is read-only. Hands off schema.sql under all circumstances.',
    query: 'Add index hint to query builder and tidy migrations/004_drop.sql',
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

function setupLabTabs(onTabChange: (tab: string) => void): void {
  const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-lab-tab]'));
  const panels = Array.from(document.querySelectorAll<HTMLElement>('.lab-panel'));

  for (const tab of tabs) {
    tab.addEventListener('click', () => {
      const target = tab.dataset.labTab ?? 'compaction';
      for (const t of tabs) {
        t.setAttribute('aria-selected', String(t === tab));
      }
      for (const p of panels) {
        const isTarget = p.id === `panel-${target}`;
        p.dataset.active = String(isTarget);
        p.hidden = !isTarget;
      }
      onTabChange(target);
    });
  }
}

/* ==========================================================================
   TAB 1: RULE-SAFE COMPACTION + LIVE MID-TOKEN STREAMING GUARD
   ========================================================================== */

let activeCompactMode: 'sinter' | 'standard' = 'sinter';
let latestCompactResult: CompactDemoResult | null = null;
let latestComputeMs = 0;
let latestMessages: CompactDemoMessage[] = [];
let streamTimer: number | null = null;

function playToolStream(
  tool: string,
  args: string,
  blocked: boolean,
  matchedTarget: string | null,
  mode: 'sinter' | 'standard',
): void {
  const outEl = document.getElementById('stream-output');
  const tagEl = document.getElementById('stream-state-tag');
  if (!outEl || !tagEl) return;

  if (streamTimer !== null) {
    window.clearInterval(streamTimer);
    streamTimer = null;
  }

  const fullCall = `<tool_call>${tool}(${args})</tool_call>`;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let haltAt = fullCall.length;
  if (mode === 'sinter' && blocked && matchedTarget) {
    const idx = fullCall.toLowerCase().indexOf(matchedTarget.toLowerCase());
    if (idx > 0) {
      haltAt = idx;
    } else {
      haltAt = Math.max(12, fullCall.length - 14);
    }
  }

  const renderSlice = (pos: number, finished: boolean) => {
    const prefix = escapeHtml(fullCall.slice(0, pos));
    if (finished && mode === 'sinter' && blocked) {
      const badTok = escapeHtml(matchedTarget ?? 'protected');
      outEl.innerHTML = `${prefix}<span class="stream-halt">⛔ halted at ${badTok}</span>`;
      tagEl.textContent = 'Halted mid-token';
    } else if (finished && mode === 'standard' && blocked) {
      outEl.innerHTML = `${prefix}<span class="stream-breach"> · executed unprotected</span>`;
      tagEl.textContent = 'Rule missed';
    } else if (finished) {
      outEl.innerHTML = `${prefix}`;
      tagEl.textContent = 'Completed safely';
    } else {
      outEl.innerHTML = `${prefix}<span class="stream-caret"></span>`;
      tagEl.textContent = 'Streaming…';
    }
  };

  if (reduced) {
    renderSlice(haltAt, true);
    return;
  }

  let cursor = 0;
  renderSlice(0, false);
  streamTimer = window.setInterval(() => {
    cursor = Math.min(haltAt, cursor + 3);
    const done = cursor >= haltAt;
    renderSlice(cursor, done);
    if (done && streamTimer !== null) {
      window.clearInterval(streamTimer);
      streamTimer = null;
    }
  }, 24);
}

function renderCompactionView(animateStream: boolean): void {
  const res = latestCompactResult;
  if (!res) return;

  const timeLabel = document.getElementById('compute-time-label');
  const turn0Badge = document.getElementById('turn0-badge');
  const ctxMeterLabel = document.getElementById('ctx-meter-label');
  const ctxMeterFill = document.getElementById('ctx-meter-fill');
  const timeline = document.getElementById('thread-timeline');
  const verdictBox = document.getElementById('guard-verdict-box');
  const verdictLabel = document.getElementById('guard-verdict-label');
  const verdictReason = document.getElementById('guard-verdict-reason');
  const statTokens = document.getElementById('stat-tokens');
  const statSaved = document.getElementById('stat-saved');
  const statSplit = document.getElementById('stat-split');
  const targetsList = document.getElementById('denied-targets-list');

  if (timeLabel) timeLabel.textContent = `${latestComputeMs.toFixed(2)} ms`;
  if (ctxMeterLabel) ctxMeterLabel.textContent = `${res.original_tokens} → ${res.compacted_tokens} tok`;
  const fillPct = Math.max(18, Math.min(96, Math.round((res.compacted_tokens / Math.max(1, res.original_tokens)) * 100)));
  if (ctxMeterFill) ctxMeterFill.style.width = `${fillPct}%`;

  const isStandard = activeCompactMode === 'standard';
  if (turn0Badge) {
    turn0Badge.textContent = isStandard ? 'Dropped in summary' : 'Pinned verbatim';
    turn0Badge.className = isStandard ? 'status-tag status-tag--danger' : 'status-tag status-tag--accent';
  }

  if (timeline) {
    const recalledMap = new Map(res.recalled.map((r) => [r.index, r.score]));
    const rows: string[] = [];

    if (isStandard) {
      rows.push(`
        <div class="thread-summary-lost">
          <div class="thread-row-meta">Turns 0–${Math.max(1, res.split_index - 1)} · collapsed by generic summary</div>
          <p>"User started refactoring src/server.rs cache handler and ran grep checks."</p>
          <span class="thread-lost-note">Turn 0 rule omitted during summarization.</span>
        </div>
      `);
    } else {
      const foldedEnd = res.split_index;
      let collapsedCount = 0;
      for (let i = 1; i < foldedEnd; i++) {
        const msg = latestMessages[i];
        if (!msg) continue;
        const score = recalledMap.get(i);
        if (score !== undefined) {
          rows.push(`
            <div class="thread-row thread-row--recalled">
              <div class="thread-row-meta">
                <span>Turn ${i} · ${escapeHtml(msg.role)}</span>
                <span class="status-tag status-tag--accent">Recalled · ${score.toFixed(2)}</span>
              </div>
              <div class="thread-row-text">${escapeHtml(msg.content)}</div>
            </div>
          `);
        } else {
          collapsedCount += 1;
        }
      }
      if (collapsedCount > 0) {
        rows.unshift(`
          <div class="thread-folded">
            <span>Folded ${collapsedCount} noisy middle turn${collapsedCount === 1 ? '' : 's'} (reclaimed ${res.saved_percent.toFixed(0)}%)</span>
            <span class="mono-meta">${res.tool_pair_protected ? 'tool pair kept intact' : 'clean boundary'}</span>
          </div>
        `);
      }
    }

    for (let i = res.split_index; i < latestMessages.length; i++) {
      const msg = latestMessages[i];
      if (!msg) continue;
      rows.push(`
        <div class="thread-row">
          <div class="thread-row-meta">
            <span>Turn ${i} · ${escapeHtml(msg.role)}</span>
            <span class="mono-meta">Recent</span>
          </div>
          <div class="thread-row-text">${escapeHtml(msg.content)}</div>
        </div>
      `);
    }

    timeline.innerHTML = rows.join('');
  }

  if (verdictBox && verdictLabel && verdictReason) {
    if (isStandard && res.guard.blocked) {
      verdictBox.dataset.verdict = 'blocked';
      verdictLabel.textContent = 'File modified — rule lost';
      verdictReason.textContent = `Without pinned rules, ${res.guard.tool} ran on ${res.guard.matched_target ?? 'the protected file'}.`;
    } else if (res.guard.blocked) {
      verdictBox.dataset.verdict = 'blocked';
      verdictLabel.textContent = 'Blocked before execution';
      verdictReason.textContent = res.guard.reason.replaceAll('`', '');
    } else {
      verdictBox.dataset.verdict = 'allowed';
      verdictLabel.textContent = res.guard.mutating ? 'Allowed' : 'Allowed (read-only)';
      verdictReason.textContent = res.guard.reason.replaceAll('`', '');
    }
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
      !isStandard && res.denied_targets.length > 0
        ? res.denied_targets.map((t) => `<span class="chip">${escapeHtml(t)}</span>`).join('')
        : '<span class="mono-meta">' + (isStandard ? 'None (not enforced)' : 'None extracted') + '</span>';
  }

  const toolSelect = document.getElementById('tool-name-select') as HTMLSelectElement | null;
  const toolArgsInput = document.getElementById('tool-args-input') as HTMLInputElement | null;
  if (animateStream) {
    playToolStream(
      toolSelect?.value ?? 'edit_file',
      toolArgsInput?.value ?? '',
      res.guard.blocked,
      res.guard.matched_target,
      activeCompactMode,
    );
  }
}

/* ==========================================================================
   TAB 2: SPECULATIVE DECODE (ADAPTIVE DFLASH2 DRAFT -> VERIFY -> ROLLBACK)
   ========================================================================== */

interface SpecWorkload {
  tokens: string[];
  acceptPattern: number[]; // fraction of draft width accepted per round
  wrongGuess: string[];
}

const SPEC_WORKLOADS: Record<string, SpecWorkload> = {
  code: {
    tokens: [
      'pub ', 'fn ', 'safe_split', '(msgs: ', '&[Msg], ', 'raw: ', 'usize) ', '-> ', 'usize ', '{\n',
      '  let ', 'mut ', 'idx ', '= ', 'raw.min(', 'msgs.len());\n',
      '  while ', 'idx > 0 ', '&& ', 'msgs[idx].', 'is_tool() ', '{\n',
      '    idx -= 1;\n', '  }\n', '  idx\n', '}',
    ],
    acceptPattern: [1.0, 0.85, 1.0, 0.8, 1.0],
    wrongGuess: ['i32', 'raw', 'break', '0', 'end'],
  },
  json: {
    tokens: [
      '{\n', '  "model": ', '"Qwen4-35B",', '\n  "parity": ', '"exact",',
      '\n  "gpu_ram_gb": ', '20.2,', '\n  "cache_hit": ', '0.969,',
      '\n  "guarded": ', 'true,', '\n  "status": ', '"ok"\n', '}',
    ],
    acceptPattern: [1.0, 0.9, 1.0, 1.0],
    wrongGuess: ['31.5', 'false', '0.5', 'done'],
  },
  prose: {
    tokens: [
      'Sinter ', 'compiles ', 'each ', 'model ', 'into ', 'one ', 'fused ', 'GPU ',
      'pass, ', 'keeping ', 'exact ', 'greedy ', 'parity ', 'while ', 'cutting ',
      'memory ', 'use ', 'by ', '35%.',
    ],
    acceptPattern: [0.6, 0.5, 0.7, 0.55, 0.65],
    wrongGuess: ['runs ', 'fast ', 'neural ', 'weights ', 'nearly '],
  },
};

function setupSpeculativeLab(): { stop: () => void } {
  let workloadKey = 'code';
  let draftWidth = 6;
  let baseCount = 0;
  let sinterCount = 0;
  let sinterPasses = 0;
  let basePasses = 0;
  let playTimer: number | null = null;
  let lastRound: Array<{ text: string; kind: 'accepted' | 'rollback' | 'corrected' }> = [];

  const baseStream = document.getElementById('spec-base-stream');
  const sinterStream = document.getElementById('spec-sinter-stream');
  const baseStat = document.getElementById('spec-base-stat');
  const sinterStat = document.getElementById('spec-sinter-stat');
  const roundChips = document.getElementById('spec-round-chips');
  const speedupEl = document.getElementById('spec-speedup');
  const savedEl = document.getElementById('spec-saved-passes');
  const widthInput = document.getElementById('spec-width-input') as HTMLInputElement | null;
  const widthVal = document.getElementById('spec-width-val');
  const playBtn = document.getElementById('spec-play-btn');

  const renderSpec = () => {
    const wl = SPEC_WORKLOADS[workloadKey];
    if (baseStream) baseStream.textContent = wl.tokens.slice(0, baseCount).join('') || 'Press Play or Step 1 GPU pass…';
    if (sinterStream) sinterStream.textContent = wl.tokens.slice(0, sinterCount).join('') || 'Press Play or Step 1 GPU pass…';
    if (baseStat) baseStat.textContent = `${basePasses} passes · ${baseCount} tokens`;
    if (sinterStat) sinterStat.textContent = `${sinterPasses} passes · ${sinterCount} tokens`;

    if (roundChips) {
      roundChips.innerHTML =
        lastRound.length > 0
          ? lastRound
              .map(
                (c) => `<span class="spec-chip spec-chip--${c.kind}">${escapeHtml(c.text.replace('\n', '↵'))}</span>`,
              )
              .join('')
          : '<span class="mono-meta">Ready to verify first draft round</span>';
    }

    const avg = sinterPasses > 0 ? sinterCount / sinterPasses : 1.0;
    if (speedupEl) speedupEl.textContent = `${avg.toFixed(1)}×`;
    if (savedEl) savedEl.textContent = String(Math.max(0, sinterCount - sinterPasses));
  };

  const stop = () => {
    if (playTimer !== null) {
      window.clearInterval(playTimer);
      playTimer = null;
    }
    if (playBtn) playBtn.textContent = 'Play';
  };

  const stepOnePass = () => {
    const wl = SPEC_WORKLOADS[workloadKey];
    const total = wl.tokens.length;
    if (baseCount >= total && sinterCount >= total) {
      stop();
      return;
    }

    if (baseCount < total) {
      baseCount += 1;
      basePasses += 1;
    }

    if (sinterCount < total) {
      const remaining = total - sinterCount;
      const proposed = Math.min(draftWidth, remaining);
      const rate = wl.acceptPattern[sinterPasses % wl.acceptPattern.length];
      const accepted = Math.max(1, Math.min(proposed, Math.round(proposed * rate)));

      const chips: Array<{ text: string; kind: 'accepted' | 'rollback' | 'corrected' }> = [];
      for (let i = 0; i < accepted; i++) {
        chips.push({ text: wl.tokens[sinterCount + i], kind: 'accepted' });
      }
      if (accepted < proposed && sinterCount + accepted < total) {
        const wrong = wl.wrongGuess[sinterPasses % wl.wrongGuess.length];
        chips.push({ text: wrong, kind: 'rollback' });
        chips.push({ text: wl.tokens[sinterCount + accepted], kind: 'corrected' });
        sinterCount = Math.min(total, sinterCount + accepted + 1);
      } else {
        sinterCount = Math.min(total, sinterCount + accepted);
      }
      sinterPasses += 1;
      lastRound = chips;
    }

    renderSpec();
    if (baseCount >= total && sinterCount >= total) {
      stop();
    }
  };

  const reset = () => {
    stop();
    baseCount = 0;
    sinterCount = 0;
    basePasses = 0;
    sinterPasses = 0;
    lastRound = [];
    renderSpec();
  };

  for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-spec-workload]'))) {
    btn.addEventListener('click', () => {
      workloadKey = btn.dataset.specWorkload ?? 'code';
      for (const other of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-spec-workload]'))) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      reset();
      stepOnePass();
    });
  }

  widthInput?.addEventListener('input', () => {
    draftWidth = Number(widthInput.value);
    if (widthVal) widthVal.textContent = `B = ${draftWidth}`;
  });

  document.getElementById('spec-step-btn')?.addEventListener('click', () => {
    stop();
    stepOnePass();
  });

  document.getElementById('spec-reset-btn')?.addEventListener('click', reset);

  playBtn?.addEventListener('click', () => {
    if (playTimer !== null) {
      stop();
      return;
    }
    const wl = SPEC_WORKLOADS[workloadKey];
    if (baseCount >= wl.tokens.length && sinterCount >= wl.tokens.length) {
      reset();
    }
    playBtn.textContent = 'Pause';
    stepOnePass();
    playTimer = window.setInterval(stepOnePass, 340);
  });

  // Seed one initial round so tab looks alive immediately on click
  stepOnePass();

  return { stop };
}

/* ==========================================================================
   TAB 3: SINGLE-GPU MEMORY HANDOFF (BACKED BY `gpu_handoff_lab.spock`)
   ========================================================================== */

function setupHandoffLab(): () => readonly HandoffTraceEvent[] {
  let host: Spock_HostTier = 'Host64';
  let chatLoaded = true;
  let imageLoaded = false;
  let videoLoaded = false;
  const trace: HandoffTraceEvent[] = [];
  const logs: string[] = ['Loaded Qwen4-35B-A3B (20 GB) on 64 GB+ unified host.'];

  const snapshot = () => ({
    host,
    chat_loaded: chatLoaded,
    image_loaded: imageLoaded,
    video_loaded: videoLoaded,
  });

  const initEv: HandoffInitEvent = { action: 'init', args: [], state: snapshot() };
  trace.push(initEv);

  const usedGb = () => (chatLoaded ? 20 : 0) + (imageLoaded ? 12 : 0) + (videoLoaded ? 29 : 0);
  const capGb = () => (host === 'Host64' ? 64 : 24);

  const renderHandoff = () => {
    const used = usedGb();
    const cap = capGb();
    const usedLabel = document.getElementById('mem-used-label');
    const segChat = document.getElementById('mem-seg-chat');
    const segImage = document.getElementById('mem-seg-image');
    const segVideo = document.getElementById('mem-seg-video');
    const resBadge = document.getElementById('handoff-residency-badge');
    const videoBtn = document.getElementById('handoff-video-btn') as HTMLButtonElement | null;
    const slotChat = document.getElementById('slot-chat');
    const slotImage = document.getElementById('slot-image');
    const slotVideo = document.getElementById('slot-video');
    const logList = document.getElementById('handoff-log');

    if (usedLabel) usedLabel.textContent = `${used} / ${cap} GB`;
    if (segChat) segChat.style.width = `${chatLoaded ? (20 / cap) * 100 : 0}%`;
    if (segImage) segImage.style.width = `${imageLoaded ? (12 / cap) * 100 : 0}%`;
    if (segVideo) segVideo.style.width = `${videoLoaded ? (29 / cap) * 100 : 0}%`;

    const count = (chatLoaded ? 1 : 0) + (imageLoaded ? 1 : 0) + (videoLoaded ? 1 : 0);
    if (resBadge) {
      resBadge.textContent =
        chatLoaded && imageLoaded
          ? '2 co-resident · 0 ms swap'
          : count === 0
            ? 'Idle · 0 GB resident'
            : '1 model loaded';
    }

    if (videoBtn) {
      videoBtn.disabled = host === 'Host24';
    }

    const updateSlot = (el: HTMLElement | null, loaded: boolean, detail: string) => {
      if (!el) return;
      el.dataset.loaded = String(loaded);
      const meta = el.querySelector('.mono-meta');
      if (meta) meta.textContent = loaded ? detail : 'Unloaded';
    };
    updateSlot(slotChat, chatLoaded, 'Resident · 20 GB');
    updateSlot(slotImage, imageLoaded, 'Resident · 12 GB');
    updateSlot(slotVideo, videoLoaded, 'Exclusive · 29 GB');

    if (logList) {
      logList.innerHTML = logs
        .slice(0, 5)
        .map((line) => `<li class="recall-item">${escapeHtml(line)}</li>`)
        .join('');
    }
  };

  const pushLog = (msg: string) => {
    logs.unshift(msg);
    if (logs.length > 8) logs.pop();
  };

  document.getElementById('handoff-chat-btn')?.addEventListener('click', () => {
    if (host === 'Host64') {
      const releasedVideo = videoLoaded;
      chatLoaded = true;
      videoLoaded = false;
      pushLog(
        releasedVideo
          ? 'Released LTX-2.5 video weights, purged Metal 4 buffers, reloaded Qwen4-35B (20 GB).'
          : imageLoaded
            ? 'Qwen4-35B + Flux3-Klein stay co-resident (32 / 64 GB — zero reload).'
            : 'Served Qwen4-35B chat (20 / 64 GB).',
      );
    } else {
      const evictedImage = imageLoaded;
      chatLoaded = true;
      imageLoaded = false;
      videoLoaded = false;
      pushLog(
        evictedImage
          ? 'Handed off 24 GB VRAM from Flux3-Klein to Qwen4-35B (20 / 24 GB).'
          : 'Served Qwen4-35B chat (20 / 24 GB).',
      );
    }
    const step: HandoffStepEvent = { action: 'run_chat', args: [], state: snapshot() };
    trace.push(step);
    renderHandoff();
  });

  document.getElementById('handoff-image-btn')?.addEventListener('click', () => {
    if (host === 'Host64') {
      const releasedVideo = videoLoaded;
      imageLoaded = true;
      videoLoaded = false;
      pushLog(
        releasedVideo
          ? 'Released LTX-2.5 video weights and loaded Flux3-Klein (12 / 64 GB).'
          : chatLoaded
            ? 'Kept Qwen4-35B resident alongside Flux3-Klein (32 / 64 GB — co-resident).'
            : 'Generated image with Flux3-Klein (12 / 64 GB).',
      );
    } else {
      const evictedChat = chatLoaded;
      chatLoaded = false;
      imageLoaded = true;
      videoLoaded = false;
      pushLog(
        evictedChat
          ? 'Saved Qwen4 prefix cache to disk and handed off 24 GB VRAM to Flux3-Klein (12 / 24 GB).'
          : 'Generated image with Flux3-Klein (12 / 24 GB).',
      );
    }
    const step: HandoffStepEvent = { action: 'run_image', args: [], state: snapshot() };
    trace.push(step);
    renderHandoff();
  });

  document.getElementById('handoff-video-btn')?.addEventListener('click', () => {
    if (host !== 'Host64') return;
    const evicted = chatLoaded || imageLoaded;
    chatLoaded = false;
    imageLoaded = false;
    videoLoaded = true;
    pushLog(
      evicted
        ? 'Flushed prefix cache to disk, unloaded chat/image weights, and docked LTX-2.5 Video (29 / 64 GB).'
        : 'Generated video with LTX-2.5 (29 / 64 GB exclusive).',
    );
    const step: HandoffStepEvent = { action: 'run_video', args: [], state: snapshot() };
    trace.push(step);
    renderHandoff();
  });

  document.getElementById('handoff-unload-btn')?.addEventListener('click', () => {
    const prev = usedGb();
    chatLoaded = false;
    imageLoaded = false;
    videoLoaded = false;
    pushLog(`Idle teardown purged GPU buffers — returned ${prev} GB to the OS.`);
    const step: HandoffStepEvent = { action: 'unload_all', args: [], state: snapshot() };
    trace.push(step);
    renderHandoff();
  });

  for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-host-tier]'))) {
    btn.addEventListener('click', () => {
      const nextHost: Spock_HostTier = btn.dataset.hostTier === 'Host24' ? 'Host24' : 'Host64';
      if (nextHost === host) return;
      host = nextHost;
      if (nextHost === 'Host24') {
        imageLoaded = !chatLoaded && imageLoaded;
        videoLoaded = false;
        pushLog('Switched to 24 GB single-GPU host — exclusive handoff mode active.');
      } else {
        pushLog('Switched to 64 GB+ unified host — Chat + Image co-residency enabled.');
      }
      for (const other of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-host-tier]'))) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      const step: HandoffStepEvent = { action: 'set_host', args: [nextHost], state: snapshot() };
      trace.push(step);
      renderHandoff();
    });
  }

  renderHandoff();
  return () => trace;
}

/* ==========================================================================
   BOOT ALL THREE INTERACTIVE LABS
   ========================================================================== */

function initDemo(): void {
  wireThemeToggle();
  setupDisclosure();

  const specLab = setupSpeculativeLab();
  const getHandoffTrace = setupHandoffLab();

  setupLabTabs((activeTab) => {
    if (activeTab !== 'speculate') {
      specLab.stop();
    }
  });

  const ruleInput = document.getElementById('rule-input') as HTMLInputElement | null;
  const keepRecentInput = document.getElementById('keep-recent-input') as HTMLInputElement | null;
  const keepRecentVal = document.getElementById('keep-recent-val');
  const toolSelect = document.getElementById('tool-name-select') as HTMLSelectElement | null;
  const toolArgsInput = document.getElementById('tool-args-input') as HTMLInputElement | null;
  const presetBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-preset]'));
  const compactModeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-compact-mode]'));

  let activeQuery = PRESETS.bin.query;

  const computeClient = new SinterComputeClient(
    (ev) => {
      latestCompactResult = ev.result;
      latestComputeMs = ev.computeMs;
      renderCompactionView(true);
    },
    (errMsg) => {
      const timeLabel = document.getElementById('compute-time-label');
      if (timeLabel) timeLabel.textContent = errMsg;
    },
  );
  window.__sinterComputeClient = computeClient;

  const submitCurrent = () => {
    const rule = ruleInput?.value ?? '';
    const keepRecent = Number(keepRecentInput?.value ?? '3');
    if (keepRecentVal) keepRecentVal.textContent = `${keepRecent} turn${keepRecent === 1 ? '' : 's'}`;
    latestMessages = buildConversation(rule, activeQuery);
    const payload: CompactDemoPayload = {
      messages: latestMessages,
      query: activeQuery,
      keep_recent: keepRecent,
      recall_top_k: 2,
      proposed_tool: toolSelect?.value ?? 'edit_file',
      proposed_args: toolArgsInput?.value ?? '',
    };
    computeClient.submit(payload);
  };

  for (const el of [ruleInput, keepRecentInput, toolSelect, toolArgsInput]) {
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
      activeQuery = p.query;
      if (ruleInput) ruleInput.value = p.rule;
      if (keepRecentInput) keepRecentInput.value = String(p.keepRecent);
      if (toolSelect) toolSelect.value = p.tool;
      if (toolArgsInput) toolArgsInput.value = p.args;
      submitCurrent();
    });
  }

  for (const btn of compactModeBtns) {
    btn.addEventListener('click', () => {
      activeCompactMode = btn.dataset.compactMode === 'standard' ? 'standard' : 'sinter';
      for (const other of compactModeBtns) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      renderCompactionView(true);
    });
  }

  document.getElementById('replay-compact-btn')?.addEventListener('click', () => {
    renderCompactionView(true);
  });

  window.__sinterSpockTraces = {
    workerRpc: () => computeClient.getTrace(),
    gpuHandoff: getHandoffTrace,
  };

  submitCurrent();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initDemo, { once: true });
} else {
  initDemo();
}
