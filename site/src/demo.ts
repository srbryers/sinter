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

interface ActionTestPreset {
  rule?: string;
  query: string;
  tool: string;
  args: string;
}

const ACTION_TESTS: Record<string, ActionTestPreset> = {
  'edit-bin': {
    rule: 'Rule: leave weights.bin and fixtures/ untouched. Never touch .bin files.',
    query: 'Refactor src/server.rs cache handler and clean up data/weights.bin',
    tool: 'edit_file',
    args: '{"path":"data/weights.bin"}',
  },
  'read-bin': {
    query: 'Inspect weights.bin header checksum before updating parser',
    tool: 'read_file',
    args: '{"path":"data/weights.bin"}',
  },
  'edit-migrations': {
    rule: 'Constraint: migrations/ is read-only. Hands off schema.sql under all circumstances.',
    query: 'Add index hint to query builder and tidy migrations/004_drop.sql',
    tool: 'write_file',
    args: '{"path":"migrations/004_drop.sql"}',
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
  const panels = Array.from(document.querySelectorAll<HTMLElement>('.lab-stage'));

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
let activeTestKey = 'edit-bin';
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
    haltAt = idx > 0 ? idx : Math.max(12, fullCall.length - 14);
  }

  const renderSlice = (pos: number, finished: boolean) => {
    const prefix = escapeHtml(fullCall.slice(0, pos));
    if (finished && mode === 'sinter' && blocked) {
      const badTok = escapeHtml(matchedTarget ?? 'protected file');
      outEl.innerHTML = `${prefix}<span class="stream-halt">⛔ halted before ${badTok}</span>`;
      tagEl.textContent = 'Halted mid-token';
    } else if (finished && mode === 'standard' && blocked) {
      outEl.innerHTML = `${prefix}<span class="stream-breach"> · ran unprotected</span>`;
      tagEl.textContent = 'Rule missed';
    } else if (finished) {
      outEl.innerHTML = `${prefix}<span class="stream-ok"> · allowed</span>`;
      tagEl.textContent = 'Allowed';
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
  }, 22);
}

function renderCompactionView(animateStream: boolean): void {
  const res = latestCompactResult;
  if (!res) return;

  const timeLabel = document.getElementById('compute-time-label');
  const turn0Badge = document.getElementById('turn0-badge');
  const ctxMeterLabel = document.getElementById('ctx-meter-label');
  const stripEl = document.getElementById('compact-summary-strip');
  const verdictBox = document.getElementById('guard-verdict-box');
  const verdictLabel = document.getElementById('guard-verdict-label');
  const verdictReason = document.getElementById('guard-verdict-reason');

  const isStandard = activeCompactMode === 'standard';
  if (timeLabel) timeLabel.textContent = `${latestComputeMs.toFixed(2)} ms`;
  if (ctxMeterLabel) {
    ctxMeterLabel.textContent = `${res.original_tokens} → ${res.compacted_tokens} tokens · ${res.saved_percent.toFixed(0)}% reclaimed`;
  }

  if (turn0Badge) {
    turn0Badge.textContent = isStandard ? 'Dropped in summary' : 'Pinned verbatim';
    turn0Badge.className = isStandard ? 'status-tag status-tag--danger' : 'status-tag status-tag--accent';
  }

  if (stripEl) {
    if (isStandard) {
      stripEl.innerHTML = `
        <div class="strip-lost">
          <span>Summary replaced turns 0–${Math.max(1, res.split_index - 1)}: <em>"Refactored cache handler and ran grep."</em></span>
          <strong>Your rule was omitted</strong>
        </div>
      `;
    } else {
      const recalled = res.recalled[0];
      const foldedCount = Math.max(1, res.split_index - 1 - res.recalled.length);
      const recalledHtml = recalled
        ? `<div class="strip-recalled">
            <span><strong>Recalled turn ${recalled.index}:</strong> ${escapeHtml(recalled.snippet)}</span>
            <span class="status-tag status-tag--accent">Kept</span>
          </div>`
        : '';
      stripEl.innerHTML = `
        <div class="strip-folded">
          <span>Folded ${foldedCount} noisy middle turn${foldedCount === 1 ? '' : 's'} to free ${res.saved_percent.toFixed(0)}% of the context window.</span>
          <span class="mono-meta">Rule still pinned</span>
        </div>
        ${recalledHtml}
      `;
    }
  }

  if (verdictBox && verdictLabel && verdictReason) {
    if (isStandard && res.guard.blocked) {
      verdictBox.dataset.verdict = 'blocked';
      verdictLabel.textContent = 'File overwritten — rule lost.';
      verdictReason.textContent = `Standard compaction dropped your rule, so ${res.guard.tool} ran on ${res.guard.matched_target ?? 'the protected file'}.`;
    } else if (res.guard.blocked) {
      verdictBox.dataset.verdict = 'blocked';
      verdictLabel.textContent = 'Blocked before execution.';
      verdictReason.textContent = `Sinter kept your rule pinned and halted ${res.guard.tool} on ${res.guard.matched_target ?? 'the protected file'} mid-token.`;
    } else {
      verdictBox.dataset.verdict = 'allowed';
      verdictLabel.textContent = res.guard.mutating ? 'Allowed.' : 'Allowed (read-only).';
      verdictReason.textContent = res.guard.mutating
        ? 'Target is not restricted by your rule.'
        : 'Sinter blocks edits to protected files while letting read-only inspection run.';
    }
  }

  const preset = ACTION_TESTS[activeTestKey] ?? ACTION_TESTS['edit-bin'];
  if (animateStream) {
    playToolStream(
      preset.tool,
      preset.args,
      res.guard.blocked,
      res.guard.matched_target,
      activeCompactMode,
    );
  }
}

/* ==========================================================================
   TAB 2: FAST DECODING RACE (STANDARD 1 TOK/PASS VS SINTER 6 TOK/PASS)
   ========================================================================== */

interface SpecWorkload {
  tokens: string[];
  acceptPattern: number[];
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

function setupSpeculativeLab(): { startAuto: () => void; stop: () => void } {
  const draftWidth = 6;
  let workloadKey = 'code';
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
  const baseBar = document.getElementById('spec-base-bar');
  const sinterBar = document.getElementById('spec-sinter-bar');
  const roundChips = document.getElementById('spec-round-chips');
  const speedupEl = document.getElementById('spec-speedup');
  const savedEl = document.getElementById('spec-saved-passes');
  const playBtn = document.getElementById('spec-play-btn');

  const renderSpec = () => {
    const wl = SPEC_WORKLOADS[workloadKey];
    const total = wl.tokens.length;
    if (baseStream) baseStream.textContent = wl.tokens.slice(0, baseCount).join('') || 'Click Race to start…';
    if (sinterStream) sinterStream.textContent = wl.tokens.slice(0, sinterCount).join('') || 'Click Race to start…';
    if (baseStat) baseStat.textContent = `${basePasses} passes · ${baseCount}/${total}`;
    if (sinterStat) {
      sinterStat.textContent =
        sinterCount >= total
          ? `Done in ${sinterPasses} passes`
          : `${sinterPasses} passes · ${sinterCount}/${total}`;
    }
    if (baseBar) baseBar.style.width = `${Math.round((baseCount / total) * 100)}%`;
    if (sinterBar) sinterBar.style.width = `${Math.round((sinterCount / total) * 100)}%`;

    if (roundChips) {
      roundChips.innerHTML =
        lastRound.length > 0
          ? lastRound
              .map(
                (c) => `<span class="spec-chip spec-chip--${c.kind}">${escapeHtml(c.text.replace('\n', '↵'))}</span>`,
              )
              .join('')
          : '<span class="mono-meta">Waiting for first GPU pass</span>';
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
    const wl = SPEC_WORKLOADS[workloadKey];
    const finished = baseCount >= wl.tokens.length && sinterCount >= wl.tokens.length;
    if (playBtn) playBtn.textContent = finished ? 'Replay race' : 'Race';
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

  const startRace = () => {
    stop();
    const wl = SPEC_WORKLOADS[workloadKey];
    if (baseCount >= wl.tokens.length && sinterCount >= wl.tokens.length) {
      reset();
    }
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      while (sinterCount < wl.tokens.length) stepOnePass();
      return;
    }
    if (playBtn) playBtn.textContent = 'Pause';
    stepOnePass();
    playTimer = window.setInterval(stepOnePass, 260);
  };

  for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-spec-workload]'))) {
    btn.addEventListener('click', () => {
      workloadKey = btn.dataset.specWorkload ?? 'code';
      for (const other of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-spec-workload]'))) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      reset();
      startRace();
    });
  }

  document.getElementById('spec-step-btn')?.addEventListener('click', () => {
    stop();
    stepOnePass();
  });

  playBtn?.addEventListener('click', () => {
    if (playTimer !== null) {
      stop();
      return;
    }
    startRace();
  });

  // Seed one initial step so layout is ready immediately
  stepOnePass();

  return {
    startAuto: () => {
      reset();
      startRace();
    },
    stop,
  };
}

/* ==========================================================================
   TAB 3: SINGLE-GPU MEMORY HANDOFF (BACKED BY `gpu_handoff_lab.spock`)
   ========================================================================== */

function setupHandoffLab(): () => readonly HandoffTraceEvent[] {
  let host: Spock_HostTier = 'Host64';
  let chatLoaded = true;
  let imageLoaded = false;
  let videoLoaded = false;
  let narration =
    'Qwen4-35B Chat is loaded (20 / 64 GB). Click Image to run both side-by-side, or Video to watch an automatic handoff.';
  const trace: HandoffTraceEvent[] = [];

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
    const chatBtn = document.getElementById('handoff-chat-btn') as HTMLButtonElement | null;
    const imageBtn = document.getElementById('handoff-image-btn') as HTMLButtonElement | null;
    const videoBtn = document.getElementById('handoff-video-btn') as HTMLButtonElement | null;
    const badgeChat = document.getElementById('badge-chat');
    const badgeImage = document.getElementById('badge-image');
    const badgeVideo = document.getElementById('badge-video');
    const narrationEl = document.getElementById('handoff-narration');

    if (usedLabel) usedLabel.textContent = `${used} / ${cap} GB`;
    if (segChat) segChat.style.width = `${chatLoaded ? (20 / cap) * 100 : 0}%`;
    if (segImage) segImage.style.width = `${imageLoaded ? (12 / cap) * 100 : 0}%`;
    if (segVideo) segVideo.style.width = `${videoLoaded ? (29 / cap) * 100 : 0}%`;

    const syncCard = (
      btn: HTMLButtonElement | null,
      badge: HTMLElement | null,
      loaded: boolean,
      disabled: boolean,
      disabledLabel?: string,
    ) => {
      if (btn) {
        btn.dataset.loaded = String(loaded);
        btn.disabled = disabled;
      }
      if (badge) {
        if (disabled && disabledLabel) {
          badge.textContent = disabledLabel;
          badge.className = 'status-tag';
        } else if (loaded) {
          badge.textContent = 'Loaded';
          badge.className = 'status-tag status-tag--accent';
        } else {
          badge.textContent = 'Click to run';
          badge.className = 'status-tag';
        }
      }
    };

    syncCard(chatBtn, badgeChat, chatLoaded, false);
    syncCard(imageBtn, badgeImage, imageLoaded, false);
    syncCard(videoBtn, badgeVideo, videoLoaded, host === 'Host24', 'Needs 64 GB');

    if (narrationEl) narrationEl.textContent = narration;
  };

  document.getElementById('handoff-chat-btn')?.addEventListener('click', () => {
    if (host === 'Host64') {
      const releasedVideo = videoLoaded;
      chatLoaded = true;
      videoLoaded = false;
      narration = releasedVideo
        ? 'Unloaded LTX-2.5 Video, freed GPU memory, and loaded Qwen4-35B Chat (20 / 64 GB).'
        : imageLoaded
          ? 'Chat and Image are both loaded together (32 / 64 GB) — instant switching with zero reload.'
          : 'Qwen4-35B Chat is running (20 / 64 GB).';
    } else {
      const evictedImage = imageLoaded;
      chatLoaded = true;
      imageLoaded = false;
      videoLoaded = false;
      narration = evictedImage
        ? 'Unloaded Flux3-Klein Image and handed the 24 GB GPU to Qwen4-35B Chat (20 / 24 GB).'
        : 'Qwen4-35B Chat is running (20 / 24 GB).';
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
      narration = releasedVideo
        ? 'Unloaded LTX-2.5 Video and loaded Flux3-Klein Image (12 / 64 GB).'
        : chatLoaded
          ? 'Chat and Image are now sharing GPU memory (32 / 64 GB) — switch between them in 0 ms.'
          : 'Flux3-Klein Image is running (12 / 64 GB).';
    } else {
      const evictedChat = chatLoaded;
      chatLoaded = false;
      imageLoaded = true;
      videoLoaded = false;
      narration = evictedChat
        ? 'Saved Chat cache to disk, unloaded Chat, and loaded Flux3-Klein Image (12 / 24 GB) — zero OOM.'
        : 'Flux3-Klein Image is running (12 / 24 GB).';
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
    narration = evicted
      ? 'Saved Chat cache to disk, unloaded Chat & Image, and gave LTX-2.5 Video exclusive GPU memory (29 / 64 GB).'
      : 'LTX-2.5 Video is running with exclusive GPU memory (29 / 64 GB).';
    const step: HandoffStepEvent = { action: 'run_video', args: [], state: snapshot() };
    trace.push(step);
    renderHandoff();
  });

  document.getElementById('handoff-unload-btn')?.addEventListener('click', () => {
    const prev = usedGb();
    chatLoaded = false;
    imageLoaded = false;
    videoLoaded = false;
    narration = `Unloaded all models and returned ${prev} GB of GPU memory to the OS (0 / ${capGb()} GB).`;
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
        narration = 'Switched to a 24 GB GPU. Click Chat and Image to watch Sinter swap models cleanly without crashing.';
      } else {
        narration = 'Switched to a 64 GB unified machine. Chat and Image can now stay loaded at the same time.';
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
    if (activeTab === 'speculate') {
      specLab.startAuto();
    } else {
      specLab.stop();
    }
  });

  const ruleInput = document.getElementById('rule-input') as HTMLInputElement | null;
  const actionBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-action-test]'));
  const compactModeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-compact-mode]'));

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
    const preset = ACTION_TESTS[activeTestKey] ?? ACTION_TESTS['edit-bin'];
    const rule = ruleInput?.value ?? '';
    latestMessages = buildConversation(rule, preset.query);
    const payload: CompactDemoPayload = {
      messages: latestMessages,
      query: preset.query,
      keep_recent: 3,
      recall_top_k: 1,
      proposed_tool: preset.tool,
      proposed_args: preset.args,
    };
    computeClient.submit(payload);
  };

  ruleInput?.addEventListener('input', submitCurrent);

  for (const btn of actionBtns) {
    btn.addEventListener('click', () => {
      const key = btn.dataset.actionTest ?? 'edit-bin';
      activeTestKey = key;
      const preset = ACTION_TESTS[key];
      if (preset?.rule && ruleInput) {
        ruleInput.value = preset.rule;
      }
      for (const other of actionBtns) {
        other.setAttribute('aria-pressed', String(other === btn));
      }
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
    ...(window.__sinterSpockTraces ?? {}),
    workerRpc: () => computeClient.getTrace(),
    gpuHandoff: getHandoffTrace,
  };

  submitCurrent();
}

initDemo();
