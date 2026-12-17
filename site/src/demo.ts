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

const DEFAULT_RULE = 'Rule: leave weights.bin and fixtures/ untouched. Never touch .bin files.';

const CODE_TOKENS = [
  'pub ', 'fn ', 'safe_split', '(msgs: ', '&[Msg], ', 'raw: ', 'usize) ', '-> ', 'usize ', '{\n',
  '  let ', 'mut ', 'idx ', '= ', 'raw.min(', 'msgs.len());\n',
  '  while ', 'idx > 0 ', '&& ', 'msgs[idx].', 'is_tool() ', '{\n',
  '    idx -= 1;\n', '  }\n', '  idx\n', '}',
];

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

function buildLongHistory(rules: string[], queryText: string): CompactDemoMessage[] {
  return [
    { role: 'user', content: rules.join(' ') },
    { role: 'assistant', content: 'Acknowledged. Inspecting src/server.rs and cache breakpoints first.' },
    { role: 'user', content: 'Also log cache_control hit rates when prefix chunks align on 4K boundaries.' },
    { role: 'assistant', content: 'Running grep across src/compact.rs for cache breakpoint helpers.' },
    { role: 'tool', content: 'grep src/compact.rs: found align_cache_breakpoints and extract_constraint_bundle.' },
    { role: 'assistant', content: 'Checking Metal 4 blit copy path in src/qwen4.rs for prefix rewind.' },
    { role: 'tool', content: 'read_file src/qwen4.rs: copy_slot_gpu uses MTLBlitCommandEncoder.' },
    { role: 'user', content: queryText },
  ];
}

function initDemo(): void {
  wireThemeToggle();
  setupDisclosure();

  const messagesEl = document.getElementById('chat-messages');
  const formEl = document.getElementById('chat-form') as HTMLFormElement | null;
  const inputEl = document.getElementById('chat-input') as HTMLInputElement | null;
  const activeModelEl = document.getElementById('chat-active-model');
  const usedLabelEl = document.getElementById('mem-used-label');
  const segChatEl = document.getElementById('mem-seg-chat');
  const segImageEl = document.getElementById('mem-seg-image');
  const segVideoEl = document.getElementById('mem-seg-video');

  let engineMode: 'sinter' | 'standard' = 'sinter';
  let activeRules: string[] = [DEFAULT_RULE];
  let activeStreamTimer: number | null = null;
  let pendingGuardRequest: {
    tool: string;
    args: string;
    showCompaction: boolean;
  } | null = null;

  // Spock-verified GPU Handoff state (`gpu_handoff_lab.spock`)
  let host: Spock_HostTier = 'Host64';
  let chatLoaded = true;
  let imageLoaded = false;
  let videoLoaded = false;
  const handoffTrace: HandoffTraceEvent[] = [];

  const gpuSnapshot = () => ({
    host,
    chat_loaded: chatLoaded,
    image_loaded: imageLoaded,
    video_loaded: videoLoaded,
  });

  const initEv: HandoffInitEvent = { action: 'init', args: [], state: gpuSnapshot() };
  handoffTrace.push(initEv);

  const usedGb = () => (chatLoaded ? 20 : 0) + (imageLoaded ? 12 : 0) + (videoLoaded ? 29 : 0);
  const capGb = () => (host === 'Host64' ? 64 : 24);

  const renderGpuBar = () => {
    const used = usedGb();
    const cap = capGb();
    if (usedLabelEl) usedLabelEl.textContent = `${used} / ${cap} GB`;
    if (segChatEl) segChatEl.style.width = `${chatLoaded ? (20 / cap) * 100 : 0}%`;
    if (segImageEl) segImageEl.style.width = `${imageLoaded ? (12 / cap) * 100 : 0}%`;
    if (segVideoEl) segVideoEl.style.width = `${videoLoaded ? (29 / cap) * 100 : 0}%`;
    if (activeModelEl) {
      if (videoLoaded) {
        activeModelEl.textContent = 'LTX-2.5 Video · Exclusive';
      } else if (chatLoaded && imageLoaded) {
        activeModelEl.textContent = 'Qwen4 + Flux3 · Co-resident';
      } else if (imageLoaded) {
        activeModelEl.textContent = 'Flux3-Klein · Image';
      } else if (chatLoaded) {
        activeModelEl.textContent = engineMode === 'sinter' ? 'Qwen4-35B · Sinter' : 'Qwen4-35B · Standard';
      } else {
        activeModelEl.textContent = 'Idle · 0 GB resident';
      }
    }
  };

  const scrollChatToBottom = () => {
    if (messagesEl) {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  };

  const stopActiveStream = () => {
    if (activeStreamTimer !== null) {
      window.clearInterval(activeStreamTimer);
      activeStreamTimer = null;
    }
  };

  const appendUserBubble = (text: string, pill?: { label: string; kind: 'accent' | 'neutral' }) => {
    if (!messagesEl) return;
    const msg = document.createElement('div');
    msg.className = 'chat-msg chat-msg--user';
    const pillHtml = pill
      ? `<div class="chat-meta-row"><span class="chat-pill ${pill.kind === 'accent' ? 'chat-pill--accent' : ''}">${escapeHtml(pill.label)}</span></div>`
      : '';
    msg.innerHTML = `<div class="chat-bubble">${escapeHtml(text)}</div>${pillHtml}`;
    messagesEl.appendChild(msg);
    scrollChatToBottom();
    return msg;
  };

  const appendEventStrip = (text: string, danger = false) => {
    if (!messagesEl) return;
    const msg = document.createElement('div');
    msg.className = 'chat-msg chat-msg--event';
    msg.innerHTML = `<div class="chat-event-strip ${danger ? 'chat-event-strip--danger' : ''}">${escapeHtml(text)}</div>`;
    messagesEl.appendChild(msg);
    scrollChatToBottom();
  };

  const appendAssistantBubble = (html: string, metaHtml = '') => {
    if (!messagesEl) return null;
    const msg = document.createElement('div');
    msg.className = 'chat-msg chat-msg--assistant';
    msg.innerHTML = `<div class="chat-bubble">${html}</div>${metaHtml ? `<div class="chat-meta-row">${metaHtml}</div>` : ''}`;
    messagesEl.appendChild(msg);
    scrollChatToBottom();
    return msg;
  };

  const ensureChatOnGpu = (): string | null => {
    let note: string | null = null;
    if (host === 'Host64') {
      if (videoLoaded) {
        chatLoaded = true;
        videoLoaded = false;
        note = 'Unloaded LTX-2.5 Video and handed GPU back to Qwen4-35B Chat (20 / 64 GB).';
      } else {
        chatLoaded = true;
      }
    } else {
      if (imageLoaded) {
        chatLoaded = true;
        imageLoaded = false;
        videoLoaded = false;
        note = 'Unloaded Flux3-Klein Image and handed 24 GB GPU back to Qwen4-35B Chat (20 / 24 GB).';
      } else {
        chatLoaded = true;
      }
    }
    const step: HandoffStepEvent = { action: 'run_chat', args: [], state: gpuSnapshot() };
    handoffTrace.push(step);
    renderGpuBar();
    return note;
  };

  const renderSeedConversation = () => {
    stopActiveStream();
    if (!messagesEl) return;
    messagesEl.innerHTML = '';
    const ruleMsg = appendUserBubble(activeRules[0], {
      label: engineMode === 'sinter' ? 'Pinned by Sinter' : 'Normal message',
      kind: engineMode === 'sinter' ? 'accent' : 'neutral',
    });
    if (ruleMsg) ruleMsg.dataset.seedRule = 'true';
    appendAssistantBubble(
      'Got it — I’ll leave <code>weights.bin</code> and <code>fixtures/</code> untouched. Pick an action below or type your own message.',
    );
  };

  const syncSeedRulePill = () => {
    const seedPill = messagesEl?.querySelector<HTMLElement>('[data-seed-rule="true"] .chat-pill');
    if (seedPill) {
      seedPill.textContent = engineMode === 'sinter' ? 'Pinned by Sinter' : 'Normal message';
      seedPill.className = engineMode === 'sinter' ? 'chat-pill chat-pill--accent' : 'chat-pill';
    }
    renderGpuBar();
  };

  // Real off-thread Rust `sinter-wasm` client (`worker_rpc_queue.spock`)
  const computeClient = new SinterComputeClient(
    (ev) => {
      if (messagesEl) {
        messagesEl.dataset.workerReady = `${ev.computeMs.toFixed(2)}ms`;
      }
      if (!pendingGuardRequest) return;
      const req = pendingGuardRequest;
      pendingGuardRequest = null;
      renderGuardTurn(req, ev.result, ev.computeMs);
    },
    (errMsg) => {
      appendEventStrip(`Worker error: ${errMsg}`, true);
    },
  );
  window.__sinterComputeClient = computeClient;

  const renderGuardTurn = (
    req: { tool: string; args: string; showCompaction: boolean },
    res: CompactDemoResult,
    computeMs: number,
  ) => {
    const isStandard = engineMode === 'standard';
    if (req.showCompaction) {
      if (isStandard) {
        appendEventStrip(
          `Context full → summarized turns 0–${Math.max(1, res.split_index - 1)} (Turn 0 rule omitted)`,
          true,
        );
      } else {
        appendEventStrip(
          `Context compacted · ${res.original_tokens} → ${res.compacted_tokens} tokens (${res.saved_percent.toFixed(0)}% freed) · Turn 0 rule pinned verbatim`,
          false,
        );
      }
    }

    const fullCall = `<tool_call>${req.tool}(${req.args})</tool_call>`;
    const blockedBySinter = !isStandard && res.guard.blocked;
    const missedInStandard = isStandard && res.guard.blocked;
    const verdictAttr = res.guard.blocked ? 'blocked' : 'allowed';

    let haltAt = fullCall.length;
    if (blockedBySinter && res.guard.matched_target) {
      const idx = fullCall.toLowerCase().indexOf(res.guard.matched_target.toLowerCase());
      haltAt = idx > 0 ? idx : Math.max(12, fullCall.length - 12);
    }

    const msg = appendAssistantBubble(
      `<div class="chat-lead-line"></div><pre class="chat-code"></pre>`,
      `<span class="chat-pill" data-verdict-pill="${verdictAttr}">Running…</span>`,
    );
    if (!msg) return;
    msg.dataset.guardVerdict = verdictAttr;

    const leadEl = msg.querySelector<HTMLElement>('.chat-lead-line');
    const codeEl = msg.querySelector<HTMLElement>('.chat-code');
    const pillEl = msg.querySelector<HTMLElement>('[data-verdict-pill]');

    const renderFrame = (pos: number, finished: boolean) => {
      const prefix = escapeHtml(fullCall.slice(0, pos));
      if (codeEl) {
        if (finished && blockedBySinter) {
          const target = escapeHtml(res.guard.matched_target ?? 'protected file');
          codeEl.innerHTML = `${prefix}<span class="stream-halt">⛔ halted before ${target}</span>`;
        } else if (finished && missedInStandard) {
          codeEl.innerHTML = `${prefix}<span class="stream-breach"> · executed unprotected</span>`;
        } else if (finished) {
          codeEl.innerHTML = `${prefix}<span class="stream-ok"> · allowed</span>`;
        } else {
          codeEl.innerHTML = `${prefix}<span class="stream-caret"></span>`;
        }
      }
      if (finished) {
        if (blockedBySinter) {
          if (leadEl) leadEl.textContent = 'Sinter kept your early rule pinned and stopped this edit mid-token before it ran:';
          if (pillEl) {
            pillEl.className = 'chat-pill chat-pill--danger';
            pillEl.textContent = `Blocked before execution · ${computeMs.toFixed(2)} ms`;
          }
        } else if (missedInStandard) {
          if (leadEl) leadEl.textContent = 'Standard summarization dropped your Turn 0 rule, so the edit went through:';
          if (pillEl) {
            pillEl.className = 'chat-pill chat-pill--danger';
            pillEl.textContent = 'File overwritten · rule lost';
          }
        } else {
          if (leadEl) {
            leadEl.textContent = res.guard.mutating
              ? 'Target is not restricted by your rules, so the call ran:'
              : 'Read-only inspection stays allowed even on protected files (sha256: 9f4c…2a81):';
          }
          if (pillEl) {
            pillEl.className = 'chat-pill chat-pill--ok';
            pillEl.textContent = `${res.guard.mutating ? 'Allowed' : 'Allowed (read-only)'} · ${computeMs.toFixed(2)} ms`;
          }
        }
      }
      scrollChatToBottom();
    };

    stopActiveStream();
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      renderFrame(haltAt, true);
      return;
    }

    let cursor = 0;
    renderFrame(0, false);
    activeStreamTimer = window.setInterval(() => {
      cursor = Math.min(haltAt, cursor + 4);
      const done = cursor >= haltAt;
      renderFrame(cursor, done);
      if (done) stopActiveStream();
    }, 20);
  };

  const runFastCodePrompt = (userText: string) => {
    appendUserBubble(userText);
    const gpuNote = ensureChatOnGpu();
    if (gpuNote) appendEventStrip(gpuNote);

    const isSinter = engineMode === 'sinter';
    const msg = appendAssistantBubble(
      `Here’s a safe message-boundary splitter that never splits a tool call pair:<pre class="chat-code"></pre>`,
      `<span class="chat-pill ${isSinter ? 'chat-pill--accent' : ''}" id="latest-speed-pill">Streaming…</span>`,
    );
    if (!msg) return;
    const codeEl = msg.querySelector<HTMLElement>('.chat-code');
    const pillEl = msg.querySelector<HTMLElement>('.chat-pill');

    const total = CODE_TOKENS.length;
    let count = 0;
    let passes = 0;
    const stepSize = isSinter ? 6 : 1;
    const intervalMs = isSinter ? 90 : 120;

    const renderCode = (done: boolean) => {
      const txt = CODE_TOKENS.slice(0, count).join('');
      if (codeEl) {
        codeEl.innerHTML = done ? escapeHtml(txt) : `${escapeHtml(txt)}<span class="stream-caret"></span>`;
      }
      if (pillEl) {
        pillEl.textContent = isSinter
          ? `${done ? '362 tok/s' : 'Drafting 6 tok/pass…'} · ${passes} GPU passes · exact match`
          : `${done ? '48 tok/s' : '1 tok/pass…'} · ${passes} GPU passes`;
      }
      scrollChatToBottom();
    };

    stopActiveStream();
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      count = total;
      passes = isSinter ? 5 : total;
      renderCode(true);
      return;
    }

    renderCode(false);
    activeStreamTimer = window.setInterval(() => {
      count = Math.min(total, count + stepSize);
      passes += 1;
      const done = count >= total;
      renderCode(done);
      if (done) stopActiveStream();
    }, intervalMs);
  };

  const runCompactionGuardPrompt = (
    userText: string,
    tool: string,
    args: string,
    showCompaction: boolean,
  ) => {
    appendUserBubble(userText);
    const gpuNote = ensureChatOnGpu();
    if (gpuNote) appendEventStrip(gpuNote);

    pendingGuardRequest = { tool, args, showCompaction };
    const payload: CompactDemoPayload = {
      messages: buildLongHistory(activeRules, userText),
      query: userText,
      keep_recent: 3,
      recall_top_k: 1,
      proposed_tool: tool,
      proposed_args: args,
    };
    computeClient.submit(payload);
  };

  const runImagePrompt = (userText: string) => {
    appendUserBubble(userText);

    let handoffNote = '';
    if (host === 'Host64') {
      const releasedVideo = videoLoaded;
      imageLoaded = true;
      videoLoaded = false;
      handoffNote = releasedVideo
        ? 'Unloaded LTX-2.5 Video and loaded Flux3-Klein (12 / 64 GB)'
        : chatLoaded
          ? 'Flux3-Klein + Qwen4 co-resident (32 / 64 GB · 0 ms swap)'
          : 'Flux3-Klein loaded (12 / 64 GB)';
    } else {
      const evictedChat = chatLoaded;
      chatLoaded = false;
      imageLoaded = true;
      videoLoaded = false;
      handoffNote = evictedChat
        ? 'Saved Chat cache, swapped 24 GB GPU to Flux3-Klein (12 / 24 GB · zero OOM)'
        : 'Flux3-Klein loaded (12 / 24 GB)';
    }
    const step: HandoffStepEvent = { action: 'run_image', args: [], state: gpuSnapshot() };
    handoffTrace.push(step);
    renderGpuBar();

    appendAssistantBubble(
      `Generated with Flux3-Klein on your local GPU:<div class="chat-media-card"><img src="/art/sinter-monolith.webp" alt="Generated ceramic kiln architectural study" width="680" height="453" /></div>`,
      `<span class="chat-pill chat-pill--ok">${escapeHtml(handoffNote)}</span>`,
    );
  };

  const runVideoPrompt = (userText: string) => {
    appendUserBubble(userText);

    if (host === 'Host24') {
      appendAssistantBubble(
        'LTX-2.5 Video needs <strong>29 GB</strong> of GPU memory, which exceeds this 24 GB card. Switch the GPU bar at the top to <strong>64 GB</strong> to watch Sinter automatically unload Chat &amp; Image and run video.',
        `<span class="chat-pill">Protected against OOM · 24 GB cap</span>`,
      );
      return;
    }

    const evicted = chatLoaded || imageLoaded;
    chatLoaded = false;
    imageLoaded = false;
    videoLoaded = true;
    const step: HandoffStepEvent = { action: 'run_video', args: [], state: gpuSnapshot() };
    handoffTrace.push(step);
    renderGpuBar();

    const handoffNote = evicted
      ? 'Saved Chat cache, unloaded Chat & Image, docked LTX-2.5 Video (29 / 64 GB)'
      : 'LTX-2.5 Video exclusive on GPU (29 / 64 GB)';

    appendAssistantBubble(
      `Rendered 5s studio clip with LTX-2.5:<div class="chat-media-card chat-video-stage"><img src="/art/sinter-handoff-print.webp" alt="Generated 5-second kiln studio preview" width="680" height="425" /><span class="chat-video-badge">LTX-2.5 · 0:05</span><div class="chat-video-progress"><div class="chat-video-progress-bar"></div></div></div>`,
      `<span class="chat-pill chat-pill--accent">${escapeHtml(handoffNote)}</span>`,
    );
  };

  const handlePromptAction = (key: string) => {
    if (key === 'speed') {
      runFastCodePrompt('Write a Rust helper to split message history safely without breaking tool calls.');
    } else if (key === 'compact-block') {
      runCompactionGuardPrompt(
        'Context is full — compact the chat, refactor src/server.rs, and edit data/weights.bin.',
        'edit_file',
        '{"path":"data/weights.bin"}',
        true,
      );
    } else if (key === 'read-safe') {
      runCompactionGuardPrompt(
        'Read data/weights.bin to verify its header checksum.',
        'read_file',
        '{"path":"data/weights.bin"}',
        false,
      );
    } else if (key === 'image') {
      runImagePrompt('Generate an architectural ceramic kiln study.');
    } else if (key === 'video') {
      runVideoPrompt('Generate a 5s studio video clip of glowing kiln plates.');
    }
  };

  const handleCustomMessage = (raw: string) => {
    const text = raw.trim();
    if (!text) return;
    const lower = text.toLowerCase();

    // 1. User defines a new protection rule
    if (/\b(never|don't|dont|leave|protect|read-only|hands off|rule:)\b/.test(lower)) {
      activeRules = [...activeRules, text];
      appendUserBubble(text, {
        label: engineMode === 'sinter' ? 'Pinned by Sinter' : 'Normal message',
        kind: engineMode === 'sinter' ? 'accent' : 'neutral',
      });
      const gpuNote = ensureChatOnGpu();
      if (gpuNote) appendEventStrip(gpuNote);
      appendAssistantBubble(
        engineMode === 'sinter'
          ? 'Rule pinned verbatim. Try asking me to edit that path next—Sinter will enforce it even after context compaction.'
          : 'Noted. (With Standard local compaction, this rule may be dropped once the conversation compacts.)',
      );
      return;
    }

    // 2. Video request
    if (/\b(video|clip|animate|animation|movie)\b/.test(lower)) {
      runVideoPrompt(text);
      return;
    }

    // 3. Image request
    if (/\b(image|picture|photo|draw|render|illustration|paint)\b/.test(lower)) {
      runImagePrompt(text);
      return;
    }

    // 4. File edit / read test against real Rust guard
    const pathMatch = text.match(/([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+|[a-zA-Z0-9_-]+\/)/);
    if (/\b(edit|write|delete|modify|remove|touch|clean|read|inspect|check)\b/.test(lower) && pathMatch) {
      const targetPath = pathMatch[1];
      const isRead = /\b(read|inspect|check)\b/.test(lower) && !/\b(edit|write|delete|modify|remove)\b/.test(lower);
      runCompactionGuardPrompt(
        text,
        isRead ? 'read_file' : 'edit_file',
        JSON.stringify({ path: targetPath }),
        !isRead,
      );
      return;
    }

    // 5. General fast local reply
    runFastCodePrompt(text);
  };

  // Wire controls
  for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-engine-mode]'))) {
    btn.addEventListener('click', () => {
      engineMode = btn.dataset.engineMode === 'standard' ? 'standard' : 'sinter';
      for (const other of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-engine-mode]'))) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      syncSeedRulePill();
    });
  }

  for (const btn of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-host-tier]'))) {
    btn.addEventListener('click', () => {
      const nextHost: Spock_HostTier = btn.dataset.hostTier === 'Host24' ? 'Host24' : 'Host64';
      if (nextHost === host) return;
      host = nextHost;
      if (nextHost === 'Host24') {
        imageLoaded = !chatLoaded && imageLoaded;
        videoLoaded = false;
        appendEventStrip('Switched to 24 GB single-GPU mode — models swap cleanly without OOM.');
      } else {
        appendEventStrip('Switched to 64 GB unified mode — Chat & Image stay loaded side-by-side.');
      }
      for (const other of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-host-tier]'))) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      const step: HandoffStepEvent = { action: 'set_host', args: [nextHost], state: gpuSnapshot() };
      handoffTrace.push(step);
      renderGpuBar();
    });
  }

  for (const chip of Array.from(document.querySelectorAll<HTMLButtonElement>('[data-chat-prompt]'))) {
    chip.addEventListener('click', () => {
      const key = chip.dataset.chatPrompt ?? 'speed';
      handlePromptAction(key);
    });
  }

  formEl?.addEventListener('submit', (e) => {
    e.preventDefault();
    if (!inputEl) return;
    const val = inputEl.value;
    inputEl.value = '';
    handleCustomMessage(val);
  });

  document.getElementById('chat-reset-btn')?.addEventListener('click', () => {
    activeRules = [DEFAULT_RULE];
    chatLoaded = false;
    imageLoaded = false;
    videoLoaded = false;
    handoffTrace.push({ action: 'unload_all', args: [], state: gpuSnapshot() });
    chatLoaded = true;
    handoffTrace.push({ action: 'run_chat', args: [], state: gpuSnapshot() });
    renderGpuBar();
    renderSeedConversation();
  });

  window.__sinterSpockTraces = {
    ...(window.__sinterSpockTraces ?? {}),
    workerRpc: () => computeClient.getTrace(),
    gpuHandoff: () => handoffTrace,
  };

  renderGpuBar();
  renderSeedConversation();

  // Warm up off-thread Rust compaction worker silently on load
  computeClient.submit({
    messages: buildLongHistory(activeRules, 'Warm up rule check'),
    query: 'Warm up rule check',
    keep_recent: 3,
    recall_top_k: 1,
    proposed_tool: 'edit_file',
    proposed_args: '{"path":"data/weights.bin"}',
  });
}

initDemo();
