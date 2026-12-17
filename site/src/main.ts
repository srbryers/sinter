import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import { PipelineCanvasController } from './lib/canvas-controller';
import type { CanvasTheme, PipelineMode } from './workers/pipeline-render.worker';

declare global {
  interface Window {
    __sinterSpockTraces?: {
      workerRpc?: () => readonly unknown[];
      canvasLifecycle?: () => readonly unknown[];
      pipelineMode?: () => readonly unknown[];
      gpuHandoff?: () => readonly unknown[];
    };
    __sinterCanvasCtrl?: PipelineCanvasController;
  }
}

const INSTALL_COMMANDS: Record<string, string> = {
  curl: 'curl -fsSL https://raw.githubusercontent.com/srbryers/sinter/main/scripts/install.sh | sh',
  brew: 'brew install srbryers/tap/sinter',
  serve: 'sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit --dflash RadixArk/Qwen4-35B-A3B-Dflash2 --kv-int8 --port 8089',
};

const CLIENT_SNIPPETS: Record<string, string> = {
  mahi: `# 1. Start Sinter locally on port 8089
sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \\
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 --ranked-compaction --kv-int8 --port 8089

# 2. Open Mahi (Mac, iPhone, or Web) — detects local Sinter automatically
# https://mahi.showerthoughts.dev`,
  claude: `ANTHROPIC_BASE_URL=http://127.0.0.1:8089 \\
ANTHROPIC_API_KEY=sinter \\
claude --model unsloth/Qwen4-35B-A3B-MLX-4bit`,
  media: `# Generate an image (co-resident with Qwen4 on 64 GB+ hosts)
curl http://127.0.0.1:8089/v1/images/generations \\
  -H "Content-Type: application/json" \\
  -d '{"model":"flux3-klein","prompt":"Matte basalt monolith with bronze inlays on warm paper"}'

# Generate video with automatic GPU memory handoff & teardown
curl http://127.0.0.1:8089/v1/videos/generations \\
  -H "Content-Type: application/json" \\
  -d '{"model":"ltx-2.5","prompt":"Slow studio pan across brushed ceramic strata"}'`,
  sidecars: `sinter serve unsloth/Qwen4-35B-A3B-MLX-4bit \\
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \\
  --judge-model mlx-community/Qwen3-Reranker-0.6B-4bit \\
  --embed-model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ \\
  --ranked-compaction-judge --kv-int8 --port 8089`,
  cuda: `sinter serve mlx-community/Qwen4-35B-A3B-4bit-text \\
  --dflash RadixArk/Qwen4-35B-A3B-Dflash2 \\
  --max-batch 4 --port 8089`,
};

interface LedgerRow {
  workload: string;
  sinter: string;
  pct: number;
  baseline: string;
  accuracy: string;
}

const LEDGERS: Record<PipelineMode, { rows: LedgerRow[]; note: string }> = {
  metal4: {
    rows: [
      { workload: 'Code edits (Adaptive DFlash2 + Lookup)', sinter: '362.1 tok/s', pct: 100, baseline: '21.9 tok/s (mlx-lm)', accuracy: 'Exact greedy' },
      { workload: 'Structured JSON (tg128)', sinter: '271.4 tok/s', pct: 75, baseline: '21.9 tok/s (mlx-lm)', accuracy: 'Exact greedy' },
      { workload: 'Concurrent HTTP (S = 4)', sinter: '218.5 tok/s', pct: 60, baseline: '99.1% prefix cache hit', accuracy: 'Exact greedy' },
      { workload: '4-task average (Qwen4-35B-A3B 4-bit)', sinter: '162.3 tok/s', pct: 45, baseline: '20.2 GB vs 31.5 GB', accuracy: 'Exact greedy' },
      { workload: 'Batched embeddings & 32-doc rerank', sinter: '3.43 ms/doc', pct: 32, baseline: '82.3 ms (24) · 453 ms (32)', accuracy: 'Exact 2-row head' },
    ],
    note: 'Apple M3 Ultra (60-core GPU, 96 GB unified memory), Qwen4-35B-A3B 4-bit + RadixArk DFlash2, temperature=0.',
  },
  cuda: {
    rows: [
      { workload: 'Multi-slot batching (L4 24 GB, B = 4)', sinter: '197.2 tok/s', pct: 100, baseline: '19.75 GB VRAM', accuracy: 'Exact greedy' },
      { workload: 'Code decode with DFlash2 (L4 24 GB)', sinter: '140.2 tok/s', pct: 71, baseline: '19.75 GB VRAM', accuracy: 'Exact greedy' },
      { workload: 'Baseline decode (L4 24 GB, B = 1)', sinter: '90.8 tok/s', pct: 46, baseline: '919 tok/s WMMA prefill', accuracy: 'Exact greedy' },
      { workload: '24-doc batched embeddings (Tesla T4)', sinter: '170.3 ms', pct: 38, baseline: '7.09 ms/doc · 1024-dim', accuracy: '0.83 vs 0.38 cos' },
      { workload: '32-doc tree-masked rerank (Tesla T4)', sinter: '323.2 ms', pct: 32, baseline: 'Qwen3-Reranker-0.6B-4bit', accuracy: 'Exact 2-row head' },
    ],
    note: 'Single 24 GB NVIDIA L4 and 16 GB Tesla T4 via dynamic libcuda.so + libnvrtc.so — zero Python or PyTorch.',
  },
};

const KINETIC_COPY: Record<'fusion' | 'handoff' | 'video', { heading: string; lead: string; caption: string }> = {
  fusion: {
    heading: 'One fused pass, not hundreds of hops.',
    lead: 'Sinter compiles every layer from config.json into a single continuous GPU kernel—streaming tokens through all layers without stopping between ops.',
    caption: 'Unedited 1x capture (Qwen4-35B-A3B 4-bit, temperature=0): 4.40s (20.2 GB) vs mlx-lm in 12.28s (31.3 GB) — identical tokens.',
  },
  handoff: {
    heading: 'Text, images, and video sharing one GPU.',
    lead: 'Language and image models stay co-resident on 64 GB+ hosts. When heavy video runs, Sinter slides weights aside cleanly and purges memory on teardown.',
    caption: 'Unified endpoints on :8089 — /v1/chat/completions, /v1/images/generations (flux3-klein, qwen-image-2.1), and /v1/videos/generations (ltx-2.5).',
  },
  video: {
    heading: 'Unedited 1x real-time capture.',
    lead: 'Side-by-side greedy generation on identical Qwen4-35B-A3B 4-bit weights—Sinter finishes nearly three times faster while using 35% less GPU memory.',
    caption: 'Apple M3 Ultra (96 GB), temp=0, zero cache: Sinter 4.40s (96.8 tok/s, 20.2 GB) vs mlx-lm 0.32.3 in 12.28s (31.2 tok/s, 31.3 GB).',
  },
};

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function getEffectiveTheme(): CanvasTheme {
  const attr = document.documentElement.dataset.theme;
  if (attr === 'dark' || attr === 'light') return attr;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function wireThemeToggle(onChange: (theme: CanvasTheme) => void): void {
  const btn = document.getElementById('theme-toggle');
  const saved = localStorage.getItem('sinter_theme');
  if (saved === 'light' || saved === 'dark') {
    document.documentElement.dataset.theme = saved;
  }

  const syncLabel = () => {
    const t = getEffectiveTheme();
    if (btn) btn.textContent = t === 'dark' ? 'Light' : 'Dark';
    onChange(t);
  };

  syncLabel();

  btn?.addEventListener('click', () => {
    const next: CanvasTheme = getEffectiveTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem('sinter_theme', next);
    } catch {
      // Ignore storage errors in private contexts
    }
    syncLabel();
  });

  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (!document.documentElement.dataset.theme) syncLabel();
  });
}

function wireCopyButton(button: HTMLButtonElement | null, getText: () => string): void {
  if (!button) return;
  let timer: number | null = null;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(getText());
    } catch {
      const ta = document.createElement('textarea');
      ta.value = getText();
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    button.textContent = 'Copied';
    button.dataset.copied = 'true';
    if (timer !== null) window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      button.textContent = 'Copy';
      button.dataset.copied = 'false';
    }, 1500);
  });
}

function renderLedger(platform: PipelineMode): void {
  const tbody = document.getElementById('bench-tbody');
  const note = document.getElementById('bench-note');
  if (!tbody || !note) return;

  const data = LEDGERS[platform];
  tbody.innerHTML = data.rows
    .map(
      (row) => `
      <tr>
        <td>${escapeHtml(row.workload)}</td>
        <td class="num-strong">${escapeHtml(row.sinter)}</td>
        <td class="ledger-bar-cell"><div class="ledger-bar-track"><div class="ledger-bar-fill" style="width: ${row.pct}%"></div></div></td>
        <td class="num">${escapeHtml(row.baseline)}</td>
        <td class="num">${escapeHtml(row.accuracy)}</td>
      </tr>`,
    )
    .join('');
  note.textContent = data.note;
}

function initPage(): void {
  const canvasEl = document.getElementById('pipeline-canvas') as HTMLCanvasElement | null;
  let canvasCtrl: PipelineCanvasController | null = null;
  if (canvasEl) {
    canvasCtrl = new PipelineCanvasController(canvasEl, getEffectiveTheme());
    window.__sinterCanvasCtrl = canvasCtrl;
  }

  wireThemeToggle((t) => canvasCtrl?.setTheme(t));

  // Install tabs
  const installCmdEl = document.getElementById('install-cmd');
  const installTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-install-tab]'));
  for (const tab of installTabs) {
    tab.addEventListener('click', () => {
      const key = tab.dataset.installTab ?? 'curl';
      for (const other of installTabs) {
        other.setAttribute('aria-selected', String(other === tab));
      }
      if (installCmdEl && INSTALL_COMMANDS[key]) {
        installCmdEl.textContent = INSTALL_COMMANDS[key];
      }
    });
  }
  wireCopyButton(
    document.getElementById('install-copy-btn') as HTMLButtonElement | null,
    () => installCmdEl?.textContent ?? '',
  );

  // Interactive 3D stage toggle (One GPU pass | GPU handoff | 1x capture)
  const racePane = document.getElementById('race-pane');
  const videoPane = document.getElementById('video-pane');
  const replayBtn = document.getElementById('replay-race-btn');
  const kineticHeading = document.getElementById('kinetic-heading');
  const kineticLead = document.getElementById('kinetic-lead');
  const kineticCaption = document.getElementById('kinetic-caption-text');
  const viewTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-view-tab]'));

  for (const tab of viewTabs) {
    tab.addEventListener('click', () => {
      const key = (tab.dataset.viewTab ?? 'fusion') as 'fusion' | 'handoff' | 'video';
      const isVideo = key === 'video';
      for (const other of viewTabs) {
        other.setAttribute('aria-selected', String(other === tab));
      }
      if (racePane) racePane.dataset.active = String(!isVideo);
      if (videoPane) videoPane.dataset.active = String(isVideo);
      if (replayBtn) replayBtn.style.visibility = isVideo ? 'hidden' : 'visible';
      if (!isVideo) {
        canvasCtrl?.setScene(key);
      }
      canvasCtrl?.setViewportVisible(!isVideo);
      const copy = KINETIC_COPY[key];
      if (kineticHeading) kineticHeading.textContent = copy.heading;
      if (kineticLead) kineticLead.textContent = copy.lead;
      if (kineticCaption) kineticCaption.textContent = copy.caption;
    });
  }
  replayBtn?.addEventListener('click', () => canvasCtrl?.replay());

  // Hardware benchmark switcher synced with canvas palette
  const benchBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-bench-platform]'));
  for (const btn of benchBtns) {
    btn.addEventListener('click', () => {
      const mode: PipelineMode = btn.dataset.benchPlatform === 'cuda' ? 'cuda' : 'metal4';
      for (const other of benchBtns) {
        other.setAttribute('aria-selected', String(other === btn));
      }
      renderLedger(mode);
      canvasCtrl?.setPipelineMode(mode);
    });
  }

  // Client setup tabs
  const clientCodeEl = document.getElementById('client-code');
  const clientTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-client-tab]'));
  for (const tab of clientTabs) {
    tab.addEventListener('click', () => {
      const key = tab.dataset.clientTab ?? 'claude';
      for (const other of clientTabs) {
        other.setAttribute('aria-selected', String(other === tab));
      }
      if (clientCodeEl && CLIENT_SNIPPETS[key]) {
        clientCodeEl.textContent = CLIENT_SNIPPETS[key];
      }
    });
  }
  wireCopyButton(
    document.getElementById('client-copy-btn') as HTMLButtonElement | null,
    () => clientCodeEl?.textContent ?? '',
  );

  window.__sinterSpockTraces = {
    canvasLifecycle: () => canvasCtrl?.getTrace() ?? [],
    pipelineMode: () => canvasCtrl?.getPipelineModeTrace() ?? [],
  };
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initPage, { once: true });
} else {
  initPage();
}
