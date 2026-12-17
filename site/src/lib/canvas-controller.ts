import type {
  InitEvent,
  Spock_RenderMode,
  StepEvent,
  TraceEvent,
} from '../generated/canvas-lifecycle-trace';
import type {
  InitEvent as PipelineInitEvent,
  Spock_AccentPalette,
  Spock_CanvasTheme,
  Spock_PipelineMode,
  StepEvent as PipelineStepEvent,
  TraceEvent as PipelineTraceEvent,
} from '../generated/pipeline-mode-trace';
import type { CanvasTheme, PipelineMode, VisualScene } from '../workers/pipeline-render.worker';

/**
 * OffscreenCanvas render worker lifecycle controller.
 * State transitions match `site/specs/canvas_lifecycle_and_scroll.spock` and
 * `site/specs/pipeline_mode.spock` 1:1 and emit typed Spock trace events so
 * Playwright verifies live runs with `spock trace`.
 */
export class PipelineCanvasController {
  private readonly canvas: HTMLCanvasElement;
  private worker: Worker | null = null;
  private mode: Spock_RenderMode;
  private viewportVisible = true;
  private tabVisible = !document.hidden;
  private reducedMotion: boolean;
  private rafRunning = false;
  private pipelineMode: PipelineMode = 'metal4';
  private scene: VisualScene = 'fusion';
  private theme: CanvasTheme;
  private switchEpoch = 0;
  private readonly trace: TraceEvent[] = [];
  private readonly pipelineTrace: PipelineTraceEvent[] = [];
  private resizeObserver: ResizeObserver | null = null;
  private intersectionObserver: IntersectionObserver | null = null;
  private reducedQuery: MediaQueryList;

  constructor(canvas: HTMLCanvasElement, initialTheme: CanvasTheme) {
    this.canvas = canvas;
    this.theme = initialTheme;
    this.reducedQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    this.reducedMotion = this.reducedQuery.matches;

    const canTransfer =
      typeof canvas.transferControlToOffscreen === 'function' &&
      typeof Worker === 'function';

    this.mode = canTransfer ? 'OffscreenWorker' : 'StaticFallback';
    this.rafRunning = this.shouldAnimate();

    const initEvent: InitEvent = {
      action: 'init',
      args: [],
      state: this.snapshotState(),
    };
    this.trace.push(initEvent);

    const pipelineInitEvent: PipelineInitEvent = {
      action: 'init',
      args: [],
      state: this.snapshotPipelineModeState(),
    };
    this.pipelineTrace.push(pipelineInitEvent);

    if (canTransfer) {
      this.bootOffscreenWorker();
    }

    this.attachLifecycleObservers();
  }

  private shouldAnimate(): boolean {
    return (
      this.mode === 'OffscreenWorker' &&
      this.viewportVisible &&
      this.tabVisible &&
      !this.reducedMotion
    );
  }

  private snapshotState() {
    return {
      mode: this.mode,
      viewport_visible: this.viewportVisible,
      tab_visible: this.tabVisible,
      reduced_motion: this.reducedMotion,
      raf_running: this.rafRunning,
      wheel_captured: false,
      touch_pan_y_blocked: false,
      main_thread_wasm: false,
    };
  }

  private snapshotPipelineModeState() {
    const spockMode: Spock_PipelineMode = this.pipelineMode === 'cuda' ? 'Cuda' : 'Metal4';
    const spockTheme: Spock_CanvasTheme = this.theme === 'dark' ? 'Dark' : 'Light';
    const accentPalette: Spock_AccentPalette = spockMode === 'Cuda' ? 'Emerald' : 'Terracotta';
    return {
      worker_initialized: true,
      ledger_mode: spockMode,
      worker_mode: spockMode,
      theme: spockTheme,
      accent_palette: accentPalette,
      animate_allowed: this.rafRunning,
      raf_running: this.rafRunning,
      switch_epoch: this.switchEpoch,
    };
  }

  private recordAnimateTransition(prevRaf: boolean): void {
    if (prevRaf === this.rafRunning) return;
    const step: PipelineStepEvent = {
      action: 'set_animate_allowed',
      args: [this.rafRunning],
      state: this.snapshotPipelineModeState(),
    };
    this.pipelineTrace.push(step);
  }

  private bootOffscreenWorker(): void {
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(300, Math.round(rect.width || 720));
    const height = Math.max(260, Math.round(rect.height || 310));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const offscreen = this.canvas.transferControlToOffscreen();
    this.worker = new Worker(
      new URL('../workers/pipeline-render.worker.ts', import.meta.url),
      { type: 'module' },
    );
    this.worker.postMessage(
      {
        type: 'init',
        canvas: offscreen,
        width,
        height,
        dpr,
        animate: this.rafRunning,
        mode: this.pipelineMode,
        theme: this.theme,
        scene: this.scene,
      },
      [offscreen],
    );

    if (typeof ResizeObserver === 'function') {
      this.resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry || !this.worker) return;
        const w = Math.max(260, Math.round(entry.contentRect.width));
        const h = Math.max(240, Math.round(entry.contentRect.height));
        this.worker.postMessage({
          type: 'resize',
          width: w,
          height: h,
          dpr: Math.min(window.devicePixelRatio || 1, 2),
        });
      });
      this.resizeObserver.observe(this.canvas);
    }
  }

  private attachLifecycleObservers(): void {
    this.canvas.addEventListener(
      'wheel',
      () => {
        const step: StepEvent = {
          action: 'user_wheel_scroll',
          args: [],
          state: this.snapshotState(),
        };
        this.trace.push(step);
      },
      { passive: true },
    );

    this.canvas.addEventListener(
      'pointermove',
      (ev) => {
        if (!this.worker) return;
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        this.worker.postMessage({
          type: 'pointer',
          x: (ev.clientX - rect.left) / rect.width,
          y: (ev.clientY - rect.top) / rect.height,
          active: true,
        });
      },
      { passive: true },
    );

    this.canvas.addEventListener(
      'pointerleave',
      () => {
        this.worker?.postMessage({ type: 'pointer', x: 0.5, y: 0.5, active: false });
      },
      { passive: true },
    );

    if (typeof IntersectionObserver === 'function') {
      this.intersectionObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          this.setViewportVisible(entry.isIntersecting);
        },
        { threshold: 0.05 },
      );
      this.intersectionObserver.observe(this.canvas);
    }

    document.addEventListener('visibilitychange', () => {
      this.setTabVisible(!document.hidden);
    });

    this.reducedQuery.addEventListener('change', (ev) => {
      this.setReducedMotion(ev.matches);
    });
  }

  public setViewportVisible(visible: boolean): void {
    if (this.viewportVisible === visible) return;
    const prevRaf = this.rafRunning;
    this.viewportVisible = visible;
    this.rafRunning = this.shouldAnimate();
    this.worker?.postMessage({ type: 'animate', animate: this.rafRunning });
    const step: StepEvent = {
      action: 'set_viewport_visible',
      args: [visible],
      state: this.snapshotState(),
    };
    this.trace.push(step);
    this.recordAnimateTransition(prevRaf);
  }

  public setTabVisible(visible: boolean): void {
    if (this.tabVisible === visible) return;
    const prevRaf = this.rafRunning;
    this.tabVisible = visible;
    this.rafRunning = this.shouldAnimate();
    this.worker?.postMessage({ type: 'animate', animate: this.rafRunning });
    const step: StepEvent = {
      action: 'set_tab_visible',
      args: [visible],
      state: this.snapshotState(),
    };
    this.trace.push(step);
    this.recordAnimateTransition(prevRaf);
  }

  public setReducedMotion(reduced: boolean): void {
    if (this.reducedMotion === reduced) return;
    const prevRaf = this.rafRunning;
    this.reducedMotion = reduced;
    this.rafRunning = this.shouldAnimate();
    this.worker?.postMessage({ type: 'animate', animate: this.rafRunning });
    const step: StepEvent = {
      action: 'set_reduced_motion',
      args: [reduced],
      state: this.snapshotState(),
    };
    this.trace.push(step);
    this.recordAnimateTransition(prevRaf);
  }

  public setPipelineMode(mode: PipelineMode): void {
    this.pipelineMode = mode;
    this.switchEpoch += 1;
    this.worker?.postMessage({ type: 'mode', mode });
    const spockMode: Spock_PipelineMode = mode === 'cuda' ? 'Cuda' : 'Metal4';
    const step: PipelineStepEvent = {
      action: 'switch_pipeline_mode',
      args: [spockMode],
      state: this.snapshotPipelineModeState(),
    };
    this.pipelineTrace.push(step);
  }

  public setScene(scene: VisualScene): void {
    if (this.scene === scene) return;
    this.scene = scene;
    this.worker?.postMessage({ type: 'scene', scene });
  }

  public setTheme(theme: CanvasTheme): void {
    if (this.theme === theme) return;
    this.theme = theme;
    this.worker?.postMessage({ type: 'theme', theme });
    const spockTheme: Spock_CanvasTheme = theme === 'dark' ? 'Dark' : 'Light';
    const step: PipelineStepEvent = {
      action: 'set_theme',
      args: [spockTheme],
      state: this.snapshotPipelineModeState(),
    };
    this.pipelineTrace.push(step);
  }

  public replay(): void {
    this.worker?.postMessage({ type: 'replay' });
    const step: PipelineStepEvent = {
      action: 'replay_wave',
      args: [],
      state: this.snapshotPipelineModeState(),
    };
    this.pipelineTrace.push(step);
  }

  public getPipelineMode(): PipelineMode {
    return this.pipelineMode;
  }

  public getState() {
    return this.snapshotState();
  }

  public getTrace(): readonly TraceEvent[] {
    return this.trace;
  }

  public getPipelineModeTrace(): readonly PipelineTraceEvent[] {
    return this.pipelineTrace;
  }

  public destroy(): void {
    this.resizeObserver?.disconnect();
    this.intersectionObserver?.disconnect();
    this.worker?.terminate();
  }
}
