import type {
  InitEvent,
  Spock_Option_0___MAX_GEN_,
  StepEvent,
  TraceEvent,
} from '../generated/worker-rpc-trace';
import type { CompactWorkerResponse } from '../workers/sinter-compute.worker';

export interface CompactDemoMessage {
  role: 'user' | 'assistant' | 'tool' | 'system';
  content: string;
}

export interface CompactDemoPayload {
  messages: CompactDemoMessage[];
  query: string;
  keep_recent: number;
  recall_top_k: number;
  proposed_tool: string;
  proposed_args: string;
}

export interface CompactDemoResult {
  original_tokens: number;
  compacted_tokens: number;
  saved_percent: number;
  split_index: number;
  raw_split_index: number;
  tool_pair_protected: boolean;
  folded_count: number;
  kept_recent_count: number;
  pinned_constraints: string[];
  denied_targets: string[];
  recalled: Array<{ index: number; role: string; score: number; snippet: string }>;
  guard: {
    tool: string;
    mutating: boolean;
    blocked: boolean;
    matched_target: string | null;
    reason: string;
  };
}

export interface AppliedCompactEvent {
  gen: number;
  computeMs: number;
  result: CompactDemoResult;
}

/**
 * Coalescing single-flight Rust/WASM Web Worker client.
 * State transitions match `site/specs/worker_rpc_queue.spock` 1:1 and emit typed
 * Spock trace events so Playwright runs can be checked directly with `spock trace`.
 */
export class SinterComputeClient {
  private worker: Worker;
  private latestGen = 0;
  private workerBusy = false;
  private inFlightGen = 0;
  private queuedGen: number | null = null;
  private queuedPayloadJson: string | null = null;
  private appliedGen = 0;
  private droppedStaleCount = 0;
  private readonly trace: TraceEvent[] = [];
  private readonly onResult: (ev: AppliedCompactEvent) => void;
  private readonly onError: (message: string) => void;

  constructor(
    onResult: (ev: AppliedCompactEvent) => void,
    onError: (message: string) => void,
  ) {
    this.onResult = onResult;
    this.onError = onError;
    this.worker = new Worker(
      new URL('../workers/sinter-compute.worker.ts', import.meta.url),
      { type: 'module' },
    );

    const initEvent: InitEvent = {
      action: 'init',
      args: [],
      state: this.snapshotState(),
    };
    this.trace.push(initEvent);

    this.worker.addEventListener('message', (event: MessageEvent<CompactWorkerResponse>) => {
      this.handleWorkerResponse(event.data);
    });
    this.worker.addEventListener('error', (err) => {
      this.onError(err.message || 'Compute worker error');
    });
  }

  private encodeOption(val: number | null): Spock_Option_0___MAX_GEN_ {
    return val === null ? 'None' : { Some: val };
  }

  private snapshotState() {
    return {
      latest_gen: this.latestGen,
      worker_busy: this.workerBusy,
      in_flight_gen: this.inFlightGen,
      queued_gen: this.encodeOption(this.queuedGen),
      applied_gen: this.appliedGen,
      dropped_stale_count: this.droppedStaleCount,
    };
  }

  public submit(payload: CompactDemoPayload): number {
    const payloadJson = JSON.stringify(payload);
    const nextGen = this.latestGen + 1;
    this.latestGen = nextGen;

    if (!this.workerBusy) {
      this.workerBusy = true;
      this.inFlightGen = nextGen;
      this.queuedGen = null;
      this.queuedPayloadJson = null;
      const step: StepEvent = {
        action: 'submit',
        args: [],
        state: this.snapshotState(),
      };
      this.trace.push(step);
      this.worker.postMessage({ type: 'compact', gen: nextGen, payloadJson });
    } else {
      this.queuedGen = nextGen;
      this.queuedPayloadJson = payloadJson;
      const step: StepEvent = {
        action: 'submit',
        args: [],
        state: this.snapshotState(),
      };
      this.trace.push(step);
    }

    return nextGen;
  }

  private handleWorkerResponse(msg: CompactWorkerResponse): void {
    if (!this.workerBusy) return;

    const finishedGen = this.inFlightGen;
    const isStale = finishedGen < this.latestGen;

    if (isStale) {
      this.droppedStaleCount += 1;
    } else {
      this.appliedGen = finishedGen;
    }

    const nextQueuedGen = this.queuedGen;
    const nextQueuedPayload = this.queuedPayloadJson;

    if (nextQueuedGen !== null && nextQueuedPayload !== null) {
      this.workerBusy = true;
      this.inFlightGen = nextQueuedGen;
      this.queuedGen = null;
      this.queuedPayloadJson = null;
      const step: StepEvent = {
        action: 'worker_complete',
        args: [],
        state: this.snapshotState(),
      };
      this.trace.push(step);
      this.worker.postMessage({
        type: 'compact',
        gen: nextQueuedGen,
        payloadJson: nextQueuedPayload,
      });
    } else {
      this.workerBusy = false;
      const step: StepEvent = {
        action: 'worker_complete',
        args: [],
        state: this.snapshotState(),
      };
      this.trace.push(step);
    }

    if (!isStale) {
      if (msg.type === 'result' && msg.resultJson) {
        const parsed = JSON.parse(msg.resultJson) as CompactDemoResult;
        this.onResult({
          gen: finishedGen,
          computeMs: msg.computeMs ?? 0,
          result: parsed,
        });
      } else if (msg.type === 'error') {
        this.onError(msg.error ?? 'Unknown WASM error');
      }
    }
  }

  public getTrace(): readonly TraceEvent[] {
    return this.trace;
  }

  public isIdle(): boolean {
    return !this.workerBusy && this.appliedGen === this.latestGen;
  }

  public destroy(): void {
    this.worker.terminate();
  }
}
