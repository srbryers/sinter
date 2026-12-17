/// <reference lib="webworker" />
import init, { evaluate_compaction_json } from '../wasm-pkg/sinter_wasm.js';

export interface CompactWorkerRequest {
  type: 'compact';
  gen: number;
  payloadJson: string;
}

export interface CompactWorkerResponse {
  type: 'result' | 'error';
  gen: number;
  resultJson?: string;
  computeMs?: number;
  error?: string;
}

let wasmReady: Promise<unknown> | null = null;

function ensureWasm(): Promise<unknown> {
  if (!wasmReady) {
    wasmReady = init();
  }
  return wasmReady;
}

self.addEventListener('message', async (event: MessageEvent<CompactWorkerRequest>) => {
  const msg = event.data;
  if (!msg || msg.type !== 'compact') return;

  try {
    await ensureWasm();
    const t0 = performance.now();
    const resultJson = evaluate_compaction_json(msg.payloadJson);
    const computeMs = Math.round((performance.now() - t0) * 100) / 100;
    const response: CompactWorkerResponse = {
      type: 'result',
      gen: msg.gen,
      resultJson,
      computeMs,
    };
    self.postMessage(response);
  } catch (err) {
    const response: CompactWorkerResponse = {
      type: 'error',
      gen: msg.gen,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(response);
  }
});
