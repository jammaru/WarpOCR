import type { DbPostProcessOptions, OcrRegion } from '@warpocr/core';
import type { WebGpuProbeResult } from '@warpocr/webgpu';
import {
  createOcr,
  type WarpOcrActiveBackend,
  type WarpOcrBackendPreference,
  type WarpOcrEngine,
  type WarpOcrResult,
} from './index.ts';

export interface WorkerOcrInitMessage {
  readonly type: 'init';
  readonly id: number;
  readonly detModel: ArrayBuffer;
  readonly recModel: ArrayBuffer;
  readonly dictionary: string;
  readonly backend?: WarpOcrBackendPreference;
  readonly detMaxSide?: number;
  readonly maxBatch?: number;
  readonly detection?: DbPostProcessOptions;
}

type WorkerRequest =
  | WorkerOcrInitMessage
  | {
      readonly type: 'recognize';
      readonly id: number;
      readonly bitmap: ImageBitmap;
      readonly width: number;
      readonly height: number;
    }
  | { readonly type: 'abort'; readonly id: number }
  | { readonly type: 'dispose'; readonly id: number };

type WorkerResponse =
  | {
      readonly type: 'ready';
      readonly id: number;
      readonly backend: WarpOcrActiveBackend;
      readonly probe: WebGpuProbeResult | null;
    }
  | { readonly type: 'progress'; readonly id: number; readonly regions: readonly OcrRegion[] }
  | { readonly type: 'result'; readonly id: number; readonly result: WarpOcrResult }
  | { readonly type: 'disposed'; readonly id: number }
  | {
      readonly type: 'error';
      readonly id: number;
      readonly message: string;
      readonly name?: string;
    };

export interface WorkerOcrClient {
  readonly backend: WarpOcrActiveBackend;
  readonly probe: WebGpuProbeResult | null;
  recognize(
    bitmap: ImageBitmap,
    options?: {
      readonly signal?: AbortSignal;
      readonly onRegions?: (regions: readonly OcrRegion[]) => void;
    },
  ): Promise<WarpOcrResult>;
  dispose(): Promise<void>;
}

/**
 * Attaches the WarpOCR handler inside a Dedicated Web Worker (zero COOP/COEP needed).
 * Call this from your worker entry file: `attachWarpOcrWorkerHost(self);`
 */
export function attachWarpOcrWorkerHost(scope: {
  postMessage(message: unknown): void;
  addEventListener(type: 'message', listener: (ev: MessageEvent<WorkerRequest>) => void): void;
}): void {
  let engine: WarpOcrEngine | null = null;
  const controllers = new Map<number, AbortController>();

  scope.addEventListener('message', (ev) => {
    const msg = ev.data;
    if (msg.type === 'abort') {
      controllers.get(msg.id)?.abort();
      controllers.delete(msg.id);
      return;
    }

    void (async () => {
      try {
        if (msg.type === 'init') {
          engine?.dispose();
          engine = await createOcr({
            detModel: msg.detModel,
            recModel: msg.recModel,
            dictionary: msg.dictionary,
            ...(msg.backend !== undefined ? { backend: msg.backend } : {}),
            ...(msg.detMaxSide !== undefined ? { detMaxSide: msg.detMaxSide } : {}),
            ...(msg.maxBatch !== undefined ? { maxBatch: msg.maxBatch } : {}),
            ...(msg.detection !== undefined ? { detection: msg.detection } : {}),
          });
          const reply: WorkerResponse = {
            type: 'ready',
            id: msg.id,
            backend: engine.backend,
            probe: engine.probe,
          };
          scope.postMessage(reply);
        } else if (msg.type === 'recognize') {
          if (!engine) throw new Error('WarpOCR worker not initialized');
          const ac = new AbortController();
          controllers.set(msg.id, ac);
          try {
            const result = await engine.recognize(msg.bitmap, msg.width, msg.height, {
              signal: ac.signal,
              onRegions: (regions) => {
                const prog: WorkerResponse = { type: 'progress', id: msg.id, regions };
                scope.postMessage(prog);
              },
            });
            const reply: WorkerResponse = { type: 'result', id: msg.id, result };
            scope.postMessage(reply);
          } finally {
            controllers.delete(msg.id);
            msg.bitmap.close();
          }
        } else if (msg.type === 'dispose') {
          engine?.dispose();
          engine = null;
          const reply: WorkerResponse = { type: 'disposed', id: msg.id };
          scope.postMessage(reply);
        }
      } catch (err) {
        const reply: WorkerResponse = {
          type: 'error',
          id: msg.id,
          message: err instanceof Error ? err.message : String(err),
          ...(err instanceof Error ? { name: err.name } : {}),
        };
        scope.postMessage(reply);
      }
    })();
  });
}

/**
 * Main-thread client that drives a Dedicated Worker running `attachWarpOcrWorkerHost`.
 * Guarantees 0 ms main-thread blocking and zero-copy ImageBitmap transfer.
 */
export async function createWorkerOcr(
  worker: Worker,
  options: Omit<WorkerOcrInitMessage, 'type' | 'id'>,
): Promise<WorkerOcrClient> {
  let nextId = 1;
  const pending = new Map<
    number,
    {
      resolve: (val: unknown) => void;
      reject: (err: Error) => void;
      onRegions?: (regions: readonly OcrRegion[]) => void;
    }
  >();

  const onMessage = (ev: MessageEvent<WorkerResponse>): void => {
    const msg = ev.data;
    const slot = pending.get(msg.id);
    if (!slot) return;
    if (msg.type === 'progress') {
      slot.onRegions?.(msg.regions);
      return;
    }
    pending.delete(msg.id);
    if (msg.type === 'error') {
      const err = new Error(msg.message);
      if (msg.name) err.name = msg.name;
      slot.reject(err);
    } else if (msg.type === 'ready') {
      slot.resolve({ backend: msg.backend, probe: msg.probe });
    } else if (msg.type === 'result') {
      slot.resolve(msg.result);
    } else {
      slot.resolve(undefined);
    }
  };
  worker.addEventListener('message', onMessage);

  const initId = nextId++;
  const initRes = await new Promise<{
    backend: WarpOcrActiveBackend;
    probe: WebGpuProbeResult | null;
  }>((resolve, reject) => {
    pending.set(initId, {
      resolve: resolve as (v: unknown) => void,
      reject,
    });
    const req: WorkerOcrInitMessage = { type: 'init', id: initId, ...options };
    worker.postMessage(req, [options.detModel, options.recModel]);
  });

  return {
    backend: initRes.backend,
    probe: initRes.probe,
    recognize(bitmap, recOpts) {
      const id = nextId++;
      return new Promise<WarpOcrResult>((resolve, reject) => {
        if (recOpts?.signal?.aborted) {
          bitmap.close();
          reject(new DOMException('WarpOCR recognition aborted', 'AbortError'));
          return;
        }
        const onAbort = (): void => {
          const abortMsg: WorkerRequest = { type: 'abort', id };
          worker.postMessage(abortMsg);
        };
        recOpts?.signal?.addEventListener('abort', onAbort, { once: true });

        pending.set(id, {
          resolve: (val) => {
            recOpts?.signal?.removeEventListener('abort', onAbort);
            resolve(val as WarpOcrResult);
          },
          reject: (err) => {
            recOpts?.signal?.removeEventListener('abort', onAbort);
            reject(err);
          },
          ...(recOpts?.onRegions ? { onRegions: recOpts.onRegions } : {}),
        });

        const req: WorkerRequest = {
          type: 'recognize',
          id,
          bitmap,
          width: bitmap.width,
          height: bitmap.height,
        };
        worker.postMessage(req, [bitmap]);
      });
    },
    async dispose() {
      const id = nextId++;
      await new Promise<void>((resolve, reject) => {
        pending.set(id, { resolve: () => resolve(), reject });
        const req: WorkerRequest = { type: 'dispose', id };
        worker.postMessage(req);
      });
      worker.removeEventListener('message', onMessage);
      worker.terminate();
    },
  };
}
