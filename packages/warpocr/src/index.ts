import {
  decodeCtcIndices,
  extractDbBoxes,
  orderOcrRegions,
  parseDictionary,
  planWidthBuckets,
  type DbPostProcessOptions,
  type OcrRegion,
  type OcrResult,
} from '@warpocr/core';
import {
  probeWebGpuHardware,
  WebGpuDetSession,
  WebGpuRecSession,
  type WebGpuProbeResult,
} from '@warpocr/webgpu';

export * from '@warpocr/core';
export {
  probeWebGpuHardware,
  WEBGPU_BACKEND_VERSION,
  WebGpuDetSession,
  WebGpuRecSession,
} from '@warpocr/webgpu';
export type { RecCtcResult, WebGpuProbeResult } from '@warpocr/webgpu';
export { WASM_BACKEND_VERSION } from '@warpocr/wasm';
export { OpfsModelStore } from './store/opfs.ts';
export type { ModelStore } from './store/opfs.ts';

export interface CreateOcrOptions {
  /** Pre-loaded detection ONNX model bytes (air-gapped / strict-CSP mode). */
  readonly detModel: ArrayBuffer | Uint8Array;
  /** Pre-loaded recognition ONNX model bytes (air-gapped / strict-CSP mode). */
  readonly recModel: ArrayBuffer | Uint8Array;
  /** Character dictionary string (one char per line) or pre-parsed array. */
  readonly dictionary: string | readonly string[];
  /** Maximum side length for detection resize (default: 1600). */
  readonly detMaxSide?: number;
  /** Max batch size per width bucket for recognition (default: 16). */
  readonly maxBatch?: number;
  /** Optional DB post-processing tuning. */
  readonly detection?: DbPostProcessOptions;
  /** Optional existing WebGPU device. */
  readonly device?: GPUDevice;
}

export interface RecognizeOptions {
  readonly signal?: AbortSignal;
  readonly onRegions?: (regions: readonly OcrRegion[]) => void;
}

export interface WarpOcrTimings {
  readonly detMs: number;
  readonly dbMs: number;
  readonly recMs: number;
  readonly totalMs: number;
  readonly totalReadbackBytes: number;
  readonly boxCount: number;
  readonly bucketCount: number;
}

export interface WarpOcrResult extends OcrResult {
  readonly timings: WarpOcrTimings;
}

export interface WarpOcrEngine {
  readonly backend: 'webgpu';
  readonly probe: WebGpuProbeResult;
  recognize(
    source: GPUCopyExternalImageSource,
    width: number,
    height: number,
    options?: RecognizeOptions,
  ): Promise<WarpOcrResult>;
  dispose(): void;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('WarpOCR recognition aborted', 'AbortError');
  }
}

export async function createOcr(options: CreateOcrOptions): Promise<WarpOcrEngine> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error('WebGPU is not available in this environment');
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter available');

  const ownsDevice = !options.device;
  const device =
    options.device ??
    (await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(
          adapter.limits.maxStorageBufferBindingSize,
          512 * 1024 * 1024,
        ),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
      },
    }));

  const probe = await probeWebGpuHardware(adapter, device);
  if (!probe.ok) {
    if (ownsDevice) device.destroy();
    throw new Error(`WebGPU hardware truth probe failed: ${probe.reason ?? 'unknown'}`);
  }

  const [det, rec] = await Promise.all([
    WebGpuDetSession.create(device, options.detModel),
    WebGpuRecSession.create(device, options.recModel),
  ]);

  const dictionary =
    typeof options.dictionary === 'string'
      ? parseDictionary(options.dictionary)
      : options.dictionary;
  const detMaxSide = options.detMaxSide ?? 1600;
  const maxBatch = options.maxBatch ?? 16;

  return {
    backend: 'webgpu',
    probe,
    async recognize(source, width, height, recOpts) {
      const tStart = performance.now();
      throwIfAborted(recOpts?.signal);

      // Stage 1: Zero-Copy GPU Upload + Preprocess + Detection
      const tDet0 = performance.now();
      const detRes = await det.runTexture(source, width, height, detMaxSide, 32);
      const detMs = performance.now() - tDet0;

      try {
        throwIfAborted(recOpts?.signal);

        // Stage 2: Fast typed-array DB Post-Processing
        const tDb0 = performance.now();
        const boxes = extractDbBoxes(
          detRes.data,
          detRes.width,
          detRes.height,
          detRes.resizedWidth,
          detRes.resizedHeight,
          width,
          height,
          options.detection,
        );
        const dbMs = performance.now() - tDb0;

        if (boxes.length === 0) {
          return {
            text: '',
            regions: [],
            timings: {
              detMs: Number(detMs.toFixed(1)),
              dbMs: Number(dbMs.toFixed(1)),
              recMs: 0,
              totalMs: Number((performance.now() - tStart).toFixed(1)),
              totalReadbackBytes: detRes.data.byteLength,
              boxCount: 0,
              bucketCount: 0,
            },
          };
        }

        // Stage 3: Width-Bucketed Zero-Copy GPU Perspective Warp + Batched Rec + Fused CTC ArgMax
        const tRec0 = performance.now();
        const buckets = planWidthBuckets(boxes, 48, 4096, maxBatch);
        const regions: OcrRegion[] = [];
        let recReadbackBytes = 0;

        for (const bucket of buckets) {
          throwIfAborted(recOpts?.signal);
          const ctc = await rec.warpAndRecognize(
            detRes.texture,
            width,
            height,
            bucket.items,
            bucket.bucketWidth,
          );
          recReadbackBytes += ctc.readbackBytes;

          for (let i = 0; i < bucket.items.length; i += 1) {
            const item = bucket.items[i]!;
            const decoded = decodeCtcIndices(
              ctc.classIds,
              ctc.probs,
              i * ctc.timeSteps,
              ctc.timeSteps,
              dictionary,
              true,
            );
            regions.push({
              quad: item.quad,
              text: decoded.text,
              confidence: decoded.confidence,
              vertical: item.vertical,
            });
          }
          recOpts?.onRegions?.(regions);
        }
        const recMs = performance.now() - tRec0;

        const ordered = orderOcrRegions(regions);
        return {
          text: ordered.map((r) => r.text).join('\n'),
          regions: ordered,
          timings: {
            detMs: Number(detMs.toFixed(1)),
            dbMs: Number(dbMs.toFixed(1)),
            recMs: Number(recMs.toFixed(1)),
            totalMs: Number((performance.now() - tStart).toFixed(1)),
            totalReadbackBytes: detRes.data.byteLength + recReadbackBytes,
            boxCount: boxes.length,
            bucketCount: buckets.length,
          },
        };
      } finally {
        detRes.texture.destroy();
      }
    },
    dispose() {
      det.dispose();
      rec.dispose();
      if (ownsDevice) device.destroy();
    },
  };
}
