import {
  decodeCtcIndices,
  extractDbBoxes,
  orderOcrRegions,
  parseDictionary,
  planWidthBuckets,
  type DbPostProcessOptions,
  type ImageDataLike,
  type OcrRegion,
  type OcrResult,
} from '@warpocr/core';
import {
  probeWebGpuHardware,
  WebGpuDetSession,
  WebGpuRecSession,
  type WebGpuProbeResult,
} from '@warpocr/webgpu';
import { WasmDetSession, WasmRecSession, type WasmSimdPreference } from '@warpocr/wasm';

export * from '@warpocr/core';
export {
  probeWebGpuHardware,
  WEBGPU_BACKEND_VERSION,
  WebGpuDetSession,
  WebGpuRecSession,
} from '@warpocr/webgpu';
export type { RecCtcResult, WebGpuProbeResult } from '@warpocr/webgpu';
export {
  createWasmKernelInstance,
  preprocessDetImageData,
  WASM_BACKEND_VERSION,
  WasmArena,
  WasmDetSession,
  WasmRecSession,
  warpPackImageData,
} from '@warpocr/wasm';
export type {
  WasmKernelExports,
  WasmRecResult,
  WasmSimdPreference,
  WasmSimdVariant,
} from '@warpocr/wasm';
export { OpfsModelStore } from './store/opfs.ts';
export type { ModelStore } from './store/opfs.ts';
export { attachWarpOcrWorkerHost, createWorkerOcr } from './worker.ts';
export type { WorkerOcrClient, WorkerOcrInitMessage } from './worker.ts';

export type WarpOcrBackendPreference = 'auto' | 'webgpu' | 'wasm';
export type WarpOcrActiveBackend = 'webgpu' | 'wasm';

export interface CreateOcrOptions {
  /** Pre-loaded detection ONNX model bytes (air-gapped / strict-CSP mode). */
  readonly detModel: ArrayBuffer | Uint8Array;
  /** Pre-loaded recognition ONNX model bytes (air-gapped / strict-CSP mode). */
  readonly recModel: ArrayBuffer | Uint8Array;
  /** Character dictionary string (one char per line) or pre-parsed array. */
  readonly dictionary: string | readonly string[];
  /** Backend preference (default: 'auto' — WebGPU with truth probe, automatic WASM-SIMD fallback). */
  readonly backend?: WarpOcrBackendPreference;
  /** Maximum side length for detection resize (default: 1600). */
  readonly detMaxSide?: number;
  /** Max batch size per width bucket for recognition (default: 16). */
  readonly maxBatch?: number;
  /** Optional DB post-processing tuning. */
  readonly detection?: DbPostProcessOptions;
  /** Optional existing WebGPU device. */
  readonly device?: GPUDevice;
  /** CPU kernel SIMD selection (default: 'auto' probes relaxed-SIMD and falls back to fixed SIMD128). */
  readonly wasmSimd?: WasmSimdPreference;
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
  readonly backend: WarpOcrActiveBackend;
  readonly probe: WebGpuProbeResult | null;
  recognize(
    source: GPUCopyExternalImageSource,
    width: number,
    height: number,
    options?: RecognizeOptions,
  ): Promise<WarpOcrResult>;
  recognizeImageData(image: ImageDataLike, options?: RecognizeOptions): Promise<WarpOcrResult>;
  dispose(): void;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('WarpOCR recognition aborted', 'AbortError');
  }
}

function imageSourceToImageData(
  source: GPUCopyExternalImageSource,
  width: number,
  height: number,
): ImageDataLike {
  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to create 2D OffscreenCanvas context for WASM fallback');
    ctx.drawImage(source as CanvasImageSource, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height);
  }
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to create 2D canvas context for WASM fallback');
    ctx.drawImage(source as CanvasImageSource, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height);
  }
  throw new Error('Cannot extract ImageData from GPUCopyExternalImageSource in this environment');
}

async function createWasmEngine(
  options: CreateOcrOptions,
  probe: WebGpuProbeResult | null,
): Promise<WarpOcrEngine> {
  const [det, rec] = await Promise.all([
    WasmDetSession.create(options.detModel, options.wasmSimd ?? 'auto'),
    WasmRecSession.create(options.recModel, options.wasmSimd ?? 'auto'),
  ]);
  const dictionary =
    typeof options.dictionary === 'string'
      ? parseDictionary(options.dictionary)
      : options.dictionary;
  const detMaxSide = options.detMaxSide ?? 1600;
  const maxBatch = options.maxBatch ?? 8;

  const runOnImageData = (image: ImageDataLike, recOpts?: RecognizeOptions): WarpOcrResult => {
    const tStart = performance.now();
    throwIfAborted(recOpts?.signal);

    const tDet0 = performance.now();
    const detRes = det.runImageData(image, detMaxSide, 32);
    const detMs = performance.now() - tDet0;
    throwIfAborted(recOpts?.signal);

    const tDb0 = performance.now();
    const boxes = extractDbBoxes(
      detRes.data,
      detRes.width,
      detRes.height,
      detRes.resizedWidth,
      detRes.resizedHeight,
      image.width,
      image.height,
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
          totalReadbackBytes: 0,
          boxCount: 0,
          bucketCount: 0,
        },
      };
    }

    const tRec0 = performance.now();
    const buckets = planWidthBuckets(boxes, 48, 4096, maxBatch);
    const regions: OcrRegion[] = [];

    for (const bucket of buckets) {
      throwIfAborted(recOpts?.signal);
      const ctc = rec.warpAndRecognize(image, bucket.items, bucket.bucketWidth);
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
          symbolScores: decoded.symbolScores,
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
        totalReadbackBytes: 0,
        boxCount: boxes.length,
        bucketCount: buckets.length,
      },
    };
  };

  return {
    backend: 'wasm',
    probe,
    recognize(source, width, height, recOpts) {
      const image = imageSourceToImageData(source, width, height);
      return Promise.resolve(runOnImageData(image, recOpts));
    },
    recognizeImageData(image, recOpts) {
      return Promise.resolve(runOnImageData(image, recOpts));
    },
    dispose() {
      // WASM linear memory is reclaimed by GC when session is dropped
    },
  };
}

export async function createOcr(options: CreateOcrOptions): Promise<WarpOcrEngine> {
  const pref = options.backend ?? 'auto';
  if (pref === 'wasm') {
    return createWasmEngine(options, null);
  }

  let probe: WebGpuProbeResult | null = null;
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter) {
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

      probe = await probeWebGpuHardware(adapter, device);
      if (probe.ok) {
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

        const runTextureSource = async (
          source: GPUCopyExternalImageSource,
          width: number,
          height: number,
          recOpts?: RecognizeOptions,
        ): Promise<WarpOcrResult> => {
          const tStart = performance.now();
          throwIfAborted(recOpts?.signal);

          const tDet0 = performance.now();
          const detRes = await det.runTexture(source, width, height, detMaxSide, 32);
          const detMs = performance.now() - tDet0;

          try {
            throwIfAborted(recOpts?.signal);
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
                  symbolScores: decoded.symbolScores,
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
        };

        return {
          backend: 'webgpu',
          probe,
          recognize: runTextureSource,
          async recognizeImageData(image, recOpts) {
            const imgData = new ImageData(
              new Uint8ClampedArray(image.data),
              image.width,
              image.height,
            );
            const bitmap = await createImageBitmap(imgData);
            try {
              return await runTextureSource(bitmap, image.width, image.height, recOpts);
            } finally {
              bitmap.close();
            }
          },
          dispose() {
            det.dispose();
            rec.dispose();
            if (ownsDevice) device.destroy();
          },
        };
      }
      if (ownsDevice) device.destroy();
      if (pref === 'webgpu') {
        throw new Error(`WebGPU hardware truth probe failed: ${probe.reason ?? 'unknown'}`);
      }
    }
  }

  if (pref === 'webgpu') {
    throw new Error('WebGPU is not available in this environment');
  }

  // Automatic, zero-config fallback to Rust WASM-SIMD (works without COOP/COEP)
  return createWasmEngine(options, probe);
}
