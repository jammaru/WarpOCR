import {
  probeWebGpuHardware,
  WasmDetSession,
  WasmRecSession,
  WebGpuDetSession,
  WebGpuRecSession,
  type WebGpuProbeResult,
} from 'warpocr';

export interface SakuttoOcrTensor {
  readonly data: Float32Array;
  readonly dims: readonly [1, 3, number, number];
}

export interface SakuttoProbabilityMap {
  readonly data: ArrayLike<number>;
  readonly width: number;
  readonly height: number;
}

export interface SakuttoCtcOutput {
  readonly data: ArrayLike<number>;
  readonly dims: readonly number[];
}

export interface SakuttoOcrRunner {
  readonly backend: 'webgpu' | 'wasm';
  readonly probe: WebGpuProbeResult | null;
  readonly detect: (
    input: SakuttoOcrTensor,
    signal?: AbortSignal,
  ) => Promise<SakuttoProbabilityMap>;
  readonly recognize: (input: SakuttoOcrTensor, signal?: AbortSignal) => Promise<SakuttoCtcOutput>;
  readonly dispose: () => void;
}

export interface CreateSakuttoRunnerOptions {
  readonly detModel: ArrayBuffer | Uint8Array;
  readonly recModel: ArrayBuffer | Uint8Array;
  readonly backend?: 'auto' | 'webgpu' | 'wasm';
  readonly numClasses?: number;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('OCR aborted', 'AbortError');
  }
}

/**
 * Reconstructs sparse [1, T, numClasses] probability array from WarpOCR's compact
 * GPU/WASM Fused CTC ArgMax output so existing Sakutto `decodeCtc` consumers work unchanged.
 */
function expandCompactCtc(
  classIds: Uint32Array,
  probs: Float32Array,
  timeSteps: number,
  numClasses: number,
): SakuttoCtcOutput {
  const data = new Float32Array(timeSteps * numClasses);
  for (let t = 0; t < timeSteps; t += 1) {
    const cls = classIds[t]!;
    if (cls < numClasses) {
      data[t * numClasses + cls] = probs[t]!;
    }
  }
  return { data, dims: [1, timeSteps, numClasses] };
}

/**
 * Creates a drop-in Sakutto `OcrRunner` backed by WarpOCR (zero `onnxruntime-web`).
 * Automatically uses WebGPU after verifying the `<30ms` hardware truth probe, and falls
 * back seamlessly to the 9.3 KB Rust WASM-SIMD engine when WebGPU is unavailable.
 */
export async function createSakuttoOcrRunner(
  options: CreateSakuttoRunnerOptions,
): Promise<SakuttoOcrRunner> {
  const pref = options.backend ?? 'auto';
  const numClasses = options.numClasses ?? 18_710;

  let probe: WebGpuProbeResult | null = null;
  if (pref !== 'wasm' && typeof navigator !== 'undefined' && navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter) {
      const device = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: Math.min(
            adapter.limits.maxStorageBufferBindingSize,
            512 * 1024 * 1024,
          ),
          maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
        },
      });
      probe = await probeWebGpuHardware(adapter, device);
      if (probe.ok) {
        const [det, rec] = await Promise.all([
          WebGpuDetSession.create(device, options.detModel),
          WebGpuRecSession.create(device, options.recModel),
        ]);
        return {
          backend: 'webgpu',
          probe,
          async detect(input, signal) {
            throwIfAborted(signal);
            const [, , h, w] = input.dims;
            const res = await det.runTensor(input.data, h, w);
            throwIfAborted(signal);
            return { data: res.data, width: res.width, height: res.height };
          },
          async recognize(input, signal) {
            throwIfAborted(signal);
            const [, , , w] = input.dims;
            const res = await rec.runTensor(input.data, 1, w);
            throwIfAborted(signal);
            return expandCompactCtc(res.classIds, res.probs, res.timeSteps, numClasses);
          },
          dispose() {
            det.dispose();
            rec.dispose();
            device.destroy();
          },
        };
      }
      device.destroy();
      if (pref === 'webgpu') {
        throw new Error(`WebGPU hardware truth probe failed: ${probe.reason ?? 'unknown'}`);
      }
    }
  }

  if (pref === 'webgpu') {
    throw new Error('WebGPU is not available in this environment');
  }

  const [det, rec] = await Promise.all([
    WasmDetSession.create(options.detModel),
    WasmRecSession.create(options.recModel),
  ]);
  return {
    backend: 'wasm',
    probe,
    detect(input, signal) {
      throwIfAborted(signal);
      const [, , h, w] = input.dims;
      const res = det.runTensor(input.data, h, w);
      return Promise.resolve({ data: res.data, width: res.width, height: res.height });
    },
    recognize(input, signal) {
      throwIfAborted(signal);
      const [, , , w] = input.dims;
      const res = rec.runTensor(input.data, 1, w);
      return Promise.resolve(expandCompactCtc(res.classIds, res.probs, res.timeSteps, numClasses));
    },
    dispose() {
      // WASM linear memory reclaimed on GC
    },
  };
}
