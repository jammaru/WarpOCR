import { WASM_KERNELS_FIXED_BASE64, WASM_KERNELS_RELAXED_GZIP_BASE64 } from './wasm-bytes.ts';

export type WasmSimdVariant = 'fixed' | 'relaxed';
export type WasmSimdPreference = 'auto' | WasmSimdVariant;

export interface WasmKernelExports {
  readonly memory: WebAssembly.Memory;
  warp_heap_init(): number;
  warp_alloc(bytes: number): number;
  warp_heap_reset(mark: number): void;
  conv1x1_packed_nchw_f32(
    inp: number,
    weight: number,
    bias: number,
    out: number,
    batch: number,
    inC: number,
    outC: number,
    spatial: number,
    hasBias: number,
    act: number,
    scratch: number,
  ): void;
  conv2d_nchw_f32(
    inp: number,
    weight: number,
    bias: number,
    out: number,
    batch: number,
    inC: number,
    inH: number,
    inW: number,
    outC: number,
    outH: number,
    outW: number,
    kh: number,
    kw: number,
    sh: number,
    sw: number,
    ph: number,
    pw: number,
    dh: number,
    dw: number,
    groups: number,
    hasBias: number,
    act: number,
  ): void;
  global_avg_pool_f32(inp: number, out: number, planes: number, hw: number): void;
  transpose_f32(
    inp: number,
    out: number,
    rank: number,
    d0: number,
    d1: number,
    d2: number,
    d3: number,
    d4: number,
    p0: number,
    p1: number,
    p2: number,
    p3: number,
    p4: number,
  ): void;
  layer_norm_f32(
    inp: number,
    gamma: number,
    beta: number,
    out: number,
    rows: number,
    dim: number,
    eps: number,
  ): void;
  softmax_last_f32(inp: number, out: number, rows: number, dim: number): void;
  avg_pool2d_f32(
    inp: number,
    out: number,
    batchC: number,
    inH: number,
    inW: number,
    outH: number,
    outW: number,
    kh: number,
    kw: number,
    sh: number,
    sw: number,
    pt: number,
    pl: number,
  ): void;
  conv2d_packed_nchw_f32(
    inp: number,
    weight: number,
    bias: number,
    out: number,
    batch: number,
    inC: number,
    inH: number,
    inW: number,
    outC: number,
    outH: number,
    outW: number,
    kh: number,
    kw: number,
    sh: number,
    sw: number,
    ph: number,
    pw: number,
    hasBias: number,
    act: number,
    inputScratch: number,
    weightScratch: number,
  ): void;
  matmul_f32(
    a: number,
    b: number,
    out: number,
    batch: number,
    bHasBatch: number,
    m: number,
    k: number,
    n: number,
  ): void;
  pack_b4_f32(src: number, dst: number, k: number, n: number): void;
  fused_ctc_argmax_packed_f32(
    feat: number,
    packedWeight: number,
    bias: number,
    outIds: number,
    outProbs: number,
    logitsScratch: number,
    bt: number,
    hidden: number,
    numClasses: number,
  ): void;
  unary_f32(inp: number, out: number, len: number, kind: number, alpha: number, beta: number): void;
  binary_same_f32(a: number, b: number, out: number, len: number, kind: number): void;
  binary_scalar_f32(a: number, bval: number, out: number, len: number, kind: number): void;
  binary_ch_f32(
    a: number,
    b: number,
    out: number,
    batch: number,
    channels: number,
    hw: number,
    bHasBatch: number,
    kind: number,
  ): void;
  conv_transpose2d_f32(
    inp: number,
    weight: number,
    bias: number,
    out: number,
    inC: number,
    inH: number,
    inW: number,
    outC: number,
    outH: number,
    outW: number,
    kh: number,
    kw: number,
    sh: number,
    sw: number,
    pt: number,
    pl: number,
    hasBias: number,
    act: number,
  ): void;
  resize_nearest_f32(
    inp: number,
    out: number,
    channels: number,
    inH: number,
    inW: number,
    outH: number,
    outW: number,
  ): void;
  max_pool2d_f32(
    inp: number,
    out: number,
    batchC: number,
    inH: number,
    inW: number,
    outH: number,
    outW: number,
    kh: number,
    kw: number,
    sh: number,
    sw: number,
    pt: number,
    pl: number,
  ): void;
}

function decodeBase64(b64: string): Uint8Array<ArrayBuffer> {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(new ArrayBuffer(bin.length));
    for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
    return out;
  }
  const buf = Buffer.from(b64, 'base64');
  const out = new Uint8Array(new ArrayBuffer(buf.byteLength));
  out.set(buf);
  return out;
}

// Minimal module whose body contains f32x4.relaxed_madd. Validating these 82
// bytes tells us whether the engine accepts relaxed-SIMD before choosing which
// embedded kernel binary to compile.
const RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02,
  0x01, 0x00, 0x0a, 0x3e, 0x01, 0x3c, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x85, 0x02,
  0x1a, 0x0b,
]);

let detectedRelaxedSimd: boolean | null = null;

export function hasRelaxedSimdSupport(): boolean {
  if (detectedRelaxedSimd === null) {
    try {
      detectedRelaxedSimd = WebAssembly.validate(RELAXED_SIMD_PROBE);
    } catch {
      detectedRelaxedSimd = false;
    }
  }
  return detectedRelaxedSimd;
}

export function resolveWasmSimdVariant(preference: WasmSimdPreference = 'auto'): WasmSimdVariant {
  if (preference !== 'auto') return preference;
  return hasRelaxedSimdSupport() ? 'relaxed' : 'fixed';
}

const cachedModulePromises = new Map<WasmSimdVariant, Promise<WebAssembly.Module>>();

async function decodeGzipBase64(b64: string): Promise<Uint8Array<ArrayBuffer>> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('DecompressionStream is required to decode the relaxed-SIMD kernel');
  }
  const stream = new Blob([decodeBase64(b64)])
    .stream()
    .pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function compileKernelModule(variant: WasmSimdVariant): Promise<WebAssembly.Module> {
  const cached = cachedModulePromises.get(variant);
  if (cached) return cached;
  const promise =
    variant === 'relaxed'
      ? decodeGzipBase64(WASM_KERNELS_RELAXED_GZIP_BASE64).then((bytes) =>
          WebAssembly.compile(bytes),
        )
      : WebAssembly.compile(decodeBase64(WASM_KERNELS_FIXED_BASE64));
  cachedModulePromises.set(variant, promise);
  promise.catch(() => cachedModulePromises.delete(variant));
  return promise;
}

export async function createWasmKernelInstance(
  preference: WasmSimdPreference = 'auto',
): Promise<WasmKernelExports> {
  let variant = resolveWasmSimdVariant(preference);
  let mod: WebAssembly.Module;
  try {
    mod = await compileKernelModule(variant);
  } catch (error) {
    if (preference !== 'auto' || variant === 'fixed') throw error;
    variant = 'fixed';
    mod = await compileKernelModule(variant);
  }
  const inst = await WebAssembly.instantiate(mod, {});
  const exports = inst.exports as unknown as WasmKernelExports;
  exports.warp_heap_init();
  return exports;
}

export class WasmArena {
  readonly exports: WasmKernelExports;

  constructor(exports: WasmKernelExports) {
    this.exports = exports;
  }

  allocF32(length: number): number {
    const ptr = this.exports.warp_alloc(Math.max(length, 1) * 4);
    if (ptr === 0) throw new Error(`WASM OOM allocating ${String(length * 4)} bytes`);
    return ptr;
  }

  allocU32(length: number): number {
    return this.allocF32(length);
  }

  uploadF32(data: Float32Array): number {
    const ptr = this.allocF32(data.length);
    new Float32Array(this.exports.memory.buffer, ptr, data.length).set(data);
    return ptr;
  }

  viewF32(ptr: number, length: number): Float32Array {
    return new Float32Array(this.exports.memory.buffer, ptr, length);
  }

  viewU32(ptr: number, length: number): Uint32Array {
    return new Uint32Array(this.exports.memory.buffer, ptr, length);
  }

  mark(): number {
    return this.exports.warp_alloc(0);
  }

  reset(mark: number): void {
    this.exports.warp_heap_reset(mark);
  }
}
