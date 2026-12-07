import { WASM_KERNELS_BASE64 } from './wasm-bytes.ts';

export interface WasmKernelExports {
  readonly memory: WebAssembly.Memory;
  warp_heap_init(): number;
  warp_alloc(bytes: number): number;
  warp_heap_reset(mark: number): void;
  conv1x1_nchw_f32(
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
  fused_ctc_argmax_f32(
    feat: number,
    weight: number,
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

let cachedModulePromise: Promise<WebAssembly.Module> | null = null;

export async function createWasmKernelInstance(): Promise<WasmKernelExports> {
  if (!cachedModulePromise) {
    cachedModulePromise = WebAssembly.compile(decodeBase64(WASM_KERNELS_BASE64));
  }
  const mod = await cachedModulePromise;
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
