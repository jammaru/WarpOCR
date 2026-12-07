import {
  compileDetGraph,
  parseOnnxModel,
  type CompiledGraph,
  type FusedActivation,
  type ImageDataLike,
  type OnnxModel,
} from '@warpocr/core';
import { createWasmKernelInstance, WasmArena } from './kernels.ts';

function actId(act: FusedActivation): number {
  switch (act.kind) {
    case 'none':
      return 0;
    case 'relu':
      return 1;
    case 'hardswish':
      return 2;
    case 'gelu':
      return 3;
    case 'sigmoid':
      return 4;
  }
}

function erfApprox(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const poly =
    t *
    (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return s * (1 - poly * Math.exp(-a * a));
}

function applyUnary(x: number, kind: string, alpha = 1 / 6, beta = 0.5): number {
  switch (kind) {
    case 'relu':
      return x > 0 ? x : 0;
    case 'sigmoid':
      return 1 / (1 + Math.exp(-x));
    case 'hardsigmoid':
      return Math.max(0, Math.min(1, alpha * x + beta));
    case 'hardswish':
      return x * Math.max(0, Math.min(1, alpha * x + beta));
    case 'gelu':
      return 0.5 * x * (1 + erfApprox(x * Math.SQRT1_2));
    case 'erf':
      return erfApprox(x);
    default:
      return x;
  }
}

export function preprocessDetImageData(
  image: ImageDataLike,
  maxSide = 1600,
  multiple = 32,
): {
  readonly tensor: Float32Array;
  readonly width: number;
  readonly height: number;
  readonly resizedWidth: number;
  readonly resizedHeight: number;
} {
  const { width: srcW, height: srcH, data } = image;
  const maxDim = Math.max(srcW, srcH);
  const scale = maxDim > maxSide ? maxSide / maxDim : 1;
  const resizedW = Math.max(1, Math.round(srcW * scale));
  const resizedH = Math.max(1, Math.round(srcH * scale));
  const padW = Math.max(multiple, Math.ceil(resizedW / multiple) * multiple);
  const padH = Math.max(multiple, Math.ceil(resizedH / multiple) * multiple);

  const tensor = new Float32Array(3 * padH * padW);
  const mean = [0.485, 0.456, 0.406];
  const invStd = [1 / 0.229, 1 / 0.224, 1 / 0.225];
  const plane = padH * padW;
  // Pre-fill padded border with normalized black (0, 0, 0) matching PREPROCESS_DET_WGSL
  for (let c = 0; c < 3; c += 1) {
    tensor.fill(-mean[c]! * invStd[c]!, c * plane, (c + 1) * plane);
  }
  const rx = srcW / resizedW;
  const ry = srcH / resizedH;

  for (let y = 0; y < resizedH; y += 1) {
    const sy = Math.max(0, Math.min(srcH - 1, (y + 0.5) * ry - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const rowOff = y * padW;

    for (let x = 0; x < resizedW; x += 1) {
      const sx = Math.max(0, Math.min(srcW - 1, (x + 0.5) * rx - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const idx = rowOff + x;
      for (let c = 0; c < 3; c += 1) {
        const v =
          (data[i00 + c]! * w00 +
            data[i10 + c]! * w10 +
            data[i01 + c]! * w01 +
            data[i11 + c]! * w11) /
          255;
        tensor[c * plane + idx] = (v - mean[c]!) * invStd[c]!;
      }
    }
  }

  return { tensor, width: padW, height: padH, resizedWidth: resizedW, resizedHeight: resizedH };
}

export class WasmDetSession {
  readonly #model: OnnxModel;
  readonly #arena: WasmArena;
  readonly #weights = new Map<string, number>();
  readonly #scratchMark: number;
  #compiled: CompiledGraph | null = null;
  #compiledKey = '';
  #slotPtrs: number[] = [];
  #inputPtr = 0;

  private constructor(model: OnnxModel, arena: WasmArena) {
    this.#model = model;
    this.#arena = arena;
    for (const [name, tensor] of model.graph.initializers) {
      const f32 =
        tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
      this.#weights.set(name, arena.uploadF32(f32));
    }
    this.#scratchMark = arena.mark();
  }

  static async create(onnxBytes: ArrayBuffer | Uint8Array): Promise<WasmDetSession> {
    const model = parseOnnxModel(onnxBytes);
    const exports = await createWasmKernelInstance();
    return new WasmDetSession(model, new WasmArena(exports));
  }

  #ensureCompiled(h: number, w: number): CompiledGraph {
    const key = `${String(h)}x${String(w)}`;
    if (this.#compiled && this.#compiledKey === key) return this.#compiled;

    this.#arena.reset(this.#scratchMark);
    const compiled = compileDetGraph(this.#model.graph, [1, 3, h, w]);
    this.#inputPtr = this.#arena.allocF32(3 * h * w);
    this.#slotPtrs = compiled.slotSizes.map((sz) => this.#arena.allocF32(sz));
    this.#compiled = compiled;
    this.#compiledKey = key;
    return compiled;
  }

  #getPtr(compiled: CompiledGraph, name: string): number {
    if (name === compiled.inputName) return this.#inputPtr;
    const wPtr = this.#weights.get(name);
    if (wPtr !== undefined) return wPtr;
    const meta = compiled.tensors.get(name);
    if (!meta || meta.slot < 0) throw new Error(`Missing WASM tensor: ${name}`);
    return this.#slotPtrs[meta.slot]!;
  }

  runTensor(
    input: Float32Array,
    height: number,
    width: number,
  ): { readonly data: Float32Array; readonly height: number; readonly width: number } {
    const compiled = this.#ensureCompiled(height, width);
    const ex = this.#arena.exports;
    this.#arena.viewF32(this.#inputPtr, input.length).set(input);

    for (const op of compiled.ops) {
      const outPtr = this.#getPtr(compiled, op.output);
      const outShape = compiled.tensors.get(op.output)!.shape;
      const outLen = outShape[0]! * outShape[1]! * outShape[2]! * outShape[3]!;

      switch (op.op) {
        case 'conv2d': {
          const inPtr = this.#getPtr(compiled, op.input);
          const inShape = compiled.tensors.get(op.input)!.shape;
          const wPtr = this.#getPtr(compiled, op.weight);
          const wDims = compiled.initializers.get(op.weight)!.dims;
          const kh = wDims[2]!;
          const kw = wDims[3]!;
          const bPtr = op.bias ? this.#getPtr(compiled, op.bias) : 0;
          const [inC, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outC, outH, outW] = [outShape[1]!, outShape[2]!, outShape[3]!];
          const [sh, sw] = op.strides;
          const [pt, pl] = op.pads;
          const [dh, dw] = op.dilations;
          const is1x1 =
            kh === 1 && kw === 1 && sh === 1 && sw === 1 && pt === 0 && pl === 0 && op.group === 1;
          if (is1x1) {
            ex.conv1x1_nchw_f32(
              inPtr,
              wPtr,
              bPtr,
              outPtr,
              1,
              inC,
              outC,
              outH * outW,
              op.bias ? 1 : 0,
              actId(op.activation),
            );
          } else {
            ex.conv2d_nchw_f32(
              inPtr,
              wPtr,
              bPtr,
              outPtr,
              1,
              inC,
              inH,
              inW,
              outC,
              outH,
              outW,
              kh,
              kw,
              sh,
              sw,
              pt,
              pl,
              dh,
              dw,
              op.group,
              op.bias ? 1 : 0,
              actId(op.activation),
            );
          }
          break;
        }
        case 'convTranspose2d': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [inC, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outC, outH, outW] = [outShape[1]!, outShape[2]!, outShape[3]!];
          const wDims = compiled.initializers.get(op.weight)!.dims;
          const kh = wDims[2]!;
          const kw = wDims[3]!;
          const [sh, sw] = op.strides;
          const [pt, pl] = op.pads;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), inC * inH * inW);
          const wView = this.#arena.viewF32(
            this.#getPtr(compiled, op.weight),
            wDims[0]! * wDims[1]! * kh * kw,
          );
          const bView = op.bias ? this.#arena.viewF32(this.#getPtr(compiled, op.bias), outC) : null;
          const outView = this.#arena.viewF32(outPtr, outLen);
          for (let oc = 0; oc < outC; oc += 1) {
            const bval = bView ? bView[oc]! : 0;
            outView.fill(bval, oc * outH * outW, (oc + 1) * outH * outW);
          }
          for (let ic = 0; ic < inC; ic += 1) {
            for (let iy = 0; iy < inH; iy += 1) {
              for (let ix = 0; ix < inW; ix += 1) {
                const iv = inView[(ic * inH + iy) * inW + ix]!;
                if (iv === 0) continue;
                for (let oc = 0; oc < outC; oc += 1) {
                  const wBase = (ic * outC + oc) * kh * kw;
                  for (let ky = 0; ky < kh; ky += 1) {
                    const oy = iy * sh + ky - pt;
                    if (oy < 0 || oy >= outH) continue;
                    for (let kx = 0; kx < kw; kx += 1) {
                      const ox = ix * sw + kx - pl;
                      if (ox < 0 || ox >= outW) continue;
                      const oi = (oc * outH + oy) * outW + ox;
                      outView[oi] = outView[oi]! + iv * wView[wBase + ky * kw + kx]!;
                    }
                  }
                }
              }
            }
          }
          if (op.activation.kind !== 'none') {
            const alpha = op.activation.kind === 'hardswish' ? op.activation.alpha : 1 / 6;
            const beta = op.activation.kind === 'hardswish' ? op.activation.beta : 0.5;
            for (let i = 0; i < outLen; i += 1) {
              outView[i] = applyUnary(outView[i]!, op.activation.kind, alpha, beta);
            }
          }
          break;
        }
        case 'maxPool2d': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [inC, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outH, outW] = [outShape[2]!, outShape[3]!];
          const [kh, kw] = op.kernel;
          const [sh, sw] = op.strides;
          const [pt, pl] = op.pads;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), inC * inH * inW);
          const outView = this.#arena.viewF32(outPtr, outLen);
          for (let c = 0; c < inC; c += 1) {
            for (let oy = 0; oy < outH; oy += 1) {
              for (let ox = 0; ox < outW; ox += 1) {
                let best = -Infinity;
                for (let ky = 0; ky < kh; ky += 1) {
                  const iy = oy * sh + ky - pt;
                  if (iy < 0 || iy >= inH) continue;
                  for (let kx = 0; kx < kw; kx += 1) {
                    const ix = ox * sw + kx - pl;
                    if (ix < 0 || ix >= inW) continue;
                    const v = inView[(c * inH + iy) * inW + ix]!;
                    if (v > best) best = v;
                  }
                }
                outView[(c * outH + oy) * outW + ox] = best;
              }
            }
          }
          break;
        }
        case 'globalAvgPool': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const inC = inShape[1]!;
          const hw = inShape[2]! * inShape[3]!;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), inC * hw);
          const outView = this.#arena.viewF32(outPtr, outLen);
          for (let c = 0; c < inC; c += 1) {
            let s = 0;
            const base = c * hw;
            for (let i = 0; i < hw; i += 1) s += inView[base + i]!;
            outView[c] = s / hw;
          }
          break;
        }
        case 'resizeNearest': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [cN, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outH, outW] = [outShape[2]!, outShape[3]!];
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), cN * inH * inW);
          const outView = this.#arena.viewF32(outPtr, outLen);
          for (let c = 0; c < cN; c += 1) {
            for (let oy = 0; oy < outH; oy += 1) {
              const iy = Math.min(inH - 1, Math.floor(oy / op.scaleH));
              for (let ox = 0; ox < outW; ox += 1) {
                const ix = Math.min(inW - 1, Math.floor(ox / op.scaleW));
                outView[(c * outH + oy) * outW + ox] = inView[(c * inH + iy) * inW + ix]!;
              }
            }
          }
          break;
        }
        case 'concat': {
          const outView = this.#arena.viewF32(outPtr, outLen);
          let off = 0;
          for (const inpName of op.inputs) {
            const s = compiled.tensors.get(inpName)!.shape;
            const len = s[0]! * s[1]! * s[2]! * s[3]!;
            const v = this.#arena.viewF32(this.#getPtr(compiled, inpName), len);
            outView.set(v, off);
            off += len;
          }
          break;
        }
        case 'binary': {
          const aShape = compiled.tensors.get(op.a)!.shape;
          const bShape = compiled.tensors.get(op.b)!.shape;
          const aLen = aShape[0]! * aShape[1]! * aShape[2]! * aShape[3]!;
          const bLen = bShape[0]! * bShape[1]! * bShape[2]! * bShape[3]!;
          const aView = this.#arena.viewF32(this.#getPtr(compiled, op.a), aLen);
          const bView = this.#arena.viewF32(this.#getPtr(compiled, op.b), bLen);
          const outView = this.#arena.viewF32(outPtr, outLen);
          if (aLen === outLen && bLen === outLen) {
            if (op.kind === 'add') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! + bView[i]!;
            } else if (op.kind === 'mul') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! * bView[i]!;
            } else {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! / bView[i]!;
            }
            break;
          }
          if (aLen === outLen && bShape[1] === outShape[1] && bShape[2] === 1 && bShape[3] === 1) {
            const C = outShape[1]!;
            const hw = outShape[2]! * outShape[3]!;
            for (let c = 0; c < C; c += 1) {
              const bv = bView[c]!;
              const base = c * hw;
              if (op.kind === 'mul') {
                for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! * bv;
              } else if (op.kind === 'add') {
                for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! + bv;
              } else {
                for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! / bv;
              }
            }
            break;
          }
          const [oC, oH, oW] = [outShape[1]!, outShape[2]!, outShape[3]!];
          for (let c = 0; c < oC; c += 1) {
            const ac = aShape[1]! === 1 ? 0 : c;
            const bc = bShape[1]! === 1 ? 0 : c;
            for (let y = 0; y < oH; y += 1) {
              const ay = aShape[2]! === 1 ? 0 : y;
              const by = bShape[2]! === 1 ? 0 : y;
              for (let x = 0; x < oW; x += 1) {
                const ax = aShape[3]! === 1 ? 0 : x;
                const bx = bShape[3]! === 1 ? 0 : x;
                const av = aView[(ac * aShape[2]! + ay) * aShape[3]! + ax]!;
                const bv = bView[(bc * bShape[2]! + by) * bShape[3]! + bx]!;
                outView[(c * oH + y) * oW + x] =
                  op.kind === 'add' ? av + bv : op.kind === 'mul' ? av * bv : av / bv;
              }
            }
          }
          break;
        }
        case 'unary': {
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), outLen);
          const outView = this.#arena.viewF32(outPtr, outLen);
          for (let i = 0; i < outLen; i += 1) {
            outView[i] = applyUnary(inView[i]!, op.kind, op.alpha, op.beta);
          }
          break;
        }
      }
    }

    const outMeta = compiled.tensors.get(compiled.outputName)!;
    const outH = outMeta.shape[2]!;
    const outW = outMeta.shape[3]!;
    const outPtr = this.#getPtr(compiled, compiled.outputName);
    const data = new Float32Array(this.#arena.viewF32(outPtr, outH * outW));
    return { data, height: outH, width: outW };
  }

  runImageData(
    image: ImageDataLike,
    maxSide = 1600,
    multiple = 32,
  ): {
    readonly data: Float32Array;
    readonly height: number;
    readonly width: number;
    readonly resizedWidth: number;
    readonly resizedHeight: number;
  } {
    const prep = preprocessDetImageData(image, maxSide, multiple);
    const res = this.runTensor(prep.tensor, prep.height, prep.width);
    return {
      ...res,
      resizedWidth: prep.resizedWidth,
      resizedHeight: prep.resizedHeight,
    };
  }
}
