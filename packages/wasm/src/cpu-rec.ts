import {
  compileRecGraph,
  parseOnnxModel,
  type CompiledRecGraph,
  type FusedActivation,
  type ImageDataLike,
  type OcrQuad,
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

function numElements(shape: readonly number[]): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function warpPackImageData(
  image: ImageDataLike,
  crops: readonly {
    readonly quad: OcrQuad;
    readonly validWidth: number;
    readonly vertical: boolean;
  }[],
  bucketWidth: number,
  recHeight = 48,
): Float32Array {
  const B = crops.length;
  const out = new Float32Array(B * 3 * recHeight * bucketWidth);
  const { width: srcW, height: srcH, data } = image;
  const plane = recHeight * bucketWidth;

  for (let b = 0; b < B; b += 1) {
    const crop = crops[b]!;
    const q = crop.vertical
      ? ([crop.quad[3], crop.quad[0], crop.quad[1], crop.quad[2]] as const)
      : crop.quad;
    const validW = Math.min(bucketWidth, Math.max(1, crop.validWidth));
    const baseB = b * 3 * plane;

    for (let y = 0; y < recHeight; y += 1) {
      const v = (y + 0.5) / recHeight;
      for (let x = 0; x < validW; x += 1) {
        const u = (x + 0.5) / validW;
        const sx =
          (1 - u) * (1 - v) * q[0].x + u * (1 - v) * q[1].x + u * v * q[2].x + (1 - u) * v * q[3].x;
        const sy =
          (1 - u) * (1 - v) * q[0].y + u * (1 - v) * q[1].y + u * v * q[2].y + (1 - u) * v * q[3].y;

        const cx = Math.max(0, Math.min(srcW - 1, sx));
        const cy = Math.max(0, Math.min(srcH - 1, sy));
        const x0 = Math.floor(cx);
        const y0 = Math.floor(cy);
        const x1 = Math.min(srcW - 1, x0 + 1);
        const y1 = Math.min(srcH - 1, y0 + 1);
        const fx = cx - x0;
        const fy = cy - y0;

        const i00 = (y0 * srcW + x0) * 4;
        const i10 = (y0 * srcW + x1) * 4;
        const i01 = (y1 * srcW + x0) * 4;
        const i11 = (y1 * srcW + x1) * 4;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const idx = y * bucketWidth + x;
        for (let c = 0; c < 3; c += 1) {
          const val =
            (data[i00 + c]! * w00 +
              data[i10 + c]! * w10 +
              data[i01 + c]! * w01 +
              data[i11 + c]! * w11) /
            255;
          out[baseB + c * plane + idx] = val * 2 - 1;
        }
      }
    }
  }
  return out;
}

export interface WasmRecResult {
  readonly batch: number;
  readonly timeSteps: number;
  readonly classIds: Uint32Array;
  readonly probs: Float32Array;
}

export class WasmRecSession {
  readonly #model: OnnxModel;
  readonly #arena: WasmArena;
  readonly #baseWeights = new Map<string, number>();
  readonly #foldedWeights = new Map<string, number>();
  readonly #baseMark: number;
  #compiled: CompiledRecGraph | null = null;
  #compiledKey = '';
  #slotPtrs: number[] = [];
  #inputPtr = 0;
  #logitsScratchPtr = 0;
  #ctcIdsPtr = 0;
  #ctcProbsPtr = 0;

  private constructor(model: OnnxModel, arena: WasmArena) {
    this.#model = model;
    this.#arena = arena;
    for (const [name, tensor] of model.graph.initializers) {
      const f32 =
        tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
      this.#baseWeights.set(name, arena.uploadF32(f32));
    }
    this.#baseMark = arena.mark();
  }

  static async create(onnxBytes: ArrayBuffer | Uint8Array): Promise<WasmRecSession> {
    const model = parseOnnxModel(onnxBytes);
    const exports = await createWasmKernelInstance();
    return new WasmRecSession(model, new WasmArena(exports));
  }

  #ensureCompiled(batch: number, width: number): CompiledRecGraph {
    const key = `${String(batch)}x${String(width)}`;
    if (this.#compiled && this.#compiledKey === key) return this.#compiled;

    this.#arena.reset(this.#baseMark);
    this.#foldedWeights.clear();
    const compiled = compileRecGraph(this.#model.graph, [batch, 3, 48, width], {
      fuseCtcHead: true,
    });
    for (const [name, tensor] of compiled.initializers) {
      if (!this.#baseWeights.has(name)) {
        const f32 =
          tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
        this.#foldedWeights.set(name, this.#arena.uploadF32(f32));
      }
    }
    this.#inputPtr = this.#arena.allocF32(batch * 3 * 48 * width);
    this.#slotPtrs = compiled.slotSizes.map((sz) => this.#arena.allocF32(sz));
    this.#logitsScratchPtr = this.#arena.allocF32(compiled.numClasses);
    this.#ctcIdsPtr = this.#arena.allocU32(batch * compiled.timeSteps);
    this.#ctcProbsPtr = this.#arena.allocF32(batch * compiled.timeSteps);
    this.#compiled = compiled;
    this.#compiledKey = key;
    return compiled;
  }

  #getPtr(compiled: CompiledRecGraph, name: string): number {
    if (name === compiled.inputName) return this.#inputPtr;
    const fPtr = this.#foldedWeights.get(name);
    if (fPtr !== undefined) return fPtr;
    const wPtr = this.#baseWeights.get(name);
    if (wPtr !== undefined) return wPtr;
    const meta = compiled.tensors.get(name);
    if (!meta || meta.slot < 0) throw new Error(`Missing WASM rec tensor: ${name}`);
    return this.#slotPtrs[meta.slot]!;
  }

  runTensor(input: Float32Array, batch: number, width: number): WasmRecResult {
    const compiled = this.#ensureCompiled(batch, width);
    const ex = this.#arena.exports;
    this.#arena.viewF32(this.#inputPtr, input.length).set(input);

    for (const op of compiled.ops) {
      const outShape = compiled.tensors.get(op.output)!.shape;
      const outLen = numElements(outShape);

      switch (op.op) {
        case 'conv2d': {
          const inPtr = this.#getPtr(compiled, op.input);
          const inShape = compiled.tensors.get(op.input)!.shape;
          const wPtr = this.#getPtr(compiled, op.weight);
          const wDims = compiled.initializers.get(op.weight)!.dims;
          const kh = wDims[2]!;
          const kw = wDims[3]!;
          const bPtr = op.bias ? this.#getPtr(compiled, op.bias) : 0;
          const outPtr = this.#getPtr(compiled, op.output);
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
              inShape[0]!,
              inShape[1]!,
              outShape[1]!,
              outShape[2]! * outShape[3]!,
              op.bias ? 1 : 0,
              actId(op.activation),
            );
          } else {
            ex.conv2d_nchw_f32(
              inPtr,
              wPtr,
              bPtr,
              outPtr,
              inShape[0]!,
              inShape[1]!,
              inShape[2]!,
              inShape[3]!,
              outShape[1]!,
              outShape[2]!,
              outShape[3]!,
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
        case 'maxPool2d':
        case 'avgPool2d': {
          const isMax = op.op === 'maxPool2d';
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [B, C, inH, inW] = [inShape[0]!, inShape[1]!, inShape[2]!, inShape[3]!];
          const [outH, outW] = [outShape[2]!, outShape[3]!];
          const [kh, kw] = op.kernel;
          const [sh, sw] = op.strides;
          const [pt, pl] = op.pads;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), B * C * inH * inW);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          for (let b = 0; b < B; b += 1) {
            for (let c = 0; c < C; c += 1) {
              for (let oy = 0; oy < outH; oy += 1) {
                for (let ox = 0; ox < outW; ox += 1) {
                  let acc = isMax ? -Infinity : 0;
                  let cnt = 0;
                  for (let ky = 0; ky < kh; ky += 1) {
                    const iy = oy * sh + ky - pt;
                    if (iy < 0 || iy >= inH) continue;
                    for (let kx = 0; kx < kw; kx += 1) {
                      const ix = ox * sw + kx - pl;
                      if (ix < 0 || ix >= inW) continue;
                      const v = inView[((b * C + c) * inH + iy) * inW + ix]!;
                      if (isMax) {
                        if (v > acc) acc = v;
                      } else {
                        acc += v;
                        cnt += 1;
                      }
                    }
                  }
                  outView[((b * C + c) * outH + oy) * outW + ox] = isMax
                    ? acc
                    : acc / Math.max(cnt, 1);
                }
              }
            }
          }
          break;
        }
        case 'globalAvgPool': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [B, C, H, W] = [inShape[0]!, inShape[1]!, inShape[2]!, inShape[3]!];
          const hw = H * W;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), B * C * hw);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          for (let bc = 0; bc < B * C; bc += 1) {
            let s = 0;
            const base = bc * hw;
            for (let i = 0; i < hw; i += 1) s += inView[base + i]!;
            outView[bc] = s / hw;
          }
          break;
        }
        case 'concatAxis1': {
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          const B = outShape[0]!;
          const outC = outShape[1]!;
          const hw = outShape[2]! * outShape[3]!;
          let cOff = 0;
          for (const inpName of op.inputs) {
            const s = compiled.tensors.get(inpName)!.shape;
            const inC = s[1]!;
            const v = this.#arena.viewF32(this.#getPtr(compiled, inpName), B * inC * hw);
            for (let b = 0; b < B; b += 1) {
              outView.set(v.subarray(b * inC * hw, (b + 1) * inC * hw), (b * outC + cOff) * hw);
            }
            cOff += inC;
          }
          break;
        }
        case 'transpose': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const rank = inShape.length;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), outLen);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          const inStrides = new Array<number>(rank).fill(1);
          for (let i = rank - 2; i >= 0; i -= 1) inStrides[i] = inStrides[i + 1]! * inShape[i + 1]!;
          const outStrides = new Array<number>(rank).fill(1);
          for (let i = rank - 2; i >= 0; i -= 1)
            outStrides[i] = outStrides[i + 1]! * outShape[i + 1]!;
          for (let idx = 0; idx < outLen; idx += 1) {
            let rem = idx;
            let inIdx = 0;
            for (let d = 0; d < rank; d += 1) {
              const coord = Math.floor(rem / outStrides[d]!);
              rem -= coord * outStrides[d]!;
              inIdx += coord * inStrides[op.perm[d]!]!;
            }
            outView[idx] = inView[inIdx]!;
          }
          break;
        }
        case 'sliceAxis0': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const sliceSize = numElements(inShape.slice(1));
          const inView = this.#arena.viewF32(
            this.#getPtr(compiled, op.input),
            numElements(inShape),
          );
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          outView.set(inView.subarray(op.index * sliceSize, (op.index + 1) * sliceSize));
          break;
        }
        case 'layerNorm': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const lastDim = inShape[inShape.length - 1]!;
          const rows = outLen / lastDim;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), outLen);
          const gammaView = this.#arena.viewF32(this.#getPtr(compiled, op.gamma), lastDim);
          const betaView = this.#arena.viewF32(this.#getPtr(compiled, op.beta), lastDim);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          for (let r = 0; r < rows; r += 1) {
            const base = r * lastDim;
            let mean = 0;
            for (let i = 0; i < lastDim; i += 1) mean += inView[base + i]!;
            mean /= lastDim;
            let variance = 0;
            for (let i = 0; i < lastDim; i += 1) {
              const d = inView[base + i]! - mean;
              variance += d * d;
            }
            const invStd = 1 / Math.sqrt(variance / lastDim + op.eps);
            for (let i = 0; i < lastDim; i += 1) {
              outView[base + i] =
                (inView[base + i]! - mean) * invStd * gammaView[i]! + betaView[i]!;
            }
          }
          break;
        }
        case 'matmul': {
          const aShape = compiled.tensors.get(op.a)!.shape;
          const bShape = compiled.tensors.get(op.b)!.shape;
          const m = aShape[aShape.length - 2]!;
          const k = aShape[aShape.length - 1]!;
          const n = bShape[bShape.length - 1]!;
          const bBatch = bShape.length > 2 ? numElements(bShape.slice(0, -2)) : 1;
          const aBatch = numElements(aShape.slice(0, -2));
          const outPtr = this.#getPtr(compiled, op.output);
          ex.matmul_f32(
            this.#getPtr(compiled, op.a),
            this.#getPtr(compiled, op.b),
            outPtr,
            aBatch,
            bBatch > 1 ? 1 : 0,
            m,
            k,
            n,
          );
          if (op.bias) {
            const biasView = this.#arena.viewF32(this.#getPtr(compiled, op.bias), n);
            const outView = this.#arena.viewF32(outPtr, outLen);
            const rows = outLen / n;
            for (let r = 0; r < rows; r += 1) {
              const base = r * n;
              for (let c = 0; c < n; c += 1) outView[base + c] = outView[base + c]! + biasView[c]!;
            }
          }
          break;
        }
        case 'softmaxLast': {
          const lastDim = outShape[outShape.length - 1]!;
          const rows = outLen / lastDim;
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), outLen);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          for (let r = 0; r < rows; r += 1) {
            const base = r * lastDim;
            let mx = -Infinity;
            for (let i = 0; i < lastDim; i += 1) {
              if (inView[base + i]! > mx) mx = inView[base + i]!;
            }
            let s = 0;
            for (let i = 0; i < lastDim; i += 1) {
              const e = Math.exp(inView[base + i]! - mx);
              outView[base + i] = e;
              s += e;
            }
            const inv = 1 / s;
            for (let i = 0; i < lastDim; i += 1) outView[base + i] = outView[base + i]! * inv;
          }
          break;
        }
        case 'binary': {
          const aShape = compiled.tensors.get(op.a)!.shape;
          const bShape = compiled.tensors.get(op.b)!.shape;
          const aLen = numElements(aShape);
          const bLen = numElements(bShape);
          const aView = this.#arena.viewF32(this.#getPtr(compiled, op.a), aLen);
          const bView = this.#arena.viewF32(this.#getPtr(compiled, op.b), bLen);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          // Fast path 1: identical shape elementwise
          if (aLen === outLen && bLen === outLen) {
            if (op.kind === 'add') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! + bView[i]!;
            } else if (op.kind === 'mul') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! * bView[i]!;
            } else if (op.kind === 'sub') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! - bView[i]!;
            } else {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! / bView[i]!;
            }
            break;
          }
          // Fast path 2: scalar broadcast on b
          if (aLen === outLen && bLen === 1) {
            const bv = bView[0]!;
            if (op.kind === 'add') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! + bv;
            } else if (op.kind === 'mul') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! * bv;
            } else if (op.kind === 'sub') {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! - bv;
            } else {
              for (let i = 0; i < outLen; i += 1) outView[i] = aView[i]! / bv;
            }
            break;
          }
          // Fast path 3: NCHW channel broadcast [B, C, H, W] op [B_or_1, C, 1, 1]
          if (
            outShape.length === 4 &&
            aLen === outLen &&
            bShape.length === 4 &&
            bShape[1] === outShape[1] &&
            bShape[2] === 1 &&
            bShape[3] === 1
          ) {
            const B = outShape[0]!;
            const C = outShape[1]!;
            const hw = outShape[2]! * outShape[3]!;
            const bBatch = bShape[0]! > 1;
            for (let b = 0; b < B; b += 1) {
              for (let c = 0; c < C; c += 1) {
                const bv = bView[bBatch ? b * C + c : c]!;
                const base = (b * C + c) * hw;
                if (op.kind === 'mul') {
                  for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! * bv;
                } else if (op.kind === 'add') {
                  for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! + bv;
                } else if (op.kind === 'sub') {
                  for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! - bv;
                } else {
                  for (let i = 0; i < hw; i += 1) outView[base + i] = aView[base + i]! / bv;
                }
              }
            }
            break;
          }
          const pad = (s: readonly number[], len: number): number[] => [
            ...new Array<number>(len - s.length).fill(1),
            ...s,
          ];
          const rank = outShape.length;
          const aP = pad(aShape, rank);
          const bP = pad(bShape, rank);
          const aStr = new Array<number>(rank).fill(1);
          const bStr = new Array<number>(rank).fill(1);
          const oStr = new Array<number>(rank).fill(1);
          for (let i = rank - 2; i >= 0; i -= 1) {
            aStr[i] = aStr[i + 1]! * aP[i + 1]!;
            bStr[i] = bStr[i + 1]! * bP[i + 1]!;
            oStr[i] = oStr[i + 1]! * outShape[i + 1]!;
          }
          for (let idx = 0; idx < outLen; idx += 1) {
            let rem = idx;
            let ai = 0;
            let bi = 0;
            for (let d = 0; d < rank; d += 1) {
              const c = Math.floor(rem / oStr[d]!);
              rem -= c * oStr[d]!;
              if (aP[d]! > 1) ai += c * aStr[d]!;
              if (bP[d]! > 1) bi += c * bStr[d]!;
            }
            const av = aView[ai]!;
            const bv = bView[bi]!;
            outView[idx] =
              op.kind === 'add'
                ? av + bv
                : op.kind === 'sub'
                  ? av - bv
                  : op.kind === 'mul'
                    ? av * bv
                    : av / bv;
          }
          break;
        }
        case 'unary': {
          const inView = this.#arena.viewF32(this.#getPtr(compiled, op.input), outLen);
          const outView = this.#arena.viewF32(this.#getPtr(compiled, op.output), outLen);
          for (let i = 0; i < outLen; i += 1) {
            outView[i] = applyUnary(inView[i]!, op.kind, op.alpha, op.beta);
          }
          break;
        }
        case 'fusedCtcArgMax': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const hidden = inShape[inShape.length - 1]!;
          const bt = batch * compiled.timeSteps;
          ex.fused_ctc_argmax_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.weight),
            this.#getPtr(compiled, op.bias),
            this.#ctcIdsPtr,
            this.#ctcProbsPtr,
            this.#logitsScratchPtr,
            bt,
            hidden,
            compiled.numClasses,
          );
          break;
        }
      }
    }

    const bt = batch * compiled.timeSteps;
    return {
      batch,
      timeSteps: compiled.timeSteps,
      classIds: new Uint32Array(this.#arena.viewU32(this.#ctcIdsPtr, bt)),
      probs: new Float32Array(this.#arena.viewF32(this.#ctcProbsPtr, bt)),
    };
  }

  warpAndRecognize(
    image: ImageDataLike,
    crops: readonly {
      readonly quad: OcrQuad;
      readonly validWidth: number;
      readonly vertical: boolean;
    }[],
    bucketWidth: number,
  ): WasmRecResult {
    const packed = warpPackImageData(image, crops, bucketWidth, 48);
    return this.runTensor(packed, crops.length, bucketWidth);
  }
}
