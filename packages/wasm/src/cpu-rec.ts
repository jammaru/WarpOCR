import {
  compileRecGraph,
  parseOnnxModel,
  type CompiledRecGraph,
  type FusedActivation,
  type ImageDataLike,
  type OcrQuad,
  type OnnxModel,
} from '@warpocr/core';
import { createWasmKernelInstance, WasmArena, type WasmSimdPreference } from './kernels.ts';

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
  readonly #packedCtcWeights = new Map<string, number>();
  readonly #compiledCache = new Map<string, CompiledRecGraph>();
  readonly #baseMark: number;
  #foldedMark: number | null = null;
  #compiled: CompiledRecGraph | null = null;
  #compiledKey = '';
  #slotPtrs: number[] = [];
  #inputPtr = 0;
  #convPackPtr = 0;
  #convWeightPackPtr = 0;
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

  static async create(
    onnxBytes: ArrayBuffer | Uint8Array,
    simdPreference: WasmSimdPreference = 'auto',
  ): Promise<WasmRecSession> {
    const model = parseOnnxModel(onnxBytes);
    const exports = await createWasmKernelInstance(simdPreference);
    return new WasmRecSession(model, new WasmArena(exports));
  }

  #ensureCompiled(batch: number, width: number): CompiledRecGraph {
    const key = `${String(batch)}x${String(width)}`;
    if (this.#compiled && this.#compiledKey === key) return this.#compiled;

    let compiled = this.#compiledCache.get(key);
    if (!compiled) {
      compiled = compileRecGraph(this.#model.graph, [batch, 3, 48, width], {
        fuseCtcHead: true,
      });
      this.#compiledCache.set(key, compiled);
    }

    if (this.#foldedMark === null) {
      this.#arena.reset(this.#baseMark);
      this.#foldedWeights.clear();
      for (const [name, tensor] of compiled.initializers) {
        if (!this.#baseWeights.has(name)) {
          const f32 =
            tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
          this.#foldedWeights.set(name, this.#arena.uploadF32(f32));
        }
      }
      for (const op of compiled.ops) {
        if (op.op !== 'fusedCtcArgMax' || this.#packedCtcWeights.has(op.weight)) continue;
        const weightTensor = compiled.initializers.get(op.weight);
        const rawPtr = this.#foldedWeights.get(op.weight) ?? this.#baseWeights.get(op.weight);
        if (!weightTensor || rawPtr === undefined) {
          throw new Error(`Missing CTC classifier weight: ${op.weight}`);
        }
        const hidden = weightTensor.dims[0]!;
        const numClasses = weightTensor.dims[1]!;
        const packedLen = hidden * Math.ceil(numClasses / 4) * 4;
        const packedPtr = this.#arena.allocF32(packedLen);
        this.#arena.exports.pack_b4_f32(rawPtr, packedPtr, hidden, numClasses);
        this.#packedCtcWeights.set(op.weight, packedPtr);
      }
      this.#foldedMark = this.#arena.mark();
    } else {
      this.#arena.reset(this.#foldedMark);
    }

    this.#inputPtr = this.#arena.allocF32(batch * 3 * 48 * width);
    this.#slotPtrs = compiled.slotSizes.map((sz) => this.#arena.allocF32(sz));
    let convPackLen = 1;
    let convWeightPackLen = 1;
    for (const op of compiled.ops) {
      if (op.op !== 'conv2d') continue;
      const wDims = compiled.initializers.get(op.weight)!.dims;
      const is1x1 =
        wDims[2] === 1 &&
        wDims[3] === 1 &&
        op.strides[0] === 1 &&
        op.strides[1] === 1 &&
        op.pads[0] === 0 &&
        op.pads[1] === 0 &&
        op.group === 1;
      const inShape = compiled.tensors.get(op.input)!.shape;
      const spatial = inShape[2]! * inShape[3]!;
      const paddedC = Math.ceil(inShape[1]! / 4) * 4;
      const isPackedDense =
        !is1x1 &&
        op.group === 1 &&
        op.dilations[0] === 1 &&
        op.dilations[1] === 1 &&
        inShape[1]! >= 16;
      if (!is1x1 && !isPackedDense) continue;
      convPackLen = Math.max(convPackLen, inShape[0]! * spatial * paddedC);
      if (isPackedDense) {
        convWeightPackLen = Math.max(
          convWeightPackLen,
          wDims[0]! * wDims[2]! * wDims[3]! * paddedC,
        );
      }
    }
    this.#convPackPtr = this.#arena.allocF32(convPackLen);
    this.#convWeightPackPtr = this.#arena.allocF32(convWeightPackLen);
    const paddedClasses = Math.ceil(compiled.numClasses / 4) * 4;
    this.#logitsScratchPtr = this.#arena.allocF32(8 * paddedClasses);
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
            ex.conv1x1_packed_nchw_f32(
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
              this.#convPackPtr,
            );
          } else if (op.group === 1 && dh === 1 && dw === 1 && inShape[1]! >= 16) {
            ex.conv2d_packed_nchw_f32(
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
              op.bias ? 1 : 0,
              actId(op.activation),
              this.#convPackPtr,
              this.#convWeightPackPtr,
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
          if (isMax) {
            ex.max_pool2d_f32(
              this.#getPtr(compiled, op.input),
              this.#getPtr(compiled, op.output),
              B * C,
              inH,
              inW,
              outH,
              outW,
              kh,
              kw,
              sh,
              sw,
              pt,
              pl,
            );
          } else {
            ex.avg_pool2d_f32(
              this.#getPtr(compiled, op.input),
              this.#getPtr(compiled, op.output),
              B * C,
              inH,
              inW,
              outH,
              outW,
              kh,
              kw,
              sh,
              sw,
              pt,
              pl,
            );
          }
          break;
        }
        case 'globalAvgPool': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [B, C, H, W] = [inShape[0]!, inShape[1]!, inShape[2]!, inShape[3]!];
          const hw = H * W;
          ex.global_avg_pool_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.output),
            B * C,
            hw,
          );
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
          const dims = [...inShape];
          while (dims.length < 5) dims.push(1);
          const perm = [...op.perm];
          while (perm.length < 5) perm.push(perm.length);
          ex.transpose_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.output),
            rank,
            dims[0]!,
            dims[1]!,
            dims[2]!,
            dims[3]!,
            dims[4]!,
            perm[0]!,
            perm[1]!,
            perm[2]!,
            perm[3]!,
            perm[4]!,
          );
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
          ex.layer_norm_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.gamma),
            this.#getPtr(compiled, op.beta),
            this.#getPtr(compiled, op.output),
            rows,
            lastDim,
            op.eps,
          );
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
          ex.softmax_last_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.output),
            rows,
            lastDim,
          );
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
          // Fast path 1: identical shape elementwise in WASM-SIMD
          if (aLen === outLen && bLen === outLen) {
            const k = op.kind === 'add' ? 0 : op.kind === 'sub' ? 1 : op.kind === 'mul' ? 2 : 3;
            ex.binary_same_f32(
              this.#getPtr(compiled, op.a),
              this.#getPtr(compiled, op.b),
              this.#getPtr(compiled, op.output),
              outLen,
              k,
            );
            break;
          }
          // Fast path 2: scalar broadcast on b or commutative scalar broadcast on a in WASM-SIMD
          if (aLen === outLen && bLen === 1) {
            const k = op.kind === 'add' ? 0 : op.kind === 'sub' ? 1 : op.kind === 'mul' ? 2 : 3;
            ex.binary_scalar_f32(
              this.#getPtr(compiled, op.a),
              bView[0]!,
              this.#getPtr(compiled, op.output),
              outLen,
              k,
            );
            break;
          }
          if (bLen === outLen && aLen === 1 && (op.kind === 'add' || op.kind === 'mul')) {
            const k = op.kind === 'add' ? 0 : 2;
            ex.binary_scalar_f32(
              this.#getPtr(compiled, op.b),
              aView[0]!,
              this.#getPtr(compiled, op.output),
              outLen,
              k,
            );
            break;
          }
          // Fast path 3: NCHW channel broadcast [B, C, H, W] op [B_or_1, C, 1, 1] in WASM-SIMD
          if (
            outShape.length === 4 &&
            aLen === outLen &&
            bShape.length === 4 &&
            bShape[1] === outShape[1] &&
            bShape[2] === 1 &&
            bShape[3] === 1
          ) {
            const k = op.kind === 'add' ? 0 : op.kind === 'sub' ? 1 : op.kind === 'mul' ? 2 : 3;
            ex.binary_ch_f32(
              this.#getPtr(compiled, op.a),
              this.#getPtr(compiled, op.b),
              this.#getPtr(compiled, op.output),
              outShape[0]!,
              outShape[1]!,
              outShape[2]! * outShape[3]!,
              bShape[0]! > 1 ? 1 : 0,
              k,
            );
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
          const kind =
            op.kind === 'relu'
              ? 0
              : op.kind === 'sigmoid'
                ? 1
                : op.kind === 'hardswish'
                  ? 2
                  : op.kind === 'hardsigmoid'
                    ? 3
                    : op.kind === 'gelu'
                      ? 4
                      : 5;
          ex.unary_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.output),
            outLen,
            kind,
            op.alpha ?? 1 / 6,
            op.beta ?? 0.5,
          );
          break;
        }
        case 'fusedCtcArgMax': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const hidden = inShape[inShape.length - 1]!;
          const bt = batch * compiled.timeSteps;
          const packedWeight = this.#packedCtcWeights.get(op.weight);
          if (packedWeight === undefined) {
            throw new Error(`Missing packed CTC classifier weight: ${op.weight}`);
          }
          ex.fused_ctc_argmax_packed_f32(
            this.#getPtr(compiled, op.input),
            packedWeight,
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
