import {
  compileDetGraph,
  parseOnnxModel,
  type CompiledGraph,
  type FusedActivation,
  type ImageDataLike,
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
  #convPackPtr = 0;
  #convWeightPackPtr = 0;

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

  static async create(
    onnxBytes: ArrayBuffer | Uint8Array,
    simdPreference: WasmSimdPreference = 'auto',
  ): Promise<WasmDetSession> {
    const model = parseOnnxModel(onnxBytes);
    const exports = await createWasmKernelInstance(simdPreference);
    return new WasmDetSession(model, new WasmArena(exports));
  }

  #ensureCompiled(h: number, w: number): CompiledGraph {
    const key = `${String(h)}x${String(w)}`;
    if (this.#compiled && this.#compiledKey === key) return this.#compiled;

    this.#arena.reset(this.#scratchMark);
    const compiled = compileDetGraph(this.#model.graph, [1, 3, h, w]);
    this.#inputPtr = this.#arena.allocF32(3 * h * w);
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
            ex.conv1x1_packed_nchw_f32(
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
          ex.conv_transpose2d_f32(
            this.#getPtr(compiled, op.input),
            this.#getPtr(compiled, op.weight),
            op.bias ? this.#getPtr(compiled, op.bias) : 0,
            outPtr,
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
            op.bias ? 1 : 0,
            actId(op.activation),
          );
          break;
        }
        case 'maxPool2d': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [inC, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outH, outW] = [outShape[2]!, outShape[3]!];
          const [kh, kw] = op.kernel;
          const [sh, sw] = op.strides;
          const [pt, pl] = op.pads;
          ex.max_pool2d_f32(
            this.#getPtr(compiled, op.input),
            outPtr,
            inC,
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
          break;
        }
        case 'globalAvgPool': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const inC = inShape[1]!;
          const hw = inShape[2]! * inShape[3]!;
          ex.global_avg_pool_f32(this.#getPtr(compiled, op.input), outPtr, inC, hw);
          break;
        }
        case 'resizeNearest': {
          const inShape = compiled.tensors.get(op.input)!.shape;
          const [cN, inH, inW] = [inShape[1]!, inShape[2]!, inShape[3]!];
          const [outH, outW] = [outShape[2]!, outShape[3]!];
          ex.resize_nearest_f32(this.#getPtr(compiled, op.input), outPtr, cN, inH, inW, outH, outW);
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
            const k = op.kind === 'add' ? 0 : op.kind === 'mul' ? 2 : 3;
            ex.binary_same_f32(
              this.#getPtr(compiled, op.a),
              this.#getPtr(compiled, op.b),
              outPtr,
              outLen,
              k,
            );
            break;
          }
          if (aLen === outLen && bLen === 1) {
            const k = op.kind === 'add' ? 0 : op.kind === 'mul' ? 2 : 3;
            ex.binary_scalar_f32(this.#getPtr(compiled, op.a), bView[0]!, outPtr, outLen, k);
            break;
          }
          if (bLen === outLen && aLen === 1 && (op.kind === 'add' || op.kind === 'mul')) {
            const k = op.kind === 'add' ? 0 : 2;
            ex.binary_scalar_f32(this.#getPtr(compiled, op.b), aView[0]!, outPtr, outLen, k);
            break;
          }
          if (aLen === outLen && bShape[1] === outShape[1] && bShape[2] === 1 && bShape[3] === 1) {
            const k = op.kind === 'add' ? 0 : op.kind === 'mul' ? 2 : 3;
            ex.binary_ch_f32(
              this.#getPtr(compiled, op.a),
              this.#getPtr(compiled, op.b),
              outPtr,
              1,
              outShape[1]!,
              outShape[2]! * outShape[3]!,
              0,
              k,
            );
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
            outPtr,
            outLen,
            kind,
            op.alpha ?? 1 / 6,
            op.beta ?? 0.5,
          );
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
