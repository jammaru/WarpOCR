import {
  compileRecGraph,
  parseOnnxModel,
  type CompiledRecGraph,
  type FusedActivation,
  type OcrQuad,
  type OnnxGraph,
  type RecCompiledOp,
} from '@warpocr/core';
import { ACT_GELU, ACT_HARDSWISH, ACT_NONE, ACT_RELU, ACT_SIGMOID } from '../shaders/common.ts';
import { GLOBAL_AVG_POOL_WGSL, UNARY_WGSL } from '../shaders/ops.ts';
import {
  BINARY_4D_WGSL,
  CONCAT_AXIS1_BATCH_WGSL,
  CONV2D_BATCH_1X1_WGSL,
  CONV2D_BATCH_GENERAL_WGSL,
  FUSED_CTC_ARGMAX_WGSL,
  LAYERNORM_WGSL,
  MATMUL_BATCH_WGSL,
  POOL2D_BATCH_WGSL,
  SLICE_AXIS0_WGSL,
  SOFTMAX_LAST_WGSL,
  TRANSPOSE_5D_WGSL,
  WARP_PACK_WGSL,
} from '../shaders/rec-ops.ts';

interface RecPipelineSet {
  readonly convGeneral: GPUComputePipeline;
  readonly conv1x1: GPUComputePipeline;
  readonly pool2d: GPUComputePipeline;
  readonly globalAvgPool: GPUComputePipeline;
  readonly concatAxis1: GPUComputePipeline;
  readonly binary4d: GPUComputePipeline;
  readonly unary: GPUComputePipeline;
  readonly transpose5d: GPUComputePipeline;
  readonly sliceAxis0: GPUComputePipeline;
  readonly layerNorm: GPUComputePipeline;
  readonly matmul: GPUComputePipeline;
  readonly softmaxLast: GPUComputePipeline;
  readonly fusedCtcArgMax: GPUComputePipeline;
  readonly warpPack: GPUComputePipeline;
}

interface EncodedDispatch {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly gx: number;
  readonly gy: number;
  readonly gz: number;
}

interface RecShapePlan {
  readonly compiled: CompiledRecGraph;
  readonly inputBuffer: GPUBuffer;
  readonly slotBuffers: readonly GPUBuffer[];
  readonly uniformBuffers: readonly GPUBuffer[];
  readonly readbackBuffer: GPUBuffer;
  readonly outputBuffer: GPUBuffer;
  readonly outputBytes: number;
  readonly dispatches: readonly EncodedDispatch[];
}

export interface RecCtcResult {
  readonly batch: number;
  readonly timeSteps: number;
  readonly classIds: Uint32Array;
  readonly probs: Float32Array;
  readonly readbackBytes: number;
}

function encodeActivation(act: FusedActivation): { kind: number; alpha: number; beta: number } {
  switch (act.kind) {
    case 'none':
      return { kind: ACT_NONE, alpha: 0, beta: 0 };
    case 'relu':
      return { kind: ACT_RELU, alpha: 0, beta: 0 };
    case 'sigmoid':
      return { kind: ACT_SIGMOID, alpha: 0, beta: 0 };
    case 'gelu':
      return { kind: ACT_GELU, alpha: 0, beta: 0 };
    case 'hardswish':
      return { kind: ACT_HARDSWISH, alpha: act.alpha, beta: act.beta };
  }
}

function pad4D(shape: readonly number[]): readonly [number, number, number, number] {
  if (shape.length === 4) return [shape[0]!, shape[1]!, shape[2]!, shape[3]!];
  if (shape.length === 3) return [1, shape[0]!, shape[1]!, shape[2]!];
  if (shape.length === 2) return [1, 1, shape[0]!, shape[1]!];
  if (shape.length === 1) return [1, 1, 1, shape[0]!];
  return [1, 1, 1, 1];
}

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

export class WebGpuRecSession {
  readonly #device: GPUDevice;
  readonly #graph: OnnxGraph;
  readonly #pipelines: RecPipelineSet;
  readonly #weightBuffers: Map<string, GPUBuffer>;
  readonly #dummyBiasBuffer: GPUBuffer;
  readonly #linearSampler: GPUSampler;
  readonly #plans = new Map<string, RecShapePlan>();

  private constructor(
    device: GPUDevice,
    graph: OnnxGraph,
    pipelines: RecPipelineSet,
    weightBuffers: Map<string, GPUBuffer>,
    dummyBiasBuffer: GPUBuffer,
    linearSampler: GPUSampler,
  ) {
    this.#device = device;
    this.#graph = graph;
    this.#pipelines = pipelines;
    this.#weightBuffers = weightBuffers;
    this.#dummyBiasBuffer = dummyBiasBuffer;
    this.#linearSampler = linearSampler;
  }

  static async create(
    device: GPUDevice,
    onnxBytes: ArrayBuffer | Uint8Array,
  ): Promise<WebGpuRecSession> {
    const model = parseOnnxModel(onnxBytes);
    const makePipeline = (code: string) =>
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ code }),
          entryPoint: 'main',
        },
      });

    const [
      convGeneral,
      conv1x1,
      pool2d,
      globalAvgPool,
      concatAxis1,
      binary4d,
      unary,
      transpose5d,
      sliceAxis0,
      layerNorm,
      matmul,
      softmaxLast,
      fusedCtcArgMax,
      warpPack,
    ] = await Promise.all([
      makePipeline(CONV2D_BATCH_GENERAL_WGSL),
      makePipeline(CONV2D_BATCH_1X1_WGSL),
      makePipeline(POOL2D_BATCH_WGSL),
      makePipeline(GLOBAL_AVG_POOL_WGSL),
      makePipeline(CONCAT_AXIS1_BATCH_WGSL),
      makePipeline(BINARY_4D_WGSL),
      makePipeline(UNARY_WGSL),
      makePipeline(TRANSPOSE_5D_WGSL),
      makePipeline(SLICE_AXIS0_WGSL),
      makePipeline(LAYERNORM_WGSL),
      makePipeline(MATMUL_BATCH_WGSL),
      makePipeline(SOFTMAX_LAST_WGSL),
      makePipeline(FUSED_CTC_ARGMAX_WGSL),
      makePipeline(WARP_PACK_WGSL),
    ]);

    const weightBuffers = new Map<string, GPUBuffer>();
    const dummyBiasBuffer = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const linearSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    return new WebGpuRecSession(
      device,
      model.graph,
      {
        convGeneral,
        conv1x1,
        pool2d,
        globalAvgPool,
        concatAxis1,
        binary4d,
        unary,
        transpose5d,
        sliceAxis0,
        layerNorm,
        matmul,
        softmaxLast,
        fusedCtcArgMax,
        warpPack,
      },
      weightBuffers,
      dummyBiasBuffer,
      linearSampler,
    );
  }

  #ensureWeightBuffer(name: string, compiled: CompiledRecGraph): GPUBuffer {
    const existing = this.#weightBuffers.get(name);
    if (existing) return existing;
    const tensor = compiled.initializers.get(name);
    if (!tensor) throw new Error(`Missing weight initializer "${name}"`);
    const byteLength = Math.max(4, Math.ceil(tensor.data.byteLength / 4) * 4);
    const buf = this.#device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const src = tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
    this.#device.queue.writeBuffer(buf, 0, src.buffer, src.byteOffset, src.byteLength);
    this.#weightBuffers.set(name, buf);
    return buf;
  }

  #createUniform(words: ArrayBuffer): GPUBuffer {
    const buf = this.#device.createBuffer({
      size: words.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#device.queue.writeBuffer(buf, 0, words);
    return buf;
  }

  #getOrBuildPlan(batch: number, width: number): RecShapePlan {
    const key = `${String(batch)}x${String(width)}`;
    const existing = this.#plans.get(key);
    if (existing) return existing;

    const compiled = compileRecGraph(this.#graph, [batch, 3, 48, width], { fuseCtcHead: true });
    const inputBuffer = this.#device.createBuffer({
      size: batch * 3 * 48 * width * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const slotBuffers = compiled.slotSizes.map((elems) =>
      this.#device.createBuffer({
        size: Math.max(4, elems * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
    );

    const resolveBuffer = (name: string): GPUBuffer => {
      if (name === compiled.inputName) return inputBuffer;
      if (compiled.initializers.has(name)) return this.#ensureWeightBuffer(name, compiled);
      const meta = compiled.tensors.get(name);
      if (!meta || meta.slot < 0) {
        throw new Error(`No GPU buffer resolved for rec tensor "${name}"`);
      }
      return slotBuffers[meta.slot]!;
    };

    const uniformBuffers: GPUBuffer[] = [];
    const dispatches: EncodedDispatch[] = [];
    for (const op of compiled.ops) {
      this.#encodeOp(op, compiled, resolveBuffer, uniformBuffers, dispatches);
    }

    const outMeta = compiled.tensors.get(compiled.outputName);
    if (!outMeta || outMeta.slot < 0) throw new Error('Missing rec output buffer slot');
    const outputBuffer = slotBuffers[outMeta.slot]!;
    const outputBytes = outMeta.elements * 4;
    const readbackBuffer = this.#device.createBuffer({
      size: outputBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const plan: RecShapePlan = {
      compiled,
      inputBuffer,
      slotBuffers,
      uniformBuffers,
      readbackBuffer,
      outputBuffer,
      outputBytes,
      dispatches,
    };
    this.#plans.set(key, plan);
    return plan;
  }

  #encodeOp(
    op: RecCompiledOp,
    compiled: CompiledRecGraph,
    resolveBuffer: (name: string) => GPUBuffer,
    uniformBuffers: GPUBuffer[],
    dispatches: EncodedDispatch[],
  ): void {
    const shapeOf = (name: string) => compiled.tensors.get(name)!.shape;

    switch (op.op) {
      case 'conv2d': {
        const inS = shapeOf(op.input);
        const wS = shapeOf(op.weight);
        const outS = shapeOf(op.output);
        const batch = inS[0]!;
        const inC = inS[1]!;
        const inH = inS[2]!;
        const inW = inS[3]!;
        const outC = outS[1]!;
        const outH = outS[2]!;
        const outW = outS[3]!;
        const kH = wS[2]!;
        const kW = wS[3]!;
        const act = encodeActivation(op.activation);

        const is1x1 =
          kH === 1 &&
          kW === 1 &&
          op.strides[0] === 1 &&
          op.strides[1] === 1 &&
          op.pads[0] === 0 &&
          op.pads[1] === 0 &&
          op.group === 1;

        if (is1x1) {
          const u = new ArrayBuffer(32);
          const u32 = new Uint32Array(u);
          const f32 = new Float32Array(u);
          u32[0] = batch;
          u32[1] = inC;
          u32[2] = outC;
          u32[3] = outH * outW;
          u32[4] = op.bias ? 1 : 0;
          u32[5] = act.kind;
          f32[6] = act.alpha;
          f32[7] = act.beta;
          const uBuf = this.#createUniform(u);
          uniformBuffers.push(uBuf);
          const bg = this.#device.createBindGroup({
            layout: this.#pipelines.conv1x1.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
              { binding: 1, resource: { buffer: resolveBuffer(op.weight) } },
              {
                binding: 2,
                resource: { buffer: op.bias ? resolveBuffer(op.bias) : this.#dummyBiasBuffer },
              },
              { binding: 3, resource: { buffer: resolveBuffer(op.output) } },
              { binding: 4, resource: { buffer: uBuf } },
            ],
          });
          dispatches.push({
            pipeline: this.#pipelines.conv1x1,
            bindGroup: bg,
            gx: ceilDiv(ceilDiv(outH * outW, 4), 64),
            gy: ceilDiv(outC, 4),
            gz: batch,
          });
        } else {
          const u = new ArrayBuffer(80);
          const u32 = new Uint32Array(u);
          const f32 = new Float32Array(u);
          u32[0] = batch;
          u32[1] = inC;
          u32[2] = inH;
          u32[3] = inW;
          u32[4] = outC;
          u32[5] = outH;
          u32[6] = outW;
          u32[7] = kH;
          u32[8] = kW;
          u32[9] = op.strides[0];
          u32[10] = op.strides[1];
          u32[11] = op.pads[0];
          u32[12] = op.pads[1];
          u32[13] = op.dilations[0];
          u32[14] = op.dilations[1];
          u32[15] = op.group;
          u32[16] = op.bias ? 1 : 0;
          u32[17] = act.kind;
          f32[18] = act.alpha;
          f32[19] = act.beta;
          const uBuf = this.#createUniform(u);
          uniformBuffers.push(uBuf);
          const bg = this.#device.createBindGroup({
            layout: this.#pipelines.convGeneral.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
              { binding: 1, resource: { buffer: resolveBuffer(op.weight) } },
              {
                binding: 2,
                resource: { buffer: op.bias ? resolveBuffer(op.bias) : this.#dummyBiasBuffer },
              },
              { binding: 3, resource: { buffer: resolveBuffer(op.output) } },
              { binding: 4, resource: { buffer: uBuf } },
            ],
          });
          dispatches.push({
            pipeline: this.#pipelines.convGeneral,
            bindGroup: bg,
            gx: ceilDiv(outW, 8),
            gy: ceilDiv(outH, 8),
            gz: batch * outC,
          });
        }
        break;
      }

      case 'maxPool2d':
      case 'avgPool2d': {
        const inS = shapeOf(op.input);
        const outS = shapeOf(op.output);
        const batchC = inS[0]! * inS[1]!;
        const u = new Uint32Array([
          op.op === 'avgPool2d' ? 1 : 0,
          batchC,
          inS[2]!,
          inS[3]!,
          outS[2]!,
          outS[3]!,
          op.kernel[0],
          op.kernel[1],
          op.strides[0],
          op.strides[1],
          op.pads[0],
          op.pads[1],
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.pool2d.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.pool2d,
          bindGroup: bg,
          gx: ceilDiv(outS[3]!, 8),
          gy: ceilDiv(outS[2]!, 8),
          gz: batchC,
        });
        break;
      }

      case 'globalAvgPool': {
        const inS = shapeOf(op.input);
        const batchC = inS[0]! * inS[1]!;
        const u = new Uint32Array([batchC, inS[2]! * inS[3]!, 0, 0]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.globalAvgPool.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.globalAvgPool,
          bindGroup: bg,
          gx: batchC,
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'concatAxis1': {
        const outS = shapeOf(op.output);
        const batch = outS[0]!;
        const dstC = outS[1]!;
        const spatial = outS[2]! * outS[3]!;
        const dstBuf = resolveBuffer(op.output);
        let cOffset = 0;
        for (const inp of op.inputs) {
          const inS = shapeOf(inp);
          const srcC = inS[1]!;
          const total = batch * srcC * spatial;
          const u = new Uint32Array([batch, srcC, dstC, cOffset, spatial, total, 0, 0]);
          const uBuf = this.#createUniform(u.buffer);
          uniformBuffers.push(uBuf);
          const bg = this.#device.createBindGroup({
            layout: this.#pipelines.concatAxis1.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: resolveBuffer(inp) } },
              { binding: 1, resource: { buffer: dstBuf } },
              { binding: 2, resource: { buffer: uBuf } },
            ],
          });
          dispatches.push({
            pipeline: this.#pipelines.concatAxis1,
            bindGroup: bg,
            gx: ceilDiv(total, 256),
            gy: 1,
            gz: 1,
          });
          cOffset += srcC;
        }
        break;
      }

      case 'binary': {
        const outS = pad4D(shapeOf(op.output));
        const aS = pad4D(shapeOf(op.a));
        const bS = pad4D(shapeOf(op.b));
        const total = outS[0] * outS[1] * outS[2] * outS[3];
        const opKind = op.kind === 'add' ? 0 : op.kind === 'mul' ? 1 : op.kind === 'div' ? 2 : 3;
        const u = new Uint32Array([
          opKind,
          total,
          outS[0],
          outS[1],
          outS[2],
          outS[3],
          aS[0],
          aS[1],
          aS[2],
          aS[3],
          bS[0],
          bS[1],
          bS[2],
          bS[3],
          0,
          0,
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.binary4d.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.a) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.b) } },
            { binding: 2, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 3, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.binary4d,
          bindGroup: bg,
          gx: ceilDiv(total, 256),
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'unary': {
        const meta = compiled.tensors.get(op.output)!;
        const kindMap: Record<typeof op.kind, number> = {
          relu: 0,
          sigmoid: 1,
          erf: 2,
          gelu: 3,
          hardsigmoid: 4,
          hardswish: 5,
        };
        const u = new ArrayBuffer(16);
        const u32 = new Uint32Array(u);
        const f32 = new Float32Array(u);
        u32[0] = kindMap[op.kind];
        u32[1] = meta.elements;
        f32[2] = op.alpha ?? 0.2;
        f32[3] = op.beta ?? 0.5;
        const uBuf = this.#createUniform(u);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.unary.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.unary,
          bindGroup: bg,
          gx: ceilDiv(meta.elements, 256),
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'transpose': {
        const inS = shapeOf(op.input);
        const outS = shapeOf(op.output);
        const rank = inS.length;
        const pad = 5 - rank;
        // Pad leading dims with 1 so every transpose is 5D
        const in5 = [...Array<number>(pad).fill(1), ...inS];
        const out5 = [...Array<number>(pad).fill(1), ...outS];
        const perm5 = [...Array.from({ length: pad }, (_, k) => k), ...op.perm.map((p) => p + pad)];
        const inStrides = [0, 0, 0, 0, 1];
        for (let d = 3; d >= 0; d -= 1) {
          inStrides[d] = inStrides[d + 1]! * in5[d + 1]!;
        }
        const mappedStrides = perm5.map((p) => inStrides[p]!);
        const total = out5[0]! * out5[1]! * out5[2]! * out5[3]! * out5[4]!;
        const u = new Uint32Array([
          total,
          5,
          0,
          0,
          out5[0]!,
          out5[1]!,
          out5[2]!,
          out5[3]!,
          out5[4]!,
          mappedStrides[0]!,
          mappedStrides[1]!,
          mappedStrides[2]!,
          mappedStrides[3]!,
          mappedStrides[4]!,
          0,
          0,
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.transpose5d.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.transpose5d,
          bindGroup: bg,
          gx: ceilDiv(total, 256),
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'sliceAxis0': {
        const outMeta = compiled.tensors.get(op.output)!;
        const count = outMeta.elements;
        const srcOffset = op.index * count;
        const u = new Uint32Array([count, srcOffset, 0, 0]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.sliceAxis0.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.sliceAxis0,
          bindGroup: bg,
          gx: ceilDiv(count, 256),
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'layerNorm': {
        const inS = shapeOf(op.input);
        const cols = inS[inS.length - 1]!;
        const rows = compiled.tensors.get(op.input)!.elements / cols;
        const u = new ArrayBuffer(16);
        const u32 = new Uint32Array(u);
        const f32 = new Float32Array(u);
        u32[0] = rows;
        u32[1] = cols;
        f32[2] = op.eps;
        u32[3] = 0;
        const uBuf = this.#createUniform(u);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.layerNorm.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.gamma) } },
            { binding: 2, resource: { buffer: resolveBuffer(op.beta) } },
            { binding: 3, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 4, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.layerNorm,
          bindGroup: bg,
          gx: rows,
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'matmul': {
        const aS = shapeOf(op.a);
        const bS = shapeOf(op.b);
        const m = aS[aS.length - 2]!;
        const k = aS[aS.length - 1]!;
        const n = bS[bS.length - 1]!;
        let batch = 1;
        for (let i = 0; i < aS.length - 2; i += 1) batch *= aS[i]!;
        const bHasBatch = bS.length > 2 ? 1 : 0;
        const u = new Uint32Array([batch, bHasBatch, m, n, k, op.bias ? 1 : 0, 0, 0]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.matmul.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.a) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.b) } },
            {
              binding: 2,
              resource: { buffer: op.bias ? resolveBuffer(op.bias) : this.#dummyBiasBuffer },
            },
            { binding: 3, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 4, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.matmul,
          bindGroup: bg,
          gx: ceilDiv(n, 16),
          gy: ceilDiv(m, 16),
          gz: batch,
        });
        break;
      }

      case 'softmaxLast': {
        const inS = shapeOf(op.input);
        const cols = inS[inS.length - 1]!;
        const rows = compiled.tensors.get(op.input)!.elements / cols;
        const u = new Uint32Array([rows, cols, 0, 0]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.softmaxLast.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.softmaxLast,
          bindGroup: bg,
          gx: rows,
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'fusedCtcArgMax': {
        const inS = shapeOf(op.input);
        const wS = shapeOf(op.weight);
        const rows = inS[0]! * inS[1]!;
        const hidden = inS[2]!;
        const numClasses = wS[1]!;
        const u = new Uint32Array([rows, hidden, numClasses, 0]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.fusedCtcArgMax.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.weight) } },
            { binding: 2, resource: { buffer: resolveBuffer(op.bias) } },
            { binding: 3, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 4, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.fusedCtcArgMax,
          bindGroup: bg,
          gx: rows,
          gy: 1,
          gz: 1,
        });
        break;
      }
    }
  }

  async runTensor(input: Float32Array, batch: number, width: number): Promise<RecCtcResult> {
    const plan = this.#getOrBuildPlan(batch, width);
    this.#device.queue.writeBuffer(
      plan.inputBuffer,
      0,
      input.buffer,
      input.byteOffset,
      input.byteLength,
    );

    const encoder = this.#device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const d of plan.dispatches) {
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
    }
    pass.end();
    encoder.copyBufferToBuffer(plan.outputBuffer, 0, plan.readbackBuffer, 0, plan.outputBytes);
    this.#device.queue.submit([encoder.finish()]);

    await plan.readbackBuffer.mapAsync(GPUMapMode.READ);
    const raw = plan.readbackBuffer.getMappedRange().slice(0);
    plan.readbackBuffer.unmap();

    const u32 = new Uint32Array(raw);
    const f32 = new Float32Array(raw);
    const totalSteps = batch * plan.compiled.timeSteps;
    const classIds = new Uint32Array(totalSteps);
    const probs = new Float32Array(totalSteps);
    for (let i = 0; i < totalSteps; i += 1) {
      classIds[i] = u32[i * 2]!;
      probs[i] = f32[i * 2 + 1]!;
    }

    return {
      batch,
      timeSteps: plan.compiled.timeSteps,
      classIds,
      probs,
      readbackBytes: plan.outputBytes,
    };
  }

  /**
   * Zero-Copy GPU Perspective Warp + Batched Recognition + Fused CTC ArgMax
   * directly from a resident GPUTexture!
   */
  async warpAndRecognize(
    texture: GPUTexture,
    srcWidth: number,
    srcHeight: number,
    crops: readonly {
      readonly quad: OcrQuad;
      readonly validWidth: number;
      readonly vertical: boolean;
    }[],
    bucketWidth: number,
  ): Promise<RecCtcResult> {
    const batch = crops.length;
    const plan = this.#getOrBuildPlan(batch, bucketWidth);

    // Pack quad metadata (12 x 4 = 48 bytes per quad)
    const quadBytes = new ArrayBuffer(batch * 48);
    const qF32 = new Float32Array(quadBytes);
    const qU32 = new Uint32Array(quadBytes);
    for (let b = 0; b < batch; b += 1) {
      const c = crops[b]!;
      // Vertical crops rotate 90° CCW: (p1, p2, p3, p0)
      const [p0, p1, p2, p3] = c.vertical ? [c.quad[1], c.quad[2], c.quad[3], c.quad[0]] : c.quad;
      const off = b * 12;
      qF32[off] = p0.x / srcWidth;
      qF32[off + 1] = p0.y / srcHeight;
      qF32[off + 2] = p1.x / srcWidth;
      qF32[off + 3] = p1.y / srcHeight;
      qF32[off + 4] = p2.x / srcWidth;
      qF32[off + 5] = p2.y / srcHeight;
      qF32[off + 6] = p3.x / srcWidth;
      qF32[off + 7] = p3.y / srcHeight;
      qU32[off + 8] = Math.min(c.validWidth, bucketWidth);
      qU32[off + 9] = 0;
      qU32[off + 10] = 0;
      qU32[off + 11] = 0;
    }

    const quadBuffer = this.#device.createBuffer({
      size: quadBytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.#device.queue.writeBuffer(quadBuffer, 0, quadBytes);
    const warpUniform = this.#createUniform(new Uint32Array([batch, 48, bucketWidth, 0]).buffer);
    const warpBg = this.#device.createBindGroup({
      layout: this.#pipelines.warpPack.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: this.#linearSampler },
        { binding: 2, resource: { buffer: quadBuffer } },
        { binding: 3, resource: { buffer: plan.inputBuffer } },
        { binding: 4, resource: { buffer: warpUniform } },
      ],
    });

    const encoder = this.#device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.#pipelines.warpPack);
    pass.setBindGroup(0, warpBg);
    pass.dispatchWorkgroups(ceilDiv(bucketWidth, 8), ceilDiv(48, 8), batch);
    for (const d of plan.dispatches) {
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
    }
    pass.end();
    encoder.copyBufferToBuffer(plan.outputBuffer, 0, plan.readbackBuffer, 0, plan.outputBytes);
    this.#device.queue.submit([encoder.finish()]);

    await plan.readbackBuffer.mapAsync(GPUMapMode.READ);
    const raw = plan.readbackBuffer.getMappedRange().slice(0);
    plan.readbackBuffer.unmap();
    quadBuffer.destroy();
    warpUniform.destroy();

    const u32 = new Uint32Array(raw);
    const f32 = new Float32Array(raw);
    const totalSteps = batch * plan.compiled.timeSteps;
    const classIds = new Uint32Array(totalSteps);
    const probs = new Float32Array(totalSteps);
    for (let i = 0; i < totalSteps; i += 1) {
      classIds[i] = u32[i * 2]!;
      probs[i] = f32[i * 2 + 1]!;
    }

    return {
      batch,
      timeSteps: plan.compiled.timeSteps,
      classIds,
      probs,
      readbackBytes: plan.outputBytes,
    };
  }

  dispose(): void {
    for (const plan of this.#plans.values()) {
      plan.inputBuffer.destroy();
      for (const b of plan.slotBuffers) b.destroy();
      for (const u of plan.uniformBuffers) u.destroy();
      plan.readbackBuffer.destroy();
    }
    this.#plans.clear();
    for (const w of this.#weightBuffers.values()) w.destroy();
    this.#weightBuffers.clear();
    this.#dummyBiasBuffer.destroy();
  }
}
