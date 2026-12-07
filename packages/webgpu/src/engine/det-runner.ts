import {
  compileDetGraph,
  parseOnnxModel,
  type CompiledGraph,
  type CompiledOp,
  type FusedActivation,
  type OnnxGraph,
} from '@warpocr/core';
import { ACT_GELU, ACT_HARDSWISH, ACT_NONE, ACT_RELU, ACT_SIGMOID } from '../shaders/common.ts';
import { CONV2D_1X1_WGSL, CONV2D_GENERAL_WGSL, CONV_TRANSPOSE2D_WGSL } from '../shaders/conv.ts';
import {
  BINARY_BROADCAST_WGSL,
  CONCAT_COPY_WGSL,
  GLOBAL_AVG_POOL_WGSL,
  MAX_POOL2D_WGSL,
  PREPROCESS_DET_WGSL,
  RESIZE_NEAREST_WGSL,
  UNARY_WGSL,
} from '../shaders/ops.ts';

interface PipelineSet {
  readonly convGeneral: GPUComputePipeline;
  readonly conv1x1: GPUComputePipeline;
  readonly convTranspose: GPUComputePipeline;
  readonly maxPool: GPUComputePipeline;
  readonly globalAvgPool: GPUComputePipeline;
  readonly resizeNearest: GPUComputePipeline;
  readonly concatCopy: GPUComputePipeline;
  readonly binary: GPUComputePipeline;
  readonly unary: GPUComputePipeline;
  readonly preprocessDet: GPUComputePipeline;
}

interface EncodedDispatch {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly gx: number;
  readonly gy: number;
  readonly gz: number;
}

interface ShapePlan {
  readonly compiled: CompiledGraph;
  readonly inputBuffer: GPUBuffer;
  readonly slotBuffers: readonly GPUBuffer[];
  readonly uniformBuffers: readonly GPUBuffer[];
  readonly readbackBuffer: GPUBuffer;
  readonly outputBuffer: GPUBuffer;
  readonly outputBytes: number;
  readonly dispatches: readonly EncodedDispatch[];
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

export class WebGpuDetSession {
  readonly #device: GPUDevice;
  readonly #graph: OnnxGraph;
  readonly #pipelines: PipelineSet;
  readonly #weightBuffers: Map<string, GPUBuffer>;
  readonly #dummyBiasBuffer: GPUBuffer;
  readonly #linearSampler: GPUSampler;
  readonly #plans = new Map<string, ShapePlan>();

  private constructor(
    device: GPUDevice,
    graph: OnnxGraph,
    pipelines: PipelineSet,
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
  ): Promise<WebGpuDetSession> {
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
      convTranspose,
      maxPool,
      globalAvgPool,
      resizeNearest,
      concatCopy,
      binary,
      unary,
      preprocessDet,
    ] = await Promise.all([
      makePipeline(CONV2D_GENERAL_WGSL),
      makePipeline(CONV2D_1X1_WGSL),
      makePipeline(CONV_TRANSPOSE2D_WGSL),
      makePipeline(MAX_POOL2D_WGSL),
      makePipeline(GLOBAL_AVG_POOL_WGSL),
      makePipeline(RESIZE_NEAREST_WGSL),
      makePipeline(CONCAT_COPY_WGSL),
      makePipeline(BINARY_BROADCAST_WGSL),
      makePipeline(UNARY_WGSL),
      makePipeline(PREPROCESS_DET_WGSL),
    ]);

    const weightBuffers = new Map<string, GPUBuffer>();
    for (const [name, tensor] of model.graph.initializers) {
      if (tensor.data.byteLength === 0) continue;
      const byteLength = Math.max(4, Math.ceil(tensor.data.byteLength / 4) * 4);
      const buf = device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const src =
        tensor.data instanceof Float32Array ? tensor.data : Float32Array.from(tensor.data);
      device.queue.writeBuffer(buf, 0, src.buffer, src.byteOffset, src.byteLength);
      weightBuffers.set(name, buf);
    }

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

    return new WebGpuDetSession(
      device,
      model.graph,
      {
        convGeneral,
        conv1x1,
        convTranspose,
        maxPool,
        globalAvgPool,
        resizeNearest,
        concatCopy,
        binary,
        unary,
        preprocessDet,
      },
      weightBuffers,
      dummyBiasBuffer,
      linearSampler,
    );
  }

  #createUniform(words: ArrayBuffer): GPUBuffer {
    const buf = this.#device.createBuffer({
      size: words.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#device.queue.writeBuffer(buf, 0, words);
    return buf;
  }

  #getOrBuildPlan(height: number, width: number): ShapePlan {
    const key = `${String(height)}x${String(width)}`;
    const existing = this.#plans.get(key);
    if (existing) return existing;

    const compiled = compileDetGraph(this.#graph, [1, 3, height, width]);
    const inputBuffer = this.#device.createBuffer({
      size: 3 * height * width * 4,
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
      const w = this.#weightBuffers.get(name);
      if (w) return w;
      const meta = compiled.tensors.get(name);
      if (!meta || meta.slot < 0) {
        throw new Error(`No GPU buffer resolved for tensor "${name}"`);
      }
      return slotBuffers[meta.slot]!;
    };

    const uniformBuffers: GPUBuffer[] = [];
    const dispatches: EncodedDispatch[] = [];

    for (const op of compiled.ops) {
      this.#encodeOp(op, compiled, resolveBuffer, uniformBuffers, dispatches);
    }

    const outMeta = compiled.tensors.get(compiled.outputName);
    if (!outMeta || outMeta.slot < 0) throw new Error('Missing output buffer slot');
    const outputBuffer = slotBuffers[outMeta.slot]!;
    const outputBytes = outMeta.elements * 4;
    const readbackBuffer = this.#device.createBuffer({
      size: outputBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const plan: ShapePlan = {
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
    op: CompiledOp,
    compiled: CompiledGraph,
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
          u32[0] = inC;
          u32[1] = outC;
          u32[2] = outH * outW;
          u32[3] = op.bias ? 1 : 0;
          u32[4] = act.kind;
          f32[5] = act.alpha;
          f32[6] = act.beta;
          u32[7] = 0;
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
            gz: 1,
          });
        } else {
          const u = new ArrayBuffer(80);
          const u32 = new Uint32Array(u);
          const f32 = new Float32Array(u);
          u32[0] = inC;
          u32[1] = inH;
          u32[2] = inW;
          u32[3] = outC;
          u32[4] = outH;
          u32[5] = outW;
          u32[6] = kH;
          u32[7] = kW;
          u32[8] = op.strides[0];
          u32[9] = op.strides[1];
          u32[10] = op.pads[0];
          u32[11] = op.pads[1];
          u32[12] = op.dilations[0];
          u32[13] = op.dilations[1];
          u32[14] = op.group;
          u32[15] = op.bias ? 1 : 0;
          u32[16] = act.kind;
          f32[17] = act.alpha;
          f32[18] = act.beta;
          u32[19] = 0;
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
            gz: outC,
          });
        }
        break;
      }

      case 'convTranspose2d': {
        const inS = shapeOf(op.input);
        const wS = shapeOf(op.weight);
        const outS = shapeOf(op.output);
        const act = encodeActivation(op.activation);
        const u = new ArrayBuffer(64);
        const u32 = new Uint32Array(u);
        const f32 = new Float32Array(u);
        u32[0] = inS[1]!;
        u32[1] = inS[2]!;
        u32[2] = inS[3]!;
        u32[3] = outS[1]!;
        u32[4] = outS[2]!;
        u32[5] = outS[3]!;
        u32[6] = wS[2]!;
        u32[7] = wS[3]!;
        u32[8] = op.strides[0];
        u32[9] = op.strides[1];
        u32[10] = op.pads[0];
        u32[11] = op.pads[1];
        u32[12] = op.bias ? 1 : 0;
        u32[13] = act.kind;
        f32[14] = act.alpha;
        f32[15] = act.beta;
        const uBuf = this.#createUniform(u);
        uniformBuffers.push(uBuf);

        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.convTranspose.getBindGroupLayout(0),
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
          pipeline: this.#pipelines.convTranspose,
          bindGroup: bg,
          gx: ceilDiv(outS[3]!, 8),
          gy: ceilDiv(outS[2]!, 8),
          gz: outS[1]!,
        });
        break;
      }

      case 'maxPool2d': {
        const inS = shapeOf(op.input);
        const outS = shapeOf(op.output);
        const u = new Uint32Array([
          inS[1]!,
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
          0,
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.maxPool.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.maxPool,
          bindGroup: bg,
          gx: ceilDiv(outS[3]!, 8),
          gy: ceilDiv(outS[2]!, 8),
          gz: inS[1]!,
        });
        break;
      }

      case 'globalAvgPool': {
        const inS = shapeOf(op.input);
        const u = new Uint32Array([inS[1]!, inS[2]! * inS[3]!, 0, 0]);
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
          gx: inS[1]!,
          gy: 1,
          gz: 1,
        });
        break;
      }

      case 'resizeNearest': {
        const inS = shapeOf(op.input);
        const outS = shapeOf(op.output);
        const u = new Uint32Array([
          inS[1]!,
          inS[2]!,
          inS[3]!,
          outS[2]!,
          outS[3]!,
          op.scaleH,
          op.scaleW,
          0,
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.resizeNearest.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.input) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 2, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.resizeNearest,
          bindGroup: bg,
          gx: ceilDiv(outS[3]!, 8),
          gy: ceilDiv(outS[2]!, 8),
          gz: inS[1]!,
        });
        break;
      }

      case 'concat': {
        let offset = 0;
        const dstBuf = resolveBuffer(op.output);
        for (const inp of op.inputs) {
          const meta = compiled.tensors.get(inp)!;
          const u = new Uint32Array([meta.elements, offset, 0, 0]);
          const uBuf = this.#createUniform(u.buffer);
          uniformBuffers.push(uBuf);
          const bg = this.#device.createBindGroup({
            layout: this.#pipelines.concatCopy.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: resolveBuffer(inp) } },
              { binding: 1, resource: { buffer: dstBuf } },
              { binding: 2, resource: { buffer: uBuf } },
            ],
          });
          dispatches.push({
            pipeline: this.#pipelines.concatCopy,
            bindGroup: bg,
            gx: ceilDiv(meta.elements, 256),
            gy: 1,
            gz: 1,
          });
          offset += meta.elements;
        }
        break;
      }

      case 'binary': {
        const outS = pad4D(shapeOf(op.output));
        const aS = pad4D(shapeOf(op.a));
        const bS = pad4D(shapeOf(op.b));
        const total = outS[0] * outS[1] * outS[2] * outS[3];
        const opKind = op.kind === 'add' ? 0 : op.kind === 'mul' ? 1 : 2;
        const u = new Uint32Array([
          opKind,
          total,
          outS[1],
          outS[2],
          outS[3],
          aS[1],
          aS[2],
          aS[3],
          bS[1],
          bS[2],
          bS[3],
          0,
        ]);
        const uBuf = this.#createUniform(u.buffer);
        uniformBuffers.push(uBuf);
        const bg = this.#device.createBindGroup({
          layout: this.#pipelines.binary.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: resolveBuffer(op.a) } },
            { binding: 1, resource: { buffer: resolveBuffer(op.b) } },
            { binding: 2, resource: { buffer: resolveBuffer(op.output) } },
            { binding: 3, resource: { buffer: uBuf } },
          ],
        });
        dispatches.push({
          pipeline: this.#pipelines.binary,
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
    }
  }

  async runTensor(
    input: Float32Array,
    height: number,
    width: number,
  ): Promise<{ data: Float32Array; height: number; width: number }> {
    const plan = this.#getOrBuildPlan(height, width);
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
    const copy = new Float32Array(plan.readbackBuffer.getMappedRange().slice(0));
    plan.readbackBuffer.unmap();
    return {
      data: copy,
      height: plan.compiled.outputShape[2]!,
      width: plan.compiled.outputShape[3]!,
    };
  }

  async runTexture(
    source: GPUCopyExternalImageSource,
    srcWidth: number,
    srcHeight: number,
    maxSide = 1600,
    multiple = 32,
  ): Promise<{
    data: Float32Array;
    height: number;
    width: number;
    resizedWidth: number;
    resizedHeight: number;
    texture: GPUTexture;
  }> {
    const scale = Math.min(1, maxSide / Math.max(srcWidth, srcHeight));
    const resizedWidth = Math.max(1, Math.round(srcWidth * scale));
    const resizedHeight = Math.max(1, Math.round(srcHeight * scale));
    const dstW = Math.max(multiple, Math.ceil(resizedWidth / multiple) * multiple);
    const dstH = Math.max(multiple, Math.ceil(resizedHeight / multiple) * multiple);

    const texture = this.#device.createTexture({
      size: [srcWidth, srcHeight],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.#device.queue.copyExternalImageToTexture(
      { source },
      { texture },
      { width: srcWidth, height: srcHeight },
    );

    const plan = this.#getOrBuildPlan(dstH, dstW);
    const preUniform = this.#createUniform(
      new Uint32Array([srcWidth, srcHeight, dstW, dstH, resizedWidth, resizedHeight, 0, 0]).buffer,
    );
    const preBg = this.#device.createBindGroup({
      layout: this.#pipelines.preprocessDet.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.createView() },
        { binding: 1, resource: this.#linearSampler },
        { binding: 2, resource: { buffer: plan.inputBuffer } },
        { binding: 3, resource: { buffer: preUniform } },
      ],
    });

    const encoder = this.#device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.#pipelines.preprocessDet);
    pass.setBindGroup(0, preBg);
    pass.dispatchWorkgroups(ceilDiv(dstW, 8), ceilDiv(dstH, 8), 1);
    for (const d of plan.dispatches) {
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(d.gx, d.gy, d.gz);
    }
    pass.end();
    encoder.copyBufferToBuffer(plan.outputBuffer, 0, plan.readbackBuffer, 0, plan.outputBytes);
    this.#device.queue.submit([encoder.finish()]);

    await plan.readbackBuffer.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(plan.readbackBuffer.getMappedRange().slice(0));
    plan.readbackBuffer.unmap();
    preUniform.destroy();

    return {
      data: copy,
      height: plan.compiled.outputShape[2]!,
      width: plan.compiled.outputShape[3]!,
      resizedWidth,
      resizedHeight,
      texture,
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
