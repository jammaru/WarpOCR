import type { OnnxGraph, OnnxNode, OnnxTensor } from '../onnx/parser.ts';
import type { FusedActivation } from './compiler.ts';

export type RecCompiledOp =
  | {
      readonly op: 'conv2d';
      readonly input: string;
      readonly weight: string;
      readonly bias: string | null;
      readonly output: string;
      readonly strides: readonly [number, number];
      readonly pads: readonly [number, number, number, number];
      readonly dilations: readonly [number, number];
      readonly group: number;
      readonly activation: FusedActivation;
    }
  | {
      readonly op: 'maxPool2d';
      readonly input: string;
      readonly output: string;
      readonly kernel: readonly [number, number];
      readonly strides: readonly [number, number];
      readonly pads: readonly [number, number, number, number];
    }
  | {
      readonly op: 'avgPool2d';
      readonly input: string;
      readonly output: string;
      readonly kernel: readonly [number, number];
      readonly strides: readonly [number, number];
      readonly pads: readonly [number, number, number, number];
    }
  | {
      readonly op: 'globalAvgPool';
      readonly input: string;
      readonly output: string;
    }
  | {
      readonly op: 'concatAxis1';
      readonly inputs: readonly string[];
      readonly output: string;
    }
  | {
      readonly op: 'binary';
      readonly kind: 'add' | 'mul' | 'div' | 'sub';
      readonly a: string;
      readonly b: string;
      readonly output: string;
    }
  | {
      readonly op: 'unary';
      readonly kind: 'relu' | 'sigmoid' | 'erf' | 'gelu' | 'hardsigmoid' | 'hardswish';
      readonly input: string;
      readonly output: string;
      readonly alpha?: number;
      readonly beta?: number;
    }
  | {
      readonly op: 'layerNorm';
      readonly input: string;
      readonly gamma: string;
      readonly beta: string;
      readonly output: string;
      readonly eps: number;
    }
  | {
      readonly op: 'transpose';
      readonly input: string;
      readonly output: string;
      readonly perm: readonly number[];
    }
  | {
      readonly op: 'sliceAxis0';
      readonly input: string;
      readonly output: string;
      readonly index: number;
    }
  | {
      readonly op: 'matmul';
      readonly a: string;
      readonly b: string;
      readonly bias: string | null;
      readonly output: string;
    }
  | {
      readonly op: 'softmaxLast';
      readonly input: string;
      readonly output: string;
    }
  | {
      readonly op: 'fusedCtcArgMax';
      readonly input: string;
      readonly weight: string;
      readonly bias: string;
      readonly output: string;
    };

export interface RecTensorMeta {
  readonly name: string;
  readonly shape: readonly number[];
  readonly elements: number;
  readonly isInitializer: boolean;
  readonly slot: number;
}

export interface CompiledRecGraph {
  readonly inputName: string;
  readonly outputName: string;
  readonly inputShape: readonly [number, number, number, number];
  readonly outputShape: readonly number[];
  readonly timeSteps: number;
  readonly numClasses: number;
  readonly fusedCtcHead: boolean;
  readonly ops: readonly RecCompiledOp[];
  readonly tensors: ReadonlyMap<string, RecTensorMeta>;
  readonly initializers: ReadonlyMap<string, OnnxTensor>;
  readonly slotSizes: readonly number[];
}

function numAttr(node: OnnxNode, key: string, fallback: number): number {
  const v = node.attrs[key];
  return typeof v === 'number' ? v : fallback;
}

function strAttr(node: OnnxNode, key: string, fallback: string): string {
  const v = node.attrs[key];
  return typeof v === 'string' ? v : fallback;
}

function intsAttr(node: OnnxNode, key: string, fallback: readonly number[]): readonly number[] {
  const v = node.attrs[key];
  return Array.isArray(v) ? (v as number[]) : fallback;
}

function shapeElements(shape: readonly number[]): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

function broadcastShape(a: readonly number[], b: readonly number[]): readonly number[] {
  const rank = Math.max(a.length, b.length);
  const out = new Array<number>(rank);
  for (let i = 0; i < rank; i += 1) {
    const da = a[a.length - 1 - i] ?? 1;
    const db = b[b.length - 1 - i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`Incompatible broadcast shapes: [${a.join(',')}] vs [${b.join(',')}]`);
    }
    out[rank - 1 - i] = Math.max(da, db);
  }
  return out;
}

function computePads(
  inH: number,
  inW: number,
  kH: number,
  kW: number,
  sH: number,
  sW: number,
  dH: number,
  dW: number,
  autoPad: string,
  explicitPads: readonly number[],
): readonly [number, number, number, number] {
  if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') {
    const outH = Math.ceil(inH / sH);
    const outW = Math.ceil(inW / sW);
    const effKH = (kH - 1) * dH + 1;
    const effKW = (kW - 1) * dW + 1;
    const padH = Math.max(0, (outH - 1) * sH + effKH - inH);
    const padW = Math.max(0, (outW - 1) * sW + effKW - inW);
    const top = autoPad === 'SAME_UPPER' ? Math.floor(padH / 2) : Math.ceil(padH / 2);
    const left = autoPad === 'SAME_UPPER' ? Math.floor(padW / 2) : Math.ceil(padW / 2);
    return [top, left, padH - top, padW - left];
  }
  return [explicitPads[0] ?? 0, explicitPads[1] ?? 0, explicitPads[2] ?? 0, explicitPads[3] ?? 0];
}

function scalarValue(inits: ReadonlyMap<string, OnnxTensor>, name: string): number | null {
  const t = inits.get(name);
  if (!t || t.data.length !== 1) return null;
  return t.data[0] ?? null;
}

export function getRecOpInputs(op: RecCompiledOp): readonly string[] {
  switch (op.op) {
    case 'conv2d':
      return op.bias ? [op.input, op.weight, op.bias] : [op.input, op.weight];
    case 'maxPool2d':
    case 'avgPool2d':
    case 'globalAvgPool':
    case 'unary':
    case 'transpose':
    case 'sliceAxis0':
    case 'softmaxLast':
      return [op.input];
    case 'concatAxis1':
      return op.inputs;
    case 'binary':
      return [op.a, op.b];
    case 'layerNorm':
      return [op.input, op.gamma, op.beta];
    case 'matmul':
      return op.bias ? [op.a, op.b, op.bias] : [op.a, op.b];
    case 'fusedCtcArgMax':
      return [op.input, op.weight, op.bias];
  }
}

export function compileRecGraph(
  graph: OnnxGraph,
  inputShape: readonly [number, number, number, number],
  options: { readonly fuseCtcHead?: boolean } = {},
): CompiledRecGraph {
  const fuseCtcHead = options.fuseCtcHead ?? true;
  const inputName = graph.inputs[0]?.name ?? 'x';
  const rawOutputName = graph.outputs[0]?.name;
  if (!rawOutputName) throw new Error('ONNX rec graph has no declared output');

  const initializers = new Map<string, OnnxTensor>(graph.initializers);

  // 1. Strip Identity nodes via alias resolution
  const alias = new Map<string, string>();
  const resolveAlias = (name: string): string => {
    let cur = name;
    while (alias.has(cur)) cur = alias.get(cur)!;
    return cur;
  };

  const noIdNodes: OnnxNode[] = [];
  for (const node of graph.nodes) {
    if (node.opType === 'Identity') {
      const src = resolveAlias(node.inputs[0] ?? '');
      const dst = node.outputs[0] ?? '';
      if (dst) alias.set(dst, src);
      continue;
    }
    noIdNodes.push({
      ...node,
      inputs: node.inputs.map((i) => (i ? resolveAlias(i) : i)),
    });
  }

  // 2. Fold BatchNormalization into preceding Conv
  const consumerCount1 = new Map<string, number>();
  consumerCount1.set(resolveAlias(rawOutputName), 1);
  for (const n of noIdNodes) {
    for (const inp of n.inputs) {
      if (inp) consumerCount1.set(inp, (consumerCount1.get(inp) ?? 0) + 1);
    }
  }

  const cleanNodes: OnnxNode[] = [];
  for (let i = 0; i < noIdNodes.length; i += 1) {
    const node = noIdNodes[i]!;
    const next = noIdNodes[i + 1];
    if (
      node.opType === 'Conv' &&
      next &&
      next.opType === 'BatchNormalization' &&
      next.inputs[0] === node.outputs[0] &&
      consumerCount1.get(node.outputs[0]!) === 1
    ) {
      const wTensor = initializers.get(node.inputs[1]!)!;
      const bTensor = node.inputs[2] ? initializers.get(node.inputs[2]) : undefined;
      const gamma = initializers.get(next.inputs[1]!)!.data;
      const beta = initializers.get(next.inputs[2]!)!.data;
      const mean = initializers.get(next.inputs[3]!)!.data;
      const variance = initializers.get(next.inputs[4]!)!.data;
      const eps = numAttr(next, 'epsilon', 1e-5);

      const outC = wTensor.dims[0]!;
      const perOutC = wTensor.data.length / outC;
      const newW = new Float32Array(wTensor.data.length);
      const newB = new Float32Array(outC);

      for (let oc = 0; oc < outC; oc += 1) {
        const scale = gamma[oc]! / Math.sqrt(variance[oc]! + eps);
        const origB = bTensor ? bTensor.data[oc]! : 0;
        newB[oc] = (origB - mean[oc]!) * scale + beta[oc]!;
        const base = oc * perOutC;
        for (let k = 0; k < perOutC; k += 1) {
          newW[base + k] = wTensor.data[base + k]! * scale;
        }
      }

      const wName = `${node.inputs[1]!}_bnfolded_${String(i)}`;
      const bName = `${node.inputs[1]!}_bnfolded_bias_${String(i)}`;
      initializers.set(wName, { name: wName, dataType: 1, dims: wTensor.dims, data: newW });
      initializers.set(bName, { name: bName, dataType: 1, dims: [outC], data: newB });

      cleanNodes.push({
        ...node,
        inputs: [node.inputs[0]!, wName, bName],
        outputs: next.outputs,
      });
      i += 1;
      continue;
    }
    cleanNodes.push(node);
  }

  const resolvedOutputName = resolveAlias(rawOutputName);
  const consumers = new Map<string, number>();
  consumers.set(resolvedOutputName, 1);
  for (const n of cleanNodes) {
    for (const inp of n.inputs) {
      if (inp) consumers.set(inp, (consumers.get(inp) ?? 0) + 1);
    }
  }

  // Track both tensor shapes and compile-time integer constant vectors (for Shape/Slice/Concat/Reshape)
  const shapes = new Map<string, readonly number[]>();
  const constInts = new Map<string, readonly number[]>();
  const viewAlias = new Map<string, string>();
  const resolveView = (name: string): string => {
    let cur = name;
    while (viewAlias.has(cur)) cur = viewAlias.get(cur)!;
    return cur;
  };

  shapes.set(inputName, inputShape);
  for (const [name, tensor] of initializers) {
    shapes.set(name, tensor.dims);
    if (tensor.data instanceof Int32Array || tensor.dataType === 6 || tensor.dataType === 7) {
      constInts.set(name, Array.from(tensor.data));
    }
  }

  const getShape = (name: string): readonly number[] => {
    const s = shapes.get(name);
    if (!s) throw new Error(`Missing inferred shape for rec tensor "${name}"`);
    return s;
  };

  const skipped = new Set<OnnxNode>();
  const rawOps: RecCompiledOp[] = [];

  for (let i = 0; i < cleanNodes.length; i += 1) {
    const node = cleanNodes[i]!;
    if (skipped.has(node)) continue;

    // Constant-fold Shape
    if (node.opType === 'Shape') {
      const srcShape = getShape(node.inputs[0]!);
      const out = node.outputs[0]!;
      constInts.set(out, [...srcShape]);
      shapes.set(out, [srcShape.length]);
      continue;
    }

    // Constant-fold shape Slice / Squeeze / Unsqueeze / Concat
    if (node.opType === 'Slice' && constInts.has(node.inputs[0]!)) {
      const arr = constInts.get(node.inputs[0]!)!;
      const starts = constInts.get(node.inputs[1]!) ?? [0];
      const ends = constInts.get(node.inputs[2]!) ?? [arr.length];
      const out = node.outputs[0]!;
      const sliced = arr.slice(starts[0], ends[0]);
      constInts.set(out, sliced);
      shapes.set(out, [sliced.length]);
      continue;
    }

    if (node.opType === 'Squeeze' && constInts.has(node.inputs[0]!)) {
      const arr = constInts.get(node.inputs[0]!)!;
      const out = node.outputs[0]!;
      constInts.set(out, [...arr]);
      shapes.set(out, []);
      continue;
    }

    if (node.opType === 'Unsqueeze' && constInts.has(node.inputs[0]!)) {
      const arr = constInts.get(node.inputs[0]!)!;
      const out = node.outputs[0]!;
      constInts.set(out, [...arr]);
      shapes.set(out, [arr.length]);
      continue;
    }

    if (node.opType === 'Concat' && node.inputs.every((inp) => constInts.has(inp))) {
      const merged: number[] = [];
      for (const inp of node.inputs) merged.push(...constInts.get(inp)!);
      const out = node.outputs[0]!;
      constInts.set(out, merged);
      shapes.set(out, [merged.length]);
      continue;
    }

    // Zero-copy view ops: Reshape, Squeeze (on float tensor)
    if (node.opType === 'Reshape') {
      const src = node.inputs[0]!;
      const targetSpec = constInts.get(node.inputs[1]!);
      if (!targetSpec) throw new Error(`Dynamic Reshape shape not folded for ${node.name}`);
      const srcShape = getShape(src);
      const total = shapeElements(srcShape);
      const outShape = targetSpec.map((d, idx) => (d === 0 ? srcShape[idx]! : d));
      const negIdx = outShape.indexOf(-1);
      if (negIdx >= 0) {
        let known = 1;
        for (let k = 0; k < outShape.length; k += 1) {
          if (k !== negIdx) known *= outShape[k]!;
        }
        outShape[negIdx] = total / known;
      }
      const out = node.outputs[0]!;
      shapes.set(out, outShape);
      viewAlias.set(out, resolveView(src));
      continue;
    }

    if (node.opType === 'Squeeze') {
      const src = node.inputs[0]!;
      const srcShape = getShape(src);
      const axes = intsAttr(node, 'axes', []).map((a) => (a < 0 ? a + srcShape.length : a));
      const axisSet = new Set(axes);
      const outShape = srcShape.filter(
        (d, idx) => !(axisSet.size > 0 ? axisSet.has(idx) : d === 1),
      );
      const out = node.outputs[0]!;
      shapes.set(out, outShape);
      viewAlias.set(out, resolveView(src));
      continue;
    }

    // Fuse LayerNorm: ReduceMean(axis=-1) -> Sub -> Pow(2) -> ReduceMean(axis=-1) -> Add(eps) -> Sqrt -> Div -> Mul(gamma) -> Add(beta)
    if (node.opType === 'ReduceMean') {
      const axes = intsAttr(node, 'axes', []);
      if (axes.length === 1 && axes[0] === -1 && i + 8 < cleanNodes.length) {
        const n1 = cleanNodes[i + 1]!; // Sub
        const n2 = cleanNodes[i + 2]!; // Pow
        const n3 = cleanNodes[i + 3]!; // ReduceMean
        const n4 = cleanNodes[i + 4]!; // Add(eps)
        const n5 = cleanNodes[i + 5]!; // Sqrt
        const n6 = cleanNodes[i + 6]!; // Div
        const n7 = cleanNodes[i + 7]!; // Mul(gamma)
        const n8 = cleanNodes[i + 8]!; // Add(beta)
        if (
          n1.opType === 'Sub' &&
          n2.opType === 'Pow' &&
          n3.opType === 'ReduceMean' &&
          n4.opType === 'Add' &&
          n5.opType === 'Sqrt' &&
          n6.opType === 'Div' &&
          n7.opType === 'Mul' &&
          n8.opType === 'Add'
        ) {
          const x = node.inputs[0]!;
          const epsName = n4.inputs[0] === n3.outputs[0] ? n4.inputs[1]! : n4.inputs[0]!;
          const eps = scalarValue(initializers, epsName) ?? 1e-5;
          const gamma = n7.inputs[0] === n6.outputs[0] ? n7.inputs[1]! : n7.inputs[0]!;
          const beta = n8.inputs[0] === n7.outputs[0] ? n8.inputs[1]! : n8.inputs[0]!;
          const out = n8.outputs[0]!;
          for (let k = 1; k <= 8; k += 1) skipped.add(cleanNodes[i + k]!);
          shapes.set(out, getShape(x));
          rawOps.push({
            op: 'layerNorm',
            input: resolveView(x),
            gamma,
            beta,
            output: out,
            eps,
          });
          continue;
        }
      }
    }

    // Fuse HardSwish
    if (node.opType === 'HardSigmoid') {
      const x = node.inputs[0]!;
      const hsOut = node.outputs[0]!;
      const alpha = numAttr(node, 'alpha', 0.2);
      const beta = numAttr(node, 'beta', 0.5);
      const next = cleanNodes[i + 1];
      if (
        next &&
        next.opType === 'Mul' &&
        consumers.get(hsOut) === 1 &&
        ((next.inputs[0] === x && next.inputs[1] === hsOut) ||
          (next.inputs[0] === hsOut && next.inputs[1] === x))
      ) {
        const out = next.outputs[0]!;
        skipped.add(next);
        shapes.set(out, getShape(x));
        rawOps.push({
          op: 'unary',
          kind: 'hardswish',
          input: resolveView(x),
          output: out,
          alpha,
          beta,
        });
        continue;
      }
      shapes.set(hsOut, getShape(x));
      rawOps.push({
        op: 'unary',
        kind: 'hardsigmoid',
        input: resolveView(x),
        output: hsOut,
        alpha,
        beta,
      });
      continue;
    }

    // Fuse GELU
    if (node.opType === 'Div') {
      const x = node.inputs[0]!;
      const c = scalarValue(initializers, node.inputs[1] ?? '');
      if (c !== null && Math.abs(c - Math.SQRT2) < 1e-3 && i + 4 < cleanNodes.length) {
        const n1 = cleanNodes[i + 1]!;
        const n2 = cleanNodes[i + 2]!;
        const n3 = cleanNodes[i + 3]!;
        const n4 = cleanNodes[i + 4]!;
        const divOut = node.outputs[0]!;
        if (
          n1.opType === 'Erf' &&
          n1.inputs[0] === divOut &&
          consumers.get(divOut) === 1 &&
          n2.opType === 'Add' &&
          n2.inputs.includes(n1.outputs[0]!) &&
          consumers.get(n1.outputs[0]!) === 1 &&
          n3.opType === 'Mul' &&
          n4.opType === 'Mul'
        ) {
          const addOther = n2.inputs[0] === n1.outputs[0] ? n2.inputs[1]! : n2.inputs[0]!;
          const addC = scalarValue(initializers, addOther);
          const addOut = n2.outputs[0]!;
          const m3Out = n3.outputs[0]!;
          if (addC !== null && Math.abs(addC - 1) < 1e-4 && consumers.get(addOut) === 1) {
            const m3HasAdd = n3.inputs.includes(addOut);
            const m4HasM3 = n4.inputs.includes(m3Out) && consumers.get(m3Out) === 1;
            if (m3HasAdd && m4HasM3) {
              const m3Other = n3.inputs[0] === addOut ? n3.inputs[1]! : n3.inputs[0]!;
              const m4Other = n4.inputs[0] === m3Out ? n4.inputs[1]! : n4.inputs[0]!;
              const c3 = scalarValue(initializers, m3Other);
              const c4 = scalarValue(initializers, m4Other);
              const isGelu =
                (m3Other === x && c4 !== null && Math.abs(c4 - 0.5) < 1e-4) ||
                (m4Other === x && c3 !== null && Math.abs(c3 - 0.5) < 1e-4);
              if (isGelu) {
                const out = n4.outputs[0]!;
                skipped.add(n1);
                skipped.add(n2);
                skipped.add(n3);
                skipped.add(n4);
                shapes.set(out, getShape(x));
                rawOps.push({ op: 'unary', kind: 'gelu', input: resolveView(x), output: out });
                continue;
              }
            }
          }
        }
      }
    }

    switch (node.opType) {
      case 'Conv': {
        const input = node.inputs[0]!;
        const weight = node.inputs[1]!;
        const bias = node.inputs[2] || null;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const wShape = getShape(weight);
        const strides = intsAttr(node, 'strides', [1, 1]);
        const dilations = intsAttr(node, 'dilations', [1, 1]);
        const group = numAttr(node, 'group', 1);
        const autoPad = strAttr(node, 'auto_pad', 'NOTSET');
        const explicitPads = intsAttr(node, 'pads', [0, 0, 0, 0]);
        const kH = wShape[2]!;
        const kW = wShape[3]!;
        const sH = strides[0] ?? 1;
        const sW = strides[1] ?? 1;
        const dH = dilations[0] ?? 1;
        const dW = dilations[1] ?? 1;
        const pads = computePads(
          inShape[2]!,
          inShape[3]!,
          kH,
          kW,
          sH,
          sW,
          dH,
          dW,
          autoPad,
          explicitPads,
        );
        const outH = Math.floor((inShape[2]! + pads[0] + pads[2] - dH * (kH - 1) - 1) / sH) + 1;
        const outW = Math.floor((inShape[3]! + pads[1] + pads[3] - dW * (kW - 1) - 1) / sW) + 1;
        shapes.set(output, [inShape[0]!, wShape[0]!, outH, outW]);
        rawOps.push({
          op: 'conv2d',
          input: resolveView(input),
          weight,
          bias,
          output,
          strides: [sH, sW],
          pads,
          dilations: [dH, dW],
          group,
          activation: { kind: 'none' },
        });
        break;
      }

      case 'MaxPool':
      case 'AveragePool': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const kernel = intsAttr(node, 'kernel_shape', [2, 2]);
        const strides = intsAttr(node, 'strides', [1, 1]);
        const autoPad = strAttr(node, 'auto_pad', 'NOTSET');
        const explicitPads = intsAttr(node, 'pads', [0, 0, 0, 0]);
        const kH = kernel[0] ?? 2;
        const kW = kernel[1] ?? 2;
        const sH = strides[0] ?? 1;
        const sW = strides[1] ?? 1;
        const pads = computePads(
          inShape[2]!,
          inShape[3]!,
          kH,
          kW,
          sH,
          sW,
          1,
          1,
          autoPad,
          explicitPads,
        );
        const outH = Math.floor((inShape[2]! + pads[0] + pads[2] - kH) / sH) + 1;
        const outW = Math.floor((inShape[3]! + pads[1] + pads[3] - kW) / sW) + 1;
        shapes.set(output, [inShape[0]!, inShape[1]!, outH, outW]);
        rawOps.push({
          op: node.opType === 'MaxPool' ? 'maxPool2d' : 'avgPool2d',
          input: resolveView(input),
          output,
          kernel: [kH, kW],
          strides: [sH, sW],
          pads,
        });
        break;
      }

      case 'GlobalAveragePool':
      case 'ReduceMean': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        shapes.set(output, [inShape[0]!, inShape[1]!, 1, 1]);
        rawOps.push({ op: 'globalAvgPool', input: resolveView(input), output });
        break;
      }

      case 'Concat': {
        const axis = numAttr(node, 'axis', 1);
        if (axis !== 1) throw new Error(`Unsupported float Concat axis=${String(axis)}`);
        const output = node.outputs[0]!;
        const firstShape = [...getShape(node.inputs[0]!)];
        let axisSum = 0;
        for (const inp of node.inputs) axisSum += getShape(inp)[1]!;
        firstShape[1] = axisSum;
        shapes.set(output, firstShape);
        rawOps.push({
          op: 'concatAxis1',
          inputs: node.inputs.map((inp) => resolveView(inp)),
          output,
        });
        break;
      }

      case 'Transpose': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const perm = intsAttr(node, 'perm', []);
        const outShape = perm.map((p) => inShape[p]!);
        shapes.set(output, outShape);
        rawOps.push({ op: 'transpose', input, output, perm });
        break;
      }

      case 'Slice': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const starts = constInts.get(node.inputs[1]!) ?? [0];
        const ends = constInts.get(node.inputs[2]!) ?? [1];
        const axes = constInts.get(node.inputs[3]!) ?? [0];
        if (axes[0] !== 0 || ends[0]! - starts[0]! !== 1) {
          throw new Error(`Unsupported float Slice in ${node.name}`);
        }
        const outShape = [1, ...inShape.slice(1)];
        shapes.set(output, outShape);
        rawOps.push({
          op: 'sliceAxis0',
          input: resolveView(input),
          output,
          index: starts[0]!,
        });
        break;
      }

      case 'MatMul': {
        const a = node.inputs[0]!;
        const b = node.inputs[1]!;
        const output = node.outputs[0]!;
        const aS = getShape(a);
        const bS = getShape(b);
        const m = aS[aS.length - 2]!;
        const n = bS[bS.length - 1]!;
        const batchDims = aS.slice(0, -2);
        shapes.set(output, [...batchDims, m, n]);
        rawOps.push({
          op: 'matmul',
          a,
          b,
          bias: null,
          output,
        });
        break;
      }

      case 'Softmax': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        shapes.set(output, getShape(input));
        rawOps.push({ op: 'softmaxLast', input: resolveView(input), output });
        break;
      }

      case 'Add':
      case 'Mul':
      case 'Div':
      case 'Sub': {
        const a = node.inputs[0]!;
        const b = node.inputs[1]!;
        const output = node.outputs[0]!;
        shapes.set(output, broadcastShape(getShape(a), getShape(b)));
        const kind =
          node.opType === 'Add'
            ? 'add'
            : node.opType === 'Mul'
              ? 'mul'
              : node.opType === 'Div'
                ? 'div'
                : 'sub';
        rawOps.push({
          op: 'binary',
          kind,
          a,
          b,
          output,
        });
        break;
      }

      case 'Relu':
      case 'Sigmoid':
      case 'Erf': {
        const input = node.inputs[0]!;
        const output = node.outputs[0]!;
        shapes.set(output, getShape(input));
        const kind =
          node.opType === 'Relu' ? 'relu' : node.opType === 'Sigmoid' ? 'sigmoid' : 'erf';
        rawOps.push({ op: 'unary', kind, input: resolveView(input), output });
        break;
      }

      default:
        throw new Error(`Unsupported ONNX operator in rec compiler: ${node.opType}`);
    }
  }

  // 3. Fuse Conv+Act, MatMul+Bias, and final MatMul+Bias+Softmax -> fusedCtcArgMax!
  const opConsumerCounts = new Map<string, number>();
  opConsumerCounts.set(resolvedOutputName, 1);
  for (const op of rawOps) {
    for (const inp of getRecOpInputs(op)) {
      opConsumerCounts.set(inp, (opConsumerCounts.get(inp) ?? 0) + 1);
    }
  }

  const ops: RecCompiledOp[] = [];
  let didFuseCtc = false;
  const finalShape = getShape(resolvedOutputName);
  const timeSteps = finalShape[1]!;
  const numClasses = finalShape[2]!;

  for (let i = 0; i < rawOps.length; i += 1) {
    const cur = rawOps[i]!;
    const next = rawOps[i + 1];
    const next2 = rawOps[i + 2];

    // Fuse final MatMul + Add(bias) + Softmax -> fusedCtcArgMax
    if (
      fuseCtcHead &&
      cur.op === 'matmul' &&
      next?.op === 'binary' &&
      next.kind === 'add' &&
      next2?.op === 'softmaxLast' &&
      next2.output === resolvedOutputName &&
      next.a === cur.output &&
      next2.input === next.output &&
      opConsumerCounts.get(cur.output) === 1 &&
      opConsumerCounts.get(next.output) === 1
    ) {
      didFuseCtc = true;
      // Output shape is [B, T, 2] where each timestep stores (u32 classId, f32 prob) = 2x 32-bit words
      shapes.set(resolvedOutputName, [inputShape[0], timeSteps, 2]);
      ops.push({
        op: 'fusedCtcArgMax',
        input: cur.a,
        weight: cur.b,
        bias: next.b,
        output: resolvedOutputName,
      });
      i += 2;
      continue;
    }

    // Fuse MatMul + 1D Bias Add
    if (
      cur.op === 'matmul' &&
      cur.bias === null &&
      next?.op === 'binary' &&
      next.kind === 'add' &&
      next.a === cur.output &&
      initializers.has(next.b) &&
      getShape(next.b).length === 1 &&
      opConsumerCounts.get(cur.output) === 1
    ) {
      ops.push({ ...cur, bias: next.b, output: next.output });
      i += 1;
      continue;
    }

    // Fuse Conv + channel-bias Add (+ Activation). PP-OCR recognition graphs
    // export convolution bias as a separate broadcast Add, unlike the detector.
    if (
      cur.op === 'conv2d' &&
      cur.bias === null &&
      next?.op === 'binary' &&
      next.kind === 'add' &&
      opConsumerCounts.get(cur.output) === 1 &&
      (next.a === cur.output || next.b === cur.output)
    ) {
      const biasName = next.a === cur.output ? next.b : next.a;
      const biasTensor = initializers.get(biasName);
      const convChannels = getShape(cur.output)[1]!;
      const isChannelBias =
        biasTensor !== undefined &&
        biasTensor.dims.length === 4 &&
        biasTensor.dims[0] === 1 &&
        biasTensor.dims[1] === convChannels &&
        biasTensor.dims[2] === 1 &&
        biasTensor.dims[3] === 1;
      if (biasTensor && isChannelBias) {
        let output = next.output;
        let activation: FusedActivation = { kind: 'none' };
        let consumed = 1;
        if (
          next2?.op === 'unary' &&
          next2.input === next.output &&
          opConsumerCounts.get(next.output) === 1 &&
          (next2.kind === 'relu' ||
            next2.kind === 'sigmoid' ||
            next2.kind === 'gelu' ||
            next2.kind === 'hardswish')
        ) {
          activation =
            next2.kind === 'hardswish'
              ? { kind: 'hardswish', alpha: next2.alpha ?? 0.2, beta: next2.beta ?? 0.5 }
              : { kind: next2.kind };
          output = next2.output;
          consumed = 2;
        }
        ops.push({ ...cur, bias: biasName, output, activation });
        i += consumed;
        continue;
      }
    }

    // Fuse Conv + Activation
    if (
      cur.op === 'conv2d' &&
      next?.op === 'unary' &&
      next.input === cur.output &&
      opConsumerCounts.get(cur.output) === 1 &&
      (next.kind === 'relu' ||
        next.kind === 'sigmoid' ||
        next.kind === 'gelu' ||
        next.kind === 'hardswish')
    ) {
      const activation: FusedActivation =
        next.kind === 'hardswish'
          ? { kind: 'hardswish', alpha: next.alpha ?? 0.2, beta: next.beta ?? 0.5 }
          : { kind: next.kind };
      ops.push({ ...cur, output: next.output, activation });
      i += 1;
      continue;
    }

    ops.push(cur);
  }

  // 4. Static Buffer Lifetime Planner (strict slotFreeAt[s] < idx)
  const lastUse = new Map<string, number>();
  lastUse.set(resolveView(resolvedOutputName), ops.length);
  for (let idx = 0; idx < ops.length; idx += 1) {
    for (const inp of getRecOpInputs(ops[idx]!)) {
      const real = resolveView(inp);
      lastUse.set(real, idx);
    }
  }

  const slotFreeAt: number[] = [];
  const slotSizes: number[] = [];
  const tensorSlot = new Map<string, number>();

  for (let idx = 0; idx < ops.length; idx += 1) {
    const out = ops[idx]!.output;
    const elems = shapeElements(getShape(out));
    const endIdx = lastUse.get(out) ?? idx;

    let chosen = -1;
    let bestWaste = Number.POSITIVE_INFINITY;
    for (let s = 0; s < slotFreeAt.length; s += 1) {
      if (slotFreeAt[s]! < idx) {
        const waste = Math.abs(slotSizes[s]! - elems);
        if (waste < bestWaste) {
          bestWaste = waste;
          chosen = s;
        }
      }
    }
    if (chosen === -1) {
      chosen = slotFreeAt.length;
      slotFreeAt.push(endIdx);
      slotSizes.push(elems);
    } else {
      slotFreeAt[chosen] = endIdx;
      if (elems > slotSizes[chosen]!) slotSizes[chosen] = elems;
    }
    tensorSlot.set(out, chosen);
  }

  const tensors = new Map<string, RecTensorMeta>();
  const addMeta = (name: string): void => {
    if (tensors.has(name)) return;
    const realName = resolveView(name);
    const shape = getShape(name);
    const isInit = initializers.has(name);
    const slot = isInit || realName === inputName ? -1 : (tensorSlot.get(realName) ?? -1);
    tensors.set(name, {
      name,
      shape,
      elements: shapeElements(shape),
      isInitializer: isInit,
      slot,
    });
  };

  addMeta(inputName);
  addMeta(resolvedOutputName);
  for (const op of ops) {
    for (const inp of getRecOpInputs(op)) addMeta(inp);
    addMeta(op.output);
  }

  return {
    inputName,
    outputName: resolvedOutputName,
    inputShape,
    outputShape: getShape(resolvedOutputName),
    timeSteps,
    numClasses,
    fusedCtcHead: didFuseCtc,
    ops,
    tensors,
    initializers,
    slotSizes,
  };
}
