import type { OnnxGraph, OnnxNode, OnnxTensor } from '../onnx/parser.ts';

export type FusedActivation =
  | { readonly kind: 'none' }
  | { readonly kind: 'relu' }
  | { readonly kind: 'sigmoid' }
  | { readonly kind: 'gelu' }
  | { readonly kind: 'hardswish'; readonly alpha: number; readonly beta: number };

export type CompiledOp =
  | {
      readonly op: 'conv2d';
      readonly input: string;
      readonly weight: string;
      readonly bias: string | null;
      readonly output: string;
      readonly strides: readonly [number, number];
      readonly pads: readonly [number, number, number, number]; // [top, left, bottom, right]
      readonly dilations: readonly [number, number];
      readonly group: number;
      readonly activation: FusedActivation;
    }
  | {
      readonly op: 'convTranspose2d';
      readonly input: string;
      readonly weight: string;
      readonly bias: string | null;
      readonly output: string;
      readonly strides: readonly [number, number];
      readonly pads: readonly [number, number, number, number];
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
      readonly op: 'globalAvgPool';
      readonly input: string;
      readonly output: string;
    }
  | {
      readonly op: 'resizeNearest';
      readonly input: string;
      readonly output: string;
      readonly scaleH: number;
      readonly scaleW: number;
    }
  | {
      readonly op: 'concat';
      readonly inputs: readonly string[];
      readonly output: string;
      readonly axis: number;
    }
  | {
      readonly op: 'binary';
      readonly kind: 'add' | 'mul' | 'div';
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
    };

export interface TensorMeta {
  readonly name: string;
  readonly shape: readonly number[];
  readonly elements: number;
  readonly isInitializer: boolean;
  readonly slot: number; // -1 for graph input or initializer
}

export interface CompiledGraph {
  readonly inputName: string;
  readonly outputName: string;
  readonly inputShape: readonly number[];
  readonly outputShape: readonly number[];
  readonly ops: readonly CompiledOp[];
  readonly tensors: ReadonlyMap<string, TensorMeta>;
  readonly initializers: ReadonlyMap<string, OnnxTensor>;
  readonly slotSizes: readonly number[]; // element count per reusable buffer slot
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

function countConsumers(nodes: readonly OnnxNode[], outputName: string): Map<string, number> {
  const counts = new Map<string, number>();
  counts.set(outputName, 1);
  for (const n of nodes) {
    for (const inp of n.inputs) {
      if (inp) counts.set(inp, (counts.get(inp) ?? 0) + 1);
    }
  }
  return counts;
}

export function compileDetGraph(
  graph: OnnxGraph,
  inputShape: readonly [number, number, number, number],
): CompiledGraph {
  const inputName = graph.inputs[0]?.name ?? 'x';
  const outputName = graph.outputs[0]?.name;
  if (!outputName) throw new Error('ONNX graph has no declared output');

  const initializers = new Map<string, OnnxTensor>(graph.initializers);

  // 1. Strip Identity nodes via alias map
  const alias = new Map<string, string>();
  const resolveAlias = (name: string): string => {
    let cur = name;
    while (alias.has(cur)) cur = alias.get(cur)!;
    return cur;
  };

  const cleanNodes: OnnxNode[] = [];
  for (const node of graph.nodes) {
    if (node.opType === 'Identity') {
      const src = resolveAlias(node.inputs[0] ?? '');
      const dst = node.outputs[0] ?? '';
      if (dst) alias.set(dst, src);
      continue;
    }
    cleanNodes.push({
      ...node,
      inputs: node.inputs.map((i) => (i ? resolveAlias(i) : i)),
    });
  }

  const resolvedOutputName = resolveAlias(outputName);

  // 2. Pattern fusion: GELU & HardSwish
  const consumers = countConsumers(cleanNodes, resolvedOutputName);
  const byOutput = new Map<string, OnnxNode>();
  for (const n of cleanNodes) {
    const out = n.outputs[0];
    if (out) byOutput.set(out, n);
  }

  const skipped = new Set<OnnxNode>();
  const rawOps: CompiledOp[] = [];
  const shapes = new Map<string, readonly number[]>();
  shapes.set(inputName, inputShape);
  for (const [name, tensor] of initializers) {
    shapes.set(name, tensor.dims);
  }

  const getShape = (name: string): readonly number[] => {
    const s = shapes.get(name);
    if (!s) throw new Error(`Missing inferred shape for tensor "${name}"`);
    return s;
  };

  for (let i = 0; i < cleanNodes.length; i += 1) {
    const node = cleanNodes[i]!;
    if (skipped.has(node)) continue;

    // Detect HardSwish: HardSigmoid(x) followed by Mul(x, hs) or Mul(hs, x)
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
        rawOps.push({ op: 'unary', kind: 'hardswish', input: x, output: out, alpha, beta });
        continue;
      }
      shapes.set(hsOut, getShape(x));
      rawOps.push({ op: 'unary', kind: 'hardsigmoid', input: x, output: hsOut, alpha, beta });
      continue;
    }

    // Detect GELU: Div(x, sqrt2) -> Erf -> Add(1) -> Mul(x, .) -> Mul(., 0.5)
    // Or: Div(x, sqrt2) -> Erf -> Add(1) -> Mul(., 0.5) -> Mul(x, .)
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
                rawOps.push({ op: 'unary', kind: 'gelu', input: x, output: out });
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
          input,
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

      case 'ConvTranspose': {
        const input = node.inputs[0]!;
        const weight = node.inputs[1]!;
        const bias = node.inputs[2] || null;
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const wShape = getShape(weight);
        const strides = intsAttr(node, 'strides', [1, 1]);
        const pads = intsAttr(node, 'pads', [0, 0, 0, 0]);
        const group = numAttr(node, 'group', 1);
        const sH = strides[0] ?? 1;
        const sW = strides[1] ?? 1;
        const kH = wShape[2]!;
        const kW = wShape[3]!;
        const pT = pads[0] ?? 0;
        const pL = pads[1] ?? 0;
        const pB = pads[2] ?? 0;
        const pR = pads[3] ?? 0;
        const outC = wShape[1]! * group;
        const outH = (inShape[2]! - 1) * sH + kH - pT - pB;
        const outW = (inShape[3]! - 1) * sW + kW - pL - pR;
        shapes.set(output, [inShape[0]!, outC, outH, outW]);
        rawOps.push({
          op: 'convTranspose2d',
          input,
          weight,
          bias,
          output,
          strides: [sH, sW],
          pads: [pT, pL, pB, pR],
          group,
          activation: { kind: 'none' },
        });
        break;
      }

      case 'MaxPool': {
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
          op: 'maxPool2d',
          input,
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
        rawOps.push({ op: 'globalAvgPool', input, output });
        break;
      }

      case 'Resize': {
        const input = node.inputs[0]!;
        const scalesName = node.inputs[2] ?? '';
        const output = node.outputs[0]!;
        const inShape = getShape(input);
        const scalesTensor = initializers.get(scalesName);
        if (!scalesTensor || scalesTensor.data.length < 4) {
          throw new Error(`Resize node "${node.name}" missing constant 4D scales`);
        }
        const scaleH = Math.round(scalesTensor.data[2]!);
        const scaleW = Math.round(scalesTensor.data[3]!);
        shapes.set(output, [inShape[0]!, inShape[1]!, inShape[2]! * scaleH, inShape[3]! * scaleW]);
        rawOps.push({ op: 'resizeNearest', input, output, scaleH, scaleW });
        break;
      }

      case 'Concat': {
        const axis = numAttr(node, 'axis', 1);
        const output = node.outputs[0]!;
        const firstShape = [...getShape(node.inputs[0]!)];
        let axisSum = 0;
        for (const inp of node.inputs) {
          axisSum += getShape(inp)[axis]!;
        }
        firstShape[axis] = axisSum;
        shapes.set(output, firstShape);
        rawOps.push({ op: 'concat', inputs: [...node.inputs], output, axis });
        break;
      }

      case 'Add':
      case 'Mul':
      case 'Div': {
        const a = node.inputs[0]!;
        const b = node.inputs[1]!;
        const output = node.outputs[0]!;
        shapes.set(output, broadcastShape(getShape(a), getShape(b)));
        const kind = node.opType === 'Add' ? 'add' : node.opType === 'Mul' ? 'mul' : 'div';
        rawOps.push({ op: 'binary', kind, a, b, output });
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
        rawOps.push({ op: 'unary', kind, input, output });
        break;
      }

      default:
        throw new Error(`Unsupported ONNX operator in det compiler: ${node.opType}`);
    }
  }

  // 3. Fuse Conv / ConvTranspose + single-consumer activation (Relu / Sigmoid / Gelu / HardSwish)
  const opConsumerCounts = new Map<string, number>();
  opConsumerCounts.set(resolvedOutputName, 1);
  for (const op of rawOps) {
    for (const inp of getOpInputs(op)) {
      opConsumerCounts.set(inp, (opConsumerCounts.get(inp) ?? 0) + 1);
    }
  }

  const ops: CompiledOp[] = [];
  for (let i = 0; i < rawOps.length; i += 1) {
    const cur = rawOps[i]!;
    const next = rawOps[i + 1];
    if (
      (cur.op === 'conv2d' || cur.op === 'convTranspose2d') &&
      next &&
      next.op === 'unary' &&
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

  // 4. Static Buffer Lifetime Planner (arena slot reuse)
  const lastUse = new Map<string, number>();
  lastUse.set(resolvedOutputName, ops.length);
  for (let idx = 0; idx < ops.length; idx += 1) {
    for (const inp of getOpInputs(ops[idx]!)) {
      lastUse.set(inp, idx);
    }
  }

  const slotFreeAt: number[] = [];
  const slotSizes: number[] = [];
  const tensorSlot = new Map<string, number>();

  for (let idx = 0; idx < ops.length; idx += 1) {
    const out = ops[idx]!.output;
    const elems = shapeElements(getShape(out));
    const endIdx = lastUse.get(out) ?? idx;

    // Pick smallest free slot >= elems, or best reusable slot to minimize VRAM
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

  const tensors = new Map<string, TensorMeta>();
  const addMeta = (name: string): void => {
    if (tensors.has(name)) return;
    const shape = getShape(name);
    const isInit = initializers.has(name);
    tensors.set(name, {
      name,
      shape,
      elements: shapeElements(shape),
      isInitializer: isInit,
      slot: isInit || name === inputName ? -1 : (tensorSlot.get(name) ?? -1),
    });
  };

  addMeta(inputName);
  addMeta(resolvedOutputName);
  for (const op of ops) {
    for (const inp of getOpInputs(op)) addMeta(inp);
    addMeta(op.output);
  }

  return {
    inputName,
    outputName: resolvedOutputName,
    inputShape,
    outputShape: getShape(resolvedOutputName),
    ops,
    tensors,
    initializers,
    slotSizes,
  };
}

export function getOpInputs(op: CompiledOp): readonly string[] {
  switch (op.op) {
    case 'conv2d':
    case 'convTranspose2d':
      return op.bias ? [op.input, op.weight, op.bias] : [op.input, op.weight];
    case 'maxPool2d':
    case 'globalAvgPool':
    case 'resizeNearest':
    case 'unary':
      return [op.input];
    case 'concat':
      return op.inputs;
    case 'binary':
      return [op.a, op.b];
  }
}
