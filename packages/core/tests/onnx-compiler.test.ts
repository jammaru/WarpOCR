import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  compileDetGraph,
  compileRecGraph,
  getOpInputs,
  getRecOpInputs,
  parseOnnxModel,
} from '../src/index.ts';

describe('ONNX parser and det graph compiler', () => {
  it('parses and compiles PP-OCRv6 tiny_det.onnx when cached locally', () => {
    const modelPath = resolve(
      import.meta.dirname,
      '..',
      '..',
      '..',
      '.cache',
      'models',
      'tiny_det.onnx',
    );
    if (!existsSync(modelPath)) return;

    const model = parseOnnxModel(readFileSync(modelPath));
    expect(model.graph.nodes.length).toBe(242);
    expect(model.graph.initializers.size).toBe(169);

    const compiled = compileDetGraph(model.graph, [1, 3, 640, 640]);
    expect(compiled.outputShape).toEqual([1, 1, 640, 640]);
    expect(compiled.ops.length).toBeLessThan(200);
    expect(compiled.slotSizes.length).toBeGreaterThanOrEqual(4);
    expect(compiled.slotSizes.length).toBeLessThanOrEqual(10);

    // Ensure no op reads and writes the same reusable buffer slot simultaneously
    for (const op of compiled.ops) {
      const outSlot = compiled.tensors.get(op.output)?.slot ?? -1;
      expect(outSlot).toBeGreaterThanOrEqual(0);
      for (const inp of getOpInputs(op)) {
        const inMeta = compiled.tensors.get(inp);
        if (inMeta && !inMeta.isInitializer && inMeta.slot >= 0) {
          expect(inMeta.slot).not.toBe(outSlot);
        }
      }
    }
  });

  it('parses and compiles PP-OCRv6 small_rec.onnx with fused CTC ArgMax when cached locally', () => {
    const modelPath = resolve(
      import.meta.dirname,
      '..',
      '..',
      '..',
      '.cache',
      'models',
      'small_rec.onnx',
    );
    if (!existsSync(modelPath)) return;

    const model = parseOnnxModel(readFileSync(modelPath));
    expect(model.graph.nodes.length).toBe(481);

    const compiled = compileRecGraph(model.graph, [10, 3, 48, 320], { fuseCtcHead: true });
    expect(compiled.fusedCtcHead).toBe(true);
    expect(compiled.timeSteps).toBe(40);
    expect(compiled.numClasses).toBe(18_710);
    expect(compiled.outputShape).toEqual([10, 40, 2]);
    expect(compiled.ops.length).toBeLessThan(240);

    for (const op of compiled.ops) {
      const outSlot = compiled.tensors.get(op.output)?.slot ?? -1;
      expect(outSlot).toBeGreaterThanOrEqual(0);
      for (const inp of getRecOpInputs(op)) {
        const inMeta = compiled.tensors.get(inp);
        if (inMeta && !inMeta.isInitializer && inMeta.slot >= 0) {
          expect(inMeta.slot).not.toBe(outSlot);
        }
      }
    }
  });
});
