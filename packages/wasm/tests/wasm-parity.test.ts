import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { WasmDetSession, WasmRecSession } from '../src/index.ts';

describe('Rust WASM-SIMD CPU fallback sessions', () => {
  it('runs tiny_det.onnx in 9.3 KB Rust WASM-SIMD with finite probability output', async () => {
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

    const session = await WasmDetSession.create(readFileSync(modelPath));
    const H = 128;
    const W = 128;
    const input = new Float32Array(3 * H * W);
    for (let i = 0; i < input.length; i += 1) input[i] = Math.sin(i * 0.01) * 0.5;

    const out = session.runTensor(input, H, W);
    expect(out.height).toBe(H);
    expect(out.width).toBe(W);
    expect(out.data.length).toBe(H * W);
    for (let i = 0; i < out.data.length; i += 1) {
      expect(Number.isFinite(out.data[i])).toBe(true);
      expect(out.data[i]).toBeGreaterThanOrEqual(0);
      expect(out.data[i]).toBeLessThanOrEqual(1);
    }
  });

  it('runs small_rec.onnx in 9.3 KB Rust WASM-SIMD with fused CTC ArgMax', async () => {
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

    const session = await WasmRecSession.create(readFileSync(modelPath));
    const input = new Float32Array(1 * 3 * 48 * 128);
    for (let i = 0; i < input.length; i += 1) input[i] = Math.cos(i * 0.007) * 0.4;

    const out = session.runTensor(input, 1, 128);
    expect(out.batch).toBe(1);
    expect(out.timeSteps).toBe(16);
    expect(out.classIds.length).toBe(16);
    expect(out.probs.length).toBe(16);
    for (let i = 0; i < out.probs.length; i += 1) {
      expect(out.classIds[i]).toBeLessThan(18_710);
      expect(out.probs[i]).toBeGreaterThan(0);
      expect(out.probs[i]).toBeLessThanOrEqual(1.0001);
    }
  });
});
