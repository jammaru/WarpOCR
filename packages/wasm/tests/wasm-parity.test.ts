import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  createWasmKernelInstance,
  WasmArena,
  WasmDetSession,
  WasmRecSession,
  type WasmSimdVariant,
} from '../src/index.ts';

function testInput(length: number, seed: number, scale = 0.35): Float32Array {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 1) out[i] = Math.sin((i + seed) * 0.173) * scale;
  return out;
}

function applyTestActivation(x: number, act: number): number {
  if (act === 1) return Math.max(x, 0);
  if (act === 4) return 1 / (1 + Math.exp(-x));
  return x;
}

function referenceConv2d(
  input: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  batch: number,
  inC: number,
  inH: number,
  inW: number,
  outC: number,
  outH: number,
  outW: number,
  kh: number,
  kw: number,
  sh: number,
  sw: number,
  ph: number,
  pw: number,
  act: number,
): Float32Array {
  const out = new Float32Array(batch * outC * outH * outW);
  for (let b = 0; b < batch; b += 1) {
    for (let oc = 0; oc < outC; oc += 1) {
      for (let oy = 0; oy < outH; oy += 1) {
        for (let ox = 0; ox < outW; ox += 1) {
          let sum = bias[oc]!;
          for (let ic = 0; ic < inC; ic += 1) {
            for (let ky = 0; ky < kh; ky += 1) {
              const iy = oy * sh + ky - ph;
              if (iy < 0 || iy >= inH) continue;
              for (let kx = 0; kx < kw; kx += 1) {
                const ix = ox * sw + kx - pw;
                if (ix < 0 || ix >= inW) continue;
                sum +=
                  input[((b * inC + ic) * inH + iy) * inW + ix]! *
                  weight[((oc * inC + ic) * kh + ky) * kw + kx]!;
              }
            }
          }
          out[((b * outC + oc) * outH + oy) * outW + ox] = applyTestActivation(sum, act);
        }
      }
    }
  }
  return out;
}

function expectCloseArrays(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tol: number,
): void {
  expect(actual.length).toBe(expected.length);
  let maxDiff = 0;
  for (let i = 0; i < actual.length; i += 1) {
    maxDiff = Math.max(maxDiff, Math.abs(actual[i]! - expected[i]!));
  }
  expect(maxDiff).toBeLessThan(tol);
}

describe('Rust WASM-SIMD numerical kernels', () => {
  for (const variant of ['fixed', 'relaxed'] as WasmSimdVariant[]) {
    it(`matches scalar references for packed GEMM, convolution, and CTC (${variant})`, async () => {
      const ex = await createWasmKernelInstance(variant);
      const arena = new WasmArena(ex);

      // Irregular conv1x1: exercises reduction-lane padding, output-channel tail,
      // odd spatial tail, bias, and fused activation.
      {
        const [batch, inC, outC, spatial, act] = [2, 13, 11, 17, 1] as const;
        const input = testInput(batch * inC * spatial, 3);
        const weight = testInput(outC * inC, 17, 0.16);
        const bias = testInput(outC, 29, 0.08);
        const inPtr = arena.uploadF32(input);
        const wPtr = arena.uploadF32(weight);
        const bPtr = arena.uploadF32(bias);
        const outPtr = arena.allocF32(batch * outC * spatial);
        const scratch = arena.allocF32(batch * spatial * Math.ceil(inC / 4) * 4);
        ex.conv1x1_packed_nchw_f32(
          inPtr,
          wPtr,
          bPtr,
          outPtr,
          batch,
          inC,
          outC,
          spatial,
          1,
          act,
          scratch,
        );
        const expected = referenceConv2d(
          input,
          weight,
          bias,
          batch,
          inC,
          1,
          spatial,
          outC,
          1,
          spatial,
          1,
          1,
          1,
          1,
          0,
          0,
          act,
        );
        expectCloseArrays(arena.viewF32(outPtr, expected.length), expected, 2e-5);
      }

      // Padded strided direct convolution through the spatial-major packed kernel.
      {
        const [batch, inC, inH, inW, outC, kh, kw, sh, sw, ph, pw, act] = [
          2, 5, 6, 7, 9, 3, 2, 2, 1, 1, 0, 4,
        ] as const;
        const outH = Math.floor((inH + 2 * ph - kh) / sh) + 1;
        const outW = Math.floor((inW + 2 * pw - kw) / sw) + 1;
        const input = testInput(batch * inC * inH * inW, 41);
        const weight = testInput(outC * inC * kh * kw, 43, 0.15);
        const bias = testInput(outC, 47, 0.05);
        const inPtr = arena.uploadF32(input);
        const wPtr = arena.uploadF32(weight);
        const bPtr = arena.uploadF32(bias);
        const outPtr = arena.allocF32(batch * outC * outH * outW);
        const inScratch = arena.allocF32(batch * inH * inW * Math.ceil(inC / 4) * 4);
        const wScratch = arena.allocF32(outC * kh * kw * Math.ceil(inC / 4) * 4);
        ex.conv2d_packed_nchw_f32(
          inPtr,
          wPtr,
          bPtr,
          outPtr,
          batch,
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
          ph,
          pw,
          1,
          act,
          inScratch,
          wScratch,
        );
        const expected = referenceConv2d(
          input,
          weight,
          bias,
          batch,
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
          ph,
          pw,
          act,
        );
        expectCloseArrays(arena.viewF32(outPtr, expected.length), expected, 3e-5);
      }

      // Row-major batched matmul, including irregular row/column tails.
      {
        const [batch, m, k, n] = [3, 7, 13, 19] as const;
        const a = testInput(batch * m * k, 61, 0.2);
        const b = testInput(batch * k * n, 67, 0.2);
        const aPtr = arena.uploadF32(a);
        const bPtr = arena.uploadF32(b);
        const outPtr = arena.allocF32(batch * m * n);
        ex.matmul_f32(aPtr, bPtr, outPtr, batch, 1, m, k, n);
        const expected = new Float32Array(batch * m * n);
        for (let ba = 0; ba < batch; ba += 1) {
          for (let r = 0; r < m; r += 1) {
            for (let c = 0; c < n; c += 1) {
              let sum = 0;
              for (let kk = 0; kk < k; kk += 1) {
                sum += a[(ba * m + r) * k + kk]! * b[(ba * k + kk) * n + c]!;
              }
              expected[(ba * m + r) * n + c] = sum;
            }
          }
        }
        expectCloseArrays(arena.viewF32(outPtr, expected.length), expected, 2e-5);
      }

      // Packed CTC classifier plus fused softmax argmax epilogue.
      {
        const [bt, hidden, classes] = [5, 17, 31] as const;
        const feat = testInput(bt * hidden, 83, 0.4);
        const weight = testInput(hidden * classes, 89, 0.12);
        const bias = testInput(classes, 97, 0.06);
        const featPtr = arena.uploadF32(feat);
        const weightPtr = arena.uploadF32(weight);
        const packedPtr = arena.allocF32(hidden * Math.ceil(classes / 4) * 4);
        const biasPtr = arena.uploadF32(bias);
        const idsPtr = arena.allocU32(bt);
        const probsPtr = arena.allocF32(bt);
        const scratchPtr = arena.allocF32(8 * Math.ceil(classes / 4) * 4);
        ex.pack_b4_f32(weightPtr, packedPtr, hidden, classes);
        ex.fused_ctc_argmax_packed_f32(
          featPtr,
          packedPtr,
          biasPtr,
          idsPtr,
          probsPtr,
          scratchPtr,
          bt,
          hidden,
          classes,
        );
        const ids = arena.viewU32(idsPtr, bt);
        const probs = arena.viewF32(probsPtr, bt);
        for (let r = 0; r < bt; r += 1) {
          const logits = new Float32Array(classes);
          for (let c = 0; c < classes; c += 1) {
            let sum = bias[c]!;
            for (let kk = 0; kk < hidden; kk += 1) {
              sum += feat[r * hidden + kk]! * weight[kk * classes + c]!;
            }
            logits[c] = sum;
          }
          let bestId = 0;
          let best = -Infinity;
          for (let c = 0; c < classes; c += 1) {
            if (logits[c]! > best) {
              best = logits[c]!;
              bestId = c;
            }
          }
          let denom = 0;
          for (let c = 0; c < classes; c += 1) denom += Math.exp(logits[c]! - best);
          expect(ids[r]).toBe(bestId);
          expect(Math.abs(probs[r]! - 1 / denom)).toBeLessThan(2e-5);
        }
      }

      // Stride-2 max/average pooling with padding and width tails.
      {
        const [planes, inH, inW, kh, kw, sh, sw, pt, pl] = [2, 5, 9, 2, 3, 2, 2, 1, 1] as const;
        const outH = Math.floor((inH + 2 * pt - kh) / sh) + 1;
        const outW = Math.floor((inW + 2 * pl - kw) / sw) + 1;
        const input = testInput(planes * inH * inW, 101);
        const inPtr = arena.uploadF32(input);
        const maxPtr = arena.allocF32(planes * outH * outW);
        const avgPtr = arena.allocF32(planes * outH * outW);
        ex.max_pool2d_f32(inPtr, maxPtr, planes, inH, inW, outH, outW, kh, kw, sh, sw, pt, pl);
        ex.avg_pool2d_f32(inPtr, avgPtr, planes, inH, inW, outH, outW, kh, kw, sh, sw, pt, pl);
        const expectedMax = new Float32Array(planes * outH * outW);
        const expectedAvg = new Float32Array(planes * outH * outW);
        for (let bc = 0; bc < planes; bc += 1) {
          for (let oy = 0; oy < outH; oy += 1) {
            for (let ox = 0; ox < outW; ox += 1) {
              let best = -Infinity;
              let sum = 0;
              let count = 0;
              for (let ky = 0; ky < kh; ky += 1) {
                const iy = oy * sh + ky - pt;
                if (iy < 0 || iy >= inH) continue;
                for (let kx = 0; kx < kw; kx += 1) {
                  const ix = ox * sw + kx - pl;
                  if (ix < 0 || ix >= inW) continue;
                  const v = input[(bc * inH + iy) * inW + ix]!;
                  best = Math.max(best, v);
                  sum += v;
                  count += 1;
                }
              }
              const outIndex = (bc * outH + oy) * outW + ox;
              expectedMax[outIndex] = best;
              expectedAvg[outIndex] = sum / Math.max(count, 1);
            }
          }
        }
        expectCloseArrays(arena.viewF32(maxPtr, expectedMax.length), expectedMax, 1e-6);
        expectCloseArrays(arena.viewF32(avgPtr, expectedAvg.length), expectedAvg, 2e-5);
      }
    });
  }
});

describe('Rust WASM-SIMD CPU fallback sessions', () => {
  for (const variant of ['fixed', 'relaxed'] as WasmSimdVariant[]) {
    it(`runs tiny_det.onnx with finite probability output (${variant} SIMD)`, async () => {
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

      const session = await WasmDetSession.create(readFileSync(modelPath), variant);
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

    it(`runs small_rec.onnx with fused CTC ArgMax (${variant} SIMD)`, async () => {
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

      const session = await WasmRecSession.create(readFileSync(modelPath), variant);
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
  }
});
