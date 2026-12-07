import { describe, expect, it } from 'vitest';
import {
  decodeCtcIndices,
  extractDbBoxes,
  orderOcrRegions,
  parseDictionary,
  planWidthBuckets,
} from '../src/index.ts';

describe('DB post-processing, CTC decoding, bucketing, and reading order', () => {
  it('extracts a box from a synthetic probability map', () => {
    const w = 64;
    const h = 64;
    const map = new Float32Array(w * h);
    for (let y = 10; y < 20; y += 1) {
      for (let x = 8; x < 48; x += 1) {
        map[y * w + x] = 0.9;
      }
    }
    const boxes = extractDbBoxes(map, w, h, w, h, 128, 128);
    expect(boxes.length).toBe(1);
    expect(boxes[0]!.vertical).toBe(false);
    expect(boxes[0]!.score).toBeGreaterThan(0.85);
  });

  it('decodes greedy CTC indices with blanks, repeats, and space', () => {
    const dict = parseDictionary('H\ne\nl\no\n');
    const classIds = new Uint32Array([0, 1, 1, 0, 2, 3, 0, 3, 4, 5, 1]);
    const probs = new Float32Array([0.9, 0.95, 0.9, 0.8, 0.92, 0.91, 0.85, 0.93, 0.94, 0.88, 0.96]);
    const decoded = decodeCtcIndices(classIds, probs, 0, classIds.length, dict, true);
    expect(decoded.text).toBe('Hello H');
    expect(decoded.confidence).toBeGreaterThan(0.9);
  });

  it('groups boxes into width buckets and orders lines top-to-bottom', () => {
    const boxes = [
      {
        quad: [
          { x: 0, y: 100 },
          { x: 200, y: 100 },
          { x: 200, y: 130 },
          { x: 0, y: 130 },
        ] as const,
        score: 0.9,
        width: 200,
        height: 30,
        vertical: false,
      },
      {
        quad: [
          { x: 0, y: 10 },
          { x: 180, y: 10 },
          { x: 180, y: 40 },
          { x: 0, y: 40 },
        ] as const,
        score: 0.9,
        width: 180,
        height: 30,
        vertical: false,
      },
    ];
    const buckets = planWidthBuckets(boxes, 48, 4096, 16);
    expect(buckets.length).toBe(1);
    expect(buckets[0]!.bucketWidth).toBe(384);

    const ordered = orderOcrRegions([
      { quad: boxes[0]!.quad, text: 'second', confidence: 0.99, vertical: false },
      { quad: boxes[1]!.quad, text: 'first', confidence: 0.99, vertical: false },
    ]);
    expect(ordered.map((r) => r.text)).toEqual(['first', 'second']);
  });

  it('orders two-column layouts column-by-column via XY-cut', () => {
    const mk = (x0: number, y0: number, x1: number, y1: number, text: string) => ({
      quad: [
        { x: x0, y: y0 },
        { x: x1, y: y0 },
        { x: x1, y: y1 },
        { x: x0, y: y1 },
      ] as const,
      text,
      confidence: 0.99,
      vertical: false,
    });
    const ordered = orderOcrRegions([
      mk(50, 20, 300, 50, 'L1'),
      mk(420, 20, 680, 50, 'R1'),
      mk(50, 70, 300, 100, 'L2'),
      mk(420, 70, 680, 100, 'R2'),
    ]);
    expect(ordered.map((r) => r.text)).toEqual(['L1', 'L2', 'R1', 'R2']);
  });
});
