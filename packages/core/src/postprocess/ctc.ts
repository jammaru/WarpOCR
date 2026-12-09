import type { OcrQuad, OcrRegion } from '../index.ts';
import type { DbBox } from './db.ts';

export interface DecodedCtcLine {
  readonly text: string;
  readonly confidence: number;
  readonly symbolScores: readonly number[];
}

export interface WidthBucket {
  readonly bucketWidth: number;
  readonly items: readonly {
    readonly boxIndex: number;
    readonly quad: OcrQuad;
    readonly validWidth: number;
    readonly vertical: boolean;
  }[];
}

const DEFAULT_WIDTH_BUCKETS = [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096] as const;

export function parseDictionary(text: string): readonly string[] {
  return text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .filter((_, i, arr) => i < arr.length - 1 || arr[i] !== '');
}

/**
 * Decodes greedy CTC argmax sequence (classIds + probs from GPU Fused CTC ArgMax)
 * into text and mean character confidence.
 * Class 0 = CTC blank; 1..dict.length = dictionary entries; dict.length + 1 = space.
 */
export function decodeCtcIndices(
  classIds: Uint32Array,
  probs: Float32Array,
  offset: number,
  timeSteps: number,
  dictionary: readonly string[],
  useSpaceChar = true,
): DecodedCtcLine {
  const spaceClass = dictionary.length + 1;
  let text = '';
  let scoreSum = 0;
  let charCount = 0;
  const symbolScores: number[] = [];
  let prev = 0;

  for (let t = 0; t < timeSteps; t += 1) {
    const cls = classIds[offset + t]!;
    if (cls !== 0 && cls !== prev) {
      if (cls <= dictionary.length) {
        const score = probs[offset + t]!;
        text += dictionary[cls - 1] ?? '';
        scoreSum += score;
        symbolScores.push(score);
        charCount += 1;
      } else if (useSpaceChar && cls === spaceClass) {
        const score = probs[offset + t]!;
        text += ' ';
        scoreSum += score;
        symbolScores.push(score);
        charCount += 1;
      }
    }
    prev = cls;
  }

  return {
    text,
    confidence: charCount > 0 ? scoreSum / charCount : 0,
    symbolScores,
  };
}

/**
 * Groups detected boxes into width buckets for efficient batched GPU recognition.
 */
export function planWidthBuckets(
  boxes: readonly DbBox[],
  recHeight = 48,
  maxWidth = 4096,
  maxBatch = 16,
): WidthBucket[] {
  const byBucket = new Map<
    number,
    { boxIndex: number; quad: OcrQuad; validWidth: number; vertical: boolean }[]
  >();

  for (let i = 0; i < boxes.length; i += 1) {
    const b = boxes[i]!;
    const effW = b.vertical ? b.height : b.width;
    const effH = b.vertical ? b.width : b.height;
    const scaledW = Math.min(
      maxWidth,
      Math.max(16, Math.ceil((effW / Math.max(effH, 1)) * recHeight)),
    );
    const bucketW =
      DEFAULT_WIDTH_BUCKETS.find((w) => w >= scaledW) ??
      Math.min(maxWidth, Math.ceil(scaledW / 32) * 32);

    let list = byBucket.get(bucketW);
    if (!list) {
      list = [];
      byBucket.set(bucketW, list);
    }
    list.push({
      boxIndex: i,
      quad: b.quad,
      validWidth: Math.min(scaledW, bucketW),
      vertical: b.vertical,
    });
  }

  const result: WidthBucket[] = [];
  for (const [bucketWidth, items] of [...byBucket.entries()].sort((a, b) => a[0] - b[0])) {
    for (let start = 0; start < items.length; start += maxBatch) {
      result.push({
        bucketWidth,
        items: items.slice(start, start + maxBatch),
      });
    }
  }
  return result;
}

function regionBounds(r: OcrRegion): {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
} {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const p of r.quad) {
    if (p.x < x0) x0 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.x > x1) x1 = p.x;
    if (p.y > y1) y1 = p.y;
  }
  return { x0, y0, x1, y1, cx: (x0 + x1) * 0.5, cy: (y0 + y1) * 0.5, w: x1 - x0, h: y1 - y0 };
}

/**
 * Sorts recognized OCR regions into natural reading order using recursive XY-cut
 * column detection (handles multi-column layouts and vertical CJK right-to-left columns).
 */
export function orderOcrRegions(regions: readonly OcrRegion[]): OcrRegion[] {
  if (regions.length <= 1) return [...regions];
  const verticalCount = regions.filter((r) => r.vertical).length;
  const isVerticalPage = verticalCount > regions.length / 2;

  if (isVerticalPage) {
    return [...regions].sort((a, b) => {
      const ba = regionBounds(a);
      const bb = regionBounds(b);
      const colTol = Math.max(ba.w, bb.w) * 0.6;
      if (Math.abs(ba.cx - bb.cx) > colTol) return bb.cx - ba.cx; // right-to-left columns
      return ba.cy - bb.cy;
    });
  }

  // Recursive X-cut: find a clean vertical whitespace gutter separating multi-column regions
  const items = regions.map((r) => ({ r, b: regionBounds(r) }));
  const medianH =
    [...items].map((it) => it.b.h).sort((a, b) => a - b)[Math.floor(items.length / 2)] ?? 20;

  const orderBlock = (block: typeof items): OcrRegion[] => {
    if (block.length <= 1) return block.map((it) => it.r);

    // Sort by x0 and look for a non-overlapping vertical gutter wider than 0.6 * medianH
    const byX = [...block].sort((a, b) => a.b.x0 - b.b.x0);
    let maxRight = byX[0]!.b.x1;
    let bestGap = 0;
    let splitIdx = -1;
    for (let i = 1; i < byX.length; i += 1) {
      const gap = byX[i]!.b.x0 - maxRight;
      if (gap > bestGap && gap >= medianH * 0.6) {
        // Only split into columns if BOTH sides have multiple vertically stacked lines
        // or the gap is genuinely wide (>= 1.2 * medianH)
        if (gap >= medianH * 1.2 || (i >= 2 && byX.length - i >= 2)) {
          bestGap = gap;
          splitIdx = i;
        }
      }
      if (byX[i]!.b.x1 > maxRight) maxRight = byX[i]!.b.x1;
    }

    if (splitIdx > 0) {
      return [...orderBlock(byX.slice(0, splitIdx)), ...orderBlock(byX.slice(splitIdx))];
    }

    return [...block]
      .sort((a, b) => {
        const lineTol = Math.max(a.b.h, b.b.h) * 0.5;
        if (Math.abs(a.b.cy - b.b.cy) > lineTol) return a.b.cy - b.b.cy;
        return a.b.cx - b.b.cx;
      })
      .map((it) => it.r);
  };

  return orderBlock(items);
}
