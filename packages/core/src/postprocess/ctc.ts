import type { OcrQuad, OcrRegion } from '../index.ts';
import type { DbBox } from './db.ts';

export interface DecodedCtcLine {
  readonly text: string;
  readonly confidence: number;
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
  let prev = 0;

  for (let t = 0; t < timeSteps; t += 1) {
    const cls = classIds[offset + t]!;
    if (cls !== 0 && cls !== prev) {
      if (cls <= dictionary.length) {
        text += dictionary[cls - 1] ?? '';
        scoreSum += probs[offset + t]!;
        charCount += 1;
      } else if (useSpaceChar && cls === spaceClass) {
        text += ' ';
        scoreSum += probs[offset + t]!;
        charCount += 1;
      }
    }
    prev = cls;
  }

  return {
    text,
    confidence: charCount > 0 ? scoreSum / charCount : 0,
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

/**
 * Sorts recognized OCR regions into natural reading order (top-to-bottom, left-to-right
 * for horizontal lines; right-to-left columns for predominantly vertical CJK pages).
 */
export function orderOcrRegions(regions: readonly OcrRegion[]): OcrRegion[] {
  if (regions.length <= 1) return [...regions];
  const verticalCount = regions.filter((r) => r.vertical).length;
  const isVerticalPage = verticalCount > regions.length / 2;

  return [...regions].sort((a, b) => {
    const ax = (a.quad[0].x + a.quad[2].x) * 0.5;
    const ay = (a.quad[0].y + a.quad[2].y) * 0.5;
    const bx = (b.quad[0].x + b.quad[2].x) * 0.5;
    const by = (b.quad[0].y + b.quad[2].y) * 0.5;
    if (isVerticalPage) {
      const colTol = Math.max(a.quad[1].x - a.quad[0].x, b.quad[1].x - b.quad[0].x) * 0.6;
      if (Math.abs(ax - bx) > colTol) return bx - ax; // right-to-left columns
      return ay - by;
    }
    const lineTol = Math.max(a.quad[3].y - a.quad[0].y, b.quad[3].y - b.quad[0].y) * 0.5;
    if (Math.abs(ay - by) > lineTol) return ay - by;
    return ax - bx;
  });
}
