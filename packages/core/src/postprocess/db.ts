import type { OcrQuad } from '../index.ts';

export interface DbBox {
  readonly quad: OcrQuad;
  readonly score: number;
  readonly width: number;
  readonly height: number;
  readonly vertical: boolean;
}

export interface DbPostProcessOptions {
  readonly thresh?: number;
  readonly boxThresh?: number;
  readonly unclipRatio?: number;
  readonly minSide?: number;
  readonly verticalRatio?: number;
  readonly maxCandidates?: number;
}

/**
 * Fast, zero-dependency DBNet probability map post-processor.
 * Extracts text quads from [1, 1, H, W] probability map using typed-array flood fill
 * (zero per-pixel object allocations) and DB unclip expansion.
 */
export function extractDbBoxes(
  probMap: Float32Array,
  mapWidth: number,
  mapHeight: number,
  resizedWidth: number,
  resizedHeight: number,
  origWidth: number,
  origHeight: number,
  options: DbPostProcessOptions = {},
): DbBox[] {
  const thresh = options.thresh ?? 0.3;
  const boxThresh = options.boxThresh ?? 0.55;
  const unclipRatio = options.unclipRatio ?? 1.5;
  const minSide = options.minSide ?? 3;
  const verticalRatio = options.verticalRatio ?? 1.5;
  const maxCandidates = options.maxCandidates ?? 1000;

  const activeW = Math.min(mapWidth, resizedWidth);
  const activeH = Math.min(mapHeight, resizedHeight);
  const visited = new Uint8Array(activeW * activeH);
  const queue = new Int32Array(activeW * activeH);

  const scaleX = origWidth / resizedWidth;
  const scaleY = origHeight / resizedHeight;
  const boxes: DbBox[] = [];

  for (let y = 0; y < activeH; y += 1) {
    const rowOff = y * mapWidth;
    const visRowOff = y * activeW;
    for (let x = 0; x < activeW; x += 1) {
      const vIdx = visRowOff + x;
      if (visited[vIdx] !== 0 || probMap[rowOff + x]! < thresh) continue;

      let head = 0;
      let tail = 0;
      visited[vIdx] = 1;
      queue[tail++] = vIdx;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let probSum = 0;
      let count = 0;

      while (head < tail) {
        const cur = queue[head++]!;
        const cy = (cur / activeW) | 0;
        const cx = cur - cy * activeW;
        probSum += probMap[cy * mapWidth + cx]!;
        count += 1;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        // 4-connected neighbors
        if (cx > 0) {
          const n = cur - 1;
          if (visited[n] === 0 && probMap[cy * mapWidth + (cx - 1)]! >= thresh) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cx + 1 < activeW) {
          const n = cur + 1;
          if (visited[n] === 0 && probMap[cy * mapWidth + (cx + 1)]! >= thresh) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cy > 0) {
          const n = cur - activeW;
          if (visited[n] === 0 && probMap[(cy - 1) * mapWidth + cx]! >= thresh) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cy + 1 < activeH) {
          const n = cur + activeW;
          if (visited[n] === 0 && probMap[(cy + 1) * mapWidth + cx]! >= thresh) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      if (Math.min(bw, bh) < minSide) continue;

      const score = probSum / count;
      if (score < boxThresh) continue;

      // DBNet unclip expansion: d = area * unclipRatio / perimeter
      const area = bw * bh;
      const perimeter = 2 * (bw + bh);
      const expand = (area * unclipRatio) / Math.max(perimeter, 1);

      const x0 = Math.max(0, (minX - expand) * scaleX);
      const y0 = Math.max(0, (minY - expand) * scaleY);
      const x1 = Math.min(origWidth, (maxX + 1 + expand) * scaleX);
      const y1 = Math.min(origHeight, (maxY + 1 + expand) * scaleY);
      const finalW = x1 - x0;
      const finalH = y1 - y0;
      if (Math.min(finalW, finalH) < minSide) continue;

      boxes.push({
        quad: [
          { x: x0, y: y0 },
          { x: x1, y: y0 },
          { x: x1, y: y1 },
          { x: x0, y: y1 },
        ],
        score,
        width: finalW,
        height: finalH,
        vertical: finalH >= finalW * verticalRatio,
      });

      if (boxes.length >= maxCandidates) return boxes;
    }
  }

  return boxes;
}
