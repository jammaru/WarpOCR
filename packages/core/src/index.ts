export interface OcrPoint {
  readonly x: number;
  readonly y: number;
}

export type OcrQuad = readonly [OcrPoint, OcrPoint, OcrPoint, OcrPoint];

export interface ImageDataLike {
  readonly data: Uint8ClampedArray | Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface OcrRegion {
  readonly quad: OcrQuad;
  readonly text: string;
  readonly confidence: number;
  readonly vertical: boolean;
}

export interface OcrResult {
  readonly text: string;
  readonly regions: readonly OcrRegion[];
}

export const WARPOCR_CORE_VERSION = '0.0.0';
