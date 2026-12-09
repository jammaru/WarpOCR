export { ONNX_DTYPE, parseOnnxModel } from './onnx/parser.ts';
export type {
  OnnxAttrValue,
  OnnxDtype,
  OnnxGraph,
  OnnxModel,
  OnnxNode,
  OnnxTensor,
  OnnxValueInfo,
} from './onnx/parser.ts';

export { compileDetGraph, getOpInputs } from './graph/compiler.ts';
export type { CompiledGraph, CompiledOp, FusedActivation, TensorMeta } from './graph/compiler.ts';

export { compileRecGraph, getRecOpInputs } from './graph/rec-compiler.ts';
export type { CompiledRecGraph, RecCompiledOp, RecTensorMeta } from './graph/rec-compiler.ts';

export { extractDbBoxes } from './postprocess/db.ts';
export type { DbBox, DbPostProcessOptions } from './postprocess/db.ts';

export {
  decodeCtcIndices,
  orderOcrRegions,
  parseDictionary,
  planWidthBuckets,
} from './postprocess/ctc.ts';
export type { DecodedCtcLine, WidthBucket } from './postprocess/ctc.ts';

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
  readonly symbolScores?: readonly number[];
}

export interface OcrResult {
  readonly text: string;
  readonly regions: readonly OcrRegion[];
}

export const WARPOCR_CORE_VERSION = '0.0.0';
