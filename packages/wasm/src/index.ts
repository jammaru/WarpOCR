import { WARPOCR_CORE_VERSION } from '@warpocr/core';

export { preprocessDetImageData, WasmDetSession } from './cpu-det.ts';
export { WasmRecSession, warpPackImageData } from './cpu-rec.ts';
export type { WasmRecResult } from './cpu-rec.ts';
export {
  createWasmKernelInstance,
  hasRelaxedSimdSupport,
  resolveWasmSimdVariant,
  WasmArena,
} from './kernels.ts';
export type { WasmKernelExports, WasmSimdPreference, WasmSimdVariant } from './kernels.ts';
export const WASM_BACKEND_VERSION = WARPOCR_CORE_VERSION;
