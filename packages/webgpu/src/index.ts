import { WARPOCR_CORE_VERSION } from '@warpocr/core';

export { WebGpuDetSession } from './engine/det-runner.ts';
export { WebGpuRecSession } from './engine/rec-runner.ts';
export type { RecCtcResult } from './engine/rec-runner.ts';
export { probeWebGpuHardware } from './probe/truth-probe.ts';
export type { WebGpuProbeResult } from './probe/truth-probe.ts';
export const WEBGPU_BACKEND_VERSION = WARPOCR_CORE_VERSION;
