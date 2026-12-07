import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

export interface PinnedModel {
  readonly id: string;
  readonly url: string;
  readonly size: number;
  readonly sha256: string;
  readonly filename: string;
}

export const PP_OCRV6_MODELS: Readonly<Record<'tiny_det' | 'small_rec', PinnedModel>> = {
  tiny_det: {
    id: 'tiny_det',
    url: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/2ba1506c0380b8f0b03dd142459aac66d4421f6c/inference.onnx',
    size: 1_780_590,
    sha256: '193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8',
    filename: 'tiny_det.onnx',
  },
  small_rec: {
    id: 'small_rec',
    url: 'https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx',
    size: 21_159_378,
    sha256: '5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634',
    filename: 'small_rec.onnx',
  },
};

export function cacheDir(): string {
  return resolve(import.meta.dirname, '..', '..', '.cache', 'models');
}

export async function ensureModel(model: PinnedModel): Promise<string> {
  const dir = cacheDir();
  mkdirSync(dir, { recursive: true });
  const target = join(dir, model.filename);

  if (existsSync(target)) {
    const existing = readFileSync(target);
    const digest = createHash('sha256').update(existing).digest('hex');
    if (digest === model.sha256) return target;
  }

  const res = await fetch(model.url);
  if (!res.ok) {
    throw new Error(`Failed to download ${model.id}: HTTP ${String(res.status)}`);
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  const digest = createHash('sha256').update(bytes).digest('hex');
  if (digest !== model.sha256) {
    throw new Error(`SHA-256 mismatch for ${model.id}: got ${digest}, expected ${model.sha256}`);
  }
  writeFileSync(target, bytes);
  return target;
}
