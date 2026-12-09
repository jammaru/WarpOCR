import { copyFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig } from 'tsup';

export default defineConfig({
  entry: {
    index: 'src/index.ts',
    worker: 'src/worker.ts',
  },
  format: ['esm'],
  target: 'es2022',
  tsconfig: 'tsconfig.build.json',
  dts: {
    resolve: true,
  },
  clean: true,
  sourcemap: true,
  splitting: true,
  treeshake: true,
  noExternal: ['@warpocr/core', '@warpocr/webgpu', '@warpocr/wasm'],
  onSuccess: async () => {
    const rootDir = resolve(import.meta.dirname, '..', '..');
    copyFileSync(resolve(rootDir, 'README.md'), resolve(import.meta.dirname, 'README.md'));
    copyFileSync(resolve(rootDir, 'LICENSE'), resolve(import.meta.dirname, 'LICENSE'));
  },
});
