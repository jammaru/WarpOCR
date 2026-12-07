import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  resolve: {
    alias: {
      '@warpocr/core': resolve(import.meta.dirname, 'packages/core/src/index.ts'),
      '@warpocr/webgpu': resolve(import.meta.dirname, 'packages/webgpu/src/index.ts'),
      '@warpocr/wasm': resolve(import.meta.dirname, 'packages/wasm/src/index.ts'),
      warpocr: resolve(import.meta.dirname, 'packages/warpocr/src/index.ts'),
    },
  },
  test: {
    include: ['packages/*/tests/**/*.test.ts', 'bench/tests/**/*.test.ts'],
    environment: 'node',
  },
});
