import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const FORBIDDEN_RUNTIME_DEPS = [
  'onnxruntime-web',
  'onnxruntime-node',
  'opencv.js',
  '@techstark/opencv-js',
  'tesseract.js',
  '@tensorflow/tfjs',
];

describe('package dependency hygiene', () => {
  it('has zero external ML/CV runtime dependencies in packages/*', () => {
    const packagesDir = resolve(import.meta.dirname, '..', '..');
    const entries = readdirSync(packagesDir, { withFileTypes: true }).filter((e) =>
      e.isDirectory(),
    );
    expect(entries.length).toBeGreaterThanOrEqual(4);

    for (const entry of entries) {
      const pkgPath = join(packagesDir, entry.name, 'package.json');
      const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as {
        dependencies?: Record<string, string>;
        peerDependencies?: Record<string, string>;
      };
      const allDeps = [
        ...Object.keys(pkg.dependencies ?? {}),
        ...Object.keys(pkg.peerDependencies ?? {}),
      ];
      for (const forbidden of FORBIDDEN_RUNTIME_DEPS) {
        expect(allDeps, `${entry.name} must not depend on ${forbidden}`).not.toContain(forbidden);
      }
    }
  });
});
