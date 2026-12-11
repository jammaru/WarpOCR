import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { resolveDictionaryPath } from '../src/paths.ts';

describe('bench environment path resolution', () => {
  let tempRoot: string;
  let previousInitCwd: string | undefined;
  let previousDictPath: string | undefined;

  beforeEach(() => {
    tempRoot = mkdtempSync(join(tmpdir(), 'warpocr-bench-paths-'));
    previousInitCwd = process.env.INIT_CWD;
    previousDictPath = process.env.WARPOCR_DICT_PATH;
  });

  afterEach(() => {
    if (previousInitCwd === undefined) {
      delete process.env.INIT_CWD;
    } else {
      process.env.INIT_CWD = previousInitCwd;
    }
    if (previousDictPath === undefined) {
      delete process.env.WARPOCR_DICT_PATH;
    } else {
      process.env.WARPOCR_DICT_PATH = previousDictPath;
    }
    rmSync(tempRoot, { recursive: true, force: true });
  });

  it('resolves relative dictionary paths against INIT_CWD', () => {
    const dictionaryDir = join(tempRoot, 'models');
    mkdirSync(dictionaryDir, { recursive: true });
    const dictionaryPath = join(dictionaryDir, 'pp-ocrv6-chars.txt');
    writeFileSync(dictionaryPath, 'A\nB\n');

    process.env.INIT_CWD = tempRoot;
    process.env.WARPOCR_DICT_PATH = join('models', 'pp-ocrv6-chars.txt');

    expect(resolveDictionaryPath()).toBe(dictionaryPath);
  });
});
