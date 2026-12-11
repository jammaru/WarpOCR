import { existsSync, statSync } from 'node:fs';
import { resolve } from 'node:path';

const REPO_ROOT = resolve(import.meta.dirname, '..', '..');
const DEFAULT_DICT_PATH = resolve(REPO_ROOT, '.cache', 'models', 'pp-ocrv6-chars.txt');

function envPath(name: string): string | undefined {
  const value = process.env[name]?.trim();
  if (!value) return undefined;
  const base = process.env.INIT_CWD?.trim() || REPO_ROOT;
  return resolve(base, value);
}

function isFile(path: string): boolean {
  return existsSync(path) && statSync(path).isFile();
}

function isDirectory(path: string): boolean {
  return existsSync(path) && statSync(path).isDirectory();
}

/**
 * Resolves the CC0 benchmark fixtures directory from WARPOCR_FIXTURES_DIR.
 * The directory must contain manifest.json and the referenced PNG files.
 */
export function resolveFixturesDir(): string {
  const configured = envPath('WARPOCR_FIXTURES_DIR');
  if (!configured) {
    throw new Error(
      'WARPOCR_FIXTURES_DIR is required for the compare benchmark. ' +
        'Set it to the directory that contains manifest.json and the CC0 PNG fixtures.',
    );
  }
  if (!isDirectory(configured)) {
    throw new Error(
      `WARPOCR_FIXTURES_DIR must point to an existing directory (got "${configured}").`,
    );
  }
  const manifestPath = resolve(configured, 'manifest.json');
  if (!isFile(manifestPath)) {
    throw new Error(
      `CC0 fixture manifest not found at "${manifestPath}". ` +
        'WARPOCR_FIXTURES_DIR must contain manifest.json and the referenced PNG fixtures.',
    );
  }
  return configured;
}

/**
 * Resolves the PP-OCRv6 character dictionary from WARPOCR_DICT_PATH, then from
 * the repository-local .cache/models directory.
 */
export function resolveDictionaryPath(): string {
  const configured = envPath('WARPOCR_DICT_PATH');
  if (configured && isFile(configured)) return configured;

  if (isFile(DEFAULT_DICT_PATH)) return DEFAULT_DICT_PATH;

  const configuredHint =
    configured !== undefined
      ? `WARPOCR_DICT_PATH points to "${configured}", which is not a readable file. `
      : '';
  throw new Error(
    `${configuredHint}PP-OCRv6 character dictionary not found. ` +
      `Set WARPOCR_DICT_PATH to pp-ocrv6-chars.txt or place it at "${DEFAULT_DICT_PATH}".`,
  );
}
