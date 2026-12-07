import { createServer } from 'node:http';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';
import { launchWebGpuBrowser } from './chromium.ts';
import { ensureModel, PP_OCRV6_MODELS } from './models.ts';

interface FixtureManifest {
  fixtures: {
    id: string;
    title: string;
    width: number;
    height: number;
    orientation: string;
    lines: { id: string; text: string }[];
  }[];
}

interface CaseMetric {
  id: string;
  title: string;
  orientation: string;
  refChars: number;
  editDistance: number;
  cer: number;
  warmMs: number;
  detMs: number;
  dbMs: number;
  recMs: number;
  boxCount: number;
  bucketCount: number;
  recognizedSample: string;
}

interface CompareReport {
  bundleRawBytes: number;
  bundleGzipBytes: number;
  coldInitMs: number;
  probeMs: number;
  vendor: string;
  architecture: string;
  cases: CaseMetric[];
  microCer: number;
  meanWarmMsPerPage: number;
  total8PagesWarmMs: number;
  wasmCheck?: {
    id: string;
    cer: number;
    ms: number;
  };
}

function normalizeForCer(s: string): string {
  return s.replace(/\s+/g, '').trim();
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Int32Array(n + 1);
  let cur = new Int32Array(n + 1);
  for (let j = 0; j <= n; j += 1) prev[j] = j;
  for (let i = 1; i <= m; i += 1) {
    cur[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j += 1) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      cur[j] = Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + cost);
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return prev[n]!;
}

const HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>WarpOCR 8-Case CC0 Benchmark</title></head>
<body>
<script type="module">
import { createOcr } from '/warpocr.js';

async function loadImageBitmap(url) {
  const blob = await fetch(url).then((r) => r.blob());
  return createImageBitmap(blob);
}

window.runCompare = async (fixtureIds) => {
  const [detModel, recModel, dictionary] = await Promise.all([
    fetch('/models/tiny_det.onnx').then((r) => r.arrayBuffer()),
    fetch('/models/small_rec.onnx').then((r) => r.arrayBuffer()),
    fetch('/models/pp-ocrv6-chars.txt').then((r) => r.text()),
  ]);

  const tInit0 = performance.now();
  const ocr = await createOcr({ detModel, recModel, dictionary, detMaxSide: 1600, maxBatch: 16 });
  const coldInitMs = performance.now() - tInit0;

  const outputs = [];
  for (const id of fixtureIds) {
    const bmp = await loadImageBitmap('/fixtures/' + id + '.png');
    // Warmup run
    await ocr.recognize(bmp, bmp.width, bmp.height);
    // 3 measured runs -> median
    const times = [];
    let last = null;
    for (let r = 0; r < 3; r += 1) {
      const s = performance.now();
      last = await ocr.recognize(bmp, bmp.width, bmp.height);
      times.push(performance.now() - s);
    }
    times.sort((a, b) => a - b);
    bmp.close();
    outputs.push({
      id,
      warmMs: Number(times[1].toFixed(1)),
      timings: last.timings,
      text: last.text,
    });
  }
  const probe = ocr.probe;
  ocr.dispose();

  // Also verify Rust WASM-SIMD CPU fallback on en-scan
  const wasmOcr = await createOcr({
    detModel,
    recModel,
    dictionary,
    backend: 'wasm',
    detMaxSide: 960,
  });
  const enBmp = await loadImageBitmap('/fixtures/en-scan.png');
  const tw0 = performance.now();
  const wasmRes = await wasmOcr.recognize(enBmp, enBmp.width, enBmp.height);
  const wasmMs = Number((performance.now() - tw0).toFixed(1));
  enBmp.close();
  wasmOcr.dispose();

  return {
    coldInitMs: Number(coldInitMs.toFixed(1)),
    probe,
    outputs,
    wasmCheck: { id: 'en-scan', text: wasmRes.text, ms: wasmMs },
  };
};
</script>
</body>
</html>`;

async function main(): Promise<void> {
  const fixturesDir = resolve('/home/ubuntu/repos/sakutto/bench/ocr/fixtures');
  if (!existsSync(fixturesDir)) {
    throw new Error(`CC0 fixtures directory not found at ${fixturesDir}`);
  }
  const manifest = JSON.parse(
    readFileSync(resolve(fixturesDir, 'manifest.json'), 'utf8'),
  ) as FixtureManifest;

  const [detPath, recPath] = await Promise.all([
    ensureModel(PP_OCRV6_MODELS.tiny_det),
    ensureModel(PP_OCRV6_MODELS.small_rec),
  ]);
  const dictPath = [
    resolve(import.meta.dirname, '..', '..', '.cache', 'models', 'pp-ocrv6-chars.txt'),
    resolve('/home/ubuntu/repos/sakutto/public/ocr/pp-ocrv6-chars.txt'),
  ].find((p) => existsSync(p));
  if (!dictPath) throw new Error('pp-ocrv6-chars.txt not found');
  const dictText = readFileSync(dictPath, 'utf8');

  const bundled = await build({
    entryPoints: [
      resolve(import.meta.dirname, '..', '..', 'packages', 'warpocr', 'src', 'index.ts'),
    ],
    bundle: true,
    minify: true,
    format: 'esm',
    target: 'es2022',
    write: false,
  });
  const jsBytes = bundled.outputFiles[0]!.contents;
  const gzipBytes = gzipSync(jsBytes);

  const server = createServer((req, res) => {
    const url = (req.url ?? '/').split('?')[0] ?? '/';
    if (url === '/' || url === '/index.html') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(HTML);
      return;
    }
    if (url === '/warpocr.js') {
      res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
      res.end(jsBytes);
      return;
    }
    if (url === '/models/tiny_det.onnx') {
      res.writeHead(200, { 'content-type': 'application/octet-stream' });
      res.end(readFileSync(detPath));
      return;
    }
    if (url === '/models/small_rec.onnx') {
      res.writeHead(200, { 'content-type': 'application/octet-stream' });
      res.end(readFileSync(recPath));
      return;
    }
    if (url === '/models/pp-ocrv6-chars.txt') {
      res.writeHead(200, { 'content-type': 'text/plain; charset=utf-8' });
      res.end(dictText);
      return;
    }
    if (url.startsWith('/fixtures/') && url.endsWith('.png')) {
      const name = url.slice('/fixtures/'.length);
      const p = resolve(fixturesDir, name);
      if (existsSync(p)) {
        res.writeHead(200, { 'content-type': 'image/png' });
        res.end(readFileSync(p));
        return;
      }
    }
    res.writeHead(404);
    res.end('Not Found');
  });

  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('Bind failed');
  const baseUrl = `http://127.0.0.1:${String(addr.port)}`;

  const browser = await launchWebGpuBrowser();
  try {
    const page = await browser.newPage();
    page.on('console', (m) => {
      if (m.type() === 'error') console.error('[browser]', m.text());
    });
    page.on('pageerror', (e) => console.error('[pageerror]', e));
    await page.goto(baseUrl, { waitUntil: 'load' });

    const fixtureIds = manifest.fixtures.map((f) => f.id);
    const raw = await page.evaluate(async (ids) => {
      const win = window as unknown as {
        runCompare: (ids: string[]) => Promise<{
          coldInitMs: number;
          probe: { vendor: string; architecture: string; probeMs: number } | null;
          outputs: {
            id: string;
            warmMs: number;
            timings: {
              detMs: number;
              dbMs: number;
              recMs: number;
              boxCount: number;
              bucketCount: number;
            };
            text: string;
          }[];
          wasmCheck: { id: string; text: string; ms: number };
        }>;
      };
      return win.runCompare(ids);
    }, fixtureIds);

    let totalRefChars = 0;
    let totalEdits = 0;
    let totalWarmMs = 0;
    const cases: CaseMetric[] = [];

    for (const f of manifest.fixtures) {
      const out = raw.outputs.find((o) => o.id === f.id)!;
      const refNorm = normalizeForCer(f.lines.map((l) => l.text).join(''));
      const hypNorm = normalizeForCer(out.text);
      const edits = levenshtein(refNorm, hypNorm);
      const cer = refNorm.length > 0 ? edits / refNorm.length : 0;
      totalRefChars += refNorm.length;
      totalEdits += edits;
      totalWarmMs += out.warmMs;
      cases.push({
        id: f.id,
        title: f.title,
        orientation: f.orientation,
        refChars: refNorm.length,
        editDistance: edits,
        cer: Number((cer * 100).toFixed(2)),
        warmMs: out.warmMs,
        detMs: out.timings.detMs,
        dbMs: out.timings.dbMs,
        recMs: out.timings.recMs,
        boxCount: out.timings.boxCount,
        bucketCount: out.timings.bucketCount,
        recognizedSample: out.text.replace(/\n/g, ' / ').slice(0, 72),
      });
    }

    const enRef = normalizeForCer(
      manifest.fixtures
        .find((f) => f.id === 'en-scan')!
        .lines.map((l) => l.text)
        .join(''),
    );
    const wasmEdits = levenshtein(enRef, normalizeForCer(raw.wasmCheck.text));
    const wasmCer = Number(((wasmEdits / Math.max(enRef.length, 1)) * 100).toFixed(2));

    const report: CompareReport = {
      bundleRawBytes: jsBytes.byteLength,
      bundleGzipBytes: gzipBytes.byteLength,
      coldInitMs: raw.coldInitMs,
      probeMs: raw.probe?.probeMs ?? 0,
      vendor: raw.probe?.vendor ?? 'unknown',
      architecture: raw.probe?.architecture ?? 'unknown',
      cases,
      microCer: Number(((totalEdits / Math.max(totalRefChars, 1)) * 100).toFixed(2)),
      meanWarmMsPerPage: Number((totalWarmMs / cases.length).toFixed(1)),
      total8PagesWarmMs: Number(totalWarmMs.toFixed(1)),
      wasmCheck: { id: 'en-scan', cer: wasmCer, ms: raw.wasmCheck.ms },
    };

    console.log('\n=== WarpOCR 8-Case CC0 Multilingual Benchmark (NVIDIA Tesla T4) ===');
    console.log(
      `Bundle: ${(jsBytes.byteLength / 1024).toFixed(1)} KB raw / ${(gzipBytes.byteLength / 1024).toFixed(1)} KB gzip | Cold Init: ${String(report.coldInitMs)} ms`,
    );
    console.log(
      `8-Case Micro-CER: ${String(report.microCer)}% | Mean Warm: ${String(report.meanWarmMsPerPage)} ms/page | Total 8 pages: ${String(report.total8PagesWarmMs)} ms`,
    );
    console.log(
      `Rust WASM-SIMD fallback check (en-scan): CER ${String(wasmCer)}% in ${String(raw.wasmCheck.ms)} ms\n`,
    );
    for (const c of cases) {
      console.log(
        `  ${c.id.padEnd(15)} | CER ${String(c.cer).padStart(5)}% (${String(c.editDistance)}/${String(c.refChars)}) | ${String(c.warmMs).padStart(5)} ms (det ${String(c.detMs)}, rec ${String(c.recMs)}, ${String(c.boxCount)} boxes) | ${c.recognizedSample}`,
      );
    }

    writeFileSync(
      resolve(import.meta.dirname, '..', 'results', 'cc0-8case-t4.json'),
      JSON.stringify(report, null, 2),
    );
  } finally {
    await browser.close();
    server.close();
  }
}

void main();
