import { createServer } from 'node:http';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';
import { launchWebGpuBrowser } from './chromium.ts';
import { ensureModel, PP_OCRV6_MODELS } from './models.ts';

interface E2eBenchResult {
  probe: {
    ok: boolean;
    vendor: string;
    architecture: string;
    fp16Available: boolean;
    subgroupsAvailable: boolean;
    probeMs: number;
  };
  coldInitMs: number;
  firstRecognizeMs: number;
  warmRecognizeMs: number;
  timings: {
    detMs: number;
    dbMs: number;
    recMs: number;
    totalMs: number;
    totalReadbackBytes: number;
    boxCount: number;
    bucketCount: number;
  };
  recognizedText: string;
  regionCount: number;
}

const HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>WarpOCR M3 Full E2E GPU Test</title></head>
<body>
<canvas id="doc" width="1200" height="900"></canvas>
<script type="module">
import { createOcr } from '/warpocr.js';

window.runE2e = async () => {
  const [detModel, recModel, dictionary] = await Promise.all([
    fetch('/models/tiny_det.onnx').then((r) => r.arrayBuffer()),
    fetch('/models/small_rec.onnx').then((r) => r.arrayBuffer()),
    fetch('/models/pp-ocrv6-chars.txt').then((r) => r.text()),
  ]);

  // Render a realistic multi-line document onto Canvas
  const canvas = document.getElementById('doc');
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#111111';
  ctx.font = 'bold 36px sans-serif';
  ctx.fillText('WarpOCR: Zero-Copy WebGPU OCR Engine', 60, 90);
  ctx.font = '28px sans-serif';
  const lines = [
    '1. No ONNX Runtime Web (15 MB -> <90 KB)',
    '2. End-to-End GPUTexture Zero-Copy Pipeline',
    '3. Fused GPU CTC ArgMax (9,355x less readback)',
    '4. Invoice #2026-1207  Total: $1,234.56',
    '5. Hardware Truth Probe verifies GPU math in <10 ms',
    '6. Works offline under strict Chrome MV3 & Firefox CSP',
  ];
  for (let i = 0; i < lines.length; i += 1) {
    ctx.fillText(lines[i], 60, 175 + i * 75);
  }

  const tInit0 = performance.now();
  const ocr = await createOcr({ detModel, recModel, dictionary, detMaxSide: 1280 });
  const coldInitMs = performance.now() - tInit0;

  const tFirst0 = performance.now();
  const first = await ocr.recognize(canvas, canvas.width, canvas.height);
  const firstRecognizeMs = performance.now() - tFirst0;

  const times = [];
  let last = first;
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    last = await ocr.recognize(canvas, canvas.width, canvas.height);
    times.push(performance.now() - s);
  }
  times.sort((a, b) => a - b);

  const out = {
    probe: ocr.probe,
    coldInitMs: Number(coldInitMs.toFixed(1)),
    firstRecognizeMs: Number(firstRecognizeMs.toFixed(1)),
    warmRecognizeMs: Number(times[2].toFixed(1)),
    timings: last.timings,
    recognizedText: last.text,
    regionCount: last.regions.length,
  };
  ocr.dispose();
  return out;
};
</script>
</body>
</html>`;

async function main(): Promise<void> {
  const [detPath, recPath] = await Promise.all([
    ensureModel(PP_OCRV6_MODELS.tiny_det),
    ensureModel(PP_OCRV6_MODELS.small_rec),
  ]);

  const dictCandidates = [
    resolve(import.meta.dirname, '..', '..', '.cache', 'models', 'pp-ocrv6-chars.txt'),
    resolve('/home/ubuntu/repos/sakutto/public/ocr/pp-ocrv6-chars.txt'),
  ];
  const dictPath = dictCandidates.find((p) => existsSync(p));
  if (!dictPath) throw new Error('pp-ocrv6-chars.txt dictionary not found');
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
  console.log(
    `Full WarpOCR SDK bundle (zero deps): ${(jsBytes.byteLength / 1024).toFixed(1)} KB raw / ${(gzipBytes.byteLength / 1024).toFixed(1)} KB gzip`,
  );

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

    const r = await page.evaluate(async () => {
      const win = window as unknown as { runE2e: () => Promise<E2eBenchResult> };
      return win.runE2e();
    });

    console.log('\n=== WarpOCR Full End-to-End T4 GPU Result ===');
    console.log('Hardware Truth Probe:', r.probe);
    console.log(
      `Cold Init: ${String(r.coldInitMs)} ms | First Recognize: ${String(r.firstRecognizeMs)} ms | Warm Median: ${String(r.warmRecognizeMs)} ms`,
    );
    console.log('Stage Timings:', r.timings);
    console.log('\n--- Recognized Text ---');
    console.log(r.recognizedText);
    console.log('-----------------------\n');

    writeFileSync(
      resolve(import.meta.dirname, '..', 'results', 'm3-e2e-t4.json'),
      JSON.stringify(
        {
          bundleRawBytes: jsBytes.byteLength,
          bundleGzipBytes: gzipBytes.byteLength,
          result: r,
        },
        null,
        2,
      ),
    );
  } finally {
    await browser.close();
    server.close();
  }
}

void main();
