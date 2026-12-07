import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { launchWebGpuBrowser } from './chromium.ts';
import { ensureModel, PP_OCRV6_MODELS } from './models.ts';

interface GpuInfo {
  vendor: string;
  architecture: string;
  description: string;
  hasF16: boolean;
  hasSubgroups: boolean;
  maxStorageBufferBindingSize: number;
}

interface OrtRunMetrics {
  provider: 'webgpu' | 'wasm';
  detInitMs: number;
  recInitMs: number;
  detWarmMs: number;
  detInputShape: number[];
  detOutputChecksum: number;
  recSingle10WarmMs: number;
  recBatch10WarmMs: number;
  recReadbackBytesPer10Boxes: number;
}

interface BaselineReport {
  timestamp: string;
  gpu: GpuInfo | null;
  ortVersion: string;
  results: OrtRunMetrics[];
}

function resolveOrtDistDir(): string {
  return resolve(import.meta.dirname, '..', 'node_modules', 'onnxruntime-web', 'dist');
}

function mimeFor(path: string): string {
  if (path.endsWith('.mjs') || path.endsWith('.js')) return 'application/javascript; charset=utf-8';
  if (path.endsWith('.wasm')) return 'application/wasm';
  if (path.endsWith('.onnx')) return 'application/octet-stream';
  if (path.endsWith('.html')) return 'text/html; charset=utf-8';
  return 'application/octet-stream';
}

const HARNESS_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>WarpOCR Baseline Harness</title></head>
<body>
<script type="module">
window.probeGpu = async () => {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return null;
  const info = adapter.info ?? {};
  return {
    vendor: info.vendor ?? 'unknown',
    architecture: info.architecture ?? 'unknown',
    description: info.description ?? 'unknown',
    hasF16: adapter.features.has('shader-f16'),
    hasSubgroups: adapter.features.has('subgroups'),
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
  };
};

window.runOrtBaseline = async (provider) => {
  const moduleName = provider === 'webgpu' ? '/ort/ort.webgpu.min.mjs' : '/ort/ort.wasm.min.mjs';
  const ort = await import(moduleName);
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = 'error';

  const [detBuf, recBuf] = await Promise.all([
    fetch('/models/tiny_det.onnx').then((r) => r.arrayBuffer()),
    fetch('/models/small_rec.onnx').then((r) => r.arrayBuffer()),
  ]);

  const opts = {
    executionProviders: provider === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
    graphOptimizationLevel: 'all',
  };

  const t0 = performance.now();
  const det = await ort.InferenceSession.create(new Uint8Array(detBuf), opts);
  const detInitMs = performance.now() - t0;

  const t1 = performance.now();
  const rec = await ort.InferenceSession.create(new Uint8Array(recBuf), opts);
  const recInitMs = performance.now() - t1;

  // Deterministic synthetic 1600x1216 detection input (matches 1600px A4 scan scale)
  const detH = 1216;
  const detW = 1600;
  const detData = new Float32Array(3 * detH * detW);
  for (let i = 0; i < detData.length; i += 97) {
    detData[i] = ((i % 251) / 251) * 2 - 1;
  }
  const detInputName = det.inputNames[0] ?? 'x';
  const detTensor = new ort.Tensor('float32', detData, [1, 3, detH, detW]);

  // Warmup det
  await det.run({ [detInputName]: detTensor });
  const detTimes = [];
  let detChecksum = 0;
  for (let r = 0; r < 3; r += 1) {
    const s = performance.now();
    const out = await det.run({ [detInputName]: detTensor });
    detTimes.push(performance.now() - s);
    const outTensor = out[det.outputNames[0]];
    if (r === 0) {
      let sum = 0;
      const arr = outTensor.data;
      for (let i = 0; i < arr.length; i += 101) sum += arr[i];
      detChecksum = Number(sum.toFixed(4));
    }
  }
  detTimes.sort((a, b) => a - b);

  // Recognition: 10 boxes of [1, 3, 48, 320] sequential vs [10, 3, 48, 320] batched
  const recInputName = rec.inputNames[0] ?? 'x';
  const recH = 48;
  const recW = 320;
  const singleData = new Float32Array(3 * recH * recW);
  for (let i = 0; i < singleData.length; i += 31) singleData[i] = ((i % 127) / 127) * 2 - 1;
  const singleTensor = new ort.Tensor('float32', singleData, [1, 3, recH, recW]);

  // Warmup single rec
  const recOutSample = await rec.run({ [recInputName]: singleTensor });
  const sampleOutTensor = recOutSample[rec.outputNames[0]];
  const readbackBytesPerBox = sampleOutTensor.data.byteLength;

  const sSingle = performance.now();
  for (let b = 0; b < 10; b += 1) {
    await rec.run({ [recInputName]: singleTensor });
  }
  const recSingle10WarmMs = performance.now() - sSingle;

  const batchData = new Float32Array(10 * 3 * recH * recW);
  for (let b = 0; b < 10; b += 1) batchData.set(singleData, b * singleData.length);
  const batchTensor = new ort.Tensor('float32', batchData, [10, 3, recH, recW]);
  await rec.run({ [recInputName]: batchTensor });
  const sBatch = performance.now();
  await rec.run({ [recInputName]: batchTensor });
  const recBatch10WarmMs = performance.now() - sBatch;

  await det.release();
  await rec.release();

  return {
    provider,
    detInitMs: Number(detInitMs.toFixed(1)),
    recInitMs: Number(recInitMs.toFixed(1)),
    detWarmMs: Number(detTimes[1].toFixed(1)),
    detInputShape: [1, 3, detH, detW],
    detOutputChecksum: detChecksum,
    recSingle10WarmMs: Number(recSingle10WarmMs.toFixed(1)),
    recBatch10WarmMs: Number(recBatch10WarmMs.toFixed(1)),
    recReadbackBytesPer10Boxes: readbackBytesPerBox * 10,
  };
};
</script>
</body>
</html>`;

async function main(): Promise<void> {
  console.log('Ensuring PP-OCRv6 models are cached and SHA-256 verified...');
  const [detPath, recPath] = await Promise.all([
    ensureModel(PP_OCRV6_MODELS.tiny_det),
    ensureModel(PP_OCRV6_MODELS.small_rec),
  ]);
  const ortDist = resolveOrtDistDir();

  const server = createServer((req, res) => {
    const url = (req.url ?? '/').split('?')[0] ?? '/';
    try {
      if (url === '/' || url === '/index.html') {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(HARNESS_HTML);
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
      if (url.startsWith('/ort/')) {
        const file = url.slice('/ort/'.length);
        if (file.includes('..') || file.includes('/')) {
          res.writeHead(403);
          res.end('Forbidden');
          return;
        }
        const full = join(ortDist, file);
        res.writeHead(200, { 'content-type': mimeFor(file) });
        res.end(readFileSync(full));
        return;
      }
      res.writeHead(404);
      res.end('Not Found');
    } catch {
      res.writeHead(404);
      res.end('Not Found');
    }
  });

  await new Promise<void>((resolveListen) => server.listen(0, '127.0.0.1', resolveListen));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('Failed to bind server');
  const baseUrl = `http://127.0.0.1:${String(address.port)}`;

  const browser = await launchWebGpuBrowser();
  try {
    const page = await browser.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') console.error('[browser]', msg.text());
    });
    await page.goto(baseUrl, { waitUntil: 'load' });

    const gpu = await page.evaluate(async () => {
      const w = window as unknown as { probeGpu: () => Promise<GpuInfo | null> };
      return w.probeGpu();
    });
    console.log('Detected WebGPU adapter:', gpu);

    const results: OrtRunMetrics[] = [];
    for (const provider of ['webgpu', 'wasm'] as const) {
      if (provider === 'webgpu' && !gpu) continue;
      console.log(`Running onnxruntime-web baseline (${provider})...`);
      const metrics = await page.evaluate(async (p) => {
        const w = window as unknown as {
          runOrtBaseline: (prov: 'webgpu' | 'wasm') => Promise<OrtRunMetrics>;
        };
        return w.runOrtBaseline(p);
      }, provider);
      results.push(metrics);
      console.log(metrics);
    }

    const report: BaselineReport = {
      timestamp: new Date().toISOString(),
      gpu,
      ortVersion: '1.21.0',
      results,
    };

    const resultsDir = resolve(import.meta.dirname, '..', 'results');
    mkdirSync(resultsDir, { recursive: true });
    writeFileSync(join(resultsDir, 'baseline-t4.json'), JSON.stringify(report, null, 2));

    const mdLines = [
      '# WarpOCR Milestone 0 Baseline (NVIDIA Tesla T4)',
      '',
      `- Generated: ${report.timestamp}`,
      `- GPU: ${gpu ? `${gpu.vendor} / ${gpu.architecture} / ${gpu.description} (f16=${String(gpu.hasF16)}, subgroups=${String(gpu.hasSubgroups)})` : 'none'}`,
      `- ONNX Runtime Web: ${report.ortVersion}`,
      '',
      '| Provider | Det Init (ms) | Rec Init (ms) | Det 1600×1216 Warm (ms) | Rec 10×seq (ms) | Rec 1×batch10 (ms) | Rec Readback / 10 boxes |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
      ...results.map(
        (r) =>
          `| \`ort-${r.provider}\` | ${String(r.detInitMs)} | ${String(r.recInitMs)} | ${String(r.detWarmMs)} | ${String(r.recSingle10WarmMs)} | ${String(r.recBatch10WarmMs)} | ${(r.recReadbackBytesPer10Boxes / (1024 * 1024)).toFixed(2)} MB |`,
      ),
      '',
    ];
    writeFileSync(join(resultsDir, 'baseline-t4.md'), mdLines.join('\n'));
    console.log('\n' + mdLines.join('\n'));
  } finally {
    await browser.close();
    server.close();
  }
}

void main();
