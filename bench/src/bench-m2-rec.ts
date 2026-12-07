import { createServer } from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';
import { launchWebGpuBrowser } from './chromium.ts';
import { ensureModel, PP_OCRV6_MODELS } from './models.ts';

interface RecBenchResult {
  batch: number;
  width: number;
  timeSteps: number;
  warpInitMs: number;
  warpFirstMs: number;
  warpBatchWarmMs: number;
  warpTextureBatchWarmMs: number;
  warpReadbackBytes: number;
  ortWebGpuInitMs: number;
  ortWebGpuSeqWarmMs: number;
  ortWebGpuBatchWarmMs: number;
  ortWasmSeqWarmMs: number;
  ortReadbackBytes: number;
  readbackReductionFactor: number;
  tokenAgreementRate: number;
  maxProbAbsDiff: number;
}

function resolveOrtDistDir(): string {
  return resolve(import.meta.dirname, '..', 'node_modules', 'onnxruntime-web', 'dist');
}

function mimeFor(path: string): string {
  if (path.endsWith('.mjs') || path.endsWith('.js')) return 'application/javascript; charset=utf-8';
  if (path.endsWith('.wasm')) return 'application/wasm';
  return 'application/octet-stream';
}

const HTML = `<!doctype html>
<html>
<head><meta charset="utf-8"><title>WarpOCR M2 Rec Parity & GPU Bench</title></head>
<body>
<canvas id="c" width="640" height="480"></canvas>
<script type="module">
import { WebGpuRecSession } from '/warpocr-webgpu.js';

window.runM2Bench = async (batch, width) => {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        512 * 1024 * 1024,
      ),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    },
  });

  const recBytes = new Uint8Array(await (await fetch('/models/small_rec.onnx')).arrayBuffer());

  // Render 10 realistic text lines onto canvas to build real normalized [batch, 3, 48, width] input
  const canvas = document.getElementById('c');
  canvas.width = width;
  canvas.height = 48 * batch;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#111111';
  ctx.font = 'bold 28px sans-serif';
  const lines = [
    'WarpOCR WebGPU',
    'Zero Copy OCR',
    'Invoice #2026-01',
    'Total: $1,234.56',
    'Hello World 123',
    'PP-OCRv6 Fast',
    'No ONNX Runtime',
    'Sub-100KB Core',
    'T4 GPU Verified',
    'Batch Inference',
  ];
  for (let b = 0; b < batch; b += 1) {
    ctx.fillText(lines[b % lines.length], 12, b * 48 + 34);
  }
  const rgba = ctx.getImageData(0, 0, width, 48 * batch).data;
  const input = new Float32Array(batch * 3 * 48 * width);
  const hw = 48 * width;
  for (let b = 0; b < batch; b += 1) {
    const bBase = b * 3 * hw;
    for (let y = 0; y < 48; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const p = ((b * 48 + y) * width + x) * 4;
        const idx = y * width + x;
        input[bBase + idx] = (rgba[p] / 255 - 0.5) / 0.5;
        input[bBase + hw + idx] = (rgba[p + 1] / 255 - 0.5) / 0.5;
        input[bBase + 2 * hw + idx] = (rgba[p + 2] / 255 - 0.5) / 0.5;
      }
    }
  }

  // 1) WarpOCR WebGPU (Batched + Fused GPU CTC ArgMax)
  const tW0 = performance.now();
  const warpRec = await WebGpuRecSession.create(device, recBytes);
  const warpInitMs = performance.now() - tW0;

  const tW1 = performance.now();
  const warpOut = await warpRec.runTensor(input, batch, width);
  const warpFirstMs = performance.now() - tW1;

  const warpTimes = [];
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    await warpRec.runTensor(input, batch, width);
    warpTimes.push(performance.now() - s);
  }
  warpTimes.sort((a, b) => a - b);

  // Zero-Copy GPUTexture Warp + Batched Rec + Fused CTC ArgMax
  const tex = device.createTexture({
    size: [canvas.width, canvas.height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: canvas }, { texture: tex }, { width: canvas.width, height: canvas.height });
  const crops = Array.from({ length: batch }, (_, b) => ({
    quad: [
      { x: 0, y: b * 48 },
      { x: width, y: b * 48 },
      { x: width, y: (b + 1) * 48 },
      { x: 0, y: (b + 1) * 48 },
    ],
    validWidth: width,
    vertical: false,
  }));
  await warpRec.warpAndRecognize(tex, canvas.width, canvas.height, crops, width);
  const texTimes = [];
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    await warpRec.warpAndRecognize(tex, canvas.width, canvas.height, crops, width);
    texTimes.push(performance.now() - s);
  }
  texTimes.sort((a, b) => a - b);
  tex.destroy();
  warpRec.dispose();

  // 2) ORT WebGPU (batch & seq)
  const ort = await import('/ort/ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = 'error';

  const tG0 = performance.now();
  const ortGpu = await ort.InferenceSession.create(recBytes, {
    executionProviders: ['webgpu', 'wasm'],
    graphOptimizationLevel: 'all',
  });
  const ortWebGpuInitMs = performance.now() - tG0;
  const inName = ortGpu.inputNames[0];
  const outName = ortGpu.outputNames[0];

  const batchTensor = new ort.Tensor('float32', input, [batch, 3, 48, width]);
  const ortGpuBatchFirst = await ortGpu.run({ [inName]: batchTensor });
  const ortReadbackBytes = ortGpuBatchFirst[outName].data.byteLength;

  const ortBatchTimes = [];
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    await ortGpu.run({ [inName]: batchTensor });
    ortBatchTimes.push(performance.now() - s);
  }
  ortBatchTimes.sort((a, b) => a - b);

  // Sequential single-box (like Sakutto / PaddleOCR.js)
  const singleTensors = Array.from({ length: batch }, (_, b) =>
    new ort.Tensor('float32', input.subarray(b * 3 * hw, (b + 1) * 3 * hw), [1, 3, 48, width]),
  );
  await ortGpu.run({ [inName]: singleTensors[0] });
  const sSeqG = performance.now();
  for (let b = 0; b < batch; b += 1) await ortGpu.run({ [inName]: singleTensors[b] });
  const ortWebGpuSeqWarmMs = performance.now() - sSeqG;
  await ortGpu.release();

  // 3) ORT WASM FP32 golden reference
  const ortWasm = await ort.InferenceSession.create(recBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const sSeqC = performance.now();
  const ortWasmBatchOut = await ortWasm.run({ [inName]: batchTensor });
  const ortWasmSeqWarmMs = performance.now() - sSeqC;
  const wasmProbs = ortWasmBatchOut[outName].data;
  const numClasses = ortWasmBatchOut[outName].dims[2];
  await ortWasm.release();

  // Compare WarpOCR Fused GPU CTC ArgMax against ORT WASM FP32 ArgMax!
  const totalSteps = batch * warpOut.timeSteps;
  let exactMatches = 0;
  let maxProbAbsDiff = 0;
  for (let s = 0; s < totalSteps; s += 1) {
    const off = s * numClasses;
    let bestCls = 0;
    let bestProb = -1;
    for (let c = 0; c < numClasses; c += 1) {
      const p = wasmProbs[off + c];
      if (p > bestProb) {
        bestProb = p;
        bestCls = c;
      }
    }
    if (warpOut.classIds[s] === bestCls) exactMatches += 1;
    const diff = Math.abs(warpOut.probs[s] - bestProb);
    if (diff > maxProbAbsDiff) maxProbAbsDiff = diff;
  }

  device.destroy();

  return {
    batch,
    width,
    timeSteps: warpOut.timeSteps,
    warpInitMs: Number(warpInitMs.toFixed(1)),
    warpFirstMs: Number(warpFirstMs.toFixed(1)),
    warpBatchWarmMs: Number(warpTimes[2].toFixed(1)),
    warpTextureBatchWarmMs: Number(texTimes[2].toFixed(1)),
    warpReadbackBytes: warpOut.readbackBytes,
    ortWebGpuInitMs: Number(ortWebGpuInitMs.toFixed(1)),
    ortWebGpuSeqWarmMs: Number(ortWebGpuSeqWarmMs.toFixed(1)),
    ortWebGpuBatchWarmMs: Number(ortBatchTimes[2].toFixed(1)),
    ortWasmSeqWarmMs: Number(ortWasmSeqWarmMs.toFixed(1)),
    ortReadbackBytes,
    readbackReductionFactor: Math.round(ortReadbackBytes / warpOut.readbackBytes),
    tokenAgreementRate: Number((exactMatches / totalSteps).toFixed(6)),
    maxProbAbsDiff: Number(maxProbAbsDiff.toExponential(3)),
  };
};
</script>
</body>
</html>`;

async function main(): Promise<void> {
  const recPath = await ensureModel(PP_OCRV6_MODELS.small_rec);
  const ortDist = resolveOrtDistDir();

  const bundled = await build({
    entryPoints: [
      resolve(import.meta.dirname, '..', '..', 'packages', 'webgpu', 'src', 'index.ts'),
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
    `WarpOCR full WebGPU (det + rec + warp + CTC ArgMax) bundle: ${(jsBytes.byteLength / 1024).toFixed(1)} KB raw / ${(gzipBytes.byteLength / 1024).toFixed(1)} KB gzip`,
  );

  const server = createServer((req, res) => {
    const url = (req.url ?? '/').split('?')[0] ?? '/';
    try {
      if (url === '/' || url === '/index.html') {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(HTML);
        return;
      }
      if (url === '/warpocr-webgpu.js') {
        res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
        res.end(jsBytes);
        return;
      }
      if (url === '/models/small_rec.onnx') {
        res.writeHead(200, { 'content-type': 'application/octet-stream' });
        res.end(readFileSync(recPath));
        return;
      }
      if (url.startsWith('/ort/')) {
        const file = url.slice('/ort/'.length);
        res.writeHead(200, { 'content-type': mimeFor(file) });
        res.end(readFileSync(join(ortDist, file)));
        return;
      }
      res.writeHead(404);
      res.end('Not Found');
    } catch {
      res.writeHead(404);
      res.end('Not Found');
    }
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

    console.log('\nRunning M2 small_rec parity & GPU bench (batch=10, W=320)...');
    const r = await page.evaluate(async () => {
      const win = window as unknown as {
        runM2Bench: (b: number, w: number) => Promise<RecBenchResult>;
      };
      return win.runM2Bench(10, 320);
    });
    console.log(r);

    const outPath = resolve(import.meta.dirname, '..', 'results', 'm2-rec-t4.json');
    writeFileSync(
      outPath,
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
