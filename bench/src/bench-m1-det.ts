import { createServer } from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';
import { launchWebGpuBrowser } from './chromium.ts';
import { ensureModel, PP_OCRV6_MODELS } from './models.ts';

interface DetParityResult {
  shape: [number, number];
  warpInitMs: number;
  warpFirstMs: number;
  warpWarmMs: number;
  ortWebGpuInitMs: number;
  ortWebGpuWarmMs: number;
  ortWasmWarmMs: number;
  maxAbsDiffVsOrtWasm: number;
  meanAbsDiffVsOrtWasm: number;
  maxAbsDiffVsOrtWebGpu: number;
  warpTextureWarmMs: number;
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
<head><meta charset="utf-8"><title>WarpOCR M1 Parity & GPU Bench</title></head>
<body>
<canvas id="c" width="1600" height="1216"></canvas>
<script type="module">
import { WebGpuDetSession } from '/warpocr-webgpu.js';

window.runM1Bench = async (detH, detW) => {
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

  const detBytes = new Uint8Array(await (await fetch('/models/tiny_det.onnx')).arrayBuffer());

  // Deterministic input tensor
  const input = new Float32Array(3 * detH * detW);
  for (let i = 0; i < input.length; i += 1) {
    input[i] = Math.sin(i * 0.013) * 1.5;
  }

  // 1) WarpOCR WebGPU
  const tW0 = performance.now();
  const warpSession = await WebGpuDetSession.create(device, detBytes);
  const warpInitMs = performance.now() - tW0;

  const tW1 = performance.now();
  const warpOut = await warpSession.runTensor(input, detH, detW);
  const warpFirstMs = performance.now() - tW1;

  const warpTimes = [];
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    await warpSession.runTensor(input, detH, detW);
    warpTimes.push(performance.now() - s);
  }
  warpTimes.sort((a, b) => a - b);

  // Zero-copy Canvas texture test
  const canvas = document.getElementById('c');
  canvas.width = detW;
  canvas.height = detH;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, detW, detH);
  ctx.fillStyle = '#111111';
  ctx.font = '32px sans-serif';
  ctx.fillText('WarpOCR Zero-Copy WebGPU Benchmark テスト', 80, 120);
  const firstTex = await warpSession.runTexture(canvas, detW, detH, 1600, 32);
  firstTex.texture.destroy();
  const texTimes = [];
  for (let r = 0; r < 3; r += 1) {
    const s = performance.now();
    const res = await warpSession.runTexture(canvas, detW, detH, 1600, 32);
    texTimes.push(performance.now() - s);
    res.texture.destroy();
  }
  texTimes.sort((a, b) => a - b);
  warpSession.dispose();

  // 2) ORT WebGPU
  const ortGpu = await import('/ort/ort.webgpu.min.mjs');
  ortGpu.env.wasm.wasmPaths = '/ort/';
  ortGpu.env.wasm.numThreads = 1;
  ortGpu.env.wasm.proxy = false;
  ortGpu.env.logLevel = 'error';
  const tG0 = performance.now();
  const ortGpuSession = await ortGpu.InferenceSession.create(detBytes, {
    executionProviders: ['webgpu', 'wasm'],
    graphOptimizationLevel: 'all',
  });
  const ortWebGpuInitMs = performance.now() - tG0;
  const ortTensor = new ortGpu.Tensor('float32', input, [1, 3, detH, detW]);
  const ortGpuFirst = await ortGpuSession.run({ [ortGpuSession.inputNames[0]]: ortTensor });
  const ortGpuData = ortGpuFirst[ortGpuSession.outputNames[0]].data;
  const ortGpuTimes = [];
  for (let r = 0; r < 5; r += 1) {
    const s = performance.now();
    await ortGpuSession.run({ [ortGpuSession.inputNames[0]]: ortTensor });
    ortGpuTimes.push(performance.now() - s);
  }
  ortGpuTimes.sort((a, b) => a - b);
  await ortGpuSession.release();

  // 3) ORT WASM FP32 golden reference
  const ortWasmSession = await ortGpu.InferenceSession.create(detBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const tC0 = performance.now();
  const ortWasmOut = await ortWasmSession.run({ [ortWasmSession.inputNames[0]]: ortTensor });
  const ortWasmWarmMs = performance.now() - tC0;
  const ortWasmData = ortWasmOut[ortWasmSession.outputNames[0]].data;
  await ortWasmSession.release();

  let maxAbsDiffVsOrtWasm = 0;
  let sumAbsDiffVsOrtWasm = 0;
  let maxAbsDiffVsOrtWebGpu = 0;
  for (let i = 0; i < warpOut.data.length; i += 1) {
    const dw = Math.abs(warpOut.data[i] - ortWasmData[i]);
    if (dw > maxAbsDiffVsOrtWasm) maxAbsDiffVsOrtWasm = dw;
    sumAbsDiffVsOrtWasm += dw;
    const dg = Math.abs(warpOut.data[i] - ortGpuData[i]);
    if (dg > maxAbsDiffVsOrtWebGpu) maxAbsDiffVsOrtWebGpu = dg;
  }

  device.destroy();

  return {
    shape: [detH, detW],
    warpInitMs: Number(warpInitMs.toFixed(1)),
    warpFirstMs: Number(warpFirstMs.toFixed(1)),
    warpWarmMs: Number(warpTimes[2].toFixed(1)),
    ortWebGpuInitMs: Number(ortWebGpuInitMs.toFixed(1)),
    ortWebGpuWarmMs: Number(ortGpuTimes[2].toFixed(1)),
    ortWasmWarmMs: Number(ortWasmWarmMs.toFixed(1)),
    maxAbsDiffVsOrtWasm: Number(maxAbsDiffVsOrtWasm.toExponential(3)),
    meanAbsDiffVsOrtWasm: Number((sumAbsDiffVsOrtWasm / warpOut.data.length).toExponential(3)),
    maxAbsDiffVsOrtWebGpu: Number(maxAbsDiffVsOrtWebGpu.toExponential(3)),
    warpTextureWarmMs: Number(texTimes[1].toFixed(1)),
  };
};
</script>
</body>
</html>`;

async function main(): Promise<void> {
  const detPath = await ensureModel(PP_OCRV6_MODELS.tiny_det);
  const ortDist = resolveOrtDistDir();

  // Bundle @warpocr/webgpu (including @warpocr/core) with esbuild to measure true bundle size!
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
    `WarpOCR (@warpocr/core + @warpocr/webgpu) bundle size: ${(jsBytes.byteLength / 1024).toFixed(1)} KB raw / ${(gzipBytes.byteLength / 1024).toFixed(1)} KB gzip`,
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
      if (url === '/models/tiny_det.onnx') {
        res.writeHead(200, { 'content-type': 'application/octet-stream' });
        res.end(readFileSync(detPath));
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

    const results: DetParityResult[] = [];
    for (const [h, w] of [
      [640, 640],
      [1216, 1600],
    ] as const) {
      console.log(`\nRunning M1 tiny_det parity & GPU bench at ${String(h)}x${String(w)}...`);
      const r = await page.evaluate(
        async ([hh, ww]) => {
          const win = window as unknown as {
            runM1Bench: (a: number, b: number) => Promise<DetParityResult>;
          };
          return win.runM1Bench(hh, ww);
        },
        [h, w] as const,
      );
      console.log(r);
      results.push(r);
    }

    const outPath = resolve(import.meta.dirname, '..', 'results', 'm1-det-t4.json');
    writeFileSync(
      outPath,
      JSON.stringify(
        {
          bundleRawBytes: jsBytes.byteLength,
          bundleGzipBytes: gzipBytes.byteLength,
          results,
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
