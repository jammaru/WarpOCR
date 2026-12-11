# WarpOCR

**Zero-dependency browser OCR for PP-OCRv6 ONNX models, with a WebGPU backend and a Rust WASM-SIMD fallback.**

WarpOCR runs detection and recognition directly in the browser. It parses standard PP-OCRv6 ONNX models itself, executes the graphs with hand-written WGSL compute shaders on WebGPU, and falls back to a compact Rust WASM-SIMD engine when WebGPU is unavailable. There is no `onnxruntime-web`, no OpenCV, no remote code loading, and no requirement for `SharedArrayBuffer`, COOP, or COEP headers.

Used by [Sakutto](https://github.com/jammaru/sakutto), a local-first browser translation extension.

## Features

- **WebGPU first**: hand-written WGSL kernels, zero-copy `GPUTexture` preprocessing, batched recognition, and fused CTC argmax.
- **WASM-SIMD fallback**: a `#![no_std]` Rust `wasm32-unknown-unknown` engine with fixed SIMD128 and relaxed-SIMD variants.
- **No COOP/COEP**: works without `crossOriginIsolated`, so it is suitable for standard web apps and Firefox extensions.
- **Zero runtime ML dependencies**: no `onnxruntime-web` and no OpenCV.js.
- **Strict-CSP friendly**: all code is bundled or local; nothing executable is fetched from a CDN.
- **Worker-ready**: `createWorkerOcr` keeps recognition off the main thread, with zero-copy `ImageBitmap` transfer.
- **OPFS model cache**: `OpfsModelStore` provides a small persistent model store for browser apps.
- **Typed public API**: geometry, per-region confidence, symbol scores, and stage timings are exposed as TypeScript types.
- **Document reading order**: DB post-processing, CTC decoding, and XY-cut ordering handle horizontal, vertical, and multi-column text.

## Supported environments

| Environment                                                      | WebGPU backend                         | WASM backend |
| ---------------------------------------------------------------- | -------------------------------------- | ------------ |
| Modern Chromium browsers (Chrome, Edge, and Chromium-based apps) | Yes, when `navigator.gpu` is available | Yes          |
| Safari with WebGPU support                                       | Yes, when WebGPU is enabled            | Yes          |
| Firefox releases with WebGPU enabled                             | Yes, when WebGPU is enabled            | Yes          |
| Firefox without WebGPU                                           | Automatic fallback                     | Yes          |
| Chrome MV3 and Firefox AMO extensions                            | Yes                                    | Yes          |
| Any browser with WebAssembly SIMD support                        | —                                      | Yes          |

The WASM backend uses single-threaded WebAssembly and does not require cross-origin isolation. WebGPU availability and performance depend on the adapter, driver, and browser.

## Install

```sh
npm install warpocr
```

or:

```sh
pnpm add warpocr
```

## Quick start

WarpOCR does not download or bundle model weights. Load the PP-OCRv6 models and dictionary from a location you control, then pass them to `createOcr`:

```ts
import { createOcr } from 'warpocr';

const [detModel, recModel, dictionary] = await Promise.all([
  fetch('/models/tiny_det.onnx').then((res) => res.arrayBuffer()),
  fetch('/models/small_rec.onnx').then((res) => res.arrayBuffer()),
  fetch('/models/pp-ocrv6-chars.txt').then((res) => res.text()),
]);

const ocr = await createOcr({
  detModel,
  recModel,
  dictionary,
  backend: 'auto', // WebGPU when the hardware probe passes, otherwise WASM-SIMD
});

const imageBitmap = await createImageBitmap(await (await fetch('/sample.png')).blob());
const result = await ocr.recognize(imageBitmap, imageBitmap.width, imageBitmap.height);

console.log(result.text);
console.log(result.regions);
console.log(result.timings);

imageBitmap.close();
ocr.dispose();
```

`createOcr` defaults to `backend: 'auto'`: it runs a short WebGPU hardware truth probe, uses WebGPU if the probe succeeds, and otherwise falls back to WASM-SIMD. Use `backend: 'webgpu'` to require WebGPU or `backend: 'wasm'` to force the CPU path.

### Progress and cancellation

`recognize` accepts an `AbortSignal` and an optional progress callback for partially decoded regions:

```ts
const controller = new AbortController();

const result = await ocr.recognize(bitmap, bitmap.width, bitmap.height, {
  signal: controller.signal,
  onRegions: (regions) => {
    console.log(`${regions.length} regions decoded so far`);
  },
});
```

### ImageData input

If the image is already decoded, use `recognizeImageData`:

```ts
const result = await ocr.recognizeImageData(imageData);
```

### Worker usage

Create a worker entry that attaches the WarpOCR host:

```ts
// ocr.worker.ts
import { attachWarpOcrWorkerHost } from 'warpocr/worker';

attachWarpOcrWorkerHost(self);
```

Then drive it from the main thread:

```ts
import { createWorkerOcr } from 'warpocr';

const worker = new Worker(new URL('./ocr.worker.ts', import.meta.url), { type: 'module' });

const ocr = await createWorkerOcr(worker, {
  detModel,
  recModel,
  dictionary,
  backend: 'auto',
});

const result = await ocr.recognize(bitmap);
await ocr.dispose();
```

Model buffers are transferred to the worker during initialization. Create fresh buffers if the main thread needs to reuse them.

### Persistent models with OPFS

`OpfsModelStore` is a small best-effort cache built on the Origin Private File System:

```ts
import { OpfsModelStore } from 'warpocr';

const store = new OpfsModelStore();
let bytes = await store.get('small_rec.onnx');
if (!bytes) {
  bytes = new Uint8Array(await (await fetch('/models/small_rec.onnx')).arrayBuffer());
  await store.set('small_rec.onnx', bytes);
}
```

## API overview

### `createOcr(options)`

| Option       | Type                             | Default                | Description                                                 |
| ------------ | -------------------------------- | ---------------------- | ----------------------------------------------------------- |
| `detModel`   | `ArrayBuffer \| Uint8Array`      | required               | PP-OCRv6 detection ONNX model bytes.                        |
| `recModel`   | `ArrayBuffer \| Uint8Array`      | required               | PP-OCRv6 recognition ONNX model bytes.                      |
| `dictionary` | `string \| readonly string[]`    | required               | Character dictionary, one character per line or pre-parsed. |
| `backend`    | `'auto' \| 'webgpu' \| 'wasm'`   | `'auto'`               | Backend preference.                                         |
| `detMaxSide` | `number`                         | `1600`                 | Maximum side length for detection input.                    |
| `maxBatch`   | `number`                         | `16` WebGPU / `8` WASM | Maximum recognition batch size per width bucket.            |
| `detection`  | `DbPostProcessOptions`           | library defaults       | DB post-processing thresholds.                              |
| `device`     | `GPUDevice`                      | internal device        | Reuse an existing WebGPU device.                            |
| `wasmSimd`   | `'auto' \| 'relaxed' \| 'fixed'` | `'auto'`               | CPU SIMD variant preference.                                |

### `WarpOcrEngine`

| Member                                       | Description                                                            |
| -------------------------------------------- | ---------------------------------------------------------------------- |
| `backend`                                    | Active backend: `'webgpu'` or `'wasm'`.                                |
| `probe`                                      | WebGPU hardware probe result, or `null` when WebGPU was not attempted. |
| `recognize(source, width, height, options?)` | Recognize a texture-compatible image source.                           |
| `recognizeImageData(image, options?)`        | Recognize an `ImageData`-like object directly.                         |
| `dispose()`                                  | Release GPU resources and engine state.                                |

`recognize` options are `signal` (`AbortSignal`) and `onRegions` (`(regions) => void`).

### `WarpOcrResult`

| Field     | Description                                                                                  |
| --------- | -------------------------------------------------------------------------------------------- |
| `text`    | Recognized text in reading order, joined by newlines.                                        |
| `regions` | Detected regions with `quad`, `text`, `confidence`, `vertical`, and optional `symbolScores`. |
| `timings` | `detMs`, `dbMs`, `recMs`, `totalMs`, `totalReadbackBytes`, `boxCount`, and `bucketCount`.    |

The package also re-exports the low-level core, WebGPU, and WASM primitives from `@warpocr/core`, `@warpocr/webgpu`, and `@warpocr/wasm` for advanced integrations.

## Packages

| Package                    | Purpose                                                                                                    |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `warpocr`                  | Public SDK: `createOcr`, `createWorkerOcr`, `OpfsModelStore`, and the main TypeScript types.               |
| `@warpocr/core`            | ONNX parser, graph compiler/fuser, DB post-processor, CTC decoder, dictionary handling, and reading order. |
| `@warpocr/webgpu`          | WGSL kernels, zero-copy preprocessing and perspective warp, fused CTC argmax, and hardware truth probe.    |
| `@warpocr/wasm`            | Rust WASM-SIMD CPU fallback, with fixed SIMD128 and relaxed-SIMD builds.                                   |
| `@warpocr/sakutto-adapter` | Drop-in Sakutto `OcrRunner` adapter.                                                                       |

## Model files

The public package does **not** include model weights. WarpOCR is tested with these PaddlePaddle PP-OCRv6 ONNX models:

| File                 | Source                                                                                                                                                                                                 | Size             | License    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------- | ---------- |
| `tiny_det.onnx`      | [`PaddlePaddle/PP-OCRv6_tiny_det_onnx`](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/tree/2ba1506c0380b8f0b03dd142459aac66d4421f6c)                                                      | 1,780,590 bytes  | Apache-2.0 |
| `small_rec.onnx`     | [`PaddlePaddle/PP-OCRv6_small_rec_onnx`](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/tree/b8f84f0b80c529de40b4fbb3544b84fa7233a513)                                                    | 21,159,378 bytes | Apache-2.0 |
| `pp-ocrv6-chars.txt` | Character dictionary published with the recognition model's [`inference.yml`](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/blob/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.yml) | —                | Apache-2.0 |

SHA-256 checksums used by the benchmark harness:

- `tiny_det.onnx`: `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8`
- `small_rec.onnx`: `5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634`

Host the models from your own origin or load them from local storage. The recognition model has 18,710 output classes; the dictionary must match the model that produced it.

## Benchmarks

The numbers below come from the committed reports in [`bench/results/`](bench/results/). They were measured on an NVIDIA Tesla T4 (Turing, Vulkan WebGPU) with Chromium WebGPU and `onnxruntime-web` 1.21.0 as the reference. Benchmarks are hardware- and driver-specific; treat them as configuration evidence rather than universal performance guarantees.

| Measurement                                               | WarpOCR                                                         | Reference in the same report                                |
| --------------------------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------- |
| Full SDK bundle (minified / gzip, model weights excluded) | **235.0 KB / 88.7 KB**                                          | `onnxruntime-web` runtime is roughly 15 MB                  |
| 8-case CC0 JA/EN benchmark                                | **0.10% micro-CER** (1 edit / 955 chars; 7 of 8 cases at 0.00%) | —                                                           |
| 8-case mean warm latency                                  | **75.3 ms/page** (all 8 pages in 602.3 ms)                      | ORT WASM: 1,412.7 ms/page                                   |
| A4 detector, 1216×1600                                    | **84.7 ms**                                                     | ORT WebGPU: 189.1 ms; max abs diff vs ORT WebGPU: `4.88e-8` |
| Recognition batch=10, W=320, including warp and CTC       | **37.8 ms**                                                     | ORT WebGPU batch: 55.7 ms; 100% CTC token agreement         |
| GPU-to-CPU readback, 10 boxes                             | **3.1 KB**                                                      | ORT: 28.55 MB                                               |
| Rust WASM-SIMD fallback, en-scan                          | **0.00% CER in 2,286.1 ms**                                     | ORT WASM: approximately 2,626 ms                            |

Measurement notes:

- The 8-case benchmark uses CC0 JA/EN fixtures covering horizontal text, vertical CJK, slides, low-resolution skew, two-column layouts, mixed Japanese/English, and small text. Each fixture is warmed up, then measured over three runs with the median reported.
- CER normalizes whitespace before computing Levenshtein distance over the full reference text; micro-CER is the aggregate edit count divided by the aggregate reference character count.
- Bundle sizes are minified ESM and gzip sizes for the full SDK (WebGPU, both WASM-SIMD variants, worker, and OPFS store), excluding ONNX model weights.
- Latency covers the end-to-end OCR pipeline on the stated hardware and input. Real-world results will vary with model size, image content, browser version, and GPU.

Detailed reports:

- [`baseline-t4.md`](bench/results/baseline-t4.md) — `onnxruntime-web` WebGPU and WASM baseline.
- [`m1-det-t4.md`](bench/results/m1-det-t4.md) — detection parity and latency.
- [`m2-rec-t4.md`](bench/results/m2-rec-t4.md) — batched recognition, warp, and fused CTC argmax.
- [`m3-e2e-t4.md`](bench/results/m3-e2e-t4.md) — end-to-end multi-line document benchmark.
- [`cc0-8case-t4.md`](bench/results/cc0-8case-t4.md) — multilingual CC0 fixture benchmark and CPU fallback check.

## Limitations

- WarpOCR supports the PP-OCRv6 detection and recognition graph patterns. Arbitrary ONNX OCR models are not guaranteed to compile or run.
- Model weights and the character dictionary are not bundled. You must provide both, and the dictionary must match the recognition model.
- The high-level engine targets browser and extension environments with Canvas, Worker, and image APIs. The ONNX parser and graph compiler are usable independently, but the package is not a Node.js OCR runtime.
- The WASM fallback is single-threaded by design so it can run without COOP/COEP; it is slower than the WebGPU path.
- WebGPU results depend on adapter support and driver quality. WarpOCR probes the hardware and falls back automatically when the probe fails.
- Detection is tuned for document-style images. Very small text, scene text, unusual scripts, and low-quality scans can reduce accuracy.
- The public API is pre-1.0 and may change in minor releases until a stable 1.0 is declared.

## Development

Requirements:

- Node.js 22 or newer.
- pnpm 12.15 (declared in `packageManager`).
- Rust 1.83 with the `wasm32-unknown-unknown` target, only when rebuilding the WASM kernels.

Install and run the verification gate:

```sh
pnpm install
pnpm lint
pnpm format:check
pnpm typecheck
pnpm test
```

Build the public package:

```sh
pnpm build
```

Rebuild the Rust WASM kernels:

```sh
pnpm --filter @warpocr/wasm run build:wasm
```

### Benchmarks

The benchmark harness is under `bench/`. It downloads pinned PP-OCRv6 models into `.cache/models/`, verifies their SHA-256 checksums, and drives a local Chromium instance with Playwright.

The 8-case CC0 comparison benchmark requires a fixtures directory containing `manifest.json` and the referenced PNG files. Set `WARPOCR_FIXTURES_DIR` before running it:

```sh
export WARPOCR_FIXTURES_DIR="/path/to/cc0-fixtures"
pnpm bench:compare
```

The character dictionary is resolved from `WARPOCR_DICT_PATH` first, then from `.cache/models/pp-ocrv6-chars.txt`:

```sh
export WARPOCR_DICT_PATH="/path/to/pp-ocrv6-chars.txt"
```

If neither location contains the dictionary, the benchmark exits with an error explaining how to provide it. See [`bench/README.md`](bench/README.md) for the full harness notes.

## License

WarpOCR is released under the [MIT License](LICENSE).

Third-party components and model weights are covered in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md):

- PP-OCRv6 ONNX weights are published by PaddlePaddle under Apache-2.0. They are not redistributed in the npm package.
- The Rust WASM kernels are compiled from the repository's own Rust source and use no external crates. The Rust standard library is distributed under the Rust project's MIT/Apache-2.0 terms.
