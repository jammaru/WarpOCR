# WarpOCR

**Zero-ORT, Zero-OpenCV, Zero-Copy WebGPU + dual-SIMD Rust WASM OCR Engine for Browsers, Extensions, and Local-First Apps.**

WarpOCR executes standard **PP-OCRv6** ONNX models directly via hand-written WGSL compute shaders (16×16 shared-memory tiled GEMM for both det & rec) and a `#![no_std]` Rust WASM-SIMD fallback with runtime-selected relaxed-SIMD and fixed-SIMD128 binaries — with **zero `onnxruntime-web`**, **zero `OpenCV.js`**, **zero CDN code loads**, and **zero COOP/COEP (`SharedArrayBuffer`) requirement**.

## Verified Benchmarks (NVIDIA Tesla T4, Chromium WebGPU, PP-OCRv6)

| Metric                                 | WarpOCR (`warpocr`)                         | `onnxruntime-web` WebGPU       | `onnxruntime-web` WASM (1t)     | `@paddleocr/paddleocr-js`       |
| -------------------------------------- | ------------------------------------------- | ------------------------------ | ------------------------------- | ------------------------------- |
| **Runtime Bundle (minified / gzip)**   | **`235.0 KB` / `88.7 KB`**                  | ~15,000 KB                     | ~15,000 KB                      | ~23,000 KB (ORT + OpenCV)       |
| **External ML/CV Dependencies**        | **0**                                       | `onnxruntime-web`              | `onnxruntime-web`               | `onnxruntime-web` + `opencv.js` |
| **8-Case CC0 JA/EN Micro-CER**         | **`0.10%`** (7/8 cases 0.00%)               | ref (0.7% Sakutto baseline)    | 0.7%                            | —                               |
| **8-Case Mean Latency / Page**         | **`75.3 ms`** (8 pages in `0.60s`)          | —                              | `1,412.7 ms` (**18.8× slower**) | —                               |
| **A4 Detector (1216×1600)**            | **`84.7 ms`** (`4.88e-8` parity)            | `189.1 ms` (**2.23× slower**)  | `1,406.6 ms` (**16.6× slower**) | —                               |
| **Rec Batch=10 (W=320) + Warp + CTC**  | **`37.8 ms`** (`100.0%` CTC parity)         | `55.7 ms` batch / `169.4 ms` s | `1,491.8 ms` (**39.5× slower**) | —                               |
| **Rec GPU→CPU Readback (10 boxes)**    | **`3.1 KB`** (**9,355× less**)              | `28.55 MB`                     | `28.55 MB`                      | `28.55 MB`                      |
| **CPU Fallback (No WebGPU / No COOP)** | **dual Rust WASM-SIMD** (`0%` CER, `2.29s`) | requires ORT WASM              | requires ORT WASM               | requires ORT + OpenCV           |
| **Strict Chrome MV3 / Firefox CSP**    | **Yes** (no CDN, no `wasmPaths`)            | Manual `wasmPaths`             | Manual `wasmPaths`              | Fails strict CSP                |

See detailed per-milestone NVIDIA Tesla T4 reports in `bench/results/`:

- `bench/results/baseline-t4.md` — ORT WebGPU & WASM baseline
- `bench/results/m1-det-t4.md` — Zero-ORT `tiny_det` (`35.6 KB`, `4.88e-8` parity, `1.94×` vs ORT WebGPU)
- `bench/results/m2-rec-t4.md` — Zero-ORT `small_rec` + GPU Warp + Fused CTC ArgMax (`37.8 ms`, `100%` parity, `9,355×` less readback)
- `bench/results/cc0-8case-t4.md` — Full 8-case CC0 JA/EN/Vertical/2-Column benchmark (`0.10%` micro-CER, `75.3 ms/page`)

## Quick Start

```ts
import { createOcr } from 'warpocr';

const ocr = await createOcr({
  detModel, // ArrayBuffer | Uint8Array (PP-OCRv6 tiny_det.onnx)
  recModel, // ArrayBuffer | Uint8Array (PP-OCRv6 small_rec.onnx)
  dictionary, // pp-ocrv6-chars.txt
  backend: 'auto', // WebGPU (with <30ms hardware truth probe) -> automatic relaxed/fixed Rust WASM-SIMD fallback
});

const result = await ocr.recognize(imageBitmap, imageBitmap.width, imageBitmap.height);
console.log(result.text, result.regions, result.timings);
ocr.dispose();
```

## Packages

| Package                    | Purpose                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `warpocr`                  | Zero-config public SDK (`createOcr`, `createWorkerOcr`, `OpfsModelStore`)                                           |
| `@warpocr/core`            | Zero-dependency ONNX parser, graph fusion compiler, DB post-processor, CTC decoder, XY-cut reading order            |
| `@warpocr/webgpu`          | Direct WGSL compute shaders, zero-copy `GPUTexture` preprocess/warp, Fused CTC ArgMax, hardware truth probe         |
| `@warpocr/wasm`            | `#![no_std]` Rust `wasm32-unknown-unknown` CPU fallback with fixed SIMD128 and relaxed-SIMD variants (no COOP/COEP) |
| `@warpocr/sakutto-adapter` | Drop-in `OcrRunner` adapter for [Sakutto](https://github.com/jammaru/sakutto)                                       |

## Development

```sh
pnpm install
pnpm lint && pnpm format:check && pnpm typecheck && pnpm test
pnpm --filter @warpocr/bench run compare
```

## License

MIT
