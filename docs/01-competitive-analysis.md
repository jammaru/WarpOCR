# WarpOCR Competitive Analysis & DX Manifesto

## 1. Market Reality: A Massive, Broken Ecosystem

Browser-side OCR has massive, proven demand, yet the ecosystem is split between an outdated lightweight incumbent and bloated, painful ONNX wrappers:

| Library                   | Monthly npm Downloads |                  Runtime Footprint (before model weights) | Core Architecture                                | Fatal Pain Points                                                                                                                                                                                                               |
| ------------------------- | --------------------: | --------------------------------------------------------: | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tesseract.js`            |        **27,242,714** |  ~4.5 MB `tesseract-core.wasm.js` + ~10–15 MB traineddata | Legacy LSTM (C++ → Emscripten WASM, CPU-only)    | Poor CJK / vertical / multi-column / low-res accuracy; CPU-only; 4.5 MB single JS file **rejected by Firefox AMO** (4 MB JS limit); manual worker/scheduler boilerplate.                                                        |
| `@paddleocr/paddleocr-js` |                94,426 | **~23 MB** (`onnxruntime-web` ~15 MB + `OpenCV.js` ~8 MB) | ORT Web + OpenCV.js + PP-OCRv5/v6                | Massive runtime bloat; manual `ortOptions.wasmPaths` asset copying; worker mode falls back to **CDN** (breaks Chrome MV3 / Firefox CSP); CPU↔GPU `cv.Mat` copy ping-pong.                                                       |
| `scribe.js-ocr`           |                51,396 |                              Tesseract WASM + PDF tooling | Tesseract-based                                  | Inherits Tesseract's CJK/layout accuracy ceiling and CPU speed limits.                                                                                                                                                          |
| `@gutenye/ocr-browser`    |                37,619 |                            **~15 MB** (`onnxruntime-web`) | Thin ORT wrapper                                 | Same ORT 15 MB bloat, `wasmPaths` pain, CPU preprocessing/cropping overhead.                                                                                                                                                    |
| `ffocr`                   |                 2,695 |                            **~15 MB** (`onnxruntime-web`) | Thin ORT wrapper                                 | Same ORT dependency, requires patched ONNX exports, CPU↔GPU ping-pong.                                                                                                                                                          |
| `@sakutto/ocr` (current)  |              internal |                            **~15 MB** (`onnxruntime-web`) | ORT WASM (`numThreads=1, proxy=false`) + pure JS | Blocks offscreen thread ~34 s/page (worked around via `setTimeout(0)`); `batch=1` sequential recognition; ~11.5M JS array allocations/page in `preprocessDetection`; ~600 MB/page GPU→CPU CTC logit readback on 18,710 classes. |

### The Core Market Insight

`tesseract.js` gets **27.2M downloads/month**, while `@paddleocr/paddleocr-js` gets only **94K/month** (~288× smaller) despite PP-OCRv6 crushing Tesseract on accuracy.

Why haven't developers switched?
Because **every modern browser OCR library forces developers to fight `onnxruntime-web` (~15 MB) and `OpenCV.js` (~8 MB)** — copying `.wasm` binaries into `/public`, breaking CSP in browser extensions, hitting COOP/COEP thread traps, and suffering slow CPU↔GPU round-trips.

---

## 2. Why Browser OCR Is Painful Today ("今本当に使いにくい" の正体)

1. **Asset & Bundler Hell (`wasmPaths`)**: Developers must manually copy multiple `.wasm` / `.mjs` files from `node_modules/onnxruntime-web/dist/` into public directories and configure bundler-specific paths for Vite, Webpack, Rollup, Next.js, and WXT.
2. **Extension & Strict-CSP Breakage**: CDN fallbacks fail under Chrome MV3 and Firefox AMO CSP; files over 4 MB (`tesseract-core.wasm.js`, large ORT JS glue) are rejected by Firefox AMO.
3. **COOP/COEP Multi-threading Trap**: Multi-threaded WASM requires `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, which breaks third-party iframes/embeds and is unavailable on Firefox extension pages — silently dropping users to 1-thread CPU.
4. **Main-Thread Freezes & Manual Worker Pools**: Running OCR blocks the UI unless developers wire up custom workers, transferable buffers, and cancellation plumbing.
5. **Silent WebGPU Driver Corruption**: AMD GCN/wave64, Intel iGPUs, and older drivers can miscompile WGSL `shader-f16` or `subgroups` shaders and silently emit garbage without throwing.
6. **Wasteful Data Movement**:
   - `Canvas/ImageBitmap` → `getImageData` (GPU→CPU) → JS pixel loops (millions of allocations) → Tensor upload (CPU→GPU) → Prob map readback (GPU→CPU) → 100× JS crops → 100× uploads (CPU→GPU) → 100× 6 MB CTC logit readbacks (GPU→CPU) → JS argmax.
7. **Model Delivery & Storage Pain**: Every consumer re-implements model downloading, OPFS caching (often via `createWritable()`, which doubles disk space via swap copies), resume, and SHA-256 verification.

---

## 3. WarpOCR's Non-Negotiable Principles (常識を壊す設計原則)

1. **Zero-ORT, Zero-OpenCV, Zero-Dependency Core (`<300 KB` total)**:
   - No `onnxruntime-web`. No `OpenCV.js`. Reads standard **PP-OCRv5 / PP-OCRv6 `.onnx`** weights directly.
   - Total runtime (Core + WebGPU + WASM-SIMD fallback + DB post-process) **< 300 KB raw (< 120 KB gzip)** — **50×–75× smaller** than ORT / PaddleOCR.js.
2. **One-Line Zero-Config DX Anywhere**:
   - `npm install warpocr` → `const result = await recognize(image)` works with zero `wasmPaths` setup in Vite, Webpack, Next.js, Chrome MV3, Firefox AMO, Safari, Electron, Tauri, and Node/Deno.
   - Zero hidden CDN fetches for executable code; strict-CSP and air-gapped offline ready.
3. **True End-to-End GPU Zero-Copy Pipeline**:
   - `ImageBitmap` / `Canvas` / `Video` → `GPUTexture` → WGSL Preprocess → WGSL Detection → WASM-SIMD DB Boxes → **WGSL Perspective Warp + Width-Bucketed Batch Pack directly from original `GPUTexture`** → WGSL Batched Recognition (`batch=8..32`) → **WGSL Fused CTC ArgMax** (9,355× less readback).
4. **Hardware Truth Probe (Never Silently Mistranslate)**:
   - `<10 ms` known-answer WGSL micro-probe on startup validates FP16, FP32, subgroups, and buffer limits on the actual GPU. Automatically selects the fastest _verified_ path or falls back cleanly to WASM-SIMD.
5. **Zero Main-Thread Blocking, No COOP/COEP Required**:
   - Runs smoothly in a Dedicated Worker (or Offscreen Document) with instant `AbortSignal` cancellation (`<20 ms`) and progressive streaming results.
6. **Production-Grade Storage Out of the Box**:
   - Built-in OPFS `SyncAccessHandle` cache (1× disk writes, no swap copy) with SHA-256 verification and resumable downloads, plus pluggable custom `ModelStore` for apps like Sakutto.
