# WarpOCR Quality Definition & Benchmark Specification

## 1. What "High Quality" Means (6 Mandatory Release Gates)

WarpOCR is only considered production-ready when **all 6 gates** pass continuously in CI / GPU benchmarks:

### Gate 1: Numerical Parity vs ONNX Runtime Web (FP32 Reference)

- **`tiny_det` probability map**: `max_abs_diff < 1e-3` (WebGPU FP32 & WASM-SIMD) and `< 5e-3` (WebGPU FP16) against `onnxruntime-web` on identical preprocessed tensors.
- **`small_rec` CTC logits / argmax**: `>= 99.8%` greedy token-ID agreement against `onnxruntime-web` on identical cropped tensors.
- **No silent degradation**: Any GPU failing the `<10 ms` hardware truth probe must automatically downgrade to FP32 or WASM-SIMD and still pass parity.

### Gate 2: End-to-End Recognition Accuracy (CER / WER / Recall)

Evaluated on a fixed, versioned corpus:

1. **Sakutto CC0 8-case suite** (`en-scan`, `ja-horizontal`, `ja-vertical`, `slides`, `low-res-skew`, `two-column`, `mixed-ja-en`, `small-text`).
2. **Dense Scanned PDF suite** (`bench/pdf/scan.pdf`, `bench/pdf/image-only-paper.pdf` with ground-truth text).
3. **Hard-Case Stress Suite** (rotated 15°/90° text, dense Japanese vertical books, receipts/invoices, dark-mode UI screenshots, low-DPI blurred scans).

**Acceptance thresholds (PP-OCRv6 standard tier `tiny_det + small_rec`):**

- Micro-CER: **<= ORT baseline + 0.1% absolute** (baseline on CC0 8-case is `0.7%`).
- Detection Recall proxy (IoU ≥ 0.30): **100%** on CC0 8-case, **>= 99% of ORT** on dense scanned PDFs.
- Reading order accuracy: 100% pass on horizontal, vertical CJK, and 2-column academic layouts.

### Gate 3: Performance & Responsiveness (Real NVIDIA T4 GPU + CPU)

All numbers measured on the **same machine, same browser, same input** (warm steady state + explicit cold-start measurement):

| Metric                                       |    Baseline (Current Sakutto ORT WASM 1t) |       Baseline (ORT WebGPU) |             WarpOCR Target (WebGPU) | WarpOCR Target (WASM-SIMD Worker) |
| -------------------------------------------- | ----------------------------------------: | --------------------------: | ----------------------------------: | --------------------------------: |
| Scanned A4 PDF page (1600px, ~60–100 boxes)  |                                ~34,000 ms |               measure in M0 | **< 1,000 ms** (stretch `< 500 ms`) |                    **< 4,000 ms** |
| CC0 8-case mean wall time / page (6–8 boxes) |                                 ~1,413 ms |               measure in M0 |                        **< 120 ms** |                      **< 600 ms** |
| Main-thread blocking time                    | ~34,000 ms (mitigated by `setTimeout(0)`) |               measure in M0 |           **0 ms** (< 16 ms budget) |                          **0 ms** |
| GPU→CPU readback per 100-box page            |                                   ~600 MB |                     ~600 MB |                          **< 1 MB** |                               N/A |
| JS temp allocations during preprocess        |                        ~11,500,000 / page |          ~11,500,000 / page |                               **0** |                             **0** |
| `AbortSignal` cancel latency                 |               waits for current ONNX call | waits for current ONNX call |                         **< 20 ms** |                       **< 50 ms** |

### Gate 4: Bundle & Runtime Size

- `@warpocr/core` + `@warpocr/webgpu`: **< 150 KB raw (< 50 KB gzip)**.
- Full `warpocr` package (including Rust WASM-SIMD DB post-process + CPU fallback): **< 300 KB raw (< 120 KB gzip)** — **>= 50× smaller** than `onnxruntime-web` (~15 MB) and **>= 75× smaller** than `@paddleocr/paddleocr-js` (~23 MB).
- Zero single JS file > 1 MB (guaranteed Firefox AMO 4 MB limit compliance with >4× safety margin).

### Gate 5: Zero-Config Environment Compatibility

Automated Playwright / runtime E2E matrix must pass with **zero manual `wasmPaths` or CDN calls**:

1. Chromium with real WebGPU (NVIDIA T4 Linux + headless GPU flags).
2. Chromium with WebGPU disabled (tests automatic WASM-SIMD Worker fallback).
3. Firefox without `crossOriginIsolated` (no `SharedArrayBuffer` / no COOP+COEP).
4. Chrome MV3 Extension page + Offscreen Document with strict CSP (`script-src 'self' 'wasm-unsafe-eval'; connect-src 'none'`).
5. Vite production build (`npm install warpocr` → `vite build` with zero plugin config).

### Gate 6: Memory Hygiene & Long-Run Stability

- 100 consecutive A4 page recognitions in one session:
  - Peak JS heap delta **< 64 MB** (no monotonic leak).
  - Active `GPUBuffer` / `GPUTexture` count returns to baseline after each page (pooled arena only).
  - `dispose()` releases 100% of GPU and Worker resources cleanly.

---

## 2. Head-to-Head Benchmark Harness Design

Every milestone runs an automated, reproducible benchmark (`pnpm bench:compare`) inside real Chromium (Playwright with NVIDIA T4 WebGPU enabled) comparing:

1. **`WarpOCR` (WebGPU FP32 & FP16)**
2. **`WarpOCR` (WASM-SIMD Worker)**
3. **`onnxruntime-web` (WebGPU & WASM)** — exact Sakutto baseline
4. **`@paddleocr/paddleocr-js`**
5. **`tesseract.js`**

### Recorded Telemetry Per Run

```json
{
  "engine": "warpocr-webgpu-fp16",
  "case": "scan-a4-1600px",
  "gpu": "NVIDIA Tesla T4",
  "coldInitMs": 0,
  "stages": {
    "uploadMs": 0,
    "preprocessDetMs": 0,
    "detectMs": 0,
    "dbDecodeMs": 0,
    "warpPackMs": 0,
    "recognizeMs": 0,
    "ctcArgmaxMs": 0,
    "readingOrderMs": 0
  },
  "totalWallMs": 0,
  "mainThreadBlockedMs": 0,
  "gpuReadbackBytes": 0,
  "peakJsHeapMb": 0,
  "bundleBytes": 0,
  "cer": 0.0,
  "detectionRecall": 1.0
}
```

This guarantees every optimization is backed by **real T4 GPU measurements**, not estimates.
