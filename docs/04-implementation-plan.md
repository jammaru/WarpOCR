# WarpOCR Implementation Plan (SWE-2.1 Hand-off Spec)

This document defines the exact, milestone-gated execution plan for implementing **WarpOCR** with continuous GPU verification on the NVIDIA Tesla T4 environment.

---

## Milestone 0: Repository Scaffold & Baseline Benchmark Harness

**Goal:** Establish a reproducible monorepo and record exact T4 GPU/CPU baseline numbers for `onnxruntime-web`, `@paddleocr/paddleocr-js`, and `tesseract.js` before writing a single kernel.

- Initialize pnpm workspace (`packages/core`, `packages/webgpu`, `packages/wasm`, `packages/warpocr`, `bench/`).
- Tooling: TypeScript strict mode, ESLint, Prettier, Vitest, Playwright (with Linux/NVIDIA T4 WebGPU Chromium flags: `--enable-unsafe-webgpu`, `--use-angle=vulkan`, `--enable-features=Vulkan`), Rust toolchain (`wasm32-unknown-unknown` + `wasm-opt`).
- Build `bench/generate-golden.ts`:
  - Downloads pinned `PP-OCRv6_tiny_det_onnx` and `PP-OCRv6_small_rec_onnx` (cached locally in `.cache/`, gitignored).
  - Runs `onnxruntime-web` (FP32) on CC0 OCR fixtures and `scan.pdf` to save golden reference tensors (`det` prob-map, `rec` CTC indices, CER, wall-clock baseline).
- **Exit Gate:** `pnpm bench:baseline` produces verified JSON/Markdown baseline numbers on the T4 GPU for ORT WebGPU, ORT WASM, PaddleOCR.js, and Tesseract.js.

---

## Milestone 1: Zero-ORT `tiny_det` WebGPU Engine (14 Ops + Zero-Copy Preprocess)

**Goal:** Prove numerical parity (`max_abs_diff < 1e-3`) and real WebGPU speedup on `PP-OCRv6_tiny_det_onnx` with zero `onnxruntime-web` dependency.

1. **`packages/core/src/onnx/`**:
   - Minimal zero-dependency protobuf reader for ONNX `ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `AttributeProto` (handles inline raw_data, float_data, int64_data).
2. **`packages/core/src/graph/`**:
   - Topological sorter, shape inference pass, `Identity` eliminator, `Conv+BN` folder, pattern fuser (`GELU`, `HardSwish`, `Conv+Bias+Act+Residual`), static buffer lifetime planner (arena slot allocator).
3. **`packages/webgpu/src/`**:
   - `preprocess-det.wgsl`: `GPUTexture` → aspect-preserving bilinear resize + pad-to-32 + ImageNet normalize → NCHW/NHWC storage buffer.
   - Core WGSL kernels for all 14 `tiny_det` ops:
     - `conv2d.wgsl` (specialized variants: 1×1 pointwise tiled, 3×3/5×5 im2col/direct, depthwise 3×3/5×5, fused bias + Relu/HardSwish/GELU/Sigmoid + residual add)
     - `conv-transpose2d.wgsl`
     - `pool2d.wgsl` (`MaxPool`, `GlobalAveragePool`, `AveragePool`)
     - `resize.wgsl` (nearest / bilinear)
     - `reduce.wgsl` (`ReduceMean`)
     - `elementwise.wgsl` (`Add`, `Mul`, `Div`, `Erf`, `Relu`, `Sigmoid`, `HardSigmoid`)
     - `concat.wgsl`
   - Pipeline & BindGroup cache + arena `GPUBuffer` pool.
4. **Verification & T4 GPU Benchmark:**
   - Compare `tiny_det` output tensor against Milestone 0 golden ORT FP32 output on all 8 CC0 fixtures: assert `max_abs_diff < 1e-3`.
   - Measure `WarpOCR tiny_det` vs `ORT WebGPU` vs `ORT WASM` on T4 GPU.

- **Exit Gate:** Numerical parity passes on all fixtures; `tiny_det` runs end-to-end from `ImageBitmap` with zero `getImageData` and beats ORT WebGPU & WASM on T4.

---

## Milestone 2: Full PP-OCRv6 Pipeline (`small_rec` + GPU Warp + Batching + GPU CTC ArgMax)

**Goal:** Achieve the headline 10×–30× end-to-end speedup on scanned pages with full CER parity.

1. **Additional WGSL Kernels for `small_rec.onnx`**:
   - `matmul.wgsl` (tiled 2D/3D batched `MatMul` with shared workgroup memory; optional `shader-f16` path)
   - `layernorm.wgsl` (single-dispatch fused 9-op LayerNorm)
   - `softmax.wgsl` (online-safe row softmax for SVTR attention)
   - `tensor-ops.wgsl` (`Transpose`, `Slice`, `Concat` — zero-copy view for `Reshape`/`Squeeze`/`Unsqueeze`)
2. **GPU Perspective Warp & Width-Bucketed Batcher**:
   - `warp-pack.wgsl`: takes resident original `GPUTexture` + array of Quad homographies (auto-rotating vertical quads 90° CCW) → outputs `[B, 3, 48, W_bucket]` normalized batch tensor in **1 dispatch per bucket**.
   - Width bucketer in `@warpocr/core` (`W ∈ {128, 256, 384, 512, 768, 1024, 1536, ...}`, `maxBatch` tuned to device limits).
3. **Fused GPU CTC ArgMax (`ctc-argmax.wgsl`)**:
   - Computes final linear projection `[B, T, C] × [C, 18710] + bias` + online softmax + workgroup argmax on GPU.
   - Reads back ONLY `[B, T]` pairs of `(u32 classId, f32 confidence)` (~640 bytes/box).
4. **Verification & T4 GPU Benchmark:**
   - Full end-to-end benchmark on CC0 8-case + `scan.pdf` + `image-only-paper.pdf` comparing `WarpOCR` vs `ORT WebGPU` vs `ORT WASM` vs `PaddleOCR.js` vs `Tesseract.js`.

- **Exit Gate:** Micro-CER within `<= +0.1%` of ORT baseline; A4 scanned page **< 1,000 ms** on T4 GPU; GPU→CPU readback **< 1 MB/page**.

---

## Milestone 3: Rust/WASM-SIMD Core, GPU Truth Probe, Worker & OPFS Vault

**Goal:** Make WarpOCR indestructible across every browser, GPU vendor, and strict-CSP environment.

1. **`packages/wasm` (Rust → `wasm32-unknown-unknown` + `simd128` + `wasm-opt -Oz`)**:
   - DB post-processor (<50 KB): binarize, connected components, convex hull, min-area quad, unclip.
   - CPU fallback kernels (SIMD128 `Conv2d`, `MatMul`, `LayerNorm`, `Pool`, `Resize`, `CTC ArgMax`) — single-threaded fast SIMD inside a Dedicated Worker (zero COOP/COEP needed).
2. **WebGPU Hardware Truth Probe (`<10 ms`)**:
   - Startup known-answer micro-tests for FP32, FP16 (`shader-f16`), subgroups, and buffer limits; automatic safe downgrade (FP16 → FP32 → WASM-SIMD).
3. **Zero-Config Worker Host + OPFS `SyncAccessHandle` Model Store**:
   - Dedicated Worker transport with `ImageBitmap` transfer, `AbortSignal` preemption (`<20 ms`), progressive `onRegions` callbacks, and strict-CSP / no-CDN compatibility.
   - OPFS `SyncAccessHandle` streaming download + resumable SHA-256 verification (1× disk writes, zero swap-file copy).

- **Exit Gate:** All 5 environment E2E targets pass (Chrome WebGPU, Chrome CPU-only, Firefox no-COOP, Chrome MV3 strict-CSP, Vite zero-config); total bundle **< 300 KB raw (< 120 KB gzip)**; 100-page leak test passes.

---

## Milestone 4: Sakutto Integration & Public OSS Launch

**Goal:** Prove real-world production impact inside Sakutto and publish WarpOCR.

1. **`packages/sakutto-adapter`**: Implements `@sakutto/ocr`'s `OcrRunner` / `OcrPipeline` interface; verify Sakutto's `pnpm bench:ocr` and `pnpm bench:pdf:quality:scan` with `onnxruntime-web` completely removed.
2. **Public OSS Polish**:
   - English + Japanese README with live T4 benchmark tables.
   - Interactive browser comparison demo (`WarpOCR <300 KB` vs `Tesseract.js` vs `ORT 15 MB` side-by-side).
   - Changesets / npm publish workflow (`warpocr`, `@warpocr/core`, `@warpocr/webgpu`, `@warpocr/wasm`).
