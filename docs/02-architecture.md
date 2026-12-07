# WarpOCR Technical Architecture

## 1. Empirical Operator Inventory (PP-OCRv6 Ground Truth)

Direct protobuf inspection of PaddlePaddle's official PP-OCRv6 ONNX graphs proves why a 15 MB generic ONNX runtime is massive overkill:

### `PP-OCRv6_tiny_det_onnx` (1.78 MB, 242 nodes, 169 FP32 initializers)
**Only 14 unique ONNX operators:**
- Compute: `Conv` (83), `ConvTranspose` (2), `GlobalAveragePool` (8), `MaxPool` (1), `Resize` (6), `ReduceMean` (5), `Concat` (2)
- Elementwise / Activations: `Mul` (39), `Add` (36), `Relu` (20), `HardSigmoid` (13), `Div` (13), `Erf` (13), `Sigmoid` (1)
- Notes: BatchNorm is already folded into `Conv`. `Div+Erf+Add+Mul` = **GELU** (13×); `Mul+HardSigmoid` = **HardSwish** (13×).

### `PP-OCRv6_small_rec_onnx` (21.16 MB, 481 nodes, 241 initializers)
**Only 25 unique ONNX operators — of which 135 nodes are `Identity` no-ops:**
- Zero-cost / Shape metadata: `Identity` (135), `Squeeze` (8), `Reshape` (8), `Shape` (4), `Unsqueeze` (1)
- Folded at load time: `BatchNormalization` (3) → folded directly into preceding `Conv`
- Compute: `Conv` (57), `MatMul` (13), `Softmax` (3), `MaxPool` (1), `AveragePool` (1), `Transpose` (9), `Slice` (8), `Concat` (3)
- Fused patterns: `LayerNorm` (5× from `ReduceMean+Sub+Pow+ReduceMean+Add+Sqrt+Div+Mul+Add`), `GELU` (13×), `HardSwish` (5×), `Relu` (10), `Sigmoid` (5), `Add` (103), `Mul` (43)

**Result:** Both models combined compile down to **~14 fused WGSL compute kernels**!

---

## 2. End-to-End Zero-Copy Pipeline

```text
Input: ImageBitmap | HTMLCanvasElement | OffscreenCanvas | HTMLImageElement | HTMLVideoElement | ImageDataLike
  │
  │ [GPU Zero-Copy Upload] device.queue.copyExternalImageToTexture()  (NO getImageData!)
  ▼
[GPUTexture: original RGBA image kept resident on GPU]
  │
  ├──► Stage 1: WGSL Detection Preprocess (1 dispatch)
  │      - Aspect-preserving bilinear resize (maxSide=1600, multiple=32)
  │      - ImageNet mean/std normalize → [1, 3, H_det, W_det] storage buffer
  │      - Zero JS allocations (replaces ~11.5M temp arrays/page)
  │
  ├──► Stage 2: WGSL Fused DBNet Inference (~110 dispatches after fusion, static BindGroups)
  │      - Conv2d (1x1, 3x3, 5x5, Depthwise, Strided) + fused Bias + Act + Residual Add
  │      - ConvTranspose2d, Resize (nearest/bilinear), Pool, Concat
  │      - Outputs compact [1, 1, H_det, W_det] probability map
  │
  ├──► Stage 3: Rust/WASM-SIMD DB Post-Processing (<50 KB wasm)
  │      - Reads back compact prob map (optional GPU threshold/downsample bitmask)
  │      - Binarize, connected-component labeling, convex hull, min-area quad, unclip
  │      - Produces N sorted quads + vertical orientation flags
  │
  ├──► Stage 4: WGSL Perspective Warp + Width-Bucketed Batch Pack (1 dispatch per bucket!)
  │      - Reads DIRECTLY from the resident original GPUTexture
  │      - Homography perspective warp per quad → height=48, vertical quads auto-rotated 90° CCW
  │      - Buckets boxes by target width (e.g., W ∈ {128, 256, 384, 512, 768, 1024, ...})
  │      - Packs B = 8..32 boxes into [B, 3, 48, W_bucket] with Rec normalization in ONE shader
  │
  ├──► Stage 5: WGSL Batched SVTR Recognition (B = 8..32 in parallel)
  │      - Fused Conv+Act, Fused LayerNorm, Fused GELU/HardSwish
  │      - Batched MatMul (SVTR Multi-Head Self-Attention + FFN + Final [B, T, 18710] CTC Head)
  │
  ├──► Stage 6: WGSL Fused CTC ArgMax + Max-Prob (1 dispatch per bucket)
  │      - Runs Softmax + ArgMax over 18,710 classes ON GPU (workgroup tree reduction)
  │      - Reads back ONLY [B, T] pairs of (u32 classId, f32 confidence)
  │      - 640 bytes/box instead of 6.0 MB/box (9,355× readback reduction!)
  │
  └──► Stage 7: CTC Collapse + Reading Order (TS / WASM)
         - Collapses blanks & repeats via dictionary → text + per-symbol confidence
         - Horizontal / vertical / multi-column reading order (CJK + Latin aware)
```

---

## 3. Package & Module Topology

```text
packages/
  core/              Pure TS: zero-dep ONNX protobuf parser, graph optimizer/fuser,
                     static buffer lifetime/arena planner, width-bucket batcher,
                     CTC text collapse, CJK/multi-column reading-order engine, types
  webgpu/            Direct GPUDevice backend: ~14 fused WGSL kernels, zero-copy texture
                     preprocess & perspective warp, GPU CTC argmax, <10ms hardware truth
                     probe, pipeline & BindGroup cache, GPU buffer arena pool
  wasm/              Rust (wasm32-unknown-unknown, SIMD128):
                     1) DB post-processor (<50 KB)
                     2) Full CPU fallback kernels (Conv2d, MatMul, LayerNorm, Pool, Resize)
                        — runs cleanly in a Worker with ZERO COOP/COEP requirement
  warpocr/           Battery-included public SDK:
                     - Zero-config createOcr() / recognize()
                     - Built-in Dedicated Worker host (inlineable / bundler-friendly, no CDN)
                     - OPFS SyncAccessHandle verified model store + custom store hook
                     - Official PP-OCRv5/v6 model registry + SHA-256 pins
  sakutto-adapter/   Drop-in OcrRunner / OcrPipeline adapter for jammaru/sakutto
```

---

## 4. Key Engineering Innovations

### 4.1 Zero-Dependency ONNX Mini-Parser & Load-Time Graph Compiler
- Parses ONNX `ModelProto` / `GraphProto` / `NodeProto` / `TensorProto` in ~250 lines of TypeScript (zero protobufjs bloat).
- **Load-time passes (<15 ms)**:
  1. Strip `Identity` nodes (eliminates 135 nodes in `small_rec` immediately).
  2. Constant-fold shape arithmetic (`Shape` → `Slice` → `Concat` → `Reshape` dims).
  3. Fold `BatchNormalization` into preceding `Conv` weights & bias.
  4. Pattern-fuse:
     - `Div(x, sqrt(2)) → Erf → Add(1) → Mul(0.5) → Mul(x)` ⇒ `FusedGELU`
     - `HardSigmoid(x) → Mul(x)` ⇒ `FusedHardSwish`
     - `ReduceMean → Sub → Pow(2) → ReduceMean → Add(eps) → Sqrt → Div → Mul(gamma) → Add(beta)` ⇒ `FusedLayerNorm`
     - `Conv → (Add bias) → (Relu | HardSwish | GELU | Sigmoid) → (Residual Add)` ⇒ `FusedConv2d`
     - Final `MatMul([B,T,C], [C,18710]) → Add(bias) → Softmax` ⇒ `FusedLinearCTCArgMax` (tiled matmul + online max/sum-exp softmax + argmax — never even materializes the `[B, T, 18710]` tensor in VRAM!).
  5. **Static Buffer Lifetime Planner**: Performs liveness analysis over topological order and assigns intermediate tensors to a minimal pool of aliased `GPUBuffer` slots — zero `createBuffer` calls during steady-state inference.

### 4.2 WebGPU Hardware Truth Probe (`<10 ms`)
Learned directly from real-world GPU failures in Sakutto (`scripts/wllama/patches/0007`, `0009`, `0015`, `0016`):
- On `createOcr()` startup, executes 3 tiny known-answer WGSL compute shaders:
  1. FP32 4×4 matmul & workgroup reduction check (failure ⇒ disable WebGPU, fall back to WASM-SIMD).
  2. FP16 (`shader-f16`) matmul & reduction check (failure ⇒ keep WebGPU in FP32 mode).
  3. Subgroup reduction / shuffle check + adapter vendor/arch inspection (disables unsafe subgroup paths on AMD GCN/wave64 while keeping NVIDIA/Apple/RDNA fast).
- Result is cached per adapter for the session. **Zero silent garbage output on any GPU.**

### 4.3 Width-Bucketed Dynamic Batching for Recognition
- Naive batching pads all boxes in a page to `maxWidth` (e.g., 1200 px), wasting 80% compute on short words.
- WarpOCR sorts detected crops by scaled width and packs into power/step buckets (e.g., `128, 256, 384, 512, 768, 1024, 1536, ...`) with `maxBatch = 16` (tunable by VRAM/buffer limit).
- All crops in a bucket are warped & normalized from the resident `GPUTexture` in **one WGSL dispatch**, then recognized in **one batched forward pass**.

### 4.4 Zero-Friction Public API
```ts
import { createOcr, recognize } from 'warpocr';

// 1) One-line zero-config usage (auto-selects WebGPU or WASM-SIMD Worker, caches model in OPFS)
const result = await recognize(imageBitmap);
console.log(result.text);

// 2) Reusable engine with progress, cancellation, and progressive streaming
const ocr = await createOcr({
  preset: 'pp-ocrv6-standard', // or 'pp-ocrv6-high', or custom { det, rec, dictionary }
  backend: 'auto',             // 'auto' | 'webgpu' | 'wasm'
  worker: true,                // default: true (0 ms main-thread blocking, no COOP/COEP needed)
  onDownloadProgress: (p) => console.log(p.ratio),
});

const page = await ocr.recognize(canvas, {
  signal: abortController.signal,
  onRegions: (regions) => renderOverlay(regions), // progressive updates per batch
});

await ocr.dispose();
```
- **Air-gapped / Extension Strict-CSP Mode**: Callers can pass pre-fetched `ArrayBuffer`/`Blob` weights or a custom `ModelStore` (like Sakutto's OPFS / SharedFolder store). Zero network calls ever occur unless explicitly configured.
