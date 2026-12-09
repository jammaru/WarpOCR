# CPU WASM-SIMD Optimization Design

This document describes the single-threaded CPU fallback optimization implemented for WarpOCR. The goal was to remove the regression against `onnxruntime-web` without threads, `SharedArrayBuffer`, COOP/COEP, external runtime dependencies, or accuracy loss.

## Starting point and constraints

The measured pre-change CPU fallback spent most of its time in dense matrix multiplication:

- `small_rec` batch 7 / width 384: conv1x1 about 51%, fused CTC classifier about 15%, attention matmul/transposes about 7%.
- `tiny_det` 672x928: conv1x1 about 30%, direct conv3x3 stem and stride-1 convolutions about 30%, transposed convolution about 14%, pooling about 12%.
- Chromium end-to-end `backend: 'wasm'` on the English scan: **4,443.4 ms** in the checked-in benchmark result. The comparable ORT WASM number on this machine class is about **2,626 ms**.
- Node warm medians before this work: **902.3 ms** for det 672x928 and **1,702.7 ms** for rec batch 7 / width 384.

The implementation remains strictly single-threaded and does not require `crossOriginIsolated`.

## 1. Dual SIMD128 binaries with runtime selection

`packages/wasm/scripts/build-wasm.mjs` now builds the same Rust source twice:

1. `fixed`: `wasm32-unknown-unknown` with `+simd128`, using deterministic multiply followed by add.
2. `relaxed`: `wasm32-unknown-unknown` with `+simd128,+relaxed-simd`, using `f32x4_relaxed_madd` in hot loops through one shared `madd_f32x4` wrapper.

The runtime validates an 82-byte probe module containing `f32x4.relaxed_madd`. If validation or compilation fails, `auto` selection falls back to the fixed binary. Callers can force either variant with `wasmSimd: 'fixed' | 'relaxed'` for verification.

The fixed binary is embedded uncompressed so the baseline SIMD128 path does not depend on newer web platform APIs. The relaxed binary is gzip-compressed at build time and decoded with `DecompressionStream`; if decoding is unavailable, auto mode falls back to the fixed binary. This keeps both variants inside the size budget while preserving the broadest fixed-SIMD fallback.

## 2. Reduction-vectorized conv1x1 GEMM

A conv1x1 is a GEMM:

```text
out[batch, outC, spatial] = weight[outC, inC] x input[batch, inC, spatial]
```

The kernel first packs each image from `[inC][spatial]` into `[spatial][ceil(inC/4)*4]` using SIMD 4x4 transposes. The hot loop then vectorizes across the reduction dimension instead of broadcasting scalar input values.

The production microkernel uses a **6 output-channel x 2 spatial-position** tile (twelve vector accumulators). Each four-wide reduction step performs twelve multiply-adds while loading four weight vectors and two input vectors. A 4x3 tile was also implemented and measured, but it was slower on this machine (about 31 GF/s versus about 35-36 GF/s for the large high-K shapes), so the 6x2 shape was kept.

Bias and activation are applied in the vector epilogue. The simultaneous four-accumulator horizontal reduction avoids scalar extraction inside the inner loop.

## 3. Packed direct convolution

Dense conv3x3/conv2x2 layers use the same reduction-vectorized strategy:

- input is packed once into `[batch][spatial][channel lanes]` layout;
- weights are repacked into `[outC][kh][kw][channel lanes]` layout;
- the main tile is 4 output channels x 2 output positions.

Low-channel stems stay on the direct generic path because packing cost dominates there. Depthwise convolutions use a separate width-vectorized path that keeps two adjacent output-column vectors in flight. Horizontal and vertical edge cases retain masked scalar handling.

The detector's dominant 2x2 stride-2 transposed convolution has a specialized path that computes even and odd output columns together and interleaves them with shuffles. General transposed convolution remains available as a fallback.

## 4. Fused CTC classifier GEMM

`fusedCtcArgMax` is internally a large GEMM over 18,710 classes. The classifier weight is packed once per session into column panels of four lanes. The kernel processes eight time rows per block, so every streamed weight vector feeds eight independent accumulators, and writes only a small per-block logits scratch.

The epilogue still computes a numerically stable argmax and max-class softmax probability without materializing or copying the full `[batch*time, 18710]` logits tensor. Kernel-level scalar-reference tests show probability error around `1e-10` for representative random inputs.

## 5. Attention and small matrix multiplication

The generic batched row-major matmul now uses a register tile of four output rows x eight contiguous output columns (eight vector accumulators). Each pair of streamed B-matrix vectors feeds eight multiply-adds. Column and row tails use four-wide and scalar variants of the same accumulation order.

This covers both the SVTR linear projections and attention score/value matmuls without transposing their row-major outputs.

## 6. Glue kernels moved into Rust SIMD

The recognizer previously spent visible time in scalar JavaScript glue. The following operations now have Rust implementations, vectorized where profitable:

- global average pooling;
- max pooling and average pooling;
- rank-3/4/5 transpose;
- layer normalization;
- last-dimension softmax.

The graph compiler also fuses `Conv + channel-bias Add + Activation` for PP-OCR recognition graphs. Fusion is restricted to exact `[1, C, 1, 1]` bias shapes so an unrelated broadcast add cannot be misinterpreted as channel bias.

## 7. Accuracy corrections

Fast vector GELU initially used the common tanh approximation. End-to-end ORT comparison exposed max recognition-probability differences up to about `0.03` even though token IDs matched. That approximation was therefore removed. Scalar and vector epilogues now use the same Abramowitz-Stegun erf approximation as the reference path. This reduced final recognition-probability error to about `4e-6` and also improved detection parity.

Relaxed multiply-add is allowed to fuse rounding, but fixed and relaxed variants remain extremely close to each other:

- detection max cross-variant difference: `2.07e-9`;
- recognition token agreement: 100%;
- recognition max cross-variant probability difference: `7.75e-7`.

## Measured results on this machine

All CPU measurements are single-threaded and do not use the NVIDIA GPU.

| Measurement                         |     Before | After (relaxed) |  After (fixed fallback) |   Speedup |
| ----------------------------------- | ---------: | --------------: | ----------------------: | --------: |
| Chromium en-scan `backend: 'wasm'`  | 4,443.4 ms |  **2,286.1 ms** | not separately measured | **1.94x** |
| Node det 672x928 warm median        |   902.3 ms |    **373.8 ms** |                440.5 ms | **2.41x** |
| Node rec batch 7, W=384 warm median | 1,702.7 ms |    **843.8 ms** |              1,130.3 ms | **2.02x** |

The final Chromium number is below the 2,600 ms ORT-parity gate and below the reference ORT WASM number of about 2,626 ms. Recognition accuracy on the en-scan CPU fallback remains **0.00% CER**. The 8-case GPU micro-CER remains **0.1%**, unchanged from the checked-in baseline.

Bundle size after embedding both SIMD variants is **240,627 bytes raw / 90,840 bytes gzip** (**235.0 KiB / 88.7 KiB**), inside the `<300 KB raw / <120 KB gzip` budget.

## Verification performed

- `pnpm lint`
- `pnpm format:check`
- `pnpm typecheck`
- `pnpm test` (fixed and relaxed sessions, plus scalar-reference kernel tests)
- Chromium ORT WASM FP32 comparison, fixed and relaxed:
  - detection max abs diff: `1.83e-7`;
  - recognition token agreement: `336/336`;
  - recognition max probability diff: `4.05e-6` fixed, `4.23e-6` relaxed.
- Explicit forced fixed-SIMD session smoke tests and kernel scalar-reference tests.
- `pnpm --filter warpocr run build`
- Real Chromium CC0 benchmark written to `bench/results/cc0-8case-t4.json`.

## Remaining limitations

- The fixed binary does not use fused multiply-add and is therefore slower than the relaxed binary, though still much faster than the original implementation.
- Very low-channel stems intentionally avoid packing because the packing cost exceeds the GEMM win.
- Packed direct-convolution weights are repacked per call. They are small for the current models, but caching packed weights would be a reasonable future improvement.
- No threading or shared memory is used; further parallelism is explicitly out of scope for this fallback design.
