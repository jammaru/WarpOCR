# WarpOCR 8-Case CC0 Multilingual Benchmark (NVIDIA Tesla T4)

- Hardware: NVIDIA Tesla T4 (Turing, Chromium Vulkan WebGPU)
- Models: `PP-OCRv6_tiny_det_onnx` (1.78 MB) + `PP-OCRv6_small_rec_onnx` (21.16 MB, 18,710 classes)
- **Full Universal SDK Bundle (WebGPU + dual fixed/relaxed Rust WASM-SIMD + Worker + OPFS, 0 external deps)**:
  - **`235.0 KB` raw / `88.7 KB` gzip** (~64× smaller than `onnxruntime-web`, ~98× smaller than `@paddleocr/paddleocr-js`)
- **Cold Init (Hardware Truth Probe + Det + Rec)**: **`446.5 ms`**
- **8-Case Micro-CER**: **`0.10%`** (1 edit / 955 chars; 7 of 8 cases at **0.00% CER**)
- **Mean Warm Latency**: **`75.3 ms / page`** (all 8 pages in **`602.3 ms`**; **18.8× faster** than ORT WASM `1,412.7 ms / page`)
- **M1 Zero-Copy A4 Det (`1216×1600`)**: **`84.7 ms`** (**2.23× faster** than ORT WebGPU `189.1 ms`, **16.6× faster** than ORT WASM `1,406.6 ms`; `4.88e-8` parity)
- **M2 Zero-Copy Batched Rec (`batch=10, W=320`)**: **`37.8 ms`** (**1.47× faster** than ORT WebGPU batch `55.7 ms`, **4.48× faster** than ORT WebGPU seq `169.4 ms`, **39.5× faster** than ORT WASM `1,491.8 ms`; `100.00%` CTC parity)
- **Rust WASM-SIMD CPU Fallback (`backend: 'wasm'`)**: **`0.00%` CER** on `en-scan` in **`2,286.1 ms`** (down from `4,443.4 ms` → **`1.94×` faster**, and faster than the ORT WASM reference of about `2,626 ms`; Node `det 672×928` **`373.8 ms`** + `rec batch=7 W=384` **`843.8 ms`** warm medians with relaxed SIMD; zero WebGPU, zero COOP/COEP)

| CC0 Fixture       | Orientation  | Reference Chars | Edit Distance |       CER |     Warm Latency |      Det / Rec |  Boxes |
| ----------------- | ------------ | --------------: | ------------: | --------: | ---------------: | -------------: | -----: |
| `en-scan`         | horizontal   |             162 |             0 | **0.00%** |          90.8 ms | 25.7 / 52.8 ms |      7 |
| `ja-horizontal`   | horizontal   |              85 |             0 | **0.00%** |          75.4 ms | 24.3 / 45.6 ms |      6 |
| `ja-vertical`     | vertical CJK |              48 |             0 | **0.00%** |          56.1 ms | 25.2 / 26.3 ms |      5 |
| `slides`          | horizontal   |             107 |             0 | **0.00%** |          74.8 ms | 28.4 / 42.6 ms |      6 |
| `low-res-skew`    | skewed       |             116 |             0 | **0.00%** |          46.1 ms | 23.7 / 16.7 ms |      6 |
| `two-column`      | 2-column     |             156 |             0 | **0.00%** |          95.3 ms | 28.5 / 62.4 ms |      8 |
| `mixed-ja-en`     | mixed        |             101 |             1 | **0.99%** |          74.4 ms | 24.6 / 46.0 ms |      6 |
| `small-text`      | horizontal   |             180 |             0 | **0.00%** |          89.4 ms | 28.7 / 56.2 ms |      8 |
| **Total / Micro** | **8 cases**  |         **955** |         **1** | **0.10%** | **75.3 ms/page** |              — | **52** |
