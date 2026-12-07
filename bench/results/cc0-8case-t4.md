# WarpOCR 8-Case CC0 Multilingual Benchmark (NVIDIA Tesla T4)

- Hardware: NVIDIA Tesla T4 (Turing, Chromium Vulkan WebGPU)
- Models: `PP-OCRv6_tiny_det_onnx` (1.78 MB) + `PP-OCRv6_small_rec_onnx` (21.16 MB, 18,710 classes)
- **Full Universal SDK Bundle (WebGPU + 36.9 KB Rust WASM-SIMD + Worker + OPFS, 0 external deps)**:
  - **`154.5 KB` raw / `45.2 KB` gzip** (~97× smaller than `onnxruntime-web`, ~149× smaller than `@paddleocr/paddleocr-js`)
- **Cold Init (Hardware Truth Probe + Det + Rec)**: **`367.8–422.8 ms`**
- **8-Case Micro-CER**: **`0.10%`** (1 edit / 955 chars; 7 of 8 cases at **0.00% CER**)
- **Mean Warm Latency**: **`80.2 ms / page`** (all 8 pages in **`641.6 ms`**; **17.6× faster** than ORT WASM `1,412.7 ms / page`)
- **M1 Zero-Copy A4 Det (`1216×1600`)**: **`84.7 ms`** (**2.23× faster** than ORT WebGPU `189.1 ms`, **16.6× faster** than ORT WASM `1,406.6 ms`; `4.88e-8` parity)
- **M2 Zero-Copy Batched Rec (`batch=10, W=320`)**: **`37.8 ms`** (**1.47× faster** than ORT WebGPU batch `55.7 ms`, **4.48× faster** than ORT WebGPU seq `169.4 ms`, **39.5× faster** than ORT WASM `1,491.8 ms`; `100.00%` CTC parity)
- **Rust WASM-SIMD CPU Fallback (`backend: 'wasm'`)**: **`0.00%` CER** on `en-scan` in **`4,428.6 ms`** (down from `15,163.2 ms` → **`3.42×` faster**; Node `det 672×928` **`932 ms`** + `rec batch=7` **`1,967 ms`** = `2.90s`; zero WebGPU, zero COOP/COEP)

| CC0 Fixture       | Orientation  | Reference Chars | Edit Distance |       CER |     Warm Latency |      Det / Rec |  Boxes |
| ----------------- | ------------ | --------------: | ------------: | --------: | ---------------: | -------------: | -----: |
| `en-scan`         | horizontal   |             162 |             0 | **0.00%** |          91.0 ms | 27.8 / 59.0 ms |      7 |
| `ja-horizontal`   | horizontal   |              85 |             0 | **0.00%** |          81.2 ms | 26.2 / 49.9 ms |      6 |
| `ja-vertical`     | vertical CJK |              48 |             0 | **0.00%** |          59.7 ms | 26.1 / 28.9 ms |      5 |
| `slides`          | horizontal   |             107 |             0 | **0.00%** |          80.7 ms | 29.2 / 47.1 ms |      6 |
| `low-res-skew`    | skewed       |             116 |             0 | **0.00%** |          49.1 ms | 26.0 / 19.7 ms |      6 |
| `two-column`      | 2-column     |             156 |             0 | **0.00%** |         103.0 ms | 30.6 / 68.1 ms |      8 |
| `mixed-ja-en`     | mixed        |             101 |             1 | **0.99%** |          80.8 ms | 26.3 / 50.6 ms |      6 |
| `small-text`      | horizontal   |             180 |             0 | **0.00%** |          99.3 ms | 31.6 / 61.8 ms |      8 |
| **Total / Micro** | **8 cases**  |         **955** |         **1** | **0.10%** | **80.6 ms/page** |              — | **52** |
