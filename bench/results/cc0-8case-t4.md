# WarpOCR 8-Case CC0 Multilingual Benchmark (NVIDIA Tesla T4)

- Hardware: NVIDIA Tesla T4 (Turing, Chromium Vulkan WebGPU)
- Models: `PP-OCRv6_tiny_det_onnx` (1.78 MB) + `PP-OCRv6_small_rec_onnx` (21.16 MB, 18,710 classes)
- **Full Universal SDK Bundle (WebGPU + 9.3 KB Rust WASM-SIMD + Worker + OPFS, 0 external deps)**:
  - **`116.7 KB` raw / `33.3 KB` gzip** (~130× smaller than `onnxruntime-web`, ~200× smaller than `@paddleocr/paddleocr-js`)
- **Cold Init (Hardware Truth Probe + Det + Rec)**: **`420.8 ms`**
- **8-Case Micro-CER**: **`0.10%`** (1 edit / 955 chars; 7 of 8 cases at **0.00% CER**)
- **Mean Warm Latency**: **`112.2 ms / page`** (all 8 pages in **`897.4 ms`**; **12.6× faster** than ORT WASM `1412.7 ms / page`)
- **Rust WASM-SIMD CPU Fallback (`backend: 'wasm'`)**: **`0.00%` CER** on `en-scan` (zero WebGPU, zero COOP/COEP)

| CC0 Fixture       | Orientation  | Reference Chars | Edit Distance |       CER |      Warm Latency |       Det / Rec |  Boxes |
| ----------------- | ------------ | --------------: | ------------: | --------: | ----------------: | --------------: | -----: |
| `en-scan`         | horizontal   |             162 |             0 | **0.00%** |          130.1 ms |  26.4 / 98.5 ms |      7 |
| `ja-horizontal`   | horizontal   |              85 |             0 | **0.00%** |          116.1 ms |  26.6 / 84.6 ms |      6 |
| `ja-vertical`     | vertical CJK |              48 |             0 | **0.00%** |           79.5 ms |  25.9 / 50.1 ms |      5 |
| `slides`          | horizontal   |             107 |             0 | **0.00%** |          109.3 ms |  29.1 / 74.7 ms |      6 |
| `low-res-skew`    | skewed       |             116 |             0 | **0.00%** |           59.7 ms |  25.9 / 30.2 ms |      6 |
| `two-column`      | 2-column     |             156 |             0 | **0.00%** |          151.5 ms | 31.2 / 115.2 ms |      8 |
| `mixed-ja-en`     | mixed        |             101 |             1 | **0.99%** |          113.0 ms |  26.6 / 82.6 ms |      6 |
| `small-text`      | horizontal   |             180 |             0 | **0.00%** |          138.2 ms | 30.4 / 103.2 ms |      8 |
| **Total / Micro** | **8 cases**  |         **955** |         **1** | **0.10%** | **112.2 ms/page** |               — | **52** |
