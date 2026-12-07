# WarpOCR Milestone 2: Zero-ORT `small_rec` + GPU Warp + Fused CTC ArgMax (NVIDIA Tesla T4)

- Hardware: NVIDIA Tesla T4 (Turing, Vulkan WebGPU, `shader-f16=true`, `subgroups=true`)
- Model: `PP-OCRv6_small_rec_onnx` (481 ONNX nodes → 216 fused ops, 6 reusable arena slots; `18,710` classes)
- **Combined WebGPU Runtime Bundle (`det + rec + preprocessDet + warpPack + fusedCtcArgMax`)**:
  - **`76.6 KB` raw / `17.8 KB` gzip** (zero external dependencies; ~200× smaller than `onnxruntime-web`, ~300× smaller than `@paddleocr/paddleocr-js`)

| Metric (batch=10, W=320, T=40)  | WarpOCR WebGPU (Zero-Copy Warp + Rec + CTC ArgMax) | ORT WebGPU (Sequential 10×1) | ORT WebGPU (Batch 10, no JS argmax) | ORT WASM (1t) |
| ------------------------------- | -------------------------------------------------: | ---------------------------: | ----------------------------------: | ------------: |
| Cold Init                       |                                        **66.8 ms** |                    1058.8 ms |                           1058.8 ms |             — |
| Warm Latency (10 boxes)         |                                        **63.4 ms** |                     181.4 ms |                             55.2 ms |     1443.3 ms |
| GPU→CPU Readback (10 boxes)     |                               **3.1 KB (3,200 B)** |      28.55 MB (29,936,000 B) |                            28.55 MB |      28.55 MB |
| Readback Reduction              |                                    **9,355× less** |                           1× |                                  1× |            1× |
| CTC Token Agreement vs ORT FP32 |                              **100.00% (400/400)** |                    reference |                           reference |     reference |
| Max Probability Abs Diff        |                                      **`2.14e-5`** |                            0 |                                   0 |             0 |
