# WarpOCR

**Zero-dependency, zero-copy WebGPU + WASM-SIMD OCR engine (`<300 KB`).**

WarpOCR runs standard **PP-OCRv5 / PP-OCRv6 `.onnx`** models directly on browser WebGPU (with a tiny Rust WASM-SIMD fallback) — completely eliminating `onnxruntime-web` (~15 MB), `OpenCV.js` (~8 MB), `wasmPaths` asset-copying headaches, and CPU↔GPU copy ping-pong.

## Why WarpOCR?

| Metric                                    |                                 `tesseract.js` | `@paddleocr/paddleocr-js` (ORT + OpenCV) |                                                 **WarpOCR** (Target) |
| ----------------------------------------- | ---------------------------------------------: | ---------------------------------------: | -------------------------------------------------------------------: |
| Runtime bundle (before model weights)     | ~4.5 MB JS (blocked by Firefox AMO 4 MB limit) | ~23 MB (`onnxruntime-web` + `OpenCV.js`) |                                   **`<300 KB` raw (`<120 KB` gzip)** |
| CJK / Japanese vertical / layout accuracy |                              Low (legacy LSTM) |                          High (PP-OCRv6) |                                **High (PP-OCRv6, numerical parity)** |
| Execution                                 |                                  CPU WASM only |    ORT WebGPU/WASM + CPU `cv.Mat` copies |                 **End-to-end Zero-Copy WebGPU + WASM-SIMD fallback** |
| CTC GPU→CPU readback (100 boxes)          |                                            N/A |                           ~600 MB / page |                             **< 1 MB / page (GPU Fused CTC ArgMax)** |
| Setup & Extension CSP                     |                 Manual workers; 4 MB AMO issue | `wasmPaths`, CDN fallback breaks MV3 CSP | **Zero-config `npm install warpocr`; strict-CSP & air-gapped ready** |

## Design & Architecture Documentation

- [01. Competitive Analysis & DX Manifesto](docs/01-competitive-analysis.md)
- [02. Technical Architecture](docs/02-architecture.md)
- [03. Quality Definition & Benchmark Specification](docs/03-quality-and-benchmarks.md)
- [04. Implementation Plan & Milestones](docs/04-implementation-plan.md)

## License

MIT — see [LICENSE](LICENSE). Model weights (e.g., PaddlePaddle PP-OCRv6) are fetched at runtime under their respective upstream licenses and are never redistributed in npm packages.
