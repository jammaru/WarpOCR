# WarpOCR Milestone 1: Zero-ORT `tiny_det` WebGPU Parity & T4 Benchmark

- Hardware: NVIDIA Tesla T4 (Turing, Vulkan WebGPU, `shader-f16=true`, `subgroups=true`)
- Model: `PP-OCRv6_tiny_det_onnx` (242 ONNX nodes → 158 fused ops, 5–6 reusable arena slots)
- **Runtime bundle (`@warpocr/core` + `@warpocr/webgpu`)**: **35.6 KB raw / 10.2 KB gzip** (zero external dependencies; vs ~15 MB `onnxruntime-web`)

| Input Shape | WarpOCR Init (ms) | ORT WebGPU Init (ms) | WarpOCR Warm (ms) | WarpOCR Zero-Copy Canvas (ms) | ORT WebGPU Warm (ms) | ORT WASM Warm (ms) | Max Abs Diff vs ORT WASM | Max Abs Diff vs ORT WebGPU |
| ----------- | ----------------: | -------------------: | ----------------: | ----------------------------: | -------------------: | -----------------: | -----------------------: | -------------------------: |
| `640×640`   |          **64.3** |                843.8 |          **22.2** |                      **20.0** |                 33.4 |              370.6 |                `1.37e-6` |                  `1.46e-8` |
| `1216×1600` |          **10.0** |                 89.9 |          **93.5** |                      **89.4** |                173.5 |             1350.2 |                `1.55e-6` |                  `4.88e-8` |

### Highlights

- **420× smaller runtime** (`35.6 KB` raw / `10.2 KB` gzip vs `~15 MB` ORT Web)
- **13.1× faster cold init** (`64.3 ms` vs `843.8 ms` on first WebGPU compile)
- **1.94× faster than ORT WebGPU** and **15.1× faster than ORT WASM** at A4 scan scale (`1216×1600`)
- **Machine-epsilon numerical parity** (`4.88e-8` max abs diff vs ORT WebGPU, `1.55e-6` vs ORT WASM FP32)
