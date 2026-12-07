# WarpOCR Milestone 0 Baseline (NVIDIA Tesla T4)

- Generated: 2026-12-07T05:33:55.068Z
- GPU: nvidia / turing / (f16=true, subgroups=true)
- ONNX Runtime Web: 1.21.0

| Provider     | Det Init (ms) | Rec Init (ms) | Det 1600×1216 Warm (ms) | Rec 10×seq (ms) | Rec 1×batch10 (ms) | Rec Readback / 10 boxes |
| ------------ | ------------: | ------------: | ----------------------: | --------------: | -----------------: | ----------------------: |
| `ort-webgpu` |         890.3 |         267.1 |                   172.8 |           145.8 |                 55 |                28.55 MB |
| `ort-wasm`   |         332.6 |         132.5 |                  1271.7 |            1351 |             1400.3 |                28.55 MB |
