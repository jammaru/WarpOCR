# Third-Party Notices

WarpOCR is distributed under the MIT License. This file describes third-party
components and model weights that are used by, or distributed with, the project.

## PP-OCRv6 ONNX model weights

WarpOCR is designed for the PaddlePaddle PP-OCRv6 ONNX models:

| Model                     | Upstream repository                                                                                 | License    |
| ------------------------- | --------------------------------------------------------------------------------------------------- | ---------- |
| PP-OCRv6 tiny detector    | [PaddlePaddle/PP-OCRv6_tiny_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx)   | Apache-2.0 |
| PP-OCRv6 small recognizer | [PaddlePaddle/PP-OCRv6_small_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx) | Apache-2.0 |

The model weights are published by PaddlePaddle and are **not** included in the
`warpocr` npm package or in this repository. Users download or host the weights
separately and remain responsible for complying with the upstream license and
any applicable model or dataset terms.

The character dictionary used by the recognition model is published with the
upstream [`inference.yml`](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/blob/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.yml)
and is likewise not redistributed by WarpOCR.

The Apache-2.0 license text is available at
<https://www.apache.org/licenses/LICENSE-2.0>.

## Rust WebAssembly kernels

The files under `packages/wasm/rust/` are original WarpOCR source code licensed
under the repository's MIT License. The checked-in WebAssembly binaries in
`packages/wasm/src/wasm-bytes.ts` are built from that source with the Rust
toolchain and the `wasm32-unknown-unknown` target.

- No third-party Rust crates are linked. `packages/wasm/rust/Cargo.lock`
  contains only the local `warpocr-wasm-kernels` crate.
- The compiled WebAssembly may include code from the Rust core library and
  compiler runtime. Rust is distributed under the MIT OR Apache-2.0 license.
  See <https://www.rust-lang.org/policies/licenses> for details.

## Benchmark and development dependencies

The `bench/` workspace uses development-only packages such as
`onnxruntime-web`, `playwright-core`, `tesseract.js`, and `esbuild` for
comparison measurements and browser automation. These packages are not runtime
dependencies of `warpocr` and are not included in the published package. Their
respective licenses apply when the benchmark harness is installed.

Benchmark fixture images and annotations used for local testing are not
redistributed in this repository. The comparison fixtures are CC0; see
`bench/README.md` for setup details.
