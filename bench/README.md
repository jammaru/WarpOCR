# WarpOCR benchmark harness

This workspace contains the comparison and milestone benchmarks for WarpOCR. It is
private and is not part of the published package.

## Setup

The harness downloads pinned PP-OCRv6 ONNX models into `.cache/models/` and verifies
their SHA-256 checksums on every run. The repository root is the intended working
directory:

```sh
pnpm install
```

WebGPU benchmarks require a Chromium build that Playwright can launch with WebGPU
enabled. The Linux launcher passes the Vulkan/WebGPU flags needed on NVIDIA T4-class
hardware.

## Environment variables

| Variable               | Required           | Purpose                                                                                            |
| ---------------------- | ------------------ | -------------------------------------------------------------------------------------------------- |
| `WARPOCR_FIXTURES_DIR` | Yes, for `compare` | Directory containing the CC0 benchmark `manifest.json` and referenced PNG fixtures.                |
| `WARPOCR_DICT_PATH`    | No                 | Path to `pp-ocrv6-chars.txt`. When unset, the harness looks in `.cache/models/pp-ocrv6-chars.txt`. |

The fixture manifest must have the shape used by `src/compare.ts`:

```json
{
  "fixtures": [
    {
      "id": "en-scan",
      "title": "English scan",
      "width": 1200,
      "height": 900,
      "orientation": "horizontal",
      "lines": [{ "id": "line-1", "text": "Reference text" }]
    }
  ]
}
```

Each fixture `id` must have a matching `<id>.png` in the same directory. Fixture
images and annotations are intentionally not committed.

Example:

```sh
export WARPOCR_FIXTURES_DIR="/path/to/cc0-fixtures"
export WARPOCR_DICT_PATH="/path/to/pp-ocrv6-chars.txt"
pnpm bench:compare
```

If a required input is missing, the harness exits with an error naming the missing
environment variable or the expected file path.

## Commands

| Command                                     | Description                             |
| ------------------------------------------- | --------------------------------------- |
| `pnpm --filter @warpocr/bench run baseline` | `onnxruntime-web` WebGPU/WASM baseline. |
| `pnpm --filter @warpocr/bench run m1`       | Detection parity and latency.           |
| `pnpm --filter @warpocr/bench run m2`       | Recognition, warp, and CTC argmax.      |
| `pnpm --filter @warpocr/bench run m3`       | End-to-end synthetic document.          |
| `pnpm --filter @warpocr/bench run compare`  | 8-case CC0 multilingual comparison.     |

Reports are written to `results/`. Committed Markdown reports are the source for
the benchmark summary in the root README.
