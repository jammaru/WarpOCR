# WarpOCR Engineering & Quality Contract (`AGENTS.md`)

This document is the canonical engineering guide for contributors and AI coding agents working on `jammaru/WarpOCR`.

## Core Non-Negotiables

1. **Zero external ML/CV runtime dependencies**: Never add `onnxruntime-web`, `opencv.js`, `@tensorflow/tfjs`, or `tesseract.js` to production package dependencies (`packages/*`). They belong ONLY in `bench/` devDependencies for head-to-head comparison.
2. **Zero hidden CDN code loads**: Never fetch executable JS/WASM from a remote CDN. Every package must work under strict Chrome MV3 and Firefox AMO CSP (`script-src 'self' 'wasm-unsafe-eval'`).
3. **No COOP/COEP requirement**: Default execution must work without `SharedArrayBuffer` / `crossOriginIsolated` (Firefox extensions and standard web apps must work out of the box).
4. **Never compromise accuracy for speed**: Every WebGPU and WASM-SIMD kernel must pass strict numerical parity against the FP32 `onnxruntime-web` reference (`max_abs_diff < 1e-3` FP32 / `< 5e-3` FP16; micro-CER delta `<= +0.1%`).
5. **Measure on real hardware**: Every performance claim must be measured on the same machine, browser, and input via `pnpm bench:compare` (Linux NVIDIA T4 WebGPU Chromium + CPU WASM).
6. **Never commit model weights or private fixtures**: `.onnx` files and downloaded cache live in `.cache/` (gitignored).

## Verification Gate

Before opening or updating any PR:

```sh
pnpm lint && pnpm format:check && pnpm typecheck && pnpm test
```

For kernel or pipeline changes, also run the numerical parity suite and T4 GPU benchmark and include before/after measurements in the PR description.

## Architecture & Milestones

See `docs/01-competitive-analysis.md` through `docs/04-implementation-plan.md` for full specifications, quality gates, and milestone exit criteria.
