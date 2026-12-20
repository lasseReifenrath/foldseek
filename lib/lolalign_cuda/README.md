# lolalign_cuda

GPU (CUDA) implementation of **LoL-align** (Reifenrath et al.) as integrated in Foldseek
(`--alignment-type 3`). Work in progress; the spec is [`docs/PLAN.md`](docs/PLAN.md), findings and
measurements are in [`docs/NOTES.md`](docs/NOTES.md).

The CPU code in the Foldseek tree is the source of truth. This repository builds the relevant CPU
sources directly from a Foldseek checkout (`FOLDSEEK_DIR`, default `../foldseek`) as a reference.

## Status

| Milestone | State |
|---|---|
| M0 golden outputs (example set, all-vs-all) | `golden/example/` via `scripts/make_golden.sh`; dump mode: todo |
| M1 CUDA forward–backward | done: warp + pipelined-CTA drivers, parity test, benchmark |
| M2 seed kernel | todo |
| M3 refinement megakernel | todo |
| M4 final scoring | todo |
| M5 Foldseek integration (`--gpu 1`) | todo |
| M6 performance | todo |
| Metal backend (Apple GPUs, fast modes) | `src/metal/`, `lolmetal_run`; see `docs/NOTES.md` 54 |

## Build

Requirements: CUDA toolkit (tested 12.6), CMake >= 3.24, g++ with AVX2, a Foldseek source tree.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFOLDSEEK_DIR=../foldseek
cmake --build build -j
```

`CMAKE_CUDA_ARCHITECTURES` defaults to `90` (sm_90 SASS + compute_90 PTX). CUDA 12.6 cannot target
sm_120; RTX 50xx GPUs run the PTX through the driver JIT. With CUDA >= 12.8 use `"90;120"`.

### macOS (Apple GPUs, Metal backend)

Requirements: macOS 15+ (Metal 3.2) on Apple silicon, Xcode Command Line Tools, CMake >= 3.24, a Foldseek source
tree. No Xcode is needed: the Metal kernels (`src/metal/*.metal`) are embedded in the binary and
compiled at run time. The Metal backend implements the fast modes (`--fast`, `--turbo`,
`--pre-score`); exact / hybrid mode is CUDA-only for now.

```bash
cmake -S . -B build -DFOLDSEEK_DIR=../foldseek    # CUDA is skipped automatically without nvcc
cmake --build build -j
build/lolmetal_run ../foldseek queryDb targetDb out.tsv --turbo --multidomain 0
```

Options of `lolmetal_run` besides those of `lolgpu_run`: `--batch` (2 s command buffers for unattended
runs, ~7% faster, the desktop lags; `--cb-ms MS` sets the length, default 200) and `--escalate THETA`
(opt-in, changes results: refine the other seeds only if the first one's result reaches eval THETA;
0.02 is ~1.55x faster at -0.5% superfamily / -1% fold sensitivity on SCOPe40, `docs/NOTES.md` 54).
SCOPe40 benchmark: use `bench.noselfhit.awk` from github.com/soedinglab/LoLalign-analysis (the
foldseek-analysis copy has an off-by-one in the superfamily / fold denominators), and check that the
database names match the lookup (`createdb` strips the `.1` of the multi-chain domain files).

With a Foldseek revision other than the reference one of `docs/NOTES.md` (e.g. current master), add
`-DLOLCUDA_INSTRUMENT_REF=OFF` (the CPU trace hooks are tied to the reference source). Environment
knobs: `LOLMETAL_VERBOSE=1` (pool, command buffers), `LOLMETAL_CB_MS` (GPU time per command buffer,
default 200: shorter keeps the desktop smoother, longer is faster), `LOLMETAL_MAXK` (default 4),
`LOLMETAL_SG_PER_CORE`, `LOLMETAL_WARPS`, `LOLMETAL_STATS=1` (forward-backward work counters),
`MTL_CAPTURE_ENABLED=1 LOLMETAL_CAPTURE=x.gputrace` (GPU capture for Xcode), `LOLMETAL_SRC_DIR=src/metal`
(load the kernel sources from disk, no rebuild while editing them). The Metal backend shares the GPU
with the display: long runs make the desktop laggy (see `docs/NOTES.md` section 54).

## Test / benchmark

```bash
build/test_fwbw            # 216 FwBw parity cases vs. CPU FwBwAligner and a double-precision arbiter
build/bench_fwbw 500 500 4096 seed     # R C jobs param [maxK ctaWarps largeChunkThreshold]
scripts/make_golden.sh     # CPU LoL-align golden outputs (needs a Release Foldseek build)
```

## Layout

```
include/lolcuda/fwbw_device.cuh   device forward–backward (score functor in, posterior sink out)
include/lolcuda/fwbw_batch.h      batched host API over dense score rectangles
src/fwbw_batch.cu                 kernels: one warp per job / one pipelined CTA per job
src/lolalign_kernel.cu            CUDA megakernel (all modes)
src/metal/                        Metal backend: kernels (*.metal, compiled at run time), host (.mm)
ref/                              stubs to link the Foldseek CPU sources standalone
tests/                            parity test, synthetic score generator, exact arbiter
bench/                            throughput benchmark
golden/                           CPU reference outputs
```
