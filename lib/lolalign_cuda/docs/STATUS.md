# GPU LoL-align: project status (2026-10-10)

Written for an external review (e.g. Codex). Detailed lab notebook: `docs/NOTES.md` (sections 1-53);
this file summarises where the project stands, what is verified, what is open, and what to check.

## 1. Context

- **LoL-align** (structure aligner; Foldseek `src/strucclustutils/LoLAlign.cpp`, CPU, forward-backward
  in log space) is to be published in Nature Methods next week. The published version must stay as it is.
- **This project** (`lolalign_cuda`, own git repo) adds:
  1. a CUDA port of LoL-align (one warp per pair, "megakernel"), with an exact mode that reproduces the
     (bug-fixed) CPU output byte for byte and fast modes for speed;
  2. a scaled-mantissa forward-backward (no logarithms), used on the GPU and ported back to the CPU
     (CPU LoL-align ~2x faster end to end);
  3. a Foldseek integration (`foldseek search --alignment-type 3 --lolalign-gpu 1|2|3`).
- A follow-up paper draft exists: `paper/lolalign_gpu.tex` (numbers partly older than the current code).

## 2. Where things are

| what | location | state |
|---|---|---|
| GPU code, CPU reference build, tests, notes, paper | `/home/lasse/Desktop/Projects/lolalign_cuda` | git, HEAD `8fecefb` (+ this file); **no remote** |
| Foldseek tree used as CPU reference (contains the user's LoL-align bug fixes, uncommitted) | `/home/lasse/Desktop/Projects/foldseek`, branch `LoLalign_clustering_clean` | user's work; not touched by this project |
| Foldseek with the GPU integration + CPU scaled FwBw | worktree `/home/lasse/Desktop/Projects/foldseek_scaled`, branch `lolalign-scaled-fwbw` (fork `lasseReifenrath/foldseek`) | **uncommitted**; full diff also in `lolalign_cuda/docs/foldseek_lolalign_scaled_gpu.patch` (applies to the main tree, `git apply --check` OK) |
| Builds (workstation, RTX 5070 Ti sm_120, CUDA 12.9 at `/usr/local/cuda-12.9`) | `lolalign_cuda/build_dev` (default), `build_prof` (`-DLOL_PROFILE=1`); `foldseek_scaled/build_gpu` (LoL GPU), `build_gpu2` (+ `ENABLE_CUDA=1` Foldseek GPU prefilter, ProstT5 off) | local |
| Cluster copy + A100/H100 benchmark | `ngs01.hpc.gwdg.de:~/lolgpu_bench` (`RESULTS.md`; worktree `lolalign_cuda_sm8090`, branch `sm80-90-mega-blocks7`) | benchmark done 2026-10-09; the cluster agent continued kernel experiments there (uncommitted edits to `fwbw_device.cuh` / `lolalign_kernel.cu`, a pending micro-benchmark job): **not reviewed** |

Test data (workstation): `lolalign_cuda/work/fs/exdb*` + `ref_fix_md1.tsv` (900-pair exactness set and the
fixed-CPU reference), `foldseek/scope/target_db*` (SCOPe40, 11,211 structures), `lolalign_cuda/work/afdb/db/queryDB*`,
`tsub*` (2,000 full-length AFDB queries, 816,791 targets), pair lists `work/afdb/qt_all.tsv` (1,825,772),
`qt_q100.tsv` (93,430), `work/bench/scope_avs2m.tsv` (2,242,200), `work/bench/afdb_q100_small.tsv` (90,121),
RTX reference outputs `work/bench/ref_rtx5070ti/`.

## 3. Components

GPU library (`src/lolalign_kernel.cu`, `include/lolcuda/*.cuh|h`), runner `tools/lolgpu.cpp` (`lolgpu_run`):
- Modes: exact (bit-exact CPU emulation, `cpuexact::runFwbwExactWarp`), hybrid (exact seed), fast (own
  scaled FwBw), turbo (fast + faster anchor selection, bf16 forward buffer by default).
- Scaled-mantissa FwBw (`fwbw_device.cuh`: `fwbwPass`, `fwbwPassU`; paper section "Scaling without logarithms").
- Memory: scratch pool sized from free memory (NOTES 46), size-class / best-fit / ring allocators,
  output lists in pinned mapped host memory, per-batch structure sets (`prepare(pairs, qs, ts)`, NOTES 50),
  distance cache full / queries only / on the fly (NOTES 47).
- Seed scores from a 441x441 class table (`S0ExpScore`, `IsTableScore`), extension-stage S0 table
  (`phaseAdvance`), warp-parallel exact rerun of flagged fast seeds (NOTES 48).
- Optional filters (off by default): pre-score skip, graded refinement (NOTES 38).

CPU: `ref/fwbw_scaled.h` (= Foldseek `lib/mmseqs/src/alignment/FwbwScaled.h`), `--lolalign-fwbw-scaled 1`,
`--lolalign-fast-lol 1` (piecewise-linear LoL network, NOTES 43). Defaults in Foldseek unchanged (0).

Foldseek integration (`foldseek_scaled/src/strucclustutils/tmalign.cpp`, `runLoLAlignGpu`): chunks of whole
queries (~1M pairs), chunk k+1 prepared/launched while chunk k runs and k's records are written (NOTES 49);
structures uploaded once if <= 25% of free device memory, else per chunk (chunk budget min(1.5 GB, 10% free),
`LolGpuParams::batchSetBytes` reserve; NOTES 50/51); OpenMP structure encoding; CPU loop's filters and hit order.
Flags: `--lolalign-gpu 0|1|2|3`, `--lolalign-fwbw-scaled`, `--lolalign-fast-lol`, `--lolalign-pre-score`,
`--lolalign-graded`; env `LOLGPU_*` switches for experiments (listed in `work/bench/CLUSTER_PROMPT.md`).

## 4. Verified

| claim | evidence |
|---|---|
| Exact mode byte-identical to the fixed CPU | `exdb` (900 pairs), every cache mode, per-batch sets; RTX 5070 Ti, A100, H100 (also PTX JIT); 60k SCOPe pairs (paper). Checked after every kernel change (`cmp` vs `ref_fix_md1.tsv`). |
| Fast / turbo deterministic | identical md5 across repeats and nodes; A100 = H100 byte for byte |
| Fast / turbo across architectures | vs RTX (sm_120): 99.9957% (SCOPe 2.24M), 99.9893% (AFDB q100), 99.9852% (full AFDB) identical lines; rest are low-score near-ties (arch-specific fast math / FMA contraction) |
| Every optimisation since NOTES 44 output-neutral | byte-identical before/after on SCOPe 2.24M and AFDB sets (each commit message / NOTES section states the check) |
| Foldseek integration = standalone runner | AFDB search (1,168,946 hits): score and q/t start/end identical to `lolgpu_run` on the same pairs; E-values equal; seq id equal up to print precision |
| Global vs per-chunk structure upload identical | md5 of hits, SCOPe search and AFDB search |
| Sensitivity unchanged by the fast modes | SCOPe40 all-vs-all fam/sfam/fold: CPU 0.916/0.699/0.225, GPU exact 0.916/0.702/0.234, turbo 0.917/0.702/0.233 (single-domain); AFDB cum. G / aln. quality: CPU 21.62/24.19, fast 22.56/24.66, turbo 22.42/24.51 (paper tables) |

## 5. Performance (current code unless noted)

RTX 5070 Ti (workstation), `lolgpu_run`:
- SCOPe 2.24M pairs, turbo, single-domain: 24.3 s (92k pairs/s). Full SCOPe all-vs-all 125.7M pairs:
  23.2 min in the paper (older build).
- Full AFDB 1.83M pairs, turbo, multi-domain: 203 s (was 221 s before NOTES 46; paper: 4.4 min).
- CPU scaled FwBw vs original CPU: SCOPe 6.77M prefilter pairs 24 threads 43.7 -> 21.9 min; AFDB 410 -> 776 pairs/s.

A100-80GB / H100-96GB (cluster, `RESULTS.md`), kernel time, default build:
| test | RTX 5070 Ti | A100 | H100 |
|---|---|---|---|
| SCOPe 2.24M turbo | 23.2 s | 52.6 s | 36.7 s |
| full AFDB turbo | 198 s | 353.8 s | 248.3 s |
Datacenter GPUs are 1.2-2.3x slower than the RTX at full occupancy (~1.7-2.1x more cycles per warp; likely
16-lane INT/FP32 sub-partitions vs 32 on consumer Blackwell; ncu blocked on the cluster). Best there:
`LOL_MEGA_BLOCKS=7` (7-8% on A100, 2-5% on H100) + `--chunk-pairs 250000`; not merged into main
(branch `sm80-90-mega-blocks7` on the cluster). Pool never limits on 80-96 GB.

`foldseek search` (24 CPU threads + RTX 5070 Ti):
| search | prefilter | structurealign gate | LoL step | total | notes |
|---|---|---|---|---|---|
| SCOPe40 --max-seqs 4000, multi-domain (default) | 16.5 s | 46.6 s | 255.2 s | 318.5 s | sfam 0.629 |
| same, `--lolalign-multidomain 0` | 16.4 s | 47.4 s | 168.7 s | 232.6 s | sfam 0.667 |
| plain Foldseek (3Di+AA), same settings | 16.4 s | 72.3 s | - | 88.8 s | sfam 0.561 |
| AFDB 2,000 x 816,791, default max-seqs | 156 s (CPU k-mer) | 9.2 s | 116.9 s | 282.5 s | 1.17M hits |
| same with `--gpu 1` (ungapped GPU prefilter) | 28.2 s | 13.2 s | 151.5 s | 193.2 s | worse candidates (NOTES 52) |

## 6. Known issues, limitations, risks

1. **No remote for `lolalign_cuda`**; Foldseek worktree uncommitted. Only copies: this disk (97% full) and
   the cluster copy `~/lolgpu_bench`. Needs a (private) remote before anything else.
2. `lolgpu_run` silently aligns 0 pairs when pair names do not resolve (found on the cluster: dangling
   `tsub.lookup` / `tsub.source` symlinks in `work/afdb/db`). Should fail loudly. (Data: the two files are
   symlinks to `targetDB.*` on the workstation.)
3. Datacenter GPUs slower than the consumer RTX (section 5); occupancy optimum differs per architecture
   (6 blocks/SM on sm_120, 7 on sm_80/90); compile-time cap, not yet per-arch in main.
4. Fast / turbo outputs differ slightly between sm_120 and sm_80/90 (0.004-0.015% of lines). Exact mode does not.
5. Foldseek's GPU prefilter (`--gpu 1`, ungapped) finds clearly worse candidates for LoL-align on full-length
   proteins (per-query top-10 LoL score sum -11%, top-50 -18%). Not recommended with LoL-align as is.
6. Multi-domain mode (Foldseek default) costs SCOPe (single-domain) sensitivity: sfam 0.629 vs 0.667 with
   `--lolalign-multidomain 0`; full-length proteins need multi-domain.
7. structurealign gate (3Di+AA E <= 10) before LoL-align: keeps 58% (AFDB) / 25% (SCOPe 4k) of prefilter hits;
   removed pairs score low under LoL (NOTES 53). Kept. It also computes a traceback LoL never uses (1-3% total; not changed).
8. Long single pairs are the critical path for small batches (AFDB longest pair ~5.7 s on the RTX); no
   multi-warp-per-pair implementation.
9. No checkpoint / resume in the Foldseek LoL step. Host RAM for index maps ~1.7 GB per 214M DB entries (x2 per-chunk).
10. Paper numbers predate NOTES 44-51 (bf16 default, pool, tables, integration); to be re-measured on a frozen version.
11. Untested: indexed target DBs (`.idx`), multiple GPUs, GPUs other than sm_80/90/120.

## 7. Decisions taken (by the user)

- Exact mode must stay byte-identical to the fixed CPU; reference bugs are fixed in CPU and GPU, not replicated.
- Optimise for AFDB-like (full-length) proteins.
- Batch size stays 1M pairs on the RTX; structurealign gate stays; traceback skip in the gate not done.
- Foldseek changes are not committed / pushed without explicit go-ahead; the cluster is used only on request.

## 8. Review checklist (suggested)

Correctness-critical code paths changed recently (NOTES 46-51), in order of risk:
1. **Per-batch structure sets** (`prepareMega`, `LolAlignGpu::launch`, `finish` in `src/lolalign_kernel.cu`):
   lifetime of host `LolStructures` (pageable `cudaMemcpyAsync` on the upload stream; caller keeps them until
   `launch` returns), stream ordering (uploads on `sUp`, kernel waits on `eUp`, frees on `sCopy` after `e1`),
   self-score kernel on the upload stream, `cudaFreeAsync` of every buffer, pool reserve (`batchSetBytes`).
2. **Pinned output lists** (`PinnedLists`, `Pending::~Pending`): buffer reuse while another batch runs,
   `cudaFreeHost` (implicitly synchronising) in `get()`, mapped-pointer use by the kernel, mutex.
3. **Pool sizing** (`prepareMega`): `min(0.92 * free, free - 2.5 * perBatch - 512 MB)`, at least 20% of free;
   allocator scheme threshold 5%; OOM margin for local memory / other allocations.
4. **`runLoLAlignGpu`** (`foldseek_scaled/src/strucclustutils/tmalign.cpp`): chunk building (identity hits,
   `qLoc` / `tLoc` reset, budget overshoot = one query), `encodeSet` thread safety (one `Sequence` /
   `Coordinate16` per thread, `getData(id, thread_idx)`, copies of the sequence chars), overlap loop
   (`cur` / `nxt` swap, `pcur` / `pnext`, chunks without pairs), `perChunk` decision, error handling.
5. **Kernel changes NOTES 47/48**: `IsTableScore` path in both passes (16-bit packing of column classes,
   `colS` sizing for odd K), `s0ExpKernel` index mapping (class = aa * 21 + 3Di), `phaseAdvance` raw-S0 table,
   warp-parallel exact fallback in fast mode (scratch: `c.fwd` as Q x ceil8(T) floats with bf16 tight rows),
   LoL-update cell loop with two compiled variants (target distances on the fly or not) and a runtime query branch.
6. Known nvcc 12.9 pitfall: `if constexpr (X) {...} else ...` with a dependent constexpr local inside a generic
   device lambda miscompiled (NOTES 45); check no such construct was added.

Quick verification (workstation; `P` = any scratch dir):
```
cd lolalign_cuda && cmake -S . -B build_dev -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc && cmake --build build_dev -j 24
# exactness (must be identical), also with LOLGPU_DIST_CACHE=0 / 2 and LOLGPU_BATCH_SETS=1
build_dev/lolgpu_run ../foldseek work/fs/exdb work/fs/exdb $P/x.tsv && cmp $P/x.tsv work/fs/ref_fix_md1.tsv
# SCOPe 2.24M turbo (~25 s), compare with work/bench/ref_rtx5070ti/scope_avs2m_turbo_md0.tsv
build_dev/lolgpu_run ../foldseek ../foldseek/scope/target_db ../foldseek/scope/target_db $P/s.tsv \
   --pairs work/bench/scope_avs2m.tsv --turbo --multidomain 0
# AFDB q100 turbo (~22 s incl. load), compare with work/bench/ref_rtx5070ti/afdb_q100_turbo_md1.tsv
cd work/afdb && ../../build_dev/lolgpu_run ../../../foldseek db/queryDB db/tsub $P/a.tsv --pairs qt_q100.tsv --multidomain 1 --turbo
```
