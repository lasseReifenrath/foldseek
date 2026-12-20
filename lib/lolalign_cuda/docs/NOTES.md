# Working notes

Companion to `docs/PLAN.md` (the implementation spec). This file records what was learned while
implementing: CPU quirks that matter for parity (beyond those listed in the plan), design
decisions, and measured results.

Foldseek reference revision: branch `LoLalign_clustering_clean` @ `6cdf73e7` **plus uncommitted
local changes in `src/strucclustutils/tmalign.cpp`** (start-anchor length: `sal = 1` for
`queryLen <= 15` or `targetLen <= 15`, `0` for `targetLen < 4`, otherwise 3). Golden dumps must be
produced from the same tree.

---

## 1. Additional CPU quirks (parity-critical, not in PLAN.md)

> **Status (2026-10-02): Q1, Q2, Q3, Q6, the seed `seqDist` precedence bug and the seed
> out-of-bounds access (no candidate found -> maxIndexX = maxIndexY = 0) are fixed in
> `foldseek/src/strucclustutils/LoLAlign.cpp` and in the GPU port (see section 12). The text below
> describes the original behaviour.

### Q1 — `lolMatrix` never sees an anchor at index 0, and can pair anchors wrongly
`LoLAlign::lolMatrix` walks the status-2 anchors with

```cpp
int anchorQ = 0, anchorT = 0;
for (int i = 0; i < anchorLength; i++) {
    for (int aq = anchorQ + 1; aq < queryLen; aq++)  if (anchorQuery[aq] == 2) { anchorQ = aq; break; }
    for (int at = anchorT + 1; at < targetLen; at++) if (anchorTarget[at] == 2) { anchorT = at; break; }
    ...
```

The search starts at `anchorQ + 1 = 1`, so a new anchor at query position 0 (or target position 0)
is skipped. Consequences, all deterministic and to be replicated:
- if both the query and target anchor lists start at 0, the first pair is dropped and the last pair
  is applied twice (the final iteration finds nothing new and reuses the previous `anchorQ/anchorT`);
- if only one side starts at 0 (e.g. query anchor 0 paired with target anchor 5), the two lists are
  shifted against each other: query anchor k+1 is paired with target anchor k, and the last
  target anchor is reused.

Anchors at index 0 are common (refinement anchors in the first row/column, seed diagonals with
`maxIndexX == sal`). The GPU LoL update must enumerate anchors with exactly this two-cursor walk.

### Q2 — `newAnchorLength[0] = 0` resets slot 0, not the current seed
Inside the refinement loop (after converting status 2 → 1) the code does `newAnchorLength[0] = 0;`
regardless of which seed slot is being refined. Seeding left `newAnchorLength[s] = 2*sal + 1` for
every candidate slot `s`. If slot 0 (the candidate found by the very first P scan, typically the
global maximum) is among the `refineSeeds` best but is **not** refined first, then by the time it
is refined its `newAnchorLength[0]` is 0, so iteration 0 of its refinement adds **no** LoL
contributions (the LoL matrix stays zero; min/max LoL row bounds come from the previous seed since
they are not reset between seeds). Its seed anchors still shape the rectangles.

### Q3 — seed scan bounds differ by direction
Even iterations scan `i in [sal, Q - sal)`, `j in [sal, T - sal)` ascending with `>=`; odd
iterations scan `i in (sal, Q - sal - 1]`, `j in (sal, T - sal - 1]` descending with `>` — i.e.
row `sal` and column `sal` are excluded in the descending scan. (The plan mentions the tie-break
difference; the bound difference matters too.) The early-exit `maxScore >= fwbw.maxP` uses the
FwBw maxP over the whole matrix, including cells already zeroed by `alignStartAnchors`
(`fwbw.maxP` is not updated by the zeroing).

### Q4 — CPU FwBw numerics
- `simdf32_exp` saturates: `exp(x) = +inf` for `x >= 87.3`, `0` for `x <= -87.3`. The GPU uses the
  same rule (`cpuLikeExp`) so the `maxP == 0` temperature-retry triggers under the same conditions.
- The CPU stores `log ZM` per cell and uses polynomial `exp/log`; its posteriors are only accurate
  to ~1e-3 near P = 1 (P values up to 1.0011 observed; worst |P_cpu - P_exact| = 2.1e-2 on the
  judged synthetic set). Blocklen 16 vs 32 differ by up to ~5e-3. This is the dominant source of
  `P > maxP - 0.1` threshold flips, not the GPU.
- Block-boundary initialisation uses `FLT_MIN_EXP` (= -125) as log(0). When the cumulative row
  scale of a block becomes very negative, `exp(-125 - current_max)` is no longer 0 and spurious mass
  enters. Observed: 300x40 "refine-like" matrix with seed parameters -> CPU maxP 0.0047, exact
  0.9992 (GPU 0.9992).
- Within one block (16 columns) the CPU recurrence is linear float: if the dynamic range of the
  true values inside a block row exceeds ~e^87 the small cells underflow and errors propagate along
  steep high-scoring bands (synthetic 1500x900 band with S/T ~ 30: CPU error 104, i.e. garbage).

---

## 2. GPU FwBw (M1) design

`include/lolcuda/fwbw_device.cuh`, batched host API in `include/lolcuda/fwbw_batch.h`.

- Same model as `FwBwAligner` (local, M/E/F, affine), not the same scaling scheme.
- A rectangle is padded to `Cp = nChunks * 32 * K` columns; lane `l` owns `K` consecutive columns
  of a 32*K-wide chunk; rows run sequentially; the E recurrence is a 5-step warp scan of affine maps
  (handles ge = 0 as a plain prefix sum). Chunks pass per-row boundary values (`M+E+F` of the last
  column for the next diagonal, the E carry) through a small buffer, like the CPU's column blocks.
- Scaling: every (row, lane-segment) carries an integer power-of-two scale `s >= 0`. Never scaling
  below 0 is safe because every ZM gets the local-start `+1`; values far below it cannot matter.
  All rescaling is exponent arithmetic (no log/exp per cell). One `exp` per cell per pass.
- Backward = the same code on reversed coordinates; with the padding the backward lane segments
  mirror the forward ones exactly, so the posterior is computed in the backward pass from the
  stored forward mantissas: `P = fm * q * 2^(fs + wb - zExp - log2(zMant))` where `q` is the
  backward `diag + 1` term (the `exp(S)` factor cancels — no division). The integer part of the
  exponent is kept exact; using a float `log2 Z` (~1e4..1e5) cost ~1e-3 relative accuracy.
- Posteriors go to a `Sink` functor (M1: dense matrix; later: per-row top-2 for anchor selection).
- Two drivers: one warp per rectangle (`fwbwWarp`), or a CTA whose warps process chunks as a
  pipelined wavefront (block-scope acquire/release progress counters). With many jobs in flight
  the warp kernel is ~5x faster; the CTA kernel only helps for a handful of big rectangles.
- `K` (columns per lane, <= 8) trades speed for scaling granularity. K = 8 segments are still finer
  than the CPU's 16-column blocks, so the GPU is never worse than the CPU on dynamic range. K = 2
  also handles the synthetic 1500x900 steep band exactly, at ~2.6x lower throughput.

### Validation (tests/test_fwbw.cpp)

216 cases: 18 sizes (1x1 ... 1500x900, 200x2100) x 6 score kinds x 2 parameter sets
(seed: go=-6, ge=-3, T=2; refinement: go=-1.5, ge=0, T=4). Arbiter: double-precision log-space
forward-backward (`tests/exact_ref.h`).

| | judged cases |
|---|---|
| worst \|P_gpu - P_exact\| | 2.7e-6 |
| worst \|P_cpu16 - P_exact\| | 2.1e-2 |
| worst \|P_warp - P_cta\| | 3.6e-7 |

Not judged: "extreme" inputs (S/T up to 80, both implementations overflow) and cases where the CPU
itself is off by > 0.05 (Q4).

### Performance (RTX 5070 Ti, CUDA 12.6, compute_90 PTX JIT; forward+backward+posterior, P not written)

| size | jobs | K=2 | K=4 | K=8 |
|---|---|---|---|---|
| 150x150 | 16384 | 20 Gcell/s | 26 Gcell/s | 46 Gcell/s |
| 500x500 | 4096 | 21 | 37 | 51 |
| 1000x1000 | 1024 | 21 | 36 | 55 |

CPU reference (1 core, blocklen 16): ~7.8 ns/cell -> ~430x one core at K=8.
At K=8 the kernel is DRAM-bound on the fp32 forward buffer (~16 B/cell, ~880 GB/s of 896).
Next performance steps (M6): keep the forward buffer in shared memory / L2 for small rectangles,
fp16 mantissas, fewer score reloads.

---

## 3. Full pipeline (M2–M4) and bit-exact parity mode

- `src/lolalign_kernel.cu`: one warp per (query, target) pair runs all of `LoLAlign::align()`:
  distances, S0, seed FwBw, 10 candidate seeds (row summaries reproduce the CPU scan tie-breaks
  and early exit), diagonal rescoring (incl. the precedence bug), refinement with the exact
  `calcGap`/anchor-walk semantics (Q1, Q2), temperature retry (Q6), anchor selection, multi-domain
  slot copies, final slot scoring. Host builds the CIGAR/record (`finalizeRecord`).
- CPU reference harness (`lolref_run`) built from the Foldseek tree reproduces the production
  `easy-search --alignment-type 3` output on all 900 example pairs.
- `--parity`: the GPU uses a bit-exact single-thread emulation of `FwBwAligner`
  (`include/lolcuda/fwbw_cpuexact.h`) instead of the fast warp FwBw. Result on foldseek/example
  all-vs-all: **900/900 pairs bit-identical** to the CPU (eval to 9 digits, CIGAR, positions).
  This validates the port logic independently of FwBw rounding.
- Float parity details that were necessary:
  - g++ contracts a*b+c into FMAs for C++ even with `-std=c++1y` (`-ffp-contract=fast` is only off
    by default for ISO C). Contraction on/off alone changes 15/900 CPU results. Contraction sites
    were pinned down empirically: scalar MLP `fma(d,w1,s*w0)`, distances `fma(dz,dz,fma(dx,dx,dy*dy))`,
    FwBw ZF `fma(zf,ge,zm*go)`, ZE fused (`test_fwbw_exact --sweep`).
  - Scalar `exp/log` in Fwbw.cpp resolve to glibc `expf/logf`, which differ from double-rounded
    results on ~1e-4 of inputs. `include/lolcuda/glibc_mathf.h` ports them with tables extracted
    from libm (glibc 2.39), exhaustively verified over all 2^32 inputs (2 hard cases hard-coded).
- Upstream issue Q5: `tmalign.cpp` sizes LoLAlign with `getMaxSeqLen()+1` but passes `maxTLen`
  rounded up to the block length; `align()` clears anchor rows up to that length -> heap overflow
  by up to blocklen-1 ints (seen under ASan in the harness; masked by allocator padding in practice).
- Fast mode (warp FwBw, more accurate than the CPU): 748/900 pairs identical to the CPU, the rest
  differ mostly by a few residues; self-hits are decided by P ties at ~1.0, i.e. by rounding noise.

### Overflow checks in the fast forward-backward

The CPU has no explicit checks; it only signals failure through `maxP == 0`, which happens when
NaN/inf propagation leaves no valid P (LoLAlign then retries the rectangle with T += 2 up to
T > 30; the seed pass has no retry in this code version). Parity mode reproduces that exactly.
The fast GPU forward-backward flags a call (`FwBwFlag`, any flag forces maxP = 0 -> same retry):

| flag | condition |
|---|---|
| 1 NaN | NaN anywhere in M/E/F (tested explicitly; `fmaxf` would drop it) |
| 2 huge | recurrence value >= 1e38 or inf (e.g. exp(S/T) saturated at S/T >= 87.3) |
| 4 Z | partition function zero or not finite |
| 8 P non-finite | posterior inf/NaN (lane segment dynamic range beyond float) |
| 16 P > 1 | posterior > 1 + 1e-3 (same cause, milder; fast FwBw is accurate to ~1e-6) |

`lolgpu_run` reports flagged calls/pairs. foldseek/example all-vs-all: 0 of 173,028 calls
flagged. The synthetic steep band (1500x900, S/T ~ 30) is now flagged (maxP 0 instead of inf).

## 4. Warp-parallel bit-exact forward-backward (default)

`include/lolcuda/fwbw_cpuexact_par.cuh`. One warp = two 16-lane groups; a group owns one 16-column
block of the CPU code (lane c = column c+1 = SIMD lane c%8 of vector c/8), so every per-column
operation runs in the CPU's order. Cross-column steps are reproduced with shuffles in CPU order (ZM
row max per SIMD lane then hmax8; ZE prefix sums with shifts 1/2/4 inside each 8-lane vector plus
the vector-0 carry). Groups process blocks g, g+2, ... as a wavefront (block b may do row i once
block b-1 finished row i+1, because it reads b-1's zInit of rows i and i+1). sum_exp keeps the eight
sequential CPU lane sums (staged through shared memory). Max reductions are order-independent
without NaN; if a NaN/+inf shows up in the log matrix or the posteriors the rectangle is redone
with the serial emulation, so NaN propagation matches as well.

Validation:
- `test_fwbw_exact_gpu`: 252 matrices (incl. overflow cases), 6.6 M cells, serial and warp modes:
  0 mismatches vs the CPU FwBwAligner (NaN-vs-NaN with different sign/payload not counted; those
  behave identically in every comparison).
- foldseek/example all-vs-all: exact mode 0/900 pairs differ from the CPU.

Speed on the 900 example pairs (RTX 5070 Ti; first run after a rebuild pays the PTX JIT):

| mode | pairs/s |
|---|---|
| exact (default) | ~3,850 |
| fast | ~9,200 |
| serial exact | ~520 |
| CPU, 1 thread | ~350 |

(The earlier "150-190 pairs/s" figures for fast mode included the PTX JIT of the first launch.)
900 pairs give only 900 warps, i.e. the GPU is far from full; larger batches will scale further.

## 5. SCOPe40 check (foldseek/scope/target_db, 1000 random queries x their prefilter hits)

581,054 pairs (scope/allvsall_pref, self hits removed), sensitivity up to the first FP
(`scripts/scop_bench.py`):

| run | family | superfamily | fold | identical to CPU | time |
|---|---|---|---|---|---|
| CPU, 24 threads | 0.8508 | 0.6011 | 0.1652 | - | 257 s |
| GPU exact | 0.8508 | 0.6011 | 0.1652 | 581,054 (100%) | 206 s |
| GPU fast | 0.8494 | 0.5984 | 0.1647 | 397,514 (68.4%) | 68 s |

Bug found by this run: with maxP = inf (overflowed rectangle) the CPU's `P > maxP - 0.1` selects
nothing; the float rewrite `P >= thrF` selected P = inf cells. Fixed (thr = inf -> NaN threshold).

### Why fast mode differs, and the hybrid mode

Trace comparison on 2,000 SCOPe40 pairs (644 with different output): 642 diverge at the very first
forward-backward (seed pass over the full matrix), 2 at the seed position. For homologous pairs many
cells along the core have P ~ 1; the seed is the largest one, so the CPU's rounding noise (~1e-3,
it reports P = 1.00009) decides between near-ties. Fast mode (error ~1e-7) picks a different, equally
valid seed and the refinement converges to a slightly different alignment. The refinement threshold
(P > maxP - 0.1) is far less sensitive.

Hybrid mode (`--hybrid`): exact forward-backward for the seed pass, fast for refinement.

| run (581,054 SCOPe40 pairs) | family | superfamily | fold | identical to CPU | time |
|---|---|---|---|---|---|
| GPU exact | 0.8508 | 0.6011 | 0.1652 | 100% | 206 s |
| GPU hybrid | 0.8508 | 0.6013 | 0.1654 | 99.0% | 74 s |
| GPU fast | 0.8494 | 0.5984 | 0.1647 | 68.4% | 68 s |

## 6. Experiment: systolic forward-backward (CUDASW4 / gpuPairHMM layout) — not adopted

`include/lolcuda/fwbw_systolic.cuh`, microbenchmark `bench_variants`. Lane t of a 4/8/16/32-lane group
works on row (step - t) with K columns in registers; 4 shuffles per step replace the per-row warp
scan of the E recurrence; forward values are stored in production ("skewed") order so that both
passes access contiguous memory. Accuracy identical (~1e-6 vs. the double arbiter).

Isolated speed (refinement parameters, P not written, Gcell/s, warp scan -> systolic):
5x5 3.3 -> 18.5, 12x20 13.1 -> 38.5, 30x30 20.7 -> 38.2, 60x60 32.7 -> 43.8, 100x120 43.2 -> 45.4,
150x150 43.9 -> 21.2, 300x300 40.7 -> 18.9, 500x500 40.1 -> 39.2. For wide rectangles every lane
reads its scores from a different row each step (uncoalesced); CUDASW4 avoids this because its
scores come from a small substitution table, ours is a dense per-pair matrix. Writing the full
posterior matrix in skewed order costs another ~30%.

In the full pipeline (SCOPe40 581k pairs, hybrid) it was slower for every threshold (kernel
72 s -> 77..86 s): per pair and iteration there are only a few narrow rectangles of different
sizes, so packed groups idle/diverge, and the extra template instances raised the megakernel
from 128 to 168 registers. Kept as an experiment, not used by the pipeline.

## 7. Phase profile and posterior candidates

`LOLGPU_PROFILE=1 lolgpu_run` now also reports cycles per phase. SCOPe40 sample (581k pairs), hybrid:
setup 1.9%, seed FwBw (exact) 13.2%, seed candidates 1.9%, LoL update 23.0%, refinement FwBw 44.1%,
anchor selection 10.2%, bookkeeping 2.8%, final scoring 2.9%.

Refinement in fast/hybrid mode no longer writes the dense posterior matrix: the sink keeps the cells
with P > 0.4 per row (the selection threshold maxP - 0.1 is always >= 0.4 and a row's posteriors sum
to <= 1, so at most two cells per row qualify); selection checks those candidates in column order.
Same results (hybrid 99.00% identical to the CPU, exact mode unchanged), selection 10.2% -> 3.8%,
kernel 72.5 s -> 69.1 s. Capping the kernel at 128 registers (launch bounds) was slower (70.7 s).

## 8. LoL update: shared-memory staging

The anchors contributing to a LoL row (query distance > 0) are staged per row in shared memory in
batches of 64 (target offset, query distance, s*w1[0][k]); each lane updates two columns per pass
(two independent accumulation chains), and the per-cell operation order is unchanged (exact mode
still bit-identical on foldseek/example, hybrid output unchanged). SCOPe40 sample: LoL update
25.5% -> 17.2% of warp time, total warp time 63.8k -> 41.5k warp-seconds, but kernel wall time
unchanged (~70 s): average resident warps dropped 10.6 -> 8.4 per SM, i.e. the run is now limited
by scheduling (waves that end with their slowest pair, cudaMalloc/cudaFree between waves).

## 9. Persistent kernel with a scratch ring buffer

Waves (scratch for a batch of pairs, launch, wait for the slowest pair, free) are replaced by one
persistent launch: warps take pairs (longest first) from an atomic counter. Scratch comes from one
ring buffer (default 60% of the free device memory); the host assigns regions in processing order
and records, per pair, exactly which earlier pairs' regions it overwrites (interval map; remainders
of partially overwritten regions stay live). A warp waits only for those pairs. Verified with rings
of 20 MB-11 GB: foldseek/example exact output identical in all cases.

SCOPe40 sample (581,054 pairs), before -> after (kernel wall time):

| mode | before | after | pairs/s | identical to CPU |
|---|---|---|---|---|
| exact | 206 s | 132 s | 4,310 | 100% (581,054) |
| hybrid | 72 s | 54.6 s | 10,085 | 99.0% |
| fast | 66 s | 45.7 s | 11,925 | 68% |

CPU (lolref, 24 threads, 7900X): 257 s (2,260 pairs/s); real foldseek is ~7% faster on the same pairs.
A 128-register cap (launch bounds) is still slower (spills).

## 10. Restructure attempt: phase-batched pipeline (`--batched`), not adopted

Refactor (kept): the megakernel is now a sequence of phase functions on a per-pair state
(`phaseSetup`, `phaseSeed`, `phasePrepare`, `phaseFwbwSequential`, `phaseSelect`, `phaseAdvance`,
`phaseFinal`); exact mode still 0 / 581,054 different from the CPU (SCOPe40 sample).

Profiling motivation: in refinement, rectangles <= 32 columns are 84% of the FwBw calls and 14% of
the cells but 42% of the FwBw time (per-call overhead).

Batched pipeline (opt-in): all pairs of a batch advance phase by phase; each refinement round runs
prepare (LoL update, rectangles, task queue) -> FwBw over the rectangles of all pairs, bucketed by
width (packed systolic groups of 4/8/16 lanes for <= 128 columns, one warp per wider rectangle,
bit-exact warp for exact mode) -> finish (CPU-order replay of maxP / restart rule, selection,
advance) -> next round with the remaining pairs.

Results (hybrid unless noted):
- SCOPe40 sample 581k pairs: 151 s vs 52 s megakernel (98.98% identical to the CPU).
- 100k pairs: 2,359 rounds, because memory limits a batch to ~1.5-2k pairs (0.5-1.2 MB scratch per
  pair). Every round waits for its slowest task (a rectangle needs R sequential steps), 5-7 launches
  per round -> the critical path, not the arithmetic, sets the speed.
- Packed systolic groups were slower than one warp per rectangle in the pipeline as well
  (100k pairs: FwBw 16.3 s vs 6.9 s with all rectangles on whole warps): rectangle heights vary
  within a warp and the per-task overhead dominates.
- Even with large batches (107k small pairs, Q*T <= 15000, 18k pairs per batch, 457 rounds) the
  batched pipeline only matched the megakernel (2.19 s vs 2.11 s).
- Exact mode in the batched pipeline differs from the CPU in 181 / 581,054 pairs (not chased).

Conclusion: the megakernel's independent per-pair warps hide the latency of the long sequential
chains better than phase barriers do. Remaining levers are within the megakernel: occupancy
(128 registers + 2 KB stack -> ~12-16 warps/SM), the per-call overhead of tiny rectangles, and the
serial lane-0 sections.
Debug switches: LOLGPU_ROUNDS=1 (per-round log), LOL_FORCE_WARP=1 (no packed groups).

## 11. Profile-guided megakernel tuning (CUDA 12.9, RTX 5070 Ti, sm_120)

Kernel time on the SCOPe40 sample (581,054 pairs):

| step | exact | hybrid |
|---|---|---|
| persistent kernel (section 9) | 132 s | 54.6 s |
| exact-emulation `Consts` in shared memory, `kMaxS0` 1024 (128 regs) | 91.3 s | 45.5 s |
| fast FwBw K <= 2 in the megakernel, `__launch_bounds__(128, 6)` (80 regs) | 83.4 s | 39.6 s |
| flattened LoL update, 4.7 KB shared/block, L1-preferring carveout | 78.2 s | 34.7 s |
| ge = 0 specialisation of the E scan (60k subset: 2.82 -> 2.68 s) | | ~33 s |

Exact mode stayed bit-identical to the CPU on all pairs after every step; hybrid stays at 99.00%
identical lines. The finer K also removed the 27 overflow-flagged FwBw calls.

Findings:
- The kernel is bound by the memory system, not by issue slots. `nvidia-smi dmon` shows the DRAM
  controller ~50% busy; throughput vs residency saturates (1/2/3/4 blocks per SM: 5.5k / 8.6k /
  10.6k / 11.8k pairs/s) while DRAM utilisation grows proportionally. Per-pair warp time with ~1
  warp/SM is 39 ms vs 80 ms at full load: contention costs 2x, the rest is latency of the sequential
  chains.
- Coalescing alone does not help (staged score loads, lane-interleaved fwd layout: both slower):
  they cut L1->L2 sector requests but not unique bytes.
- L1 capacity helps: the default carveout chose the largest shared configuration (~28 KB L1 for 24
  warps). With 4.7 KB shared per block and the smallest carveout that keeps full occupancy: -8%.
- More warps only help when they do not add memory traffic: 72 / 64 registers (7 / 8 blocks) spill
  and are slower than 80.
- Work per pair (hybrid, 60k subset): 66 refinement iterations, 458 refine FwBw calls (avg 17 x 47
  cells), 768k LoL MLP evaluations (4.4 new anchors per iteration, 2.2 contributing per cell).
  70% of FwBw calls have C <= 16 but wide rectangles (C > 32) take 65% of the FwBw cycles
  (20k cycles per row vs 6.6k): cost scales with the bytes touched.
- Not adopted: prefetching the next row's loads in `fwbwPass` (refine -4.5%, other phases slower),
  hoisting the LoL anchor loads (more traffic, slower overall), packing narrow rectangles of one
  iteration into 8/16-lane groups (lockstep saves only 36% of the row steps and each step got 40%
  more expensive), exact reciprocal for power-of-two T (no change).

Tools: `LOLGPU_PROFILE=1` (phase split), `LOL_STATS` compile switch (work counters),
`LOLGPU_BLOCKS_PER_SM`, `LOLGPU_THREADS`, `LOLGPU_CARVEOUT` (residency / L1 experiments).

Nsight Compute on the tuned build (20k-pair subset, hybrid, full residency):
- DRAM 27.6% of peak (243 GB/s), L2 hit 61%, L1 hit 67%, issue 0.41 per scheduler with 5.6
  active / 0.58 eligible warps: latency-bound, not bandwidth-bound.
- Stalls per issued instruction: long scoreboard 5.8, wait 2.8, no instruction 1.1, sleeping 1.0,
  branch resolving 0.9 (of 13.7 cycles).
- Local loads: 40% from fast-FwBw spills at the 80-register cap, 23% from calcGap's int[4] (now
  scalars; neutral in time).
- Tried without gain: placing ring regions by a predicted warp schedule (the dependency sleeps
  cost < 2% of warp capacity), one megakernel instantiation per FwBw mode (smaller code, same
  speed).
Remaining levers are structural: fewer dependent global round trips per FwBw row (keep rectangle
data on chip), more independent work per warp.

CUDASW++4.0-style streaming in the systolic variant (bench_variants, 1 warp-group per job):
CUDASW never loads per cell inside its loop (subject residues in registers, query residues as
char4 streamed through a shuffle conveyor and reloaded every 32 steps, boundary H/E stored in
batches). The transferable part, issuing the next U steps' loads (scores, forward mantissas and
scales) into registers before computing the current U steps, is now in sysPass
(LOL_SYS_PREFETCH, U = 4 / 2 / 1 for K <= 2 / 4 / larger): 17x47 23.8 -> 29.1 Gcells/s,
500x500 25.7 -> 29.7. The row-synchronous scan stays faster at every shape (17x47: 33.9; 60x60:
40.4 vs best systolic 30.0; 100x120: 51.1 vs 25.3): a G-lane wavefront needs R + G - 1 steps
for R rows, and refinement rectangles average 17 rows, so fill/drain dominates. Not adopted for
the megakernel. L1 prefetch hints in the scan (1-4 rows ahead) were time-neutral.

Pruning / reuse studies (hybrid, 60k-pair subset; instrumentation not committed):
- Wide rectangles (C > 32): 59% of their FwBw calls (44% of their cells) add no anchor, but their
  maxP feeds the global threshold. They supply 1/3 of all anchors, and those are not tightly
  banded: within +-4 / 8 / 16 / 32 of the corner diagonals 66 / 77 / 89 / 97% (P > 0.4
  candidates: 58 / 72 / 86 / 96%). A band would lose 3-11% of these anchors and shift Z inside
  the band: not adopted.
- Exact reuse of a rectangle's FwBw across iterations (same bounds, no LoL row changed):
  same bounds 65% of calls / 45% of cells, but also unchanged only 15% / 3.1% (every new anchor
  updates all rows within the distance cutoff). Not worth it.
- Register-resident FwBw for small rectangles (C <= 32, R <= RMAX; forward exp(S/T), mantissas
  and scales kept in registers, backward takes them by shuffle; bit-identical output): RMAX 16:
  3.00 s, 8: 2.78 s, 4: 2.69 s vs 2.68 s baseline (60k subset). Small rectangles are bound by the
  per-row dependent chain (scan, rescale), not by their memory traffic; the unrolled rows add code
  (icache) and spills. Not adopted.

SCOPe40 all-vs-all after the prefilter (6,771,884 pairs, 11,085 queries; RTX 5070 Ti):

| run | wall | pairs/s | family | superfam | fold | identical to CPU |
|---|---|---|---|---|---|---|
| CPU lolref, 24 threads | 3050 s | 2,220 | 0.8710 | 0.6261 | 0.1626 | 100% |
| hybrid, before section 11 | 883 s | 7,671 | 0.8710 | 0.6262 | 0.1626 | 99.00% |
| hybrid, current | 414 s | 16,419 | 0.8710 | 0.6262 | 0.1626 | 99.00% |
| fast, current | 373 s | 18,243 | 0.8704 | 0.6246 | 0.1621 | 68.29% |

Fast mode flags 20,235 seed FwBw calls (20,198 pairs; steep seed scores at T = 2), which fall back
to the CPU's temperature retry; hybrid runs the seed with the exact emulation (66 flagged calls).

Single-domain mode (`--multidomain 0`, as the earlier lolalign_analysis results), hybrid,
foldseek/scope/bench.noselfhit.awk (3,566 scored queries; ROC1):

| run | pairs | wall | pairs/s | family | superfam | fold |
|---|---|---|---|---|---|---|
| all-vs-all, no prefilter | 125,686,521 | 3425 s | 36,704 | 0.9132 | 0.6947 | 0.2266 |
| old CPU allvsall_lol.rocx (May 2025) | | | | 0.9157 | 0.6990 | 0.2245 |
| prefilter (same allvsall_pref pairs) | 6,771,884 | 328 s | | 0.8902 | 0.6626 | 0.2125 |
| old CPU allvsall_lolpref.rocx (Jun 2025) | | | | 0.8897 | 0.6626 | 0.2101 |

Multi-domain (default) on the prefilter pairs with the same awk: CPU 0.8707 / 0.6277 / 0.1772,
hybrid 0.8708 / 0.6279 / 0.1771.

## 12. LoL-align bug fixes (CPU and GPU)

Fixed in `foldseek/src/strucclustutils/LoLAlign.cpp/.h` and in `src/lolalign_kernel.cu`
(exact mode bit-identical to the fixed CPU):
- Q1: `lolMatrix` takes the new anchors as (query, target) pairs: recorded by the anchor selection,
  or, for the seed diagonal, the k-th new query with the k-th new target position from index 0.
- Q2: `newAnchorLength[startAnchor] = 0` (was slot 0: a seed in slot 0 refined later lost its
  seed anchors in the first LoL update).
- Q3: the descending seed scan covers the same rows/columns as the ascending one.
- Q6: a temperature retry calls `resetParams`, so the gap terms follow the temperature.
- Seed diagonal scoring: sequence separation `(maxIndexX + i) - (startRow + j)` (was
  `maxIndexX + i - startRow + j`).
- Seed with no candidate (all P = 0): rows/columns outside the matrices are skipped in the
  diagonal scoring and in `alignStartAnchors` (was an out-of-bounds read and heap write).

Effect (single-domain hybrid, prefilter pairs, bench.noselfhit.awk; measured with per-fix switches
before the fixes were made the default):

| fixes | family | superfam | fold |
|---|---|---|---|
| none | 0.8902 | 0.6626 | 0.2125 |
| Q1 pairing | 0.8901 | 0.6635 | 0.2118 |
| seed seqDist | 0.8916 | 0.6628 | 0.2147 |
| Q2 | 0.8909 | 0.6665 | 0.2160 |
| seed seqDist + Q2 | 0.8925 | 0.6674 | 0.2171 |
| all (incl. Q6; Q3 not in this run) | 0.8922 | 0.6679 | 0.2176 |

Q2 mostly rescues pairs whose alignment had collapsed (LoL score jumps of > 0.1 are 2.5-3x more
frequent for superfamily/fold pairs than for false positives).

## 13. Where the FwBw time goes (single-domain hybrid, after the row-scale scan)

Measured in place with clock64 per call, 1 block/SM (no contention), SCOPe40 60k subset:
- row-scale path (C <= 64): 99% of the calls, 23% of the refinement FwBw time, 1,309 cycles per
  row step (isolated benchmark: ~1,500 incl. launch);
- segment path for C > 64: 11% of the calls, 71% of the time (65-128: 26%, 129-256: 33%,
  > 256: 12%), ~3,000-3,650 cycles per row step and chunk, chunks one after the other.
- Per pair ~40 ms (115 M cycles) at ~1 warp per scheduler; throughput is roughly warps / per-pair
  latency and saturates at 24-31 warps/SM.

Tried for the wide rectangles, not adopted: row-scale single chunks with K = 4 / 8 (fallback rates
9% / 25% because one scale per row cannot hold both ends of a wide row; with a tighter precision
bound fewer fallbacks but agreement with the CPU drops to 98.9% / 96.0%, and no speed gain),
tighter renormalisation windows (more fallbacks), `__noinline__` FwBw drivers (call overhead,
slower), per-warp shared `Ctx` (stack 1,656 -> 1,088 B, same speed), 7 / 8 blocks per SM (same
speed). Kept: one-row-ahead register prefetch in the row-scale pass and copying the FwBw constants
into registers (+1.7%, bit-identical output).

LoL update experiments (single-domain hybrid, 60k subset; 2.08 s baseline), none adopted:
- 4 / 8 cells per lane: 2.14 / 2.35 s; software-pipelined anchor loads: 2.13 s;
- lanes over columns with dt in registers and dq / seqDist uniform per row: 2.36 s;
- independent anchor contributions summed afterwards (fast modes only): 2.12 s;
- fp16 copies of dq / dt (fast modes): LoL phase -8% but setup cost the same (2.085 s), and only
  89.8% of the outputs identical to the CPU (99.2% before).
The MLP loop is 80% of the LoL update; its stalls are mostly the dq / dt loads, but neither more
independent work per lane nor a smaller footprint shortened it.

## 14. Fast mode with exact seed fallback (single-domain, all bug fixes)

Source-level profile of the current build (ncu, no sudo needed any more): in single-domain hybrid the
exact seed emulation is the largest single block (fwbw_cpuexact* + glibc_mathf ~32% of the stall
samples on 2k pairs, ~18-21% of the time on 60k). Fast mode replaces it by the fast FwBw; its only
problem were overflowing seed calls (flags, maxP = 0). Fast mode now recomputes a flagged seed
FwBw with the exact emulation (~0.3% of the pairs).

SCOPe40 prefilter pairs (6,771,884), bench.noselfhit.awk:

| mode | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| hybrid | 0.8922 | 0.6679 | 0.2176 | 20,604 |
| fast, no fallback | 0.8922 | 0.6680 | 0.2174 | 24,632 |
| fast + exact seed fallback | 0.8926 | 0.6689 | 0.2177 | 23,809 |

Fast mode is only ~71% identical to the CPU per line (seed choices among near-ties of the CPU's
~1e-3-accurate posteriors), but its sensitivity matches; it is the recommended mode for searches.
Also tried: L1 eviction hints in the LoL update (evict-first LoL cells, evict-last dq/dt): no change.

## 15. Memory footprint reduction (fast mode, single-domain, 60k subset)

| variant | kernel |
|---|---|
| baseline | 1.881 / 1.909 s |
| + LoL update skips rows without a contributing anchor (exact, bit-identical) | 1.799 / 1.853 s (-3%) |
| + refinement LoL matrix in fp16 (fp32 arithmetic) | 1.849 / 1.842 s |
| + forward mantissas in bf16 | 1.870 / 1.874 s |

Halving the bytes of the LoL matrix and of the forward buffer does not help (conversions cost what
the smaller loads save), consistent with DRAM at ~28% of peak: the footprint is not the limit.
uint8 distances were not tried: dq/dt rows are only ~8 KB per iteration and the network output is
linear in the distance difference (no saturation), so 0.1 A steps would perturb contributions by up
to ~0.04. Kept: the row skipping. The full fast all-vs-all run was stopped at 42% (~43k pairs/s).

## 16. Algorithm changes for speed (fast mode, single-domain, bench.noselfhit.awk)

Prefilter pairs (6,771,884):

| variant | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| baseline (3 refined seeds, global threshold maxP - 0.1) | 0.8926 | 0.6689 | 0.2177 | 25,091 |
| `--refine-seeds 2` | 0.8918 | 0.6626 | 0.2139 | 31,871 |
| `--refine-seeds 1` | 0.8846 | 0.6430 | 0.2001 | 44,410 |
| per-rectangle threshold (LOLGPU_SEL_MODE=1), margin 0.1 | 0.8924 | 0.6679 | 0.2163 | 30,185 |
| global threshold, margin 0.2 (LOLGPU_SEL_MARGIN=0.2) | 0.8928 | 0.6682 | 0.2158 | 28,810 |
| per-rectangle threshold, margin 0.2 | 0.8924 | 0.6674 | 0.2146 | 32,039 |

Seed statistics (60k subset): the 1st / 2nd / 3rd ranked seed wins in 45 / 30 / 24% of the pairs, and
the LoL score after 3 iterations does not predict the winner (13-27% of seeds at < 20% of the best
earlier score still win) -> early seed pruning is not viable.

Full all-vs-all (125,686,521 pairs), fast + row skipping + per-rectangle threshold (margin 0.1), with
the bug fixes: 0.9169 / 0.7022 / 0.2314 at 50,582 pairs/s (41 min). Reference: hybrid before the bug
fixes 0.9132 / 0.6947 / 0.2266 at 36,704 pairs/s; old CPU allvsall_lol 0.9157 / 0.6990 / 0.2245.
The per-rectangle threshold is an option (default off) until its effect is isolated on the
all-vs-all (needs a fast run without it).

Seed skipping (LOLGPU_SEED_SKIP=f: a seed whose start anchors lie on an earlier seed's final
alignment to >= f is not refined). 60k subset: 25.5% of seeds 2-3 start fully on an earlier
alignment (17% of all refinement iterations), but only 32% of them end with the same score and 28%
beat all earlier seeds (fresh LoL matrix -> different refinement path). Prefilter pairs:

| variant | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| baseline | 0.8926 | 0.6689 | 0.2177 | 25,559 |
| seed skip f = 1.0 | 0.8918 | 0.6656 | 0.2169 | 28,082 |
| seed skip + per-rectangle threshold | 0.8917 | 0.6643 | 0.2141 | 33,259 |

Worse trade-off than the per-rectangle threshold alone; kept as an option (default off).

Zero-row gluing (LOLGPU_GLUE=1, fast modes): LoL rows without any contribution admit no match in
the refinement FwBw, only the vertical gap passes (a block of k such rows costs gap open + (k-1)
extensions, like cutting the rows out and gluing the parts with a gap); such rows need no scores,
exp or scan. 22% of the refinement FwBw cells are in zero rows on the 60k sample (26% in C > 64).

| variant | family | superfam | fold | pairs/s (prefilter) | kernel, 60k sample |
|---|---|---|---|---|---|
| baseline | 0.8926 | 0.6689 | 0.2177 | 25,559 | 1.90 s |
| glue | 0.8925 | 0.6687 | 0.2185 | 25,441 | 1.78 s (-6.5%) |
| per-rectangle threshold | 0.8924 | 0.6679 | 0.2163 | 30,185 | |
| glue + per-rectangle threshold | 0.8924 | 0.6684 | 0.2169 | 30,523 | |

Sensitivity neutral; the speed gain shows on the random sample (mostly unrelated pairs, local
anchors) but not on the prefilter pairs (related pairs, anchors over the whole query).
Iteration cap (LOLGPU_MAX_ITER): not measured; a capped seed exposed a stale-pairs bug (fixed).

Grid compaction (rows without LoL contributions + target columns > 20 A from every anchor of the
seed; each removed block collapsed into one barrier row / column, exact for ge = 0): measured on the
60k sample, 41.6% of the refinement FwBw cells are in such rows/columns and only 8 of 12.3M selected
anchors lie there. But with the barriers the grid keeps 88.7% of its rows and 82.4% of its columns
(the removed area sits in a few large rectangles), the chunk count of wide rectangles is unchanged,
and the FwBw cost follows row steps x chunks, not cells: no speed gain (1.86 s vs 1.82-1.90 s), even
after replacing the serial list build by a warp prefix sum. Not adopted (code not kept).

## 17. Distance to the hardware limits (fast mode, single-domain, 60k sample, ncu)

Kernel 1.82 s (33k pairs/s kernel-only; ncu locks the SM clock to 2.29 GHz, 2.16 s there).

| per pair | measured |
|---|---|
| warp instructions executed | 10.4 M |
| thread instructions | 256 M (24.6 active / 22.0 non-predicated lanes per instruction) |
| DRAM traffic | ~14 MB |
| L2 / L1 traffic | 41 MB / 58 MB |
| load instructions (warp) | 288k global, 167k local (spills = 37% of all loads) |

- Issue: 0.47 instructions per scheduler and cycle (5.9 resident, 0.72 eligible warps per scheduler,
  12.5 cycles per instruction, 4.2 of them L1TEX scoreboard). Occupancy 50% (23.2 warps/SM),
  limited by registers (80) and shared memory.
- DRAM 44% of peak at the locked clock (~52% at the normal clock), L2 36%.
- Ceilings for this instruction / byte count: 100% issue ~77k pairs/s, 100% DRAM ~64k pairs/s.
  The kernel runs at ~45-50% of both; the 600k pairs/s estimate of section 13's discussion counted
  only the useful arithmetic (~42 M thread instructions per pair), 6x below what executes.

Source-level split of the same run (20k pairs, warp instructions): fwbwPass (segment path: wide
rectangles, seed) 36% of the instructions and 37% of the stall samples, fwbwPassU 7%, LoL update
(phasePrepare + MLP + caDist2) ~18%, single-lane code (calcGap, phaseSelect, phaseFinal, lane-0
blocks, atomics, nanosleep) ~12% of the issued instructions at 1-2 active lanes. Opcode mix: only
~17% floating-point math (FFMA/FMUL/FADD/MUFU), ~33% integer and address arithmetic (VIMNMX 7.4%,
ISETP, IADD3, LEA, IMAD), ~15% branches / reconvergence (BRA, BSSY, BSYNC), 8% MOV.
The IEEE division s / T before the exp took its called slow path (with local-memory spills) in ~28%
of the row steps (8% of all stall samples). For power-of-two T (2, 4 and the retry 8, 16, 32) the
passes now multiply by 1/T (exact, outputs byte-identical in fast and hybrid): fast kernel
1.858 -> 1.800 s (-3%). Removing the instructions moved most of the waiting elsewhere.

## 18. Bulk anchor selection (GTalign-style few large rounds; LOLGPU_SEL_MODE=2, fast modes)

The CPU adds per iteration only cells with P >= maxP - 0.1 (greedy, ~4.4 anchors per iteration).
selMode 2 adds every candidate cell above an absolute threshold (LOLGPU_SEL_ABS, default the floor
minus the margin: 0.4 in the first iteration, then 0.6) in one round.

60k prefilter subset (iterations per pair over all seeds, refinement rows, kernel):

| selection | iterations | rows | kernel |
|---|---|---|---|
| maxP - 0.1 (CPU) | 46 | 433 M | 2.36 s |
| per rectangle | 31 | 287 M | 1.99 s |
| bulk >= 0.6 | 22 | 206 M | 1.77 s |
| bulk >= 0.7 | 15 | 157 M | 1.56 s |
| bulk >= 0.8 | 11 | 125 M | 1.45 s |

Prefilter pairs (6.77M, single-domain, bench.noselfhit.awk); baseline fast 0.8926 / 0.6689 / 0.2177
at 25,559 pairs/s:

| variant | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| bulk >= 0.6 | 0.8910 | 0.6636 | 0.2121 | 34,944 |
| bulk >= 0.7 | 0.8907 | 0.6634 | 0.2134 | 40,279 |
| bulk >= 0.8 | 0.8813 | 0.6488 | 0.2024 | 44,968 |
| bulk >= 0.6, max 6 iterations | 0.8911 | 0.6636 | 0.2126 | 37,973 |
| bulk >= 0.7, max 5 iterations | 0.8907 | 0.6620 | 0.2135 | 44,387 |

## 19. Refinement B: DP-free anchoring (LOLGPU_B_ROUNDS, fast modes, default off)

GTalign-style redesign of the refinement loop: per round, LoL update for the new anchors, then inside
the gap rectangles every cell that is the maximum of its row and of its column (by the selection
score) and has L > bTheta becomes a candidate; candidates crossing a higher-scoring one are dropped
(parallel per candidate). All steps are independent per cell / row / column / candidate. After
bRounds rounds (or an empty round) bPolish iterations of the FwBw refinement follow.
Options: LOLGPU_B_SMOOTH (selection score = LoL summed over the diagonal +-w),
LOLGPU_B_GROW (round r admits only cells within g * 2^r of a gap's bounding anchor).

60k prefilter subset, 3 rounds + 2 polish: warp time 3371 -> 941 s (refinement FwBw 45% -> 3.6%),
kernel 2.36 -> 1.02 s (tail of one long pair).

Prefilter pairs (6.77M, single-domain; fast baseline 0.8926 / 0.6689 / 0.2177 at 25.6k pairs/s;
bulk >= 0.7 max 5 iterations 0.8907 / 0.6620 / 0.2135 at 44.4k):

| B variant (rounds, polish, smooth, grow) | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| 3, 2, -, - (theta 0.5 / 1 / 2 identical within 0.001) | 0.8464 | 0.5629 | 0.1409 | 58,074 |
| 5, 2, -, - | 0.8476 | 0.5647 | 0.1406 | 57,964 |
| 3, 0, -, - | 0.8435 | 0.5557 | 0.1345 | 60,744 |
| 5, 4, -, - | 0.8476 | 0.5647 | 0.1405 | 57,489 |
| 5, 2, 3, - | 0.8861 | 0.6402 | 0.1887 | 50,762 |
| 5, 2, 6, - | 0.8881 | 0.6418 | 0.1908 | 49,159 |
| 5, 2, -, 8 | 0.8764 | 0.6140 | 0.1649 | 40,734 |
| 5, 2, 3, 8 | 0.8871 | 0.6455 | 0.1923 | 38,925 |
| 6, 2, 3, 4 | 0.8882 | 0.6431 | 0.1949 | 37,160 |
| 5, 4, 3, 8 | 0.8874 | 0.6468 | 0.1938 | 37,357 |

Row/column maxima pick isolated cells; diagonal smoothing (runs of matches, what the gap penalties of
the FwBw reward) recovers most of the loss, growth a little more at a high speed cost. Still below
bulk selection at equal speed.

Diagonal FwBw (LOLGPU_B_DIAG=1: ungapped local FwBw per gap rectangle, one lane per diagonal,
anchors P > 0.5; 2: mutual best on that posterior). A true alignment with indels is split into
competing diagonals, so per rectangle only one segment wins, rounds stop early (~30 instead of ~47
anchors on strong pairs): 0.7724 / 0.4442 / 0.0758 (P > 0.5), 0.8232 / 0.5095 / 0.0986 (plus L > 2).
B as a scaffold (1 B round, then the FwBw refinement to convergence): 0.8875 / 0.6468 / 0.1919 at
33.6k: early wrong anchors are not undone. Conclusion: the refinement needs the gapped FwBw.
Bug found by review (also in the CPU): when calcGap stops at maxLol it extends the last rectangle to
column T, past anchors below maxLol; B now blocks anchored rows/columns and checks anchor ranks.
In the fast FwBw selection the same rank check (LOLGPU_RANK_FIX=1) changes nothing (0.8926 / 0.6689 /
0.2177).

## 20. Selection schedules (fast, single-domain prefilter pairs)

| variant | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| per rectangle (iterations 0-1), then bulk >= 0.7 (LOLGPU_SEL_SWITCH=2) | 0.8920 | 0.6669 | 0.2172 | 34,117 |
| same, switch after 3 iterations | 0.8914 | 0.6669 | 0.2154 | 33,442 |
| per rectangle + glue + rank fix | 0.8924 | 0.6684 | 0.2169 | 30,416 |
| falling bulk threshold 0.9 - 0.1 * it (floor 0.7) | 0.8291 | 0.5846 | 0.1768 | 50,865 |
| falling bulk threshold 0.95 - 0.05 * it | 0.6519 | 0.4067 | 0.0990 | 58,156 |

The falling thresholds end a seed as soon as an iteration adds nothing (often iteration 0 at 0.9).
Greedy (per rectangle) for the first two iterations fixes the core of the alignment; bulk afterwards.

## 21. Per-structure distance cache, parallel row summary (all modes, byte-identical)

Distance matrices (queries with the 20 A cutoff, targets full) and the query self scores are
computed once per structure (distCacheKernel, 2 x 1.9 GB for SCOPe40 all-vs-all; skipped above 35%
of the free memory or with LOLGPU_DIST_CACHE=0), which also removes Q^2 + T^2 floats from every
pair's scratch. The seed row summary runs one lane per row. 60k sample: fast kernel 1.82 -> 1.64 s,
hybrid 2.01 -> 1.85 s; fast / hybrid outputs byte-identical, exact identical to the CPU references.

## 22. Turbo preset (--turbo = --fast + LolGpuParams::turbo)

Prefilter pairs (6.77M, single-domain, bench.noselfhit.awk), build with the per-structure cache:

| variant | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| fast (unchanged results) | 0.8926 | 0.6689 | 0.2177 | 27,524 |
| per rectangle + glue | 0.8924 | 0.6684 | 0.2169 | 33,370 |
| greedy 2 iterations, then bulk >= 0.7, glue | 0.8921 | 0.6673 | 0.2175 | 36,914 |
| greedy 1 iteration, then bulk >= 0.7, glue | 0.8918 | 0.6668 | 0.2156 | 37,873 |
| **greedy 2, bulk >= 0.7, glue, max 8 iterations per seed (--turbo)** | 0.8926 | 0.6669 | 0.2175 | 38,841 |

--turbo: +41% over fast on the same build (+52% over fast before the cache); family and fold
unchanged, superfamily -0.2 points. Environment variables (LOLGPU_SEL_MODE, ...) still override it.

Full SCOPe40 all-vs-all (125.7M pairs, single-domain), --turbo after the glue fix (ab1e75a):
0.9172 / 0.7015 / 0.2327 at 63,773 pairs/s (1971 s), no anchor-count warnings. Earlier fast +
per-rectangle threshold: 0.9169 / 0.7022 / 0.2314 at 50,582 pairs/s; plain --fast (older build,
stopped at 44%) ~41.9k pairs/s. The two --turbo runs before the fix died with MMU read faults
(Xid 31) after 18M / 45M pairs: with glue, gap rectangles of zero rows gave P = 0, which triggered
up to 14 temperature restarts and the retry break; phaseSelect then read stale candidate columns of
the uncomputed rectangles (prefilter pairs rarely produce such rectangles, unrelated pairs ~1 per
10k pairs).

## 23. LoL update cost (turbo, prefilter 60k subset, per pair)

Refinement FwBw: 277k cells (x2 passes) = 0.55M cell steps. LoL update: 1.32M (anchor, cell)
iterations, of which 716k (54%) contribute (dq > 0, 20 A cutoff): every new anchor updates every cell
of the rows within 20 A in all gap rectangles (~190 anchors x ~3.8k cells), so the update scales
with anchors x cells while the FwBw scales with cells.
- Per-row bit masks of the contributing anchors (cells visit only set bits, same summation order):
  byte-identical in all modes, warp time -4.8%, 300k prefilter pairs 39.1k -> 39.9k pairs/s.
- The network arithmetic is not the cost: in the source-level profile the MLP lines take ~5% of the
  instructions and ~2% of the stall samples; the update is bound by its loads (dq, dt, seqDist, the
  LoL cell read-modify-write). Replacing the network by its linear form (all three ReLUs active for
  d >= D(s), f = C(s) + beta d, beta = -0.070) needs a per (row, anchor) threshold and constant that
  cost about as much as the network itself in the per-cell layout: not pursued.

Inside the LoL update (source-level stall samples, turbo): the dt[b][l] load ~47%, mask loop ~14%,
network arithmetic ~14%, per-cell index math ~7%, mask tests ~4%, dq ~3.5%. Tried without gain
(300k prefilter pairs, turbo 39.7k pairs/s): jobs grouped by target (L2 reuse of dt) -1.3%,
dt loads of 2 / 4 / 8 anchors issued together 0 / -2.7% / -14%, fp16 dt -1% (6% of the outputs
change). Target cutoff (LOLGPU_TCUT, anchors farther than X from the cell's target residue are
skipped via per-column masks; the CPU has no target cutoff):

| X | family | superfam | fold | pairs/s (prefilter, turbo) |
|---|---|---|---|---|
| off | 0.8926 | 0.6669 | 0.2175 | 38,032 |
| 30 A | 0.8777 | 0.6488 | 0.2158 | 41,094 |
| 25 A | 0.8646 | 0.6333 | 0.2094 | 42,764 |
| 20 A | 0.8455 | 0.6087 | 0.2066 | 45,628 |

The negative evidence of far target residues is essential for the discrimination: not adopted
(default off).
Tiled LoL update for wide rectangles (lanes over 32 columns, the warp walks the contributing rows with
warp-uniform masks / dq / seqDist, dt of the batch anchors loaded once per column chunk into a shared
tile; byte-identical): 300k prefilter pairs 39.5k -> 30.6k (32-anchor tile, 16.9 KB shared per block)
/ 35.6k pairs/s (16-anchor tile, 12.4 KB). Residency unchanged, but every phase gets ~17% slower: the
tile takes its space from the unified L1, which the FwBw and the rest depend on. Not kept.
Target distances computed on the fly in the LoL update (anchor target coordinates staged in shared
memory per batch, column coordinates per cell, caDist2 + sqrtf: bit-identical to the table, no dt
load): LoL phase -4%, but the other phases slightly slower (1.5 KB more shared per block): 300k
prefilter pairs 39.1k -> 38.3k pairs/s. Removing the dt load moves the waiting to the sqrt and the
per-cell accumulation chain (acc = mlp(acc, ...) over the anchors). Not kept.
Column order with each target distance computed once per (anchor, column) (wide rectangles: lanes
over 32 columns, groups of G anchors with their distances in registers, the warp walks the rows;
bit-identical, no extra shared memory): 300k prefilter pairs 39.5k -> 36.9k (G = 4) / 36.1k (G = 8)
/ 33.4k pairs/s (G = 16); LoL phase 633 -> 740 warp-s (G = 4). A cell has only ~3 contributing
anchors per batch, spread over the groups, so the cell's LoL value is read and written once per
group instead of once per batch: the saved dt loads come back as LoL read-modify-writes. Not kept.

## 24. LoL update fused into the refinement forward pass (not kept)

75% of the contributing LoL evaluations lie in rectangles wider than 64 columns (segment FwBw
path), 94% in iterations with <= 32 new anchors. Fusion: phasePrepare only records per row the
pending anchor bits (dq > 0) and the row's LoL gap columns; both forward passes (row-scale and
segment) apply the classic update when loadRow fetches the row (warp-uniform anchor loop, same order
and MLP form), store it, and the masks are cleared after the forward pass (fallback reruns and
temperature retries read the stored scores; rows no forward pass reached get the classic update
afterwards). Output byte-identical to the unfused fast / turbo / hybrid modes, but slower (60k
sample): fast 1.73 -> 2.22 s, turbo 1.36 -> 1.54 s, hybrid 1.93 -> 2.11 s; with fusion off the build
was already ~5% slower (the hook in the FwBw row loop). A warp issues in order: the update's
dependent chain (loads, MLP) is not overlapped with the FwBw row chain but appended to it, with only
K = 1-2 cells per lane instead of two independent cells per lane in the separate update.
Patch: work/fused_lol_experiment.diff.

## 25. Host/GPU overlap (lolgpu_run, all modes, byte-identical)

align() in stages (prepare / launch / finish / results), persistent scratch pool; lolgpu_run
prepares chunk k + 1 on a host thread while chunk k runs and writes chunk k's records while k + 1 runs.
Before: ~23% of the all-vs-all wall time was host work (job planning, result assembly, records).

| run (--turbo, single-domain) | family | superfam | fold | pairs/s |
|---|---|---|---|---|
| prefilter pairs (6.77M), before | 0.8926 | 0.6669 | 0.2175 | 38,032 |
| prefilter pairs, overlap | 0.8926 | 0.6669 | 0.2175 | 44,077 |
| all-vs-all (125.7M), before | 0.9172 | 0.7015 | 0.2327 | 63,773 (1971 s) |
| all-vs-all, overlap | 0.9172 | 0.7015 | 0.2327 | 76,705 (1639 s; kernel 1521 s) |

## 26. AFDB full-length benchmark (LoL-align paper Fig. 2d-f), multi-domain

2000 AFDB cluster representatives as queries, each against its <= 2000 Foldseek hits: 1,825,772
pairs, 816,791 targets (mean lengths 379 x 413). Data from the GWDG server (/cbscratch/rad/e_bench:
foldseek queryDB / targetDB, Ca and pLDDT caches); local copy in work/afdb (target subset db/tsub).
Scoring with the paper's score_calc_prallel.process_alignment_row (work/afdb/score_chunks.py runs it
in chunks; re-scoring 20,000 rows of the paper's CPU table reproduces every stored value exactly);
metric as plots_full.py: per query sum of (G - 0.5) / 0.5 over the hits in the tool's order up to the
first G < 0.5, G = sqrt(LDDT_filtered x query LDDT), self-hits dropped (work/afdb/perq.awk).

| tool | mean cum. G | vs CPU | relative sens. | alignment quality | pairs/s (RTX 5070 Ti) |
|---|---|---|---|---|---|
| GPU --fast | 22.56 | +4.3% | 0.868 | 24.66 | 2,662 |
| GPU --hybrid | 22.54 | +4.2% | | 24.63 | (1,356 before section 27) |
| GPU --turbo (multi-domain preset) | 22.42 | +3.7% | | 24.51 | 3,486 |
| LoL-align CPU (paper, pre-fix) | 21.62 | | 0.837 | 24.19 | |
| GPU --turbo, single-domain preset | 19.87 | -8.1% | 0.712 | 21.45 | |
| TM-align | 16.03 | -25.8% | 0.554 | 20.81 | 167 core-h total |
| Dali | 15.11 | -30.1% | 0.578 | 21.77 | 826 core-h total |
| Foldseek | 9.06 | -58.1% | 0.435 | 18.64 | |

Turbo components on a 200-query subset (each added to --fast alone; fast 31.92): per-rectangle
threshold 31.87 (+21% speed), glue 31.52 (+11%), rank check no effect, greedy-then-bulk 30.03,
iteration cap 8: 26.70. The cap (full-length proteins and the extension stage need many more
iterations) and bulk selection cost sensitivity on multi-domain pairs, while they were neutral on
SCOPe40 domains. --turbo therefore picks its settings by mode: single-domain greedy -> bulk 0.7,
glue, cap 8 (unchanged); multi-domain per-rectangle threshold + glue + rank check, no cap.

## 27. Scratch memory limits concurrency on long proteins

On AFDB pairs (no distance cache: 642 GB) the kernel ran only 3-6 warps per SM: throughput followed
the scratch pool (200-query subset, --fast: pool 4 / 6.3 / 8 / 9.5 GB -> 1,296 / 2,091 / 2,366 /
2,631 pairs/s). Fixes (bit-identical): without the cache the distances are computed on the fly
(dqAt / dtAt; caDist2 and sqrtf like the table) instead of Q^2 + T^2 scratch floats per pair, with
two compiled variants of the LoL cell loop so the cached path keeps its table code; anchor output
lists 2 * min(Q, T) instead of 2 * max(Q, T); the pool leaves room for the per-batch buffers.
Full AFDB set: --fast 1,438 -> 2,662 pairs/s, --turbo 1,928 -> 3,486 pairs/s, outputs identical.
SCOPe40 (cache) unchanged.

Reuse study (LOL_STATS): refinement FwBw calls whose rectangle has the same bounds as in the
previous iteration and no row with a new LoL contribution (the FwBw result would be identical):

| run | calls | cells | FwBw cycles |
|---|---|---|---|
| SCOPe prefilter 60k, single-domain, fast | 11.9% | 1.9% | 3.1% |
| same, turbo | 3.3% | 0.3% | 0.5% |
| AFDB 200 queries, multi-domain, fast | 25.9% | 12.1% | 12.6% |
| same, turbo | 15.7% | 7.1% | 7.7% |

Skipping them (keep candidates and maxP; with the per-rectangle threshold such a rectangle cannot get
anchors) would save at most ~3-5% of the total time on multi-domain runs, nothing on SCOPe.

## 28. Pre-score (GTalign-style early exit), fast modes

`--pre-score S` (LolGpuParams::preScoreMin): after the seed phase, a pair whose best candidate seed
has a Kadane LoL score (diagonal through the seed, +200 bonus removed) below S keeps its seed anchors
and skips the refinement. Exact modes ignore it.

Calibration (SCOPe40, --turbo, single-domain): pre-score dump of 11.2M all-vs-all pairs (1,000
queries): S = 133 puts 51% of the pairs but only 0.5% of the counted true hits below the threshold.

| set | S | speed | sensitivity (fam / sfam / fold) |
|---|---|---|---|
| prefilter (Foldseek hits) | off | 44.1k | 0.8926 / 0.6669 / 0.2175 |
| | 133 | 44.3k | 0.8919 / 0.6665 / 0.2173 |
| | 166 | 45.3k | 0.8896 / 0.6631 / 0.2151 |
| all-vs-all sample (2.24M pairs, 200 queries) | off | 77k | |
| | 133 | 96.3k (+25%) | relative -0.5% |
| | 166 | 117k (+52%) | relative -1.7% sfam, -3.3% fold |
| | 200 | 139k (+81%) | relative -4.4% sfam, -8.1% fold |

(speeds before section 29; run-to-run spread on the sample is a few %.) The prefilter set gains nothing: Foldseek already removed the pairs the
pre-score would cut.

Full SCOPe40 all-vs-all (125.7M pairs, --turbo, build of section 29):

| S | fam | sfam | fold | time | pairs/s |
|---|---|---|---|---|---|
| off (section 25 build) | 0.9172 | 0.7015 | 0.2327 | 27.3 min | 76.7k |
| 133 | 0.9149 (-0.3%) | 0.6985 (-0.4%) | 0.2314 (-0.6%) | 18.8 min | 111.5k |
| 166 | 0.9097 (-0.8%) | 0.6907 (-1.5%) | 0.2266 (-2.6%) | 14.7 min | 142.8k |

AFDB full-length benchmark (1.83M candidate pairs, multi-domain --turbo; no pre-score: 3,973
pairs/s, mean cumG 22.420): S = 133 / 166 / 300 cut 2.0 / 4.8 / 23.5% of the pairs and run at
4,006 / 4,010 / 4,150 pairs/s with cumG 22.418 / 22.417 / 22.301 (-0.5% at 300). The raw score
grows with the protein length: the structurally unrelated AFDB pairs (G < 0.3, still 47% of the
candidate pairs) have a median pre-score of 353 vs 132 for SCOPe non-homologs, but per residue
(/ min(Q, T)) both are ~1.3-1.4. Normalising by length separates worse, though (SCOPe: per-residue
1.2 cuts 45% of the non-homologs and 8.5% of the same-superfamily pairs, raw 133: 51% and 2.8%),
and on AFDB the cut pairs are cheap ones (kernel -9% for 23.5% of the pairs cut). The pre-score is
for unfiltered all-vs-all searches; candidate lists from a prefilter gain little.

Ceiling: with every pair cut (S = 1000) the sample ran at 201.7k pairs/s, 2.7x the full run; what is
left is the seed phase (seed FwBw 61%, candidate seeds 32%, setup 4%, final 3% of the warp time).
GTalign's 10x (--speed=13 --pre-score=0.4 vs --speed=0) also includes a cheaper search per pair;
for LoL-align a larger factor needs a cheaper decision before the full Q x T seed FwBw.

## 29. Seed phase and scratch scheduling (byte-identical)

Candidate seeds took 32% of the warp time of cut pairs: lane 0 scanned the row summaries row by row,
the seed diagonal's LoL sum did a global read-modify-write per (row, cell), and every seed
re-summarised 2 sal + 1 rows with one lane per row. Now: warp-parallel scan (32 rows per step, the
CPU's break and tie rules), register accumulation along the diagonal, float4 row summary, and a
re-summary only of rows whose zeroed anchor cell could have been the row maximum. Warp time of the
candidate phase -30%, but throughput only +1%: ncu showed the time moving to long-scoreboard stalls
(the seed phase is bound by memory traffic, 0.29 issued instructions per scheduler cycle).

So the bytes went next:
- S0 is no longer stored: setup wrote a Q x T matrix that only the seed FwBw read and the seed
  phase then cleared. The seed FwBw takes S0 through a score functor (runFwbwT<S0Score>, same
  values), the seed diagonal computes it (0 on the earlier seeds' anchor cells), and c.lol is
  cleared only for pairs that continue to the refinement.
- fwdScale holds one scale per (row, 32-lane segment): Q * 32 * nChMax ints instead of Q * CpMax
  (-20% scratch per pair).
- Scratch allocator: the static ring makes a job wait for the earlier jobs whose region it reuses,
  which with the pre-score are often slow uncut pairs ("sleeping" was 27% of the stall cycles with
  every pair cut). Blocks in quarter-octave size classes, a warp keeps its block while the class
  stays, otherwise returns it and takes a free one / fresh pool memory / a split larger block.
  Jobs are sorted by class and allocations are served in job order, so a waiting request is never
  starved by splits for smaller ones (an unordered first version deadlocked on the full SCOPe
  sample). On long proteins the pool limits concurrency (AFDB: 58% of the work in pairs of which
  fewer fit than warps are resident) and the class rounding costs more than the ring's waits
  (3,241 vs 3,871 pairs/s): prepare() picks the ring when that share exceeds 20% (SCOPe: 1-3%).

| SCOPe40 all-vs-all sample, --turbo | before | after |
|---|---|---|
| pre-score off | 74.6k | 81.6k (+9%) |
| 133 | 96.3k | 103.5k (+7%) |
| 166 | 110.8k | 129.3k (+17%) |
| 1000 (all cut) | 202k | 245k (+21%) |

AFDB subset (182k pairs, multi-domain --turbo): 3,370 -> 3,933 pairs/s (smaller scratch, ring).

## 30. CPU baseline on the same machine, current build

CPU: bug-fixed Foldseek LoL-align (lolref_run), 24 threads on a Ryzen 9 7900X (12 cores, SMT).
GPU: RTX 5070 Ti, build of section 29.

| set | CPU (24 threads) | GPU exact | GPU --fast | GPU --turbo |
|---|---|---|---|---|
| SCOPe40 prefilter sample, 60k pairs, single-domain | 3,088 pairs/s | 12,723 (4.1x) | 32,686 (10.6x) | 40,754 (13.2x) |
| AFDB, 10k random candidate pairs, multi-domain | 442 pairs/s | | | 3,973 (9.0x, full set) |

GPU exact output is byte-identical to the CPU on the 60k pairs. Small sets understate the GPU (tail
of the last chunk): full prefilter set (6.77M pairs) --turbo 48,162 pairs/s (15.6x), --fast 31,087,
sensitivity 0.8926 / 0.6669 / 0.2175 (turbo) and 0.8926 / 0.6689 / 0.2177 (fast), unchanged. Full
SCOPe40 all-vs-all --turbo: 85,360 pairs/s (24.5 min, was 27.3 min), 0.9172 / 0.7015 / 0.2327,
unchanged; the CPU was not run on all-vs-all pairs (mostly unrelated, cheaper per pair than the
prefilter sample).

## 31. Smaller scratch, gap-free chunk pipelining (byte-identical)

Profile of the build of section 29 (--turbo): SCOPe all-vs-all refinement FwBw 45%, LoL update 32%,
seed FwBw 13%, candidate seeds 4%, selection 4%, final 2%; AFDB similar but only 7.4 resident warps
per SM (scratch-bound), and on SCOPe the GPU idled ~0.55 s at every chunk change.

- Scratch -35% per pair: in fast / hybrid modes the full posterior matrix exists only in the seed
  phase, where the LoL matrix is free (S0 on the fly), so both share memory; forward rows sized for
  the megakernel's layouts (max(32 * K * nChunks, ceil8(T)) with K <= 2 instead of
  T + 32 * nChMax + 32). AFDB: 7.4 -> 11.6 resident warps per SM.
- Chunk pipelining: lolgpu_run prepares and launches chunk k + 1 before waiting for chunk k. Three
  non-blocking streams: per-batch buffers (cudaMallocAsync) and inputs on an upload stream,
  allocator reset and kernel on the compute stream, downloads and cudaFreeAsync on a copy stream
  after the kernel's event. Anchor lists as uint16 (proteins up to 65,536 residues) so that two
  batches' buffers fit into the reservation. GPU idle between launches: 1.09 s -> 0 on the
  2.24M-pair sample.

| run (--turbo) | before | after |
|---|---|---|
| SCOPe all-vs-all sample (2.24M pairs) | 90.7k pairs/s | 94.0k |
| AFDB full set (1.83M pairs, multi-domain) | 3,973 pairs/s | 5,094 (+28%) |

Outputs identical (exact vs the CPU references, fast/turbo/hybrid with 1 and 9 chunks, --batched,
the full AFDB set vs the previous turbo output). On AFDB the ring still beats the allocator with the
smaller scratch (5,100 vs 4,704 pairs/s on the 182k subset); prepare() keeps choosing it there.

### AFDB runtimes of the paper (Fig. 2f) vs the GPU

From the GWDG archive (/cbscratch/rad/e_bench_archive: plots.ipynb, lol_aln/logs, sacct logs): the
paper's LoL-align run is `foldseek easy-search --alignment-type 3 --max-seqs 2000 --threads 128` on
one cluster node (pre-fix code); its lolalign step took 38 min 39 s (log 11431105; the notebook uses
38:49 from another run), i.e. ~82 thread-hours. TM-align and Dali: summed single-core job times
(167 / 826 core-hours) divided by 128; Foldseek 32 s.

| method | hardware | time for the 1.83M pairs |
|---|---|---|
| Foldseek (paper) | 128 threads | 32 s |
| LoL-align GPU --turbo | 1x RTX 5070 Ti | 6.0 min (5,094 pairs/s) |
| LoL-align CPU (paper, pre-fix) | 128-thread node | 38.8 min |
| LoL-align CPU (bug-fixed, lolref_run, 10k-pair sample) | 24 threads, Ryzen 9 7900X | ~69 min |
| TM-align (paper) | 167 core-h / 128 | ~78 min |
| Dali (paper) | 826 core-h / 128 | ~6.5 h |

GPU --turbo vs the paper's 128-thread node: 6.5x (both times are the alignment step only; the
Foldseek prefilter took 2 min of the paper's run).

## 32. GTalign on the same GPU (SCOPe40)

GTalign 1.1.0 (github.com/minmarg/gtalign_alpha) built with CUDA 12.9 for sm_120. Input: the 11,211
SCOPe40 domains written from the Foldseek DB as Ca-only PDB files (foldseek convert2pdb; the three
d1o7d domains share one source file and were split by length) - the same coordinates LoL-align
uses. Options: -s 0 --nhits=2000 --dev-min-length=3 (the default 20 skips short domains), reference
cache (-c) prepared beforehand. Hits ranked by GTalign's order (larger of the two TM-scores) or by
the query-normalised TM-score (better for GTalign); bench.noselfhit.awk as for LoL-align
(work/gtalign: parse_gt.py, run_cmp200.sh, run_full.sh).

200 queries x 11,211 targets (2.24M pairs; 64 of the queries are counted by the benchmark), RTX 5070 Ti,
wall time incl. loading:

| tool / setting | wall | pairs/s | fam | sfam | fold |
|---|---|---|---|---|---|
| LoL-align GPU --turbo | 24.5 s | 91.4k | 0.919 | 0.737 | 0.235 |
| LoL-align GPU --fast | 32.9 s | 68.2k | 0.921 | 0.746 | 0.242 |
| GTalign --speed=13 (query TM) | 31.3 s | 71.5k | 0.812 | 0.535 | 0.111 |
| GTalign --speed=9, default (query TM) | 55.0 s | 40.7k | 0.839 | 0.581 | 0.124 |
| GTalign --speed=0 --pre-score=0 (query TM) | 532 s | 4.2k | 0.797 | 0.563 | 0.097 |

GTalign's own order (max TM): 0.694 / 0.385 / 0.072 (speed 13), 0.710 / 0.408 / 0.078 (9),
0.692 / 0.424 / 0.073 (0). Without the pre-screen the 2,000 reported hits fill with high-TM matches
of short domains, so the most exhaustive setting is not the most sensitive here.

Full SCOPe40 all-vs-all (125.7M pairs, 3,566 counted queries), same GPU:

| tool / setting | time | pairs/s | fam | sfam | fold |
|---|---|---|---|---|---|
| LoL-align GPU --turbo | 23.2 min | 90.3k | 0.9172 | 0.7015 | 0.2327 |
| LoL-align GPU --turbo --pre-score 166 | 14.7 min | 142.8k | 0.9097 | 0.6907 | 0.2266 |
| GTalign --speed=13 (query TM) | 30.0 min | 69.7k | 0.7949 | 0.4920 | 0.0970 |
| GTalign --speed=9, default (query TM) | 53.8 min | 38.9k | 0.7997 | 0.5096 | 0.1096 |

GTalign's own order: 0.7208 / 0.3758 / 0.0632 (speed 13), 0.7252 / 0.3810 / 0.0727 (speed 9).

Faster GTalign variants (--speed=13, 200-query subset, query TM): more queries per GPU chunk are
slower (20 / 100 per chunk: 41.8 / 59.1 s vs 31.2 s with the default 2); the sequence pre-screen
--pre-similarity=10 / 15 gives 26.1 / 10.9 s but 0.709 / 0.436 / 0.078 and 0.423 / 0.187 / 0.015.
LoL-align --turbo on the same subset: 24.5 s, 0.919 / 0.737 / 0.235.

### GTalign on the AFDB benchmark (paper Fig. 2d-f metric)

Same 1,825,772 candidate pairs, re-ranked by GTalign like TM-align in the paper: one GTalign run per
query against its <= 2,000 Foldseek candidates (symlink directory of Ca-only PDBs written from the
Foldseek DBs), --sort=2 (query TM-score), -s 0, all hits and alignments as JSON; alignments converted
to start + CIGAR (work/afdb/gt: run_gt.py, gt2scorer.py, run_all.sh / run_rest.sh) and scored with
score_chunks.py + perq.awk.
GTalign 1.1.0 reports the alignment boundaries (query_from/to, refn_from/to) shifted by -1 in ~3%
of the hits (19,418 query and 22,096 reference starts of 630,866 hits; the aligned residue strings are
correct): the converter checks each start against the sequence and corrects it (all resolved). Without
the correction the shifted alignments become early false positives (cumG 6.1).
Without the pre-score (--speed=0 --pre-score=0) all 1,825,772 pairs are aligned; 61,582 query and
63,373 reference starts corrected (3.4%).
The pre-score (0.4) leaves 630,866 of the pairs; 27 queries keep only their self-hit and 6 produce no
output, counted as 0 (mean over all 2,000 queries, like the other tools).

| method | mean cumG | alignment quality | time |
|---|---|---|---|
| LoL-align GPU --turbo | 22.42 | 24.51 | 6.0 min, 1x RTX 5070 Ti |
| LoL-align CPU (paper) | 21.62 | 24.19 | 38.8 min, 128 threads |
| TM-align (paper) | 16.03 | 20.81 | ~78 min, 128 threads |
| GTalign --speed=0 --pre-score=0 (most accurate) | 15.79 | 21.04 | 56 min GTalign compute (71 min wall) |
| GTalign --speed=9 (default) | 15.38 | 18.90 | 7.3 min GTalign compute (22 min wall, 2,000 runs) |
| GTalign --speed=13 | 14.85 | 17.88 | 3.2 min compute (17 min wall) |
| Dali (paper) | 15.11 | 21.77 | ~6.5 h, 128 threads |
| Foldseek (paper) | 9.06 | 18.64 | 32 s |

## 33. SCOPe40 all-vs-all in all modes (current build)

| mode | time | pairs/s | fam | sfam | fold | vs CPU LoL-align, 64 threads (5.0 h, paper) |
|---|---|---|---|---|---|---|
| exact (CPU-identical) | 1.74 h | 20,052 | 0.9161 | 0.7024 | 0.2336 | 2.9x |
| --fast | 32.9 min | 63,774 | 0.9172 | 0.7032 | 0.2334 | 9.2x |
| --turbo | 23.2 min | 90,266 | 0.9172 | 0.7015 | 0.2327 | 13.0x |

Outputs streamed through a named pipe into the benchmark (work/run_avs_modes.sh; 12 GB per run otherwise).

## 34. Lane-0 phases, ungapped pre-screen, FwBw orientation (turbo, SCOPe all-vs-all sample)

Lane-0 phases (LOL_STATS, share of the pair cycles, 500k all-vs-all pairs, --turbo): enumerateRects
3.8%, phaseSelect 4.0%, phaseFinal 1.8%, phaseAdvance 0.2% (AFDB: 3.7 / 2.8 / 1.6 / 7.1%).
- enumerateRects walks over runs of (un)anchored residues (warp-computed run ends): 3.8 -> 1.0%.
- phaseSelect decides all rows in parallel when every threshold is above 0.5 (mutually exclusive
  events: at most one qualifying cell per row and column, never crossing), verified, sequential
  fallback: 4.0 -> 2.2%.
Both byte-identical. Throughput: SCOPe sample unchanged (94.3k vs 94.0k pairs/s; with 24 warps/SM
the memory system, not the warp latency, sets the pace), AFDB subset +2.6% (fewer warps in flight).

Ungapped pre-screen (--pre-screen S, fast modes, megakernel): best Kadane segment of S0 over all
diagonals before the seed; pairs below S are dropped (no output). Calibration on 1,000 queries x
11,211 targets (11.2M pairs, 313 counted queries; turbo superfamily 0.6975 without screen):

| S | pairs removed | same-sfam pairs removed | fam | sfam | fold |
|---|---|---|---|---|---|
| off | 0 | 0 | 0.9401 | 0.6975 | 0.2333 |
| 50 | 8.0% | 0.9% | 0.9401 | 0.6974 | 0.2332 |
| 60 | 14.0% | 1.4% | 0.9399 | 0.6966 | 0.2330 |
| 70 | 21.6% | 2.3% | 0.9392 | 0.6957 | 0.2325 |
| 90 | 38.7% | 5.1% | 0.9333 | 0.6906 | 0.2307 |

Speed (2.24M-pair sample): off 94.2k, screen 0 (overhead only) 94.1k, 60: 97.9k, 70: 101.9k, 90:
116.9k; pre-score 133 alone 120.9k; screen 60 + pre-score 133 123.6k; screen 70 + pre-score 133
126.1k pairs/s. The ungapped S0 segment separates much worse than the LoL-based pre-score, and the
removed pairs are the cheap unrelated ones: not adopted into --turbo (option, default off).

FwBw orientation (LOL_STATS model: row steps x chunk cost, ~1,300 cycles per single-chunk row, ~3,300
per row and chunk): 41% of the refinement calls would be cheaper transposed, modelled saving 7.0% of
the pair cycles (AFDB 4.3%), of which only 1.8% from rectangles that fit one chunk both ways. The rest
needs the transposed segment path (glue as a column mask, larger forward buffers, column-wise loads).
Not implemented.

Pair order on AFDB (ring scheme, 182k-pair subset, --turbo): LPT 5,186 pairs/s (11.4 resident warps
per SM); "zipper" interleaving of the largest and smallest remaining pairs (1:1 / 1:3 / 1:10) 5,101 /
4,829 / 4,473 pairs/s (11.2 / 10.7 / 9.5 warps per SM). The ring only reuses memory when its cursor
wraps, so short pairs between long ones do not free usable space and wait on the oldest long pair;
mixing would need an allocator that reuses freed blocks at once without class rounding. Not kept.

## 35. Best-fit scratch allocator for long proteins; bf16 forward buffer (not kept)

Best fit (`Alloc::bestFit`, replaces the static ring where the host picked it: more than 20% of the
Q*T work in pairs of which fewer fit into the pool than warps are resident). Free list of
(offset, size) blocks sorted by offset in device memory (capacity 65,536; fragments <= pairs in flight
+ 1), one global lock. A warp that takes a pair waits for its turn (`bfServe`, allocations in job
order: a large pair cannot be starved by small ones, no deadlock because every block is returned when
its pair finishes), scans the list warp-parallel for the smallest block >= the pair's exact scratch
size (1-KB granularity), takes its head and returns the block right after the pair, merged with free
neighbours. Byte-identical to the ring and the size classes.

AFDB subset (182k pairs, --turbo): ring 5,297 pairs/s (11.6 resident warps per SM), best fit 7,106
(18.3 per SM), +34%. The ring makes a pair wait for every earlier pair whose region it reuses, even
when enough memory is free elsewhere; best fit only waits when no block fits. Pair order with best
fit: LPT 7,106, zipper 1:1 7,106, 1:3 7,099 pairs/s: with exact-size reuse the order no longer
matters (the long pairs at the start fill the pool, but freed blocks are reused at once). Zipper
order not kept.

SCOPe sample (2.24M pairs, nearly all small): size classes 93.7k, best fit 68.4k pairs/s. At ~90k
pairs/s the global lock and the serialised, in-order allocation become the bottleneck; the size
classes (per-class locks, a warp keeps its block while the class does not change) stay the default.
Auto choice: SCOPe sample 94.0k (size classes), AFDB subset 7,092 (best fit).

bf16 forward buffer (`LOL_FWD_BF16=1`, compile time; megakernel fast modes store the forward
mantissas as bf16, half the largest buffer and its traffic; the recursion stays in float; the exact
emulation is unchanged and still byte-identical to the CPU). Not in the tree:
`docs/bf16_forward_buffer.patch` (apply on top of this commit, build with
`-DCMAKE_CUDA_FLAGS=-DLOL_FWD_BF16=1`).

| --turbo | float | bf16 |
|---|---|---|
| AFDB subset, ring (pairs/s) | 5,170 | 5,140 |
| AFDB subset, best fit (pairs/s, warps/SM) | 7,106 (18.3) | 7,703 (19.9) |
| AFDB full, best fit (pairs/s) | 6,964 | 7,508 (+8%) |
| SCOPe 2.24M sample, size classes (pairs/s) | 93.6k | 102.0k (+9%) |
| SCOPe prefilter 6.77M (pairs/s) | 50.7k | 54.5k (+7%) |
| SCOPe prefilter fam / sfam / fold | 0.8926 / 0.6669 / 0.2175 | 0.8923 / 0.6684 / 0.2167 |
| AFDB cum. G / aln. quality (2,000 queries) | 22.420 / 24.510 | 22.470 / 24.538 |
| FwBw calls flagged, AFDB subset | 3,262 / 48.8M | 3,227 / 48.9M |

The flags are the fast seed FwBw overflows that fall back to the exact seed, as many in float (an
earlier note blamed bf16 for them: wrong, the float baseline had not been counted). Output lines
change (37% identical on the SCOPe 60k sample) but sensitivity does not, on both benchmarks. +7-9%
for turbo; not adopted yet (would change the published turbo numbers; candidate for --turbo).

## 36. Scaled-mantissa forward-backward on the CPU

`ref/fwbw_scaled.h`: the GPU fast mode's arithmetic for FwBwAligner::runFwBw<false, 0> (LoL-align's
call). Float mantissa x 2^s, one integer scale s >= 0 per (row, 16-column block); renormalisation
only when a block leaves [2^-32, 2^32] (a branch that is almost never taken, so the row-to-row chain
is just q -> M -> E scan -> D); E along a row by decayed prefix sums in registers; posterior
P = fwdM * qb * 2^(fs + wb - log2 Z) (no division, no second exp). Per cell and pass one exp; the
original needs two exp and one log per cell and pass, one exp per posterior and three divisions.
Non-finite values, Z = 0 or P > 1 + 1e-3 fall back to the original code (temperature-retry semantics
kept). 256-bit intrinsics via SIMDe (native AVX2; SSE4.1 / NEON as two halves); exp bit-identical to
mmseqs' simdf32_exp (16M random inputs).

Profile of the original (callgrind, 300 SCOPe pairs, 1 thread): FwBw 60.5% of the instructions
(forward 27.9, backward 27.7, posterior 5.0), scalar logf/expf another 9%.

FwBw alone (`bench_cpu_scaled`, one core; error = max |P - P_true|, P_true in long double):

| case | original ns/cell | scaled ns/cell | speed-up | error original | error scaled |
|---|---|---|---|---|---|
| seed 150x150 uniform / diagonal | 7.6 / 8.6 | 2.8 / 3.4 | 2.8x / 2.5x | 4e-5 / 2e-4 | 4e-7 |
| seed 300x300 two domains | 8.7 | 3.6 | 2.4x | 2.4e-4 | 7e-7 |
| seed 600x500 / 1000x1200 | 8.9 / 8.5 | 3.4 / 2.5 | 2.6x / 3.4x | 1.5e-3 / 1.3e-3 | 1e-6 |
| refinement 24x40 / 60x70 / 150x130 | 10.4 / 10.2 / 9.1 | 4.2 / 4.3 / 3.9 | 2.3-2.5x | 7e-5 - 5e-4 | 4e-7 - 1e-6 |
| exp-saturating scores | - | flagged -> original | | | |

The original's error comes from storing log values with a running row offset; it returns maxP up to
1.0015 (> 1). The scaled version is ~1000x more accurate.

End to end (lolref_scaled_run vs lolref_run, same build otherwise):
- SCOPe 3,000 prefilter pairs (head of p60k), 1 thread: 9.45 -> 5.39 s (1.75x); 82% of the lines identical.
- AFDB 5,000 pairs, 24 threads: 18.6 -> 12.8 s, minus 7.0 s DB loading 11.7 -> 5.8 s (2.0x); 71%
  identical.
- SCOPe40 prefilter (6.77M pairs, 24 threads): 43.7 -> 23.5 min (1.86x); fam / sfam / fold
  0.8921 / 0.6677 / 0.2176 -> 0.8926 / 0.6682 / 0.2174; 71% of the lines identical. (The older
  `pref_cpu.rocx`, 0.8707 / 0.6277, is of unknown provenance; the new same-hardware baselines are
  `work/scop/pref_cpu_lolref_run.rocx` and `pref_cpu_lolref_scaled_run.rocx`.)

Foldseek: `docs/foldseek_scaled_fwbw.patch` (FwbwScaled.h, `FwBwAligner::scaled`,
`--lolalign-fwbw-scaled 0|1`, default 0), built on branch `lolalign-scaled-fwbw` in the worktree
`../foldseek_scaled` (not committed). `foldseek search` 400 SCOPe queries vs SCOPe40,
`--alignment-type 3`, 24 threads: 76.8 -> 46.2 s wall including the prefilter (1.66x), same hits,
72% of the lines identical.

GPU exact mode emulates the original CPU arithmetic. With the scaled CPU as reference, GPU fast mode
is the matching arithmetic but not bit-identical (block width, lazy vs eager renormalisation, scan
order).

Follow-up (where the scaled FwBw spends its time; stubbing parts out in `bench_cpu_scaled`, results
wrong, timing only): without the E prefix scan no change at all (2.69 -> 2.69 ns/cell) -- the scan
was hidden behind exp, which was ~40% of the time (exp stubbed: 2.68 -> 1.59; both stubbed 1.07).
Two changes, sum over the nine bench cases (3 alternating rounds), original 77.2 ns/cell:

| version | ns/cell | vs. original |
|---|---|---|
| v1: exp in both passes, log-step scan (3 cross-lane permutes) | 30.0 | 2.6x |
| v2: exp(S) of the forward pass kept for the backward pass (R x Cp floats) | 26.8 | 2.9x |
| v3: scan with two in-lane byte shifts + one cross-lane broadcast; block carries as broadcast vectors (no scalar round trips) | 25.0 | 3.1x |

Errors vs. long double unchanged (<= 3e-6). End to end: SCOPe 3k prefilter pairs, 1 thread 9.56 -> 4.97 s
(1.92x); AFDB 5k, 24 threads ~1.9x of the compute; `foldseek search` 400 queries 74.7 -> 42.9 s
(1.74x incl. prefilter), same hits. With exp halved the scan is again visible (stubbing it saves
15-27% of v2), so a scan-free layout (anti-diagonal bands: all three recurrences elementwise) or
AVX-512 (one 16-lane vector per block, masked permutes) are the next steps; not done.

Anti-diagonal bands (`ref/fwbw_band.h`, experiment, not used): lane t = row i0 + t of an 8-row band,
step s = column s - t in every lane, so M, E and F are elementwise updates plus one lane shift (no
prefix sum); exp(S) and the forward mantissas band-skewed (8x8 transposes), posteriors transposed
back; one scale per (band, step), lane 0 fed from lane 7 of the previous band. Correct (errors
~1e-6, precision flag for factors below 2^-100 of their scale), but 0.67-0.96x the speed of the row
blocks even after lifting only for > 32-bit scale gaps, renormalising to 2^-16 and rescaling the
partial Z instead of flushing it. Not latency-bound (chain ~11 cycles per step) but instruction-bound:
~70 instructions per step of 8 cells (row-above fill, scale factors, six stores) against the row
blocks' ~110 per 16 cells. 16-row bands would at best reach parity. Not pursued.

Denormals: values that decay below 2^-126 of their scale (gap chains in low-scoring regions; scales
never go below 0) hit x86's slow denormal path. Flush-to-zero / denormals-are-zero for the duration
of a call (MXCSR saved and restored) makes the row blocks 10-27% faster with unchanged errors (the
flushed values are negligible next to the local-start term). FwBw now 1.8-2.5 ns/cell, 3.6-4.5x
FwBwAligner. End to end: SCOPe 3k prefilter pairs, 1 thread 9.47 -> 4.83 s (1.96x); `foldseek search` 400 queries
74.1 -> 42.3 s (1.75x incl. prefilter), same hits. FwBw is now ~20% of the remaining CPU time; the
rest of LoL-align (LoL scoring, bookkeeping) caps the end-to-end gain at ~2.3x.

CPU (Ryzen 9 7900X, 12 cores / 24 threads, current scaled build) vs. GPU (RTX 5070 Ti), same machine:

| set | CPU original | CPU scaled | GPU --fast | GPU --turbo | fast / scaled CPU | turbo / scaled CPU |
|---|---|---|---|---|---|---|
| SCOPe all-vs-all 125.7M (CPU extrapolated from 560k random pairs: 5,550 / 11,430 pairs/s) | ~6.3 h | ~3.1 h | 32.9 min | 23.2 min | 5.6x | 7.9x |
| SCOPe prefilter 6.77M | 43.7 min | 21.9 min | 3.6 min | 2.35 min | 6.0x | 9.3x |
| AFDB 1.83M (CPU extrapolated from 50k pairs spread over the set: 410 / 776 pairs/s) | ~74 min | ~39 min | 5.8 min | 4.4 min | 6.8x | 9.0x |

Prefilter sensitivity: CPU scaled 0.8926 / 0.6683 / 0.2173 (same as before the speed-ups), GPU fast
0.893 / 0.669 / 0.218, turbo 0.893 / 0.667 / 0.218. CPU times are 24 threads without DB loading; the
GPU's include loading. The scaled CPU on the 12-core desktop (~39 min) matches the LoL-align paper's
128-thread server running the original code on AFDB (38.8 min).


## 37. GPU LoL-align inside `foldseek search` (`--lolalign-gpu`)

`docs/foldseek_lolalign_scaled_gpu.patch` (applies to the Foldseek tree with the LoL-align fixes;
built on branch `lolalign-scaled-fwbw`, worktree `../foldseek_scaled`, not committed):
- CMake: `-DLOLALIGN_GPU_DIR=<lolalign_cuda> -DCMAKE_CUDA_ARCHITECTURES=120` adds this repository
  as a subproject (library `lolcuda` only) and defines HAVE_LOLALIGN_GPU.
- `--lolalign-gpu 0|1|2|3` (CPU / GPU exact / fast / turbo; in the lolalign parameter group, so
  `search` / `easy-search --alignment-type 3` pass it on). Also `--lolalign-fwbw-scaled` (NOTES 36).
- structurealign (tmalign.cpp, runLoLAlignGpu): encodes every query with hits and every target that
  occurs like the CPU path (Sequence numeric alphabets, Coordinate16), uploads them once, aligns the
  prefilter hits in chunks of whole queries (~1M pairs) with LolAlignGpu::align, finalises the records
  on the CPU (OpenMP) and applies the CPU loop's identity handling, max-accept / max-rejected,
  coverage / seq-id filters and hit order. LoLAlign got a read-only accessor for its 3Di table.

`foldseek search` SCOPe40 all-vs-all (default prefilter: 4,612,238 hits), RTX 5070 Ti + 24 threads:

| mode | lolalign step | total wall | fam | sfam | fold |
|---|---|---|---|---|---|
| GPU exact | 503 s | 536 s | 0.8511 | 0.5957 | 0.1555 |
| GPU fast | 161 s | 193 s | 0.8512 | 0.5960 | 0.1549 |
| GPU turbo | 126 s | 157 s | 0.8513 | 0.5960 | 0.1551 |

(prefilter 16 s). 400-query subset (160,270 hits): CPU 76.8 s, CPU scaled FwBw 43.1 s, GPU exact
18.6 s with output byte-identical to the CPU, fast 7.5 s, turbo 6.3 s. align() is synchronous per
chunk (no prepare / launch / finish overlap); on the same pairs the integrated step runs at
lolgpu_run's speed (NOTES 38).

## 38. Time on non-homologous hits (`foldseek search --max-seqs 4000`, SCOPe40 all-vs-all, turbo)

`--alignment-type 3` runs structurealign (3Di+AA Smith-Waterman, score only) first; only hits with
E <= `-e` (default 10) reach LoL-align. With `--max-seqs 4000`: 9,770,267 LoL pairs, of which 1.0%
same family, 2.8% same superfamily, 4.2% same fold and 91.9% different fold (non-homologous).

| setting | total wall | LoL step | LoL pairs | fam | sfam | fold |
|---|---|---|---|---|---|---|
| plain Foldseek (3Di+AA) | 89 s | - | 6.8M hits | 0.864 | 0.561 | 0.117 |
| LoL turbo, -e 10 | 352 s | 289 s | 9.8M | 0.870 | 0.630 | 0.179 |
| LoL fast, -e 10 | 440 s | 374 s | 9.8M | 0.870 | 0.630 | 0.179 |
| LoL turbo, -e 100 | 1,070 s | 975 s | 36.7M | 0.872 | 0.632 | 0.177 |
| LoL turbo, -e 1 | 120 s | 68 s | 2.1M | 0.831 | 0.576 | 0.162 |
| LoL turbo, -e 0.1 | 62 s | 18 s | 0.58M | 0.751 | 0.465 | 0.105 |
| LoL turbo, pre-score 133 | 349 s | 283 s | 9.8M | 0.870 | 0.630 | 0.179 |
| LoL turbo, pre-score 166 | 331 s | 263 s | 9.8M | 0.869 | 0.628 | 0.177 |

A tighter E-value removes exactly the remote homologs LoL-align finds. The pre-score separates badly
after the 3Di+AA filter (quantiles 5/25/50/75/95%: different fold 143/194/238/297/418, same fold
183/245/306/385/543, same superfamily 201/293/390/535/938, same family 255/407/571/826/1509; length-
normalised pre/sqrt(QT) no better): any hard skip costs sensitivity in proportion.

Refined seeds (lolgpu_run, the 9.8M pairs): 3 seeds 279 s / sfam 0.6299, 2 seeds 200 s / 0.6259,
1 seed 121 s / 0.6083. Graded refinement (`LolGpuParams::gradedMin`, `--graded S`, fast modes): pairs
whose pre-score is below S refine only their best seed (the others keep their seed anchors and still
compete in the final selection); measured:

| graded S | LoL time | fam | sfam | fold |
|---|---|---|---|---|
| off | 279 s | 0.8698 | 0.6299 | 0.1788 |
| 200 | 239 s (-14%) | 0.8691 | 0.6295 | 0.1784 |
| 250 | 197 s (-29%) | 0.8686 | 0.6266 | 0.1771 |
| 300 | 165 s (-41%) | 0.8679 | 0.6225 | 0.1743 |

Default output unchanged (byte-identical), exact mode unaffected. Foldseek: `--lolalign-graded S`
(and `--lolalign-pre-score S`). lolgpu_run on these pairs runs at the speed of the integrated step
(279 vs 289 s; the earlier "30% slower" in 37 compared different pair sets).

Validation on AFDB (independent, full-length, multi-domain --turbo, 1,825,772 pairs, paper scorer;
`work/afdb/run_graded.sh`): off 262 s, cumG 22.420, aln. quality 24.510; graded 200: 250 s (-5%),
22.419 / 24.507; 250: 241 s (-8%), 22.412 / 24.494; 300: 233 s (-11%), 22.390 / 24.460. The SCOPe-tuned
thresholds cost no measurable accuracy on full-length proteins, but save only about a third as much:
the raw pre-score grows with protein length, so fewer full-length pairs fall below a fixed S. A
length-independent criterion (pre-score / query self-score) is untested. S = 200 is safe on both sets.

## 39. Query self-score cache without the distance cache

Without the per-structure distance cache (AFDB: distances on the fly), phaseSetup recomputed the
query's O(Q^2) LoL self score (one MLP evaluation per cell) for every pair. distCacheKernel now also
runs in a self-score-only mode (out == nullptr: distances on the fly with the 20 A cutoff, same
summation order; 8 bytes per query), used whenever the full cache is off (LOLGPU_SELF_CACHE=0: old
behaviour). SCOPe 560k all-vs-all pairs, --turbo, forced on the fly (LOLGPU_DIST_CACHE=0): 7.29 ->
7.20 s (+1.3%), output byte-identical to the old build and to the cached path; cached path unchanged.
Short domains make the self score cheap next to the per-pair work; AFDB (long queries) not measured.

## 40. Cycle counters compiled out by default (LOL_PROFILE)

The per-pair cycle counters (clock64 around every FwBw call, eight phase accumulators and the pair
total in the megakernel; reported by LOLGPU_PROFILE) ran in every build. They now need -DLOL_PROFILE=1
(or LOL_STATS); otherwise lolClock() returns 0 and the bookkeeping folds away. lolgpu_run prints a hint
when LOLGPU_PROFILE finds no counters. ptxas (sm_120, megakernel): 80 registers either way; spill
stores 1,088 -> 976 B, spill loads 1,968 -> 1,812 B, stack 2,072 -> 2,056 B. SCOPe 560k all-vs-all
pairs, --turbo, 3 alternating rounds: kernel 5.664 -> 5.613 s (-0.9%), output identical.

## 41. bf16 forward buffer in the tree (build option, default off)

docs/bf16_forward_buffer.patch applied: -DCMAKE_CUDA_FLAGS=-DLOL_FWD_BF16=1 stores the fast FwBw's
forward mantissas as bf16 (default 0: byte-identical to before). Current build (best fit, graded,
counters out), --turbo: SCOPe 560k all-vs-all pairs (50 queries x all) kernel 6.25 -> 5.55 s (-11%),
AFDB 182k subset 24.57 -> 22.41 s (-9%); megakernel spill stores 976 -> 900 B; 66% of the SCOPe
lines unchanged. Sensitivity neutral (NOTES 35). A turbo-only switch at run time would need the
FwBw templates (and the megakernel) instantiated for both storage types.

## 42. Scratch sharing, smem spilling, checkpointing, pool size (AFDB 182k subset, --turbo)

Memory-limited batches, emulated with a larger pool (--mem-gb), default pool 7.24 GB (60% of free):

| pool | float kernel | bf16 kernel |
|---|---|---|
| 7.24 GB (default) | 24.53 s | 22.46 s |
| +8.8% / +11.6% (= scratch without zbuf, 0.19 QT of ~2.3 QT floats) | 23.73 s (-3.3%) | 21.60 s (-3.8%) |
| 10.20 GB | 21.98 s (-10.4%) | - |
| 11.8 GB | out of memory (per-chunk output lists) | - |

- Sharing exact / fast scratch (dropping zbuf / paux in fast modes; flagged seeds, ~0.3% of pairs, would
  have to be re-run in hybrid mode): at most ~3-4% on memory-limited data, nothing on SCOPe. Not done.
- Forward checkpointing: even the largest pool this GPU allows gains ~10%, about what the recomputation
  (~+50% forward work) would cost. Not pursued.
- The default pool (60% of free memory) is conservative: 10.2 GB ran fine and was 10% faster on AFDB.
  Sizing the pool after reserving the chunk buffers (output lists) is the cheaper lever.
- CUDA 13.2 (conda nvcc 13.2.86, driver 595.84) compiles the megakernel with more spills: spill loads
  1,812 -> 5,980 B, stores 976 -> 1,568 B, stack 2,056 -> 2,928 B. Shared-memory register spilling
  (.pragma "enable_smem_spilling") is refused ("Smem spilling should not be enabled when functions use
  abi"), even with runFwbwT force-inlined: the kernel calls the compiler's slow-path subroutines of
  IEEE div.rn / sqrt.rn (723 call sites; exact parity needs them) and vprintf. Not feasible.

## 43. LoL network as one kink per sequence separation

The LoL network (inputs x = |d^q - d^t| >= 0 and y = sign(delta) log(1 + |delta|), delta = anchor - residue;
3 ReLU units) collapses on its input range: unit 0 (bias 0.704, y weight -1.4e-4) is always active,
unit 1 always for y > 0, unit 2 always for y < 0 (holds for |delta| up to 10^6). Per separation it is
f(x) = A(delta) + B x + w max(0, d x + c(delta)): slope -0.42 up to a kink at 0.27 A (delta 1), 2.6 A
(delta 10), 7.7 A (delta 500), then -0.07. Identical to the network up to 3.6e-14 (double); in float
only the rounding differs.

CPU (Foldseek LoLAlign::lolMatrix, --lolalign-fast-lol 1): per row and anchor A, c, B, w, d once, the
distance difference fused into the loop, 4 operations per cell instead of ~13 plus a dDist pass. The
SIMD lolScore also wrote its hidden layer to memory for every cell without ever reading it; removed
(output byte-identical: CPU original path == GPU exact on 160,270 hits). foldseek search, 400 SCOPe
queries vs SCOPe40, --alignment-type 3, 24 threads: scaled FwBw 42.1 s -> + fast LoL 39.0 s (-7%);
160,252 of 160,270 lines identical to scaled FwBw alone (flipped near-ties).

GPU (fast modes, per |delta| a float4 (A+, c+, A-, c-) behind the seqDist table): no gain. SCOPe 560k
--turbo kernel 6.25 s either way, AFDB 182k subset 24.59 -> 24.80 s (+1%); spill loads 1,812 ->
1,968 B. The GPU LoL update waits on the distance loads, the network's arithmetic is hidden. Reverted.

## 44. bf16 forward buffer on by default for --turbo

The storage type of the fast FwBw's forward mantissas is now a template parameter (FwdStore<FT>,
float or __nv_bfloat16) of fwbwPass / fwbwPassU and the dispatch chain (runFwbwT, runFwbw,
runSeedFwbw, phaseSeed, phaseFwbwSequential); the megakernel is instantiated twice
(lolalignKernel<float> / <__nv_bfloat16>) and prepare() sizes the per-pair forward buffer at run time
(kp.fwdBf16). LolGpuParams::fwdBf16 = -1 (default): bf16 for --turbo, float for --fast; exact and
hybrid always float; LOLGPU_BF16=0/1 overrides. The LOL_FWD_BF16 build macro and
docs/bf16_forward_buffer.patch (NOTES 35, 41) are gone. The flagged-seed exact fallback in a bf16 pair
uses the contiguous span fwd + bnd + fwdScale (the int region of a job directly follows its float
region in all allocators; with LOL_MAXK = 2 the span is >= Q * 64 * nChMax >= Q * ceil8(T) floats).

ptxas: float instantiation unchanged (976 / 1,812 B spill stores / loads), bf16 900 / 1,788 B.
Checks: exact mode byte-identical to the CPU; --turbo (bf16) byte-identical to the former
LOL_FWD_BF16=1 build (SCOPe 560k, AFDB 182k); LOLGPU_BF16=0 --turbo and --fast byte-identical to the
float build. --turbo kernel: SCOPe 560k 6.24 -> 5.55 s (-11%), AFDB 182k 24.59 -> 22.39 s (-9%).
Sensitivity as in NOTES 35 (neutral; AFDB per query-length class in the session notes: no class worse).
The paper's --turbo numbers (23.2 min SCOPe, 4.4 min AFDB) predate this and need re-measuring.

## 45. Nsight Compute on the megakernel (turbo, bf16) and the backward prefetch

Phase shares (LOL_PROFILE build, --turbo, share of warp time): SCOPe 560k: seed FwBw 14.6%, seed
candidates 3.4%, LoL update 26.8%, refinement FwBw 51.0%, selection 2.3%, final 1.9%; AFDB 182k: 20.1 /
0.8 / 28.0 / 47.9 / 1.1 / 2.1%.

ncu (51k random SCOPe pairs, application replay, lolalignKernel<bf16>): DRAM throughput 40% of peak,
L2 31%, L1 28%, SM / issue slots 41% / 43%, IPC 1.72; occupancy 24 of 48 warps per SM (50%, limited by
registers and shared memory). 13.8 cycles between two issued instructions per warp, 44% of them waiting
on L1TEX (global / local loads). The kernel is latency-bound at half occupancy, not bandwidth-bound
(correcting NOTES 31 / 34: there the memory system was assumed to set the pace).

Stall samples by source line: ~38% at the backward pass's prefetch of the forward mantissas
(fwbw_device.cuh loadRow, the bf16 -> float conversion consumed the load at once), ~9.6% at the
per-row zero-row check (one global load per row, branched on at once), ~6.5% S0 table lookups of the
seed pass, ~5.6% target distances of the LoL update, 2.7% the job-claim spin (started[]), ~4% E scan.
Fix: the prefetch keeps the raw FT values and the zero-row flag (loaded with the row) until the next
row uses them. Byte-identical (exact parity, --turbo / --fast on SCOPe 560k and AFDB 182k); spill
stores 976 -> 1,008 B (float) / 900 -> 952 B (bf16). --turbo kernel: SCOPe 5.57 s unchanged (24 warps
per SM already cover the wait), AFDB 182k 22.50 -> 21.58 s (-4.1%; ~20 warps per SM there).
Follow-up: the zero-row test still consumed its load inside the prefetch (the == 0 comparison), and
the one-scale-per-row pass (fwbwPassU, narrow rectangles, most refinement calls) converted its
prefetched bf16 values at once and tested zeroRow directly. Both passes now prefetch the raw value
(LolScore::zeroRowRaw) and compare / convert when the row is processed. Byte-identical; --turbo kernel
SCOPe 560k 5.565 -> 5.495 s (-1.3%), AFDB 182k 21.54 -> 20.80 s (-3.5%); --fast unchanged.
Against the float turbo build of NOTES 41: SCOPe 6.24 -> 5.50 s (-12%), AFDB 24.59 -> 20.80 s (-15%).

Occupancy (LOL_MEGA_BLOCKS, launch bounds): 7 blocks per SM (72 registers; spill loads 2.8 / 3.2 KB)
and 8 blocks (64 registers; 3.6 / 3.9 KB) against 6 (80 registers, 1.8 KB): --turbo SCOPe 560k kernel
5.50 / 5.60 / 5.75 s, AFDB 182k 20.77 / 23.38 / 25.29 s. The extra spills outweigh the extra warps; 6
stays the default.

LoL update, software pipelining of the anchor loads (dq, dt, separation of the next anchor issued
before the current anchor's MLP; cached-distance path): byte-identical but no gain (SCOPe 560k
--turbo kernel 5.50 -> 5.52 s); the distance loads are covered by the other warps. Not kept.
Pitfall found on the way: `if constexpr (!FLY) { ... } else for (...)` inside the generic `cells`
lambda (FLY a constexpr local from the lambda's tag type) produced wrong LoL matrices with nvcc 12.9,
even with the original loop copied verbatim into the first branch (exact parity broken, kernel 35%
"faster"); a plain `if (!FLY)` with the same bodies is correct. Avoid `if constexpr ... else` with a
dependent constexpr local in generic device lambdas; check exact parity after every kernel change.

## 46. Pool size, best-fit threshold and the per-batch output buffers (AFDB-like data)

On AFDB the scratch pool limits the pairs in flight (long proteins: ~20% of the Q*T work is in pairs
of which fewer fit into the pool than warps are resident), so every GB of pool counts there; SCOPe is
not pool-limited.

1. Pool size. Was 60% of the free memory; now min(frac * free, free - 2.5 * perBatch - margin), at least
   20% of the free memory. perBatch = the device buffers of one batch (two batches are in flight: the
   next is launched while the current one runs; 0.5 headroom for larger later batches).
2. Best-fit threshold. The scheme was size classes unless > 20% of the work is memory-limited; with the
   larger pool AFDB fell to 19.6% and picked size classes (slower). Now best fit above 5% (AFDB 15-25%
   depending on the batch, SCOPe < 1%). AFDB 182k subset --turbo kernel 20.75 -> 18.90 s.
3. Per-batch buffers. With 1M-pair batches the reserve for the per-batch buffers kept the AFDB pool at
   7.4 GB (full AFDB, 1.83M pairs: 221.1 s; with 250k-pair batches 10.3 GB and 201.5 s, but 250k
   batches cost SCOPe 3%: 2.24M sample 24.43 -> 25.17 s, more batch tails). The buffers were ~1.5 KB
   per AFDB pair: output lists 2 * min(Q, T) ushorts padded to 256 entries, and JobOut with 200 bytes
   of profiling counters. Now: JobOut counters only in LOL_TIMED builds (56 bytes), the output lists
   16-byte aligned and in pinned, device-mapped host memory (written once per pair at the end;
   reused across batches; LOLGPU_HOST_OUT=0 restores device buffers + copy). Device memory per pair in
   a batch ~250 bytes. Full AFDB with 1M batches: 221.1 (old) -> 217.1 (slim JobOut / padding) ->
   204.9 s (host output lists, pool 10.26 GB, capped by 85% of the free memory).
4. Pool fraction. AFDB 93k (qt_q100) --turbo kernel with frac / margin 0.85 / 768 MB, 0.92 / 400 MB,
   0.95 / 300 MB: pool 10.26 / 11.10 / 11.46 GB, kernel 10.24 / 10.15 / 9.93 s. Default now 0.92 and a
   512 MB margin (local memory, driver, other processes). Full AFDB: pool 10.91 GB, 203.0 s (kernel
   198.1 s), output identical to the 250k-batch run; SCOPe 2.24M 24.36 s (unchanged). Batch size stays
   1M pairs. Exact parity checked after each step.

The rest of the device memory on AFDB (free at prepare 11.9 of 16.3 GB) is the structures: 816,791
targets, 294M residues at 14 bytes (x, y, z, aa, 3Di) = 4.1 GB. The distance cache is off there (it
would need 642 GB).

## 47. Seed scores from one table; distance caching on AFDB (no gain)

Full-AFDB profile (LOL_PROFILE, --turbo, after NOTES 46): seed FwBw 25.6%, LoL update 31.0%,
refinement FwBw 39.1% of warp time; 1579 of 1680 warps resident on average (94%: the pool no longer
limits much). On AFDB the distance cache is off (642 GB), distances are computed on the fly.

Pairs with Q*T > 700k are 3.5% of the AFDB 93k subset (qt_q100) but 19.6% of its cells; alone they
run at 0.57 Gcells/s against 1.85 for the rest (avg 508 resident warps: the longest pair, ~5.7 s,
is the critical path). The q100 subset's kernel time is close to its longest pair's time, so
throughput comparisons use the other 90,121 pairs (q100_small) as well.

1. Seed scores (S0ExpScore, IsTableScore in fwbw_device.cuh): e^{S0 / kStartT} from one 441 x 441
   table over the (aa, 3Di) classes of the query and target residue (built once by s0ExpKernel with
   the same divT / cpuLikeExp, 0.78 MB, L1 / L2 resident). Per cell one load instead of the two class
   lookups, the S0 lookup, the division and the exp; the lane's target classes are loaded once per
   chunk and kept in registers (two 16-bit classes per register). Fast seed only (the exact seed
   keeps S0Score). Byte-identical. --turbo kernel: AFDB q100_small 7.13 -> 7.05 s (-1.2%), q100
   10.16 -> 9.86 s (-3%, long pairs: seed share 33%), SCOPe 2.24M 23.54 -> 23.28 s (-1.1%); --fast
   unchanged. LOLGPU_S0_TABLE=0: off.
2. Query distance matrices cached (few queries, many targets; target distances on the fly):
   LOLGPU_DIST_CACHE=2, 1.60 GB for the 2,000 AFDB queries (pool 11.1 -> 9.6 GB). --turbo kernel
   q100_small 7.01 (fly) vs 6.97 s, q100 9.79 vs 9.82 s: no gain, the on-the-fly query distances
   are hidden by the other warps. A ring of the few query matrices in flight (jobs grouped by query)
   would only save the pool; not built. Opt-in only.
   Note: a third compiled variant of the LoL update's cell loop (query cached / target on the fly
   next to cached / both on the fly) slowed the fly variant down by ~1.5-4% (q100 9.86 -> 10.28 s)
   and made the cache look like a 1-3% gain; with two variants (target on the fly or not, query
   distances by a warp-uniform branch) fly is back at 9.79 s.
3. Batch distance tables in idle FwBw scratch (fly): the query distances of a LoL-update batch
   (computed for the row masks anyway) stored and reused by the cells (fwdScale), and the target
   distances per (anchor, column) when reused by >= 2 rows (fwd): q100_small 7.05 -> 7.10 s (query
   distances) and -> 7.32 s (both). Recomputing is cheaper than the extra stores and loads. Removed.

Exact parity checked in all three cache modes (full cache, queries only, none).

## 48. Stall sampling on AFDB; S0 in the extension stage and the flagged-seed rerun

ncu on AFDB (22,531 pairs = every 4th of q100_small, --turbo, PC sampling only:
`--metrics group:smsp__pcsamp_warp_stall_reasons --warp-sampling-interval 14
--warp-sampling-buffer-size 536870912`). Pitfalls: (1) with the pool at 92% of the free memory
SourceCounters' kernel replay fails (LaunchFailed); LOLGPU_POOL_FRAC=0.6 for profiling; (2)
SourceCounters (SASS patching) failed on > 2k AFDB pairs even then; PC sampling alone works; (3) with
the automatic sampling interval the samples covered only the start of the kernel (allocator FIFO wait
and the seed: 19% / 18% / 10% of the samples on three lines, no LoL update at all); a fixed interval
gives shares that match the LOL_PROFILE phases. Attribute samples per SASS address (the mixed
cuda,sass export lists an inlined instruction under several source lines).

Samples (innermost line in lolalign_kernel.cu / fwbw_device.cuh; sampled stalls, not throughput):
FwBw passes 34%; distances (caDist2, dqAt, dtAt) 14%; the serial exact FwBw (fwbw_cpuexact.h) 11%;
phaseAdvance 5% + its S0 lookups ~4% (line `c.lol[k] += s0qt(c, k / T, k % T)`: integer division and
modulo and the S0 chain per cell); phasePrepare (LoL update loops) 8%.

1. phaseAdvance (multi-domain extension stage: S0 added to the LoL matrix once per seed) row by row
   with S0 from a 441 x 441 class table (KParams::s0Raw, the second half of the s0ExpKernel buffer):
   no division / modulo, one table load per cell. LOLGPU_ADV_TABLE=0: old loop.
2. A flagged fast seed FwBw (maxP 0) is rerun with the exact emulation; in fast modes that was the
   serial one on lane 0 (fwbw_cpuexact.h). Now the warp-parallel emulation (runFwbwExactWarp, the
   one exact mode uses; it falls back to the serial code itself on NaN / inf). Same scratch.
   LOLGPU_EXACT_WARP=0: old.
Both byte-identical (AFDB q100_small and q100, SCOPe 2.24M; exact parity). --turbo kernel: AFDB
q100_small 7.06 / 7.08 -> 6.95 / 6.95 s (-1.7%; separately: 1. -0.5%, 2. -1.8%), q100 9.85 / 10.28
-> 9.18 / 9.17 s (-7 to -11%: the longest pair's seed is flagged, its serial rerun was on the
critical path), SCOPe 2.24M 23.23 s unchanged (no flagged seeds, single-domain).
The sampled shares overstate the gains: a warp stalled on a long dependency chain (one active lane)
does not take issue slots from the other warps of a latency-bound kernel.

## 49. foldseek search: chunk overlap in runLoLAlignGpu, re-measured with the current kernel

runLoLAlignGpu (tmalign.cpp) now pipelines like lolgpu_run: while the GPU aligns chunk k, chunk k + 1
is parsed, prepared and launched (its kernel follows k's), then chunk k's records are finalised and
written while k + 1 runs (LOLGPU_OVERLAP=0: one chunk at a time). It logs the encoding time, the time
spent waiting for the GPU and the other host work.

SCOPe40 all-vs-all `foldseek search --alignment-type 3 --lolalign-gpu 3 --threads 24` (turbo; kernel of
NOTES 44-48: bf16, pool, S0 tables, warp-parallel exact rerun):

| run | total wall | prefilter | structurealign gate | LoL step | hits | fam | sfam | fold |
|---|---|---|---|---|---|---|---|---|
| --max-seqs 4000, overlap off | 333.1 s | 16.5 s | 49.8 s | 266.6 s | 9.77M | 0.8702 | 0.6291 | 0.1787 |
| --max-seqs 4000, overlap on | 318.5 s | 16.5 s | 46.6 s | 255.2 s | 9.77M | 0.8702 | 0.6291 | 0.1787 |
| default max-seqs, overlap on | 145.3 s | 16.3 s | 16.4 s | 112.3 s | 4.61M | 0.8521 | 0.5951 | 0.1545 |

Overlap on / off byte-identical (md5 of the sorted hits). Without overlap the host part is small:
structure encoding 0.76 s, parsing + finalising + writing 4.5 s, GPU 258 s; the overlap hides it and
the gaps between kernels (LoL step -4.3%, total -4.4%). With overlap the host timer absorbs the time
prepare / launch block on the running batch, so the split of the two timers is not meaningful there.
Against NOTES 37 / 38 (older kernel, no overlap): --max-seqs 4000 total 352 -> 318.5 s, LoL step 288.6
-> 255.2 s (-12%); default max-seqs total 157 -> 145.3 s, LoL step 126 -> 112.3 s (-11%). Plain
Foldseek (3Di+AA, CPU structurealign): 88.8 s / 47.1 s total, structurealign 72.3 / 30.8 s; the LoL
search takes 3.6x / 3.1x as long end to end. The LoL step is GPU-bound: 9.77M prefilter pairs at
~38k pairs/s (these pairs are harder than random all-vs-all pairs, NOTES 38).

Scaling caveat (not addressed): all queries with hits and all targets that occur are encoded and
uploaded once (14 bytes per residue). For AFDB-sized searches the distinct targets of all chunks
would not fit on the GPU; per-chunk structure sets (double-buffered for the overlap) would be needed.

## 50. Per-chunk structure sets (searches larger than the device memory); mode effect on SCOPe

Library: `prepare(pairs, qs, ts)` gives a batch its own structures (pairs index into them). launch()
uploads them on the upload stream with the batch's query self scores (distCacheKernel, self only);
finish() frees them after the kernel (stream-ordered). Two batches stay in flight. No distance cache
in this mode (distances on the fly, bit-identical). The pool reserve counts the batch's structures.
lolgpu_run: LOLGPU_BATCH_SETS=1 (each chunk copies its structures out of the full sets). Byte-identical
to the global upload: exact parity, SCOPe 2.24M --turbo (24.6 vs 24.3 s: no cache), AFDB q100
(kernel 9.22 vs 9.17 s).

Foldseek (runLoLAlignGpu): a first pass collects the queries with hits and the targets that occur and
their residues; if their structures take more than 25% of the free device memory (LOLGPU_CHUNK_STRUCT=1
/ 0 forces / disables), every chunk encodes and uploads only its own structures, and a chunk also ends
at min(1.5 GB, 10% of the free memory) of structures. Encoding (Sequence, Coordinate16) now runs in
parallel (one encoder per thread), in both modes. SCOPe40 search, --max-seqs 4000, turbo,
--lolalign-multidomain 0, 9,770,267 LoL pairs: global upload (auto: 0.055 GB) LoL step 168.9 s, per chunk
forced 176.0 s (+4%, no distance cache; encoding of all chunks 1.2 s); identical hits (md5).

Mode effect (same search): --lolalign-multidomain 1 (Foldseek default) fam / sfam / fold 0.8702 /
0.6291 / 0.1787, total 318.5 s, LoL step 255.2 s; --lolalign-multidomain 0 0.8881 / 0.6671 / 0.2187,
total 232.6 s, LoL step 168.7 s. The paper's SCOPe numbers are single-domain (NOTES 11: same 0.035
superfamily gap on the 6.77M prefilter pairs); on single-domain SCOPe the extension stage adds
alignments that rank false positives higher, and costs a third of the LoL time.

## 51. End-to-end foldseek search on AFDB data (per-chunk structures, pool reserve)

Pool reserve fix: the pool is sized once, from the first batch; with per-batch structures a later chunk
could carry more structures than the first (up to the chunk budget) and the next allocation could
fail. `LolGpuParams::batchSetBytes` (the largest structure set a batch may carry) now enters the
reserve; foldseek sets it to the chunk budget plus the largest set of one query with its hits (a
chunk ends after the query that crosses the budget).

`foldseek search work/afdb/db/queryDB work/afdb/db/tsub --alignment-type 3 --lolalign-gpu 3 --threads 24`
(2,000 full-length queries, 816,791 targets; default max-seqs, -e 10, multi-domain), RTX 5070 Ti:
prefilter 156 s (CPU), structurealign gate 9 s, LoL step 117 s, total 282 s, 1,168,946 hits; 633,237
targets with hits, structures 3.3 GB. Auto mode uploaded them once (< 25% of the free memory);
LOLGPU_CHUNK_STRUCT=1 (4 chunks, pool 11.4 GB): LoL step 114.5 s, identical hits (md5). Max RSS 9.7 GB.
Cross-check: lolgpu_run on the 1,168,946 output pairs (112.8 s, 10.4k pairs/s): score and query /
target start / end identical for all pairs, E-values equal; seq id equal up to foldseek's printing
(9 pairs with seq id exactly 0.010 print as 0.001; convertalis' alnlen without -a is estimated from
the coordinates, so it is not compared).

## 52. Foldseek's GPU prefilter (--gpu 1) with GPU LoL-align, AFDB data

Build: `cmake -DENABLE_CUDA=1 -DENABLE_PROSTT5=0 -DLOLALIGN_GPU_DIR=<lolalign_cuda>
-DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc` (worktree
`build_gpu2`; libmarv and lolcuda in one binary, 2.5 min; ProstT5 off only to skip the ggml-CUDA
build; CUDA 12.6 in PATH cannot target sm_120). Target DB padded with `foldseek makepaddedseqdb`
(3.3 s; aa / ca / headers linked, 3Di copied). `--gpu 1` replaces the k-mer prefilter by the ungapped
GPU prefilter (all targets scored, top max-seqs kept).

`foldseek search queryDB tsub(_pad) --alignment-type 3 --lolalign-gpu 3 --threads 24` (2,000 queries,
816,791 targets, default max-seqs 1000, -e 10, multi-domain):

| | k-mer prefilter (CPU) | ungapped prefilter (GPU) |
|---|---|---|
| prefilter | 156.1 s | 28.2 s |
| structurealign gate | 9.2 s | 13.2 s |
| LoL step | 116.9 s | 151.5 s |
| total wall | 282.5 s | 193.2 s |
| hits / targets with hits | 1,168,946 / 633,237 | 1,037,652 / 461,291 |

Only 475,578 hits are shared (identical scores and coordinates: the LoL step does not depend on the
prefilter). Hits found only with the k-mer prefilter score higher (LoL score median 2,870, 90%
11,026) than those found only with the GPU prefilter (1,784 / 5,040). Per query (self hit excluded),
sum of the top-n LoL scores, k-mer vs ungapped: top 1 higher in 364 vs 90 queries (sum -4.4% with
the GPU prefilter), top 10 1,122 vs 253 (-11.2%), top 50 1,552 vs 322 (-18.1%). On full-length
(multi-domain) proteins the ungapped prefilter misses many structurally similar targets that the
k-mer prefilter finds (proxy: LoL score; no ground truth for this search). Untested: --gpu 1 with a
larger --max-seqs to recover them (more LoL pairs).

## 53. The structurealign gate in the LoL search workflow (how much it removes, what it costs)

`--alignment-type 3` runs structurealign (3Di+AA Smith-Waterman, score only) on the prefilter hits
and passes only E <= -e (default 10) to LoL-align (upstream design, like the TM-align path).
Prefilter vs gate output, re-run from the logged commands:

| set | prefilter hits | after the gate | kept | gate (CPU, 24 threads) |
|---|---|---|---|---|
| AFDB queryDB x tsub (default max-seqs 1000) | 2,000,000 (every query at the cap) | 1,168,946 | 58.4% | 9.5 s |
| SCOPe40 all-vs-all, --max-seqs 4000 | 38,777,563 | 9,770,267 | 25.2% | 47.4 s |

SCOPe: -e 100 (36.7M of the 38.8M pairs, i.e. nearly no gate) gave sfam 0.632 vs 0.630 for a 3.4x
longer LoL step (NOTES 38). AFDB: the 831,054 removed pairs aligned with lolgpu_run (--turbo,
multi-domain, 86 s): LoL score median 1,347 / 90% 3,579 / 99% 10,310 against 3,523 / 13,698 / 35,274
for the kept pairs. Ranked by LoL score over all prefilter hits, removed pairs would take 3.0% of the
top-1 places (59 queries; top-1 score sum +0.1%), 6.1% of the top-10 (395 queries; +0.3%), 12.3% of the
top-50 (+0.9%) and 16.5% of the top-100 (+1.6%). Without the gate the LoL step would grow by ~74% on AFDB
(4x on SCOPe) for gains in the lower ranks; the gate stays. Note that on AFDB every query fills the
prefilter cap (max-seqs 1000), so max-seqs, not the gate, limits what LoL-align can find there.

## 54. Metal backend (Apple GPUs, fast modes)

Port of the megakernel to Metal (`src/metal/`: `fwbw.metal`, `lolalign.metal`, host
`lolalign_metal.mm`, runner `tools/lolmetal.cpp` -> `lolmetal_run`). Same phases, functions and
comments as the CUDA kernel; fast modes only (`--fast`, `--turbo`, `--pre-score`). Not ported:
exact / hybrid / serial forward-backward, trace, refinement B, seed skip, target cutoff, batched
pipeline, multi-warp FwBw. The kernels are compiled at run time (MSL 3.2, `MTLMathModeSafe`; no Xcode
needed to build). Machine: MacBook Pro (Mac15,8), M3 Max, 40 GPU cores, 64 GB, macOS 26.6.

Foldseek tree on the Mac: public master (463739e0) + `docs/foldseek_lolalign_fixes.patch`, adapted
(local branch `lolalign-gpu-fixes`): upstream already has both out-of-bounds fixes, only the seed
`seqDist` precedence fix was added. Master's LoLAlign differs from the reference revision (seed
temperature retry, `candidateSeeds` vs `numStartAnchors`, new scoring; CPU score columns differ), so
CPU runs on the Mac are a sanity check only (`-DLOLCUDA_INSTRUMENT_REF=OFF`: no trace hooks;
`LDDT.cpp` added when present). SCOPe40 DB built from the PDB files with the prebuilt Foldseek
binary (`createdb`), SCOP lookup and `bench.noselfhit.awk` from github.com/steineggerlab/foldseek-analysis.

Design differences to CUDA:
- Scratch: no forward-progress guarantee between threadgroups, so no allocator / ring with waits.
  Every persistent simdgroup of a dispatch owns a fixed slot sized for the dispatch's largest pair.
- Warp primitives -> `simd_*`; width-8/16 shuffles of the exact scheme emulated by index; `__syncwarp`
  -> `simdgroup_barrier` (only in uniform control flow); no `clock64` (no in-kernel profiling).
- The seed fallback (flagged fast seed FwBw) uses the warp-parallel CPU scheme with Metal's precise
  exp / log instead of the glibc ports (no double precision on the GPU), i.e. not bit-exact.
- `LOLMETAL_MAXK` (default 4): columns per lane of the multi-chunk FwBw. CUDA keeps 2 (register
  ceiling of the whole kernel); on the M3 (dynamic register allocation) 4 is faster, 8 slower.

Validation: Foldseek example (28 x 28): 817 / 900 alignments identical to the CPU (master);
Metal output deterministic. SCOPe40, 200 random queries (seed 42) x 11,211 (2.24M pairs, 59 counted
queries; not the query set of section 32): fam / sfam / fold 0.921 / 0.598 / 0.232 (turbo). An
independent review of the port against the CUDA source found no logic, layout or warp-primitive
error.

Full SCOPe40 all-vs-all, Metal --turbo, single-domain (125.7M pairs, no prefilter, 3,566 counted
queries; 83 min at 25.3k pairs/s on the MacBook, 200 ms buffers, on power): **0.9155 / 0.7000 / 0.2320**
vs 0.9172 / 0.7015 / 0.2327 on the RTX 5070 Ti (section 22) - the same within fast-mode rounding.
Two benchmark pitfalls on the Mac first gave 0.9115 / 0.6158 / 0.2028:
- `bench.noselfhit.awk` of github.com/steineggerlab/foldseek-analysis has an off-by-one in the superfamily
  and fold denominators (`sfamCnt - (famCnt - 1)` instead of `sfamCnt - famCnt`, the same for fold):
  superfamily / fold values too low. The correct script (and the same lookup) is in
  github.com/soedinglab/LoLalign-analysis, `scope_benchmark/` (cloned to `work/scop/LoLalign-analysis`).
- `createdb` strips the `.1` / `.2` / `.3` of the 51 multi-chain SCOPe domain files (`d1apy.1` -> `d1apy`,
  the three `d1o7d.*` all -> `d1o7d`), and the awk counts every hit to a name missing from the lookup as
  a false positive. Fixed in `work/scop/scopdb.lookup` (original kept as `.lookup.orig`; `d1o7d.*` by
  length 37 / 93 / 291); older outputs are renamed with `work/scop/namefix.tsv` before the benchmark
  (the three `d1o7d` are not recoverable from them).
Port check on the same database and 100 queries (1.12M pairs, public awk, old names): CPU reference
(Foldseek master, eval = sqrt of the same raw score, i.e. the same ranking) 0.8843 / 0.6173 / 0.2191,
Metal --fast 0.8845 / 0.6184 / 0.2186, --turbo 0.8864 / 0.6209 / 0.2216; identical alignments Metal
--fast vs CPU: family 71%, superfamily 73%, fold 69%, unrelated 91% (CUDA fast vs CPU ~71%, section 14).
The SCOPe numbers above in this section that come from the 200-query samples (0.92 / 0.60 / 0.23) were
computed with the faulty awk and names; their differences between variants are still valid.

### Sharing the GPU with the display (incident)

The first full all-vs-all run (one command buffer per 1M-pair chunk, ~30 s each, 24 GB scratch pool
+ 4.5 GB distance cache) got WindowServer killed by its GPU watchdog after ~1 h (user-visible
"crash"; no kernel panic): persistent threadgroups never yield, so the compositor's GPU work starves;
memory pressure (340 MB free) added to it. Fixes:
- a batch runs as pieces of ~`LOLMETAL_CB_MS` (default 200) ms of estimated GPU time, one command
  buffer each, ordered by an event (speed estimate from the core count, updated per batch);
- slot memory follows the pair sizes (pool 3-6 GB on SCOPe), pool <= 25% and distance cache <= 15%
  of the GPU working set.
With 70 ms buffers the desktop was "a bit laggy"; long unattended runs need the user's consent.

Command buffer length (50 queries, 560k pairs, turbo; a buffer drains with its slowest pairs, ~one
pair latency ~25 ms per buffer):

| buffer | GPU time | pairs/s | share |
|---|---|---|---|
| 100 ms | 16.2 s | 31.0k | 84% |
| 200 ms (default) | 14.3 s | 34.4k | 93% |
| 2,000 ms (laggy) | 13.4 s | 36.9k | 100% |

Tried without gain: overlapping consecutive buffers on two queues with two pool halves (the GPU
time-slices between queues: 13.9k pairs/s, 2x slower); ending each buffer with the smallest pairs
("fillers", 20 / 35%: no change, the drain is per-pair latency, not pair size).

### Throughput and limits

200-query sample, turbo: 38.6k pairs/s (K = 4, 200 ms buffers; K = 2: 35.9k), i.e. ~42% of the
RTX 5070 Ti (91.4k, section 32, different queries). Sustained runs on the MacBook throttle: the
all-vs-all ran at 37-41k for the first minute and ~24k after 30 min (query lengths constant along
the DB, Energy Mode "Automatic"); identical short runs varied by up to 35% after long load. A short
Metal System Trace showed the GPU at its maximum performance state 92% of the time.

Phase cost by duplication (run a phase twice, output byte-identical; 10 queries, 112k pairs, turbo,
1 s buffers, baseline 3.17 s GPU, +-1%): refinement FwBw twice +2.24 s, seed FwBw twice +0.57 s;
seed phase only (`--pre-score 1000`) 0.44 s. Duplication overestimates (the doubled seed FwBw costs
more than the whole seed-only run): refinement FwBw ~55-70%, seed phase ~15%, LoL update + selection
+ bookkeeping ~15-30% (CUDA, section 31: 45 / 13+4 / 32+4+2).

Refinement rectangles (`LOLMETAL_STATS=1`; cost model of section 13: row step 4 on the row-scale path,
10 per row and chunk on the segment path; turbo, 5.5M calls): R, C <= 64: 65% of calls, 7% of the
cost; both > 64: 11% of calls, 71% of the cost. Running a rectangle in the cheaper orientation
(transposed score view, same model) would save 16% (turbo) / 18% (fast) of that cost, but measured
+5.5% time in fast mode (lanes read the scores down a column: strided loads) and it cannot keep the
turbo glue rows; removed. Packing narrow rectangles into one simdgroup: at most 7% of the cost, not
tried. The E scan of the row-scale path with the hardware `simd_prefix_exclusive_sum` (ge = 0):
identical alignments, same time (reverted). Precise vs fast `exp` in the FwBw: 1-3%, within noise.

Profiling without Xcode is limited to these experiments (no clock in MSL). With Xcode: `xcrun xctrace
record --template 'Metal System Trace'` gives performance states, thermal state and shader-timeline
PC samples (template option `shaderprofiler`); hardware counter sets ("Performance Limiters") and
source-line costs need the Instruments / Xcode GUI. `MTL_CAPTURE_ENABLED=1
LOLMETAL_CAPTURE=x.gputrace` writes one command buffer (a middle piece of the first batch, ~5 GB
with the distance cache) for Xcode's shader profiler.

### Seed policies (fewer refined seeds)

Forced-seed runs (`LOLGPU_FORCE_SEED=r`: only the candidate of rank r is refined, `LOLMETAL_SEEDINFO=1`:
selection score of the result as last column) let any choice of refined seeds be simulated per pair
(best selection score among the chosen ones, like phaseFinal); simulated top 3 reproduces the real
3-seed run. One refined seed runs at 82-87k pairs/s vs 36k for three (2.2x).
200-query sample (seeds 0-4): the best seed (by selection score, 1 of top 5) has rank 0 / 1 / 2 / 3 / 4 in
34 / 23 / 18 / 14 / 11% of the pairs (homologs: family 40%, superfamily 32%, fold 29% at rank 0);
for homologs the runner-up ends within 0.3% (family) / 1.5% (superfamily) / 2.9% (fold) of the best
(median). Candidate features do not predict the winner: diagonal Kadane score (the current rank),
seed posterior, Kadane segment length, and an alignment-free superposition score (Horn superposition
on the Kadane segment, TM-score-like sum over query residues of 1 / (1 + (d_min / d0)^2);
`LOLMETAL_SEEDDUMP`) pick the best seed no better than the current rank or chance. Duplicate final
alignments among the top 3 seeds: family 44%, superfamily 16%, fold 8%, unrelated 4% of the pairs.

1000 counted queries (random among the 3,490 the benchmark counts, outside the 200; 11.2M pairs,
turbo; paired per-query difference to the 3-seed run, mean +- SE):

| policy | seeds / pair | fam | sfam | fold | d sfam | d fold |
|---|---|---|---|---|---|---|
| 3 seeds (default) | 3.00 | 0.9090 | 0.7016 | 0.2175 | | |
| escalate if rank-0 eval >= 0.01 | 2.11 | 0.9079 | 0.6992 | 0.2155 | -0.0024 +- 0.0006 | -0.0020 +- 0.0005 |
| escalate if >= 0.02 | 1.69 | 0.9068 | 0.6978 | 0.2153 | -0.0038 +- 0.0008 | -0.0021 +- 0.0005 |
| escalate if >= 0.03 | 1.45 | 0.9039 | 0.6963 | 0.2145 | -0.0053 +- 0.0010 | -0.0030 +- 0.0008 |
| escalate if >= 0.05 | 1.20 | 0.9032 | 0.6945 | 0.2137 | -0.0071 +- 0.0014 | -0.0038 +- 0.0008 |
| top 2 | 2.00 | 0.9067 | 0.6929 | 0.2114 | -0.0088 +- 0.0017 | -0.0061 +- 0.0017 |
| top 1 | 1.00 | 0.8953 | 0.6660 | 0.1971 | -0.0356 +- 0.0032 | -0.0204 +- 0.0030 |

(LoLalign-analysis awk, corrected names.) Escalation (refine rank 0; ranks 1-2 only if the rank-0 result's eval reaches theta) dominates top 2.
No policy is lossless; e.g. theta 0.02: ~1.55x (interpolated from the 1- and 3-seed speeds) for -0.5%
superfamily / -1% fold (relative). The 200-query sample (59 counted queries) could not resolve this.

Implemented as an opt-in (`--escalate THETA`, LolGpuParams::escalateTheta; Metal only): after the first
seed the kernel computes the eval finalizeRecord would report for it (slotEval; multi-domain: the better of
the slot and its extension copy by selection score) and refines the other seeds only if eval >= THETA;
phaseFinal then considers only the refined seeds. Default output unchanged. 1000 counted queries,
theta 0.02: 57.1k vs 37.9k pairs/s (1.51x), 0.9067 / 0.6981 / 0.2154 (simulated 0.9068 / 0.6978 / 0.2153);
99.74% of the 11.2M pairs identical to the simulation (the rest: first-seed evals at the threshold -
float in the kernel, double on the host - and the 3,000 d1o7d pairs).
`--batch` (2 s command buffers) / `--cb-ms` set the command-buffer length for unattended runs.

### Hardware counters (Instruments)

The counter set needs a template saved in the Instruments GUI (Metal System Trace, Counter Set
"Performance Limiters", shader timeline, performance state "Maximum"; user template
`~/Library/Application Support/Instruments/Templates/LoLMetal.tracetemplate`). The template stores the
counter profile and the GPU device id; Apple's shipped templates leave both at 0, so editing them is
not enough. Recording: `xcrun xctrace record --template <tpl> --launch -- lolmetal_run ...`; the
`metal-gpu-counter-intervals` export (5.6 GB XML for 5 s of kernel) is aggregated by
`work/trace/counters.py` (time-weighted means while kernel occupancy > 5%).

10 queries (112k pairs), turbo, means while the kernel runs:

| counter | value |
|---|---|
| kernel occupancy / occupancy manager target | 24% / 34% |
| top performance limiter / instruction throughput limiter | 43% / 47% |
| integer and conditional limiter (utilization) | 38% (31%) |
| integer and complex / F32 / control flow limiter | 24% / 17% / 14% |
| L1 cache limiter, buffer L1 miss rate | 5%, 29% |
| L1 read bandwidth, of it stack (thread-private) reads | 613 GB/s, 355 GB/s (49% of the L1 read accesses) |
| stack writes | 2.5 GB/s |
| last-level cache limiter, DRAM bandwidth | 29%, 148 GB/s (~37% of ~400 GB/s) |

No unit is saturated: latency-bound at low occupancy (like CUDA, section 17). Apple-specific: half of the
L1 read traffic is read-mostly thread-private memory (stack) - presumably the per-pair context and
the score / sink functors passed by reference, i.e. re-read through memory on every use - and
integer work is the busiest pipe (64-bit index arithmetic on 32-bit ALUs).

Fix (kept, byte-identical output): score functor / posterior sink passed by value, 32-bit indices in the
forward-backward and the score / sink accesses, the LoL update's context fields as locals with 32-bit
indices (host guard: Q * T and the forward buffer < 2^31 elements). 10 queries, 3 alternating runs:
GPU 3.047 s -> 2.806 s (by-value functors + 32-bit FwBw, -7.9%) -> 2.749 s (+ LoL update, -9.8%).
Counters after the fix: integer and complex limiter 23.6 -> 8.8%, stack share of the L1 read accesses
49 -> 35% (355 -> 303 GB/s), last-level cache limiter 29 -> 43%, DRAM 148 -> 287 GB/s, occupancy
unchanged (24%). The remaining stack reads (context fields in the other phases) are the next target.

Counters of the alignment kernel alone (command buffers labelled `lolalign` / `distcache`; their GPU
intervals from `metal-gpu-intervals`, `work/trace/kintervals.py`, filter in `counters.py`): DRAM
246 GB/s (~60% of ~400 GB/s), last-level cache limiter 36%, instruction throughput limiter 35%,
kernel occupancy 21% with the occupancy manager's target at 44%, stack 35% of the L1 reads. The
distance-cache build is only 67 ms of 3.2 s. 10 queries, 1 s buffers, 2 alternating rounds each:

| change | GPU time | |
|---|---|---|
| current (24 simdgroups per core, 4 per threadgroup) | 2.78-2.80 s | |
| 1 / 2 / 8 simdgroups per threadgroup | 2.77-2.81 s | no effect |
| 12 / 16 / 20 simdgroups per core | 4.04 / 3.39 / 2.99 s | too little latency hiding |
| 32 / 48 / 64 simdgroups per core | 2.89 / 2.84 / 2.82 s (pool 7.5 / 11.3 / 13.9 GB) | memory system saturates |
| pass results in locals (fwbwPass / fwbwPassU) | 2.80-2.84 s | no gain (compiler already does it) |
| forced inlining of the drivers and phases | 2.85 s | slower |

All outputs byte-identical. At 24 simdgroups per core the kernel is balanced between latency hiding
and the memory system (each simdgroup streams a scratch area of a few hundred KB, together far more
than the caches). Further gains need less memory traffic per pair. Tested (10 queries, 3 alternating
rounds, current kernel 2.76-2.80 s):

| variant | GPU time | output |
|---|---|---|
| forward values written and read twice (extra scratch, `LOLMETAL_SCRATCH_PAD=1`) | 3.15-3.26 s (+13-17%) | identical |
| forward values stored as bfloat16 | 3.68-3.80 s (+33%) | 67% identical; 76k of 5.7M FwBw calls flagged (P > 1 + 1e-3; float: 186) -> reruns and temperature restarts |
| LoL matrix stored as fp16 (float arithmetic) | 2.94-2.96 s (+7%) | 96.5% identical, flags unchanged |
| forward pass run twice (identical values) | 3.72-3.74 s (+34%) | identical |

The forward-value traffic costs 13-17% (upper bound of what recomputing the forward values in the
backward pass could save), one extra forward pass 34% (~25% without its own writes): recomputation
(checkpointing) would lose ~10% - the kernel is bound by the chain of row steps, which recomputation
lengthens. Reduced precision is slower on the M3 and changes results (fp16 half range is too small
for the row-scale path, bfloat16 too coarse for the posterior checks). Not adopted, not implemented.

Sensitivity of the precision variants (1000 counted queries, 11.2M pairs, LoLalign-analysis awk, paired
per-query difference to the current kernel, mean +- SE):

| variant | pairs/s | fam | sfam | fold | d sfam | d fold | flagged FwBw calls |
|---|---|---|---|---|---|---|---|
| current | 37.9k | 0.9090 | 0.7018 | 0.2175 | | | 11k of 495M |
| bfloat16 forward values | 27.3k | 0.9093 | 0.7064 | 0.2201 | +0.0045 +- 0.0019 | +0.0026 +- 0.0020 | 6.8M of 505M |
| fp16 LoL matrix | 33.4k | 0.9090 | 0.7020 | 0.2173 | +0.0002 +- 0.0001 | -0.0001 +- 0.0003 | 11k of 495M |

Per pair vs the current kernel (alignment identical / mean relative e-value change): fp16 LoL family
97% / 0.04%, superfamily 96% / 0.08%, fold 94% / 0.16%, unrelated 97% / 0.28%; bfloat16 44-46% / 1.8-3.6%
for homologs, 71% / 12% unrelated (mean e-values unchanged). Neither loses sensitivity; both are slower.
The slightly higher sensitivity with bfloat16 comes with 600x more flagged calls (reruns on the robust
segment path, temperature restarts), i.e. a changed algorithm course rather than rounding - a lead for
an explicit parameter study (refinement temperature), not for reduced precision.

Why fp16 LoL storage is slower (counter profile of the alignment kernel, 10 queries; rates, totals =
rate x time with fp16 ~7% longer): DRAM 246 -> 185 GB/s (-20% of the bytes in total), last-level cache
844 -> 762 GB/s (-4%), instruction throughput utilization 13.4 -> 12.7% and integer / conditional limiter
33.0 -> 30.7% (the same instruction count), buffer L1 writes 109 -> 88 GB/s, occupancy unchanged (21%).
Less memory traffic, no more instructions, no unit busier - the time goes into latency: the half -> float
conversion sits before the exp of every row step and the LoL update converts twice per cell, i.e. on
the dependent chain that bounds the kernel.

fp16 distance table (query cut / target distances of the per-structure cache stored as fp16, float
arithmetic; the LoL update's stalling loads, section 23): 10 queries 2.75 vs 2.80 s (-2%, 3 alternating
rounds), 95.9% identical alignments; 1000 counted queries 37.5k vs 37.9k pairs/s (not paired in time),
0.9087 / 0.7018 / 0.2178, paired differences -0.0003 +- 0.0003 / -0.0001 +- 0.0002 / +0.0003 +- 0.0002;
alignments identical 97 / 95 / 93 / 97% (family / superfamily / fold / unrelated), mean relative e-value
change 0.04 / 0.11 / 0.20 / 0.47%. Sensitivity unchanged, at most ~2% faster (the LoL update is only
15-30% of the time on the Mac): not adopted.

Byte-identical traffic / latency ideas (10 queries, 3 alternating rounds, current kernel 2.79-2.81 s; all
outputs identical): clearing only the LoL rows [minLol, maxLol) after each seed 2.79-2.80 s (no gain);
prefetching two rows ahead in both FwBw paths (register shift) 2.88-2.90 s (+3%); pairs grouped by query
(`LOLMETAL_ORDER_QUERY=1`, shared query distances in the caches, no fillers) 2.86-2.88 s (+2%). Not
adopted. Theoretical limits from the counters of the current kernel (35k pairs/s in the profile):
F32 11.6% utilized (~300k pairs/s at 100%), instruction issue 13.4% (~260k), all ALUs 21% (~165k),
integer / conditional 27.5% (~130k), DRAM ~62% of ~400 GB/s (~57k at ~7 MB per pair): the ceiling is the
memory traffic per pair, and latency keeps the kernel below it.

Not done yet: exact / hybrid mode on Metal (needs double-precision emulation of the glibc expf /
logf, `fp contract(off)`, precise sqrt / division); the CUDA build after the CMake changes is untested
(no CUDA on the Mac).

## 55. A100 (MPCDF Raven): instruction-cache bound, LOL_A100_TUNING

Raven: 4x A100-SXM4-40GB (sm_80, 1.41 GHz, 108 SMs) per GPU node, Slurm partitions gpu (1 day) and
gpudev (1 node, 15 min), account mbc_gpu. Build: gcc/13, cuda/12.8, CMAKE_CUDA_ARCHITECTURES=80,
Foldseek master + fix commit (upstream, so -DLOLCUDA_INSTRUMENT_REF=OFF), data in /ptmp. Inputs of all
numbers below: SCOPe40 DB from the Mac (`createdb` of the PDB files), the 200-query sample of section
54 (2.24M pairs, --turbo --multidomain 0), kernel time (lolgpu_run "kernel"), run-to-run spread < 0.2%.

Profiling on Raven (lessons): ncu counters fail on the gpu partition ("driver resource unavailable",
DCGM monitoring of hpcmd; `srun hpcmd_suspend` does not release the GPU counters) -> profile on gpudev.
Kernel replay saves/restores the multi-GB scratch per pass (40x slower, 15-min limit): use
`--replay-mode application` (deterministic output). Set TMPDIR to /ptmp (diskless nodes). Batch scripts
need `#!/bin/bash -l`; module order gcc -> cuda -> nsight_*; the ncu/nsys in the CUDA dir are stubs;
CMake picked the system GCC 7.5 (/usr/bin/cc) in one job -> CC/CXX/CUDAHOSTCXX set explicitly.
SourceCounters PC sampling is capped (~3.7M samples, ~5% of a 0.25 s kernel): per-region stall shares
are start-biased (allocator, seed, first wide rectangles over-represented); executed-instruction counts
are exact.

Baseline (metal-backend, same CUDA code as main): 52.81 s (42.5k pairs/s); 1,000-query set of
section 54: 43.3k pairs/s, sensitivity 0.9096 / 0.7045 / 0.2175 (Mac: 0.9090 / 0.7018 / 0.2175; fast-mode
rounding differs per architecture, below). One A100 = ~40% of the RTX 5070 Ti on the same queries.

Profile (20k pairs): SM 23%, DRAM 12%, occupancy 37.5% (80 registers, 6 blocks x 4 warps), 24.6 stall
cycles per issued instruction, of which no_instruction 65%, long_scoreboard 14%, wait 10%. The
megakernel is ~140k SASS instructions (2.2 MB) per instance; 13% are ever executed; 90 / 99 / 99.9% of
the executions are in the hottest 42 / 119 / 191 KB, beyond the SM instruction caches, and 24 warps per
SM in different phases need different code at the same time. 46% of the no_instruction samples are in
fwbwPass, which exists in several hot copies (BWD x GE0 x K x score type).

Variants (each built in the job, 13 md5 checks: fast, turbo, exact md1/md0, hybrid, batched, batched
turbo, 10-query exact / hybrid / turbo md1, 20k, 200-query):

| variant | 200-query | identical |
|---|---|---|
| bwd as a run-time flag (one fwbwPass / fwbwPassU copy for both passes) | -22.4% | yes |
| 8 / 5 / 4 blocks per SM | -3.8 / +1.3 / +7.5% | yes |
| cold paths __noinline__ (S0 seed FwBw, refinement B) | -2.6% | yes |
| fwbwPass / fwbwPassU __noinline__ | +2.4% | yes |
| fwbwWarp / fwbwWarpU __noinline__ | +3.5% (stack 1768 -> 2976 B) | yes |
| LOL_MAXK 4 (needed a scratch fix: bf16 + exact seed fallback overran) | +28.8% | no |
| GE0 as a run-time flag | +13.5% (stack +38%) | no |
| best-fit allocator (LOLGPU_RING=1 selects best fit, not the ring) instead of size classes | +125% | yes |
| static scratch ring (LOLGPU_SCRATCH=ring) instead of size classes | -0.02% (p20k -0.8%) | yes |
| run-time bwd + 7 / 8 / 10 blocks | +10 / +16 / +61% vs run-time bwd | yes |
| run-time bwd + cold __noinline__ | -21.3% | no (fast) |

Run-time bwd: 40.96 s, stall cycles 18.4 per instruction (no_instruction 8.4, long_scoreboard 4.6),
hot set 27 / 100 / 167 KB, but local-memory spill requests 2.6x (1.28e9). Analysis (ptxas -v, PTX local
depots, SASS joined with the source counters): stack frame 2.1 KB = 904 B kernel objects (Ctx 560 B,
PairState, functor temporaries) + 400 B serial-exact arrays (unused in fast modes) + ~830 B spill
slots; local traffic 1.78e9 LDL/STL (5% of the instructions, ~80% of the L1 sectors), 64% of it in the
row loop of fwbwPass<LolScore> (42.5 local operations per row step): score-functor fields reloaded
through a pointer (26% of all local traffic), sign-extension words of 32-bit ints widened for size_t
index math (13%), prefetch staging (the prefetched bwd mantissa is spilled right after its load: the
most-stalled instruction, 2% of the samples). LoL update: 30% of the executed instructions; e0/W,
e0%W are 102 of 141 instructions per outer iteration; the dt load is the largest single wait.

| on top of run-time bwd | 200-query | identical |
|---|---|---|
| score functor / sink by value | -0.6% | yes |
| 32-bit FwBw / LolScore / ProbSink indices (+ host guard < 2^31) | -4.5% | yes, with runSeedFwbw __noinline__ |
| LoL update: incremental (row, col) instead of divisions, hoisted fields | -4.2% | yes |
| all three | 36.31 s (-11.3%; -31.2% vs metal-backend, 61.7k pairs/s) | yes, with runFwbwT __noinline__ |

FMA-contraction trap: twice a faster variant was not identical because a changed inlining context made
nvcc contract `pM*expGo + pF*expGe` the other way round (fma(pF, expGe, pM*expGo)); the __noinline__
pins on runSeedFwbw / runFwbwT restore the original contraction. Quick check before a GPU run: nvcc -ptx
of lolalign_kernel.cu and compare the per-function float-op sequences (scripts in
/ptmp/lasre/lolalign/var/spillfix-combo-ptx on Raven: fcnt.py, fline.py, seqcmp.py).

RTX 5070 Ti (same inputs, sm_120): metal-backend 21.21 s, run-time bwd 21.37 s (+0.7%), all three
22.01 s (+3.8%); identical outputs among them, exact == CPU ref_fix_md1. Blackwell is not
instruction-cache bound with this kernel (section 17: memory bound). Hence LOL_A100_TUNING
(fwbw_device.cuh): 1 when compiling device code for sm_80, 0 otherwise, -DLOL_A100_TUNING=0/1 forces
it; =1 is token-identical to the combination, =0 to metal-backend (PTX identical for sm_90 / sm_120).
Measured: A100 default 36.40 / 36.36 s, A100 forced 0 52.81 / 52.77 s, 5070 Ti default 21.20 s, 5070 Ti
forced 1 22.0 s, all outputs identical to their architecture's reference. The 2^31 host guards are only
compiled into builds that can contain the tuned code (LOLCUDA_IDX32_GUARD: an sm_80 target or the
switch forced). The default follows the compile target: compute_80 PTX JIT-compiled on a newer GPU runs
the tuned code -> build for each generation ("80;90;120"). H100 (sm_90): untested; the tuning shrinks
the sm_90 code by the same 20% (ptxas), whether Hopper is instruction-cache bound needs an A/B run
(GWDG Grete has H100s).

Fast / turbo / hybrid outputs differ between sm_80 and sm_120 builds of the same source already for
metal-backend (e.g. 200-query turbo md5 8b74374be5fd vs 12e9d72dc024: per-architecture code generation,
FMA contraction, math functions); exact mode is identical across the GPUs. Fast-mode output is
reproducible per GPU architecture, not across architectures.

Foldseek's GPU prefilter on the same A100 (200 queries x 11,211, `foldseek search --gpu 1`, MMseqs2-GPU
/ CUDASW4 `GaplessFilter_strided_PSSM_singletile<__half2, ...>`, one instance per query-length tile, plus
a CUB radix sort): ~79 ms of kernels (prefilter step 0.86 s), ~28M pairs/s. ncu: 5.8 stall cycles per
instruction, 0.66 issued per scheduler (LoL-align after the tuning: ~0.32), IPC 2.6, no spills, no
instruction-cache stalls; the stalls are not_selected / selected / math_pipe_throttle (FP16 pipe busy):
a tight, specialised inner loop limited by the hardware. 88 blocks of 512 threads for 108 SMs on this
small DB.

Follow-up round (final build f627565, 6 blocks):

Paired harness (~/projects/lolvar/run_pair.sh on Raven): reference and variant built in one job,
q200 alternated A/B three times on the same GPU, median ratio. Null test (A = B) -0.02%, runs within
0.1%; separate jobs on different nodes differ by up to 1.2% for the same SASS, more than the effects
below, so single-job comparisons across nodes are no longer good enough.

Stall breakdown on the final build (20k input): 18.4 cycles per issued instruction as before; the
last three changes removed instructions, not latency. Representative input (every 30th pair of the
200-query set: 74,740 pairs, all 200 queries): 17.3 cycles, no_instruction 7.25 (42%),
long_scoreboard 4.4, wait 2.5. The default PC-sampling interval fills the buffer in the first ~5% of
the kernel (no_inst share 17.5% there); --warp-sampling-interval 11-13 spreads samples over the whole
kernel (share 43%, matching the counters). Where the instruction stalls are (spread sampling, 20k):
the hottest 6.7 KB (50% of executions) still has 24% of them, the next 18 KB 39%, the next 74 KB
(9% of executions) 33%, the remaining 1.6 MB 0.4%. The four hot loops are 6-9 KB each (LoL fwbwPass
row loop, seed fwbwPass, fwbwPassU Ku=2 / Ku=1, plus the LoL update); time share per top-level part
on the representative input: fwbwWarp 46%, phasePrepare 23%, fwbwWarpU 15%, phaseSeed 4.8%,
phaseSelect 2.6%, allocHead 2.2%, phaseFinal 1.8%. Reading: the six warps of a scheduler are in
different phases and evict each other's loops from the instruction caches.

Test of that reading: the batched pipeline (--batched; one kernel per phase, all warps of a kernel in
the same phase), 20k input: no_instruction 1.57 cycles per instruction (0.15-0.5 in kBatchPrepare /
FwSys / SetupSeed / Finish, 4.9 in kBatchFwWarp) against 8.03 in the megakernel, total 8.2 against
18.4. But it is 55% slower (fast mode both, identical output: kernel 0.359 s vs 0.232 s): 13.6% warps
active (96-207 registers per kernel), kBatchFwWarp 74 ms of 267 ms, launch and sync overhead. Note:
--batched --turbo runs fast mode (its md5 equals --fast).

Less state per pair, more warps (6 parallel analyses of registers, stack, warp-uniform state): the hot
LoL fwbwPass loop needs ~84-93 words at 79 usable registers; the uniform datapath is unused. Measured:
- prefetch off (-DLOL_SEG_PREFETCH=0 -DLOL_U_PREFETCH=0): +1.0%, 13/13 identical.
- 7 blocks: the static shared memory (3700 B + 1 KB reserve per block) does not fit the 32 KB carveout
  at 7 blocks, so the driver picks 64 KB and L1 shrinks 160 -> 128 KB. Forcing that carveout at 6 blocks
  (LOLGPU_CARVEOUT=39) alone costs +5.7%; part of the earlier 7/8-block penalty was this, not spills.
- var/smem7: exact staging shares the LoL anchor batch per warp (union, SHARED 3188 B, 7 blocks fit
  32 KB): 7 blocks 36.78 s (was 37.74 s), 7 blocks + prefetch off paired +0.14% vs final: no gain from
  more warps once L1 is kept. Not merged.

Allocator (allocHead 6% of stall samples on the 20k input): an in-order gate, not memory: a job whose
size class differs from its warp's block waits until all earlier jobs have started (deadlock freedom
when the pool runs out). avs20k has 2 distinct queries, so 80% of its jobs change class (q200: 7-23%).
The static ring, which has no gate and runs plain LPT order, measured paired on q200: 35.64 s vs
36.33 s (-1.89%, 13/13 identical, reproduced on a second node; on metal-backend it was -0.02%: the
current build does less work per job). The LOLGPU_POOL_STATS line is printed before the LOLGPU_SCRATCH
override and shows the automatic choice, not the one that runs. Open: the RTX 5070 Ti before making
the ring the default for non-memory-limited inputs.

Final scoring on the CPU instead of phaseFinal: at most ~2% of kernel time, against an estimated 4-12 s
of work on 18 CPU cores for q200; not pursued.

Where the A100 stands now: still latency bound (24 warps per SM, each waiting ~17-18 cycles per
instruction, 42% of it instruction fetch). Small byte-identical steps are exhausted (each 0-2%) apart
from the ring. The remaining large lever is phase coherence (warps of a scheduler in the same phase,
or a competitive phase-split pipeline): the batched profile shows it can halve the stall cycles per
instruction, but both routes are a restructuring of the kernel core. Throughput per node: the 4 GPUs
of a Raven node (lolgpu_run uses one GPU).

## 56. CPU node vs GPU, fast mode, same pairs; phase-scheduler go/no-go

Same 2,242,200 pairs (200 SCOPe queries x 11,211, avs200q, --multidomain 0), wall time including loading.
CPU: Foldseek PR branch (ee4ef015, scaled-mantissa FwBw) `foldseek lolalign` on a pair DB made from the
list (tsv2db; the module reads only the target key of each line), one full Raven node (2x Xeon Platinum
8360Y, 72 cores, AVX2 build). GPU: lolgpu_run (50d30cf), --fast unless noted.

| hardware | wall | vs CPU node |
|---|---|---|
| CPU node, scaled FwBw, 144 threads (72 threads: 145 s) | 111 s | 1.0x |
| CPU node, log-space FwBw (original arithmetic), 144 threads | 191 s | 0.58x |
| 1x A100 --fast (kernel 57.5 s) | 60.6 s | 1.8x |
| 1x RTX 5070 Ti --fast (kernel 33.7 s; office, Ryzen 9 7900X host) | 35.5 s | 3.1x |
| 4x A100 (one GPU node), pairs split by query into 4 equal-work parts, one process per GPU | 19.1 s | 5.8x |
| 1x A100 --turbo / 4x A100 --turbo | 38.5 s / 13.0 s | 2.9x / 8.5x |

SCOPe (59 of the 200 queries evaluable; fam / sfam / fold up to the first FP): CPU scaled 0.9254 / 0.6658
/ 0.2664, CPU log-space 0.9251 / 0.6656 / 0.2703, GPU fast 0.9251 / 0.6691 / 0.2677, GPU turbo 0.9201 /
0.6795 / 0.2732 (CPU scores are written with 4 significant digits by convertalis: ties). Mac (M3 Max, 12
P-cores), `foldseek search` 200 queries vs SCOPe40 --alignment-type 3: log-space 58.8 s, scaled 35.9 s
(1.64x; LoL-align step 57.0 -> 34.0 s), identical hit pairs (77,210), same top hit for all queries.

The earlier GPU/CPU factors (NOTES 36: 5.6-9.3x) were turbo against a 12-core desktop. Fast mode against
a server node: one A100 1.8x, one 5070 Ti 3.1x, a 4-GPU node 5.8x. Fast is 1.6x slower than turbo on
both GPUs (A100 57.5 vs 35.6 s kernel, 5070 Ti 33.7 vs 21.2 s).

Phase-coherent scheduler, go/no-go (A100, var/p0, paired q200 turbo, all 13 md5 identical):
- premise: lockstep (one pair repeated 25,920x, all warps in the same phase) vs mixed (25,920 different
  pairs of the same size band): no_instruction 6.71 -> 1.79 cycles per instruction (typical band),
  15.9 -> 5.9 (narrow), 3.1 -> 0.5 (wide); time per instruction -24 to -35%. Plain timing lock/mixed:
  A100 0.73 / 0.72 / 0.63, RTX 5070 Ti 0.93 / 1.33 / 0.92 (not fetch-bound). Upper bound (lockstep also
  shares data).
- overheads of cutting a pair at the stage boundaries (after seed, after the LoL update, after each
  iteration): phases __noinline__ +2.75%; PairState through global memory word by word in every lane
  +5.1%, both +10.7%; slim (lane 0 stores PairState + JobDesc with 16-byte st.global.cg, all lanes
  load them, Ctx rebuilt, phases inlined) +3.9%, plus two queue atomics per stage +4.6%. The copies are
  negligible; the cost is losing values across the cut (stack 2016 -> 2224 B). Lane 0's PairState is
  enough for the whole warp (md5 identical).
- %warpid is stable for a warp's lifetime (0 of 2592 changed), but %warpid % 4 matches the warp's index
  in its block only by chance (624 / 2592): a scheduler must group by %warpid.
Net estimate for a real scheduler: about half the lockstep gain minus >= 4.6% overhead, i.e. 5-13% on
the A100, for a 2-3 week restructuring of the kernel core and only on fetch-bound GPUs. Not built.

Also in this round (var/arch-tuning): lolgpu_run formats output records on 16 threads (q200 wall
41.66 -> 38.80 s on the A100, 23.36 -> 23.04 s on the 5070 Ti; byte-identical), and the static ring is
the default scratch scheme when the pool does not limit concurrency (A100 q200 kernel -2.0%, 5070 Ti
-0.6%; best fit unchanged for memory-limited inputs).

## 57. Lost paths in the block-scaled forward-backward: how often, and does it matter (CPU, Mac)

Mechanism (external review): values that share one exponent (scaled CPU: row x 16 columns; original
Foldseek code: the same blocks with a running log offset, the local-start term is exp(-current_max); GPU
fast/turbo: a whole row up to 64 columns, else 32-column segments) can only hold values within ~2^126 of
the group maximum. A path starting next to a much stronger one (or inside its gap tails) underflows to 0,
including its local-start "+1", and never reappears. No flag fires (finite P, slightly small Z).

Measurement: Foldseek PR branch (ee4ef015) with a local, uncommitted check in runFwBw<false, 0>
(worktree ../foldseek_refcheck): every FwBw call recomputed in double precision with log-sum-exp per cell
(the recurrence of FwbwScaled.h), compared cell by cell; LOL_REF_ORACLE=1 runs LoL-align on the exact
posteriors instead. The reference agrees with the scaled kernel to < 1e-6 in 99.9% of the calls (model
validated). `foldseek search` 200 SCOPe queries vs SCOPe40, --alignment-type 3, 77,210 pairs, M3 Max:

| FwBw calls | calls | max|dP| >= 0.1 | lose a cell with P_ref >= 0.1 |
|---|---|---|---|
| seed, scaled kernel | 75,670 | 288 (0.38%) | 286 |
| seed, log-space fallback (scaled flagged) | 1,540 | 623 | 613 (worst P 8.7e29) |
| refinement, scaled kernel | 34.2M (~443 per pair) | 4,089 (0.012%) | 3,960 |
| refinement, log-space fallback | 5,067 | 2,596 | 2,558 (worst P inf) |
| original code alone (10 queries): refinement | 1.97M | 213 | 212 (worst P 4.4e9) |

Effect on the final results (same 77,210 pairs in all three):

| | identical alignments (coords + CIGAR) | score differs > 1% | same top hit |
|---|---|---|---|
| scaled vs exact | 91.1% | 5.3% | 199 / 199 |
| original vs exact | 75.1% | 16.0% | 199 / 199 |

SCOPe (prefilter pairs, 59 evaluable queries): scaled 0.8593 / 0.5662 / 0.1554, original 0.8589 / 0.5641
/ 0.1730, exact 0.8593 / 0.5694 / 0.1612 (fold rests on few hits: +-0.01). So the lost paths are real but
do not change the top hits or the sensitivity; the scaled arithmetic is closer to exact than the original
(which is imprecise in every call, 1e-4 - 1e-3). Not fixed. Candidate fixes if ever needed: Z_fwd vs Z_bwd
check + temperature retry (the PR branch already resets the gap terms on retries, 9e0829dd), a double
fallback, or two exponents per block. The GPU modes share the mechanism (fast: coarser groups; exact:
the original's arithmetic).

Follow-up (point 5 of the review: the fallback). Flagged scaled calls fell back to FwBwAligner's log-space
blocks, which in exactly those cases are often far off (above). Variants, 200 queries, vs the exact run:

| flagged calls (6,967 = 0.02%) handled by | identical alignments | score > 1% off | SCOPe fam / sfam / fold |
|---|---|---|---|
| log-space blocks (PR as before) | 91.11% | 5.26% | 0.8593 / 0.5662 / 0.1554 |
| maxP = 0 -> temperature retry (as the GPU fast modes) | 90.73% | 5.54% | 0.8537 / 0.5688 / 0.1548 |
| double log-sum-exp per cell (FwBwScaled::runExact) | 92.37% | 4.28% | 0.8593 / 0.5686 / 0.1577 |

The retry restarts the whole refinement iteration at T+2 and changes all its rectangles, so it moves away
from exact. runExact costs nothing measurable (37.1-37.9 s vs 37.8-39.2 s wall, noise). Committed on the
Foldseek PR branch lolalign-fixes-scaled-fwbw (local, not pushed); output byte-identical to the tested
variant, --lolalign-fwbw-scaled 0 unchanged. GPU fast/turbo still use the retry on flagged calls
(2,117 of 97.6M calls on q200 turbo); matching the CPU would need a double path there.
