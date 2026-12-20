# LoL-align on CUDA — Implementation Spec & Handoff

This document is a working brief for implementing a GPU (CUDA) version of **LoL-align**
(Reifenrath et al., "LoL-align: sensitive and fast probabilistic protein structure alignment"),
as integrated in **Foldseek** (`github.com/steineggerlab/foldseek`).

It contains: what the CPU code actually does (including quirks that matter for parity), a
measured CPU cost profile, the GPU architecture to build, milestones with acceptance criteria,
a validation strategy, and performance targets for H100 / RTX 5070 / RTX 5070 Ti.

> **Ground rule:** the C++ code is the source of truth, not the paper. Where they differ, follow
> the code. Keep the CPU path intact and selectable; the GPU path is an additional backend.

---

## 1. Source map

| File | What's in it |
|---|---|
| `src/strucclustutils/LoLAlign.h` / `.cpp` (~1000 lines) | The whole algorithm: seeding, iterative refinement, LoL-score MLP (hard-coded weights), final scoring |
| `lib/mmseqs/src/alignment/Fwbw.h` / `.cpp` | SIMD forward–backward (`FwBwAligner`), `initScoreMatrix`, `forward`, `backward`, `computeProbabilityMatrix` |
| `src/strucclustutils/tmalign.cpp` | Driver (`runStructureAligner`): per-thread `LoLAlign` + `FwBwAligner` objects, OpenMP loop over hits, short-protein special cases |
| `src/strucclustutils/LoLAlignProbability.h` (+ `...Weights.h`) | 40-feature homology-probability MLP (40→32→16→1) |
| `src/commons/LDDT.cpp/.h` | LDDT used as a feature |
| `src/commons/LocalParameters.cpp` | Defaults: `multiDomain=1`, `candidateSeeds=10`, `refineSeeds=3`; `--blocklen` default 16 (mmseqs `Parameters.cpp`) |
| `src/workflow/StructureSearch.cpp` | `--alignment-type 3` → runs module `lolalign` with `par.lolalign` params |
| `lib/mmseqs/lib/libmarv` | Existing GPU prefilter used by Foldseek-GPU (reuse its padded-DB / device-residency patterns) |

---

## 2. The algorithm as implemented (parity-critical details)

Notation: query length Q (rows i/j), target length T (cols k/l). `sal` = `startAnchorLength`
(3 normally; 0 if Q < 10 or Q ≤ 15; 1 or 0 for very short targets — see `tmalign.cpp`).

### 2.1 Per-query precompute (`initQuery`)
- Query distance matrix `distanceij` with **20 Å cutoff** (entries > 20 Å set to 0; diagonal 0).
  "Neighbor" ⇔ `distanceij[a][b] > 0`.
- `qqScore` = Σ over all query pairs (a,b) with `distanceij>0` of g(Δd=0, s(a−b)) + 3·Σ_a DiScore(a,a).
  In single-domain mode divide by (Q·Q)^0.25.
- Also `lddtcalc->initQuery`, `lolProb.prepareQuery` (contact graph of query).

### 2.2 Scores
- **3Di+AA score:** `S0[i][k] = 1.4·subMatAA.subMatrix[aaQ][aaT] + 2.1·scoringMatrix3Di[3diQ][3diT]`.
  - `scoringMatrix3Di` is the **hard-coded** 20×20 table in `LoLAlign.h`.
  - `subMatAA` is BLOSUM62 built with bitFactor `aaFactor` (1.4 when the `lolalign` module runs with
    the default alignment-type), i.e. it is already scaled/rounded. **On the GPU, copy the exact
    `short subMatrix[21][21]` values from the CPU `SubstitutionMatrix` instance**; do not re-derive.
  - Residue numbering comes from `Sequence::numSequence` (AA via BLOSUM alphabet, 3Di via `mat3di.out`).
- **LoL MLP** `g(Δd, s)` — 2 inputs → 3 ReLU → 1, weights `w1[2][3]`, `b1[3]`, `w2[3]`, `b2` in `LoLAlign.h`:
  - `Δd = |d_q(anchorQ, j) − d_t(anchorT, l)|` (target distances are **not** cut off)
  - `s = copysign(1, anchorQ − j) · log(1 + |anchorQ − j|)`
  - `g = b2 + Σ_k w2[k]·max(0, w1[0][k]·s + w1[1][k]·Δd + b1[k])`
  - (Paper says inputs are (d_ij, d_kl, i−j); code uses the above. Follow the code.)
  - For fixed (anchor, row) `s` is constant ⇒ `g` is **piecewise linear in Δd with ≤ 3 kinks**.
    You may precompute segment slopes/intercepts per (anchor,row) — identical function up to rounding.

### 2.3 `align()` flow
1. `S = S0` written into `lolScoreMatrix` (Q×T). Target distance matrix `distancekl` (no cutoff).
2. **Seed FwBw** on the full Q×T with `go=-6, ge=-3, T=2` (`startAnchorGo/Ge/T`).
   Retry: `while (maxP == 0 && T <= 30) { T += 2; rerun }`.
3. **Candidate seeds** (`candidateSeeds`=10 iterations):
   - Scan P over `i∈[sal, Q−sal)`, `j∈[sal, T−sal)`. Even iteration: ascending scan with `>=`;
     odd iteration: descending scan with `>`. Early exit after a row once `maxScore >= fwbw.maxP`.
     (Tie-breaking differs by direction — reproduce if you want parity on ties.)
   - Diagonal through the max: copy `S0` along the diagonal into `lolScoreVec`, add **+200** at the seed.
   - For offsets `i = -sal … sal-1` (**asymmetric**: 6 offsets for sal=3) add LoL contributions along the
     diagonal (vector `lolScore`, which skips entries with dist < 0, i.e. beyond the 20 Å cutoff).
   - ⚠ **Likely upstream bug, preserve for parity:** the seq-distance there is computed as
     `(maxIndexX+i - startRow + j)` (operator precedence), not `(maxIndexX+i) - (startRow+j)`.
   - Score = `maxSubArray(lolScoreVec)` (Kadane).
   - `alignStartAnchors`: mark the 2·sal+1 diagonal cells as anchors (status 2) and **zero P and S
     at those cells** (this changes subsequent scans).
4. Zero `lolScoreMatrix`. Sort candidates by score ascending (`indexSort`); refine the top
   `refineSeeds` (=3) taken from the end of the sorted index.
5. **Refinement loop per seed** (`iteration < 1000`), FwBw params `go=-1.5, ge=0, T=4` (`lolGo/Ge/T`):
   1. Enumerate rectangles with `calcGap` (anchors stored as Q- and T-length int masks: 0 = free,
      1 = old anchor, 2 = new anchor; `calcGap` treats any nonzero as anchored).
      For each rectangle run `lolMatrix`: for every **status-2** anchor (aq, at), for each row j in the
      rectangle with `distanceij[aq][j] > 0`, add `g` to every column l of the rectangle.
      `lolMatrix` also updates `minLolMatrixIndex` / `maxLolMatrixIndex` (row range that received any
      LoL contribution). These are **not reset between seeds** (only at the start of `align`).
   2. Convert status 2 → 1.
   3. `maxP` floor = **0.5 in iteration 0, else `lolMinP` = 0.7**.
      Loop rectangles again via `calcGap(..., maxLolMatrixIndex, targetLen)` (rows bounded by
      `maxLolMatrixIndex`; note `gaps[0] = minLolMatrixIndex` is overwritten inside `calcGap`, so the
      min bound is effectively unused — replicate exactly). For each rectangle: FwBw on S/T;
      `maxP = max(maxP, rect.maxP)`; if `rect.maxP == 0`: if `T > 30` reset T and break, else `T += 2`
      and **restart the rectangle loop from the beginning** (maxP not reset). Copy P into
      `probabilityMatrix`.
   4. Reset T. **Anchor selection:** for each rectangle, for each row i, take the **first** column j
      (ascending) with `P[i][j] > maxP − 0.1` and both i and j unanchored → mark status 2, then
      **break to the next row** (≤ 1 new anchor per row per pass).
   5. If no new anchors: if `multiDomain && !addSeq` → `addSeq = true`, `minLol=0`, `maxLol=Q`,
      add `S0` to the whole `lolScoreMatrix` (`addForwardScoreMatrix`), copy the current anchor masks
      (as status 1) into slot `startAnchorIndex[numStartAnchors − iter − 1 − seedNumber]`, and continue
      iterating. Otherwise break.
   6. After the seed: zero `lolScoreMatrix`.
6. **Final selection** over `seedIter` = 3 slots (6 in multi-domain: the 3 refined + 3 pre-extension
   copies): total = Σ over all aligned pairs (a,b) with `distanceij>0` of g(|d_q−d_t|, s) (A² MLP evals).
   Initial best = `std::numeric_limits<float>::min()` (smallest *positive*, not lowest — quirk).
7. **Score of the best set:**
   - `maxAA3DiScore` = Σ DiScore over aligned pairs; self-hit vector (Δd=0) and real vector (A² each)
   - `normSelf = Σ_a vec[a]/vecSelf[a]` (NaN-guarded)
   - `eval = sqrt(max(0, ((maxLol + 3·maxAA3Di)·normSelf / A) / qqScore))`; single-domain additionally
     `/ (Q·T)^0.25`
   - Backtrace from masks (M/I/D), trim leading gaps, LDDT, `lolProb.predict(...)`,
     `result.score = round(prob·10000)`.

### 2.4 Forward–backward semantics (`Fwbw.cpp`)
- **Local** alignment with three states (M, E, F), affine gaps. Recurrence (linear space):
  `ZM_ij = (ZM_{i-1,j-1} + ZE_{i-1,j-1} + ZF_{i-1,j-1} + 1)·exp(S_ij/T)`,
  `ZE_ij = ZM_{i,j-1}·e^{go/T} + ZE_{i,j-1}·e^{ge/T}`, `ZF_ij = ZM_{i-1,j}·e^{go/T} + ZF_{i-1,j}·e^{ge/T}`.
  (go/ge passed as negative numbers.) `Z = Σ_ij ZM_ij`. `P_ij = ZM_ij·ẐM_ij / (exp(S_ij/T)·Z)`.
- CPU rescales per (row, block of `blocklen` columns) and stores log values. Padding columns get
  score `FLT_MIN_EXP`. Read `backward()` for the exact mirrored recurrence.
- With **ge = 0** (refinement), the E recurrence is a plain prefix sum along the row.
- Implement the **same math**, not the same scaling scheme; but see §6 on numerics.

---

## 3. Measured CPU profile (why the GPU design looks the way it does)

Measured with an instrumented standalone build of `LoLAlign.cpp` + `Fwbw.cpp` (see §8), one AVX2
core (Xeon @ 2.1 GHz VM), Foldseek `example/` structures (28 structures: globins ~150 aa, TIM dimer 494 aa).

| | Globin pairs (Q·T≈29k) | TIM dimer 494² (Q·T≈244k) |
|---|---|---|
| ms / pair (multi-domain) | 7.3–8.0 | 51 |
| ms / pair (single-domain) | 5.1 | 49 |
| ns·core per Q·T cell | ~270 | ~210 |
| FwBw calls / pair | 171 | 84 |
| FwBw cells | 7.4 × Q·T | 4.9 × Q·T |
| LoL MLP updates | 16 × Q·T | 12 × Q·T |
| Refinement iterations (3 seeds) | 36 | 17 |
| Time split | FwBw 51%, LoL update 10%, final scoring/LDDT/prob ~20%, rest scans/bookkeeping | similar |

**FwBw rectangle size distribution** (globins): ~74% of calls are ≤ 256 cells but hold ~2% of cells;
≥ 75% of cells come from a few large rectangles (seed full-matrix pass ≈ 13–20% of FwBw cells, plus
the first 1–3 refinement iterations). Full-matrix CPU FwBw cost: ~12 ns/cell (blocklen 16),
~9.5 ns/cell (blocklen 32); in situ ~17–22 ns/cell because of small rectangles.

**Consequences:**
- Offloading only FwBw with CPU control is a non-starter (~170 tiny launches per pair, Amdahl ≤ 2×).
  **The entire per-pair loop must run on device.**
- The kernel must handle a few big DP problems efficiently *and* hundreds of tiny ones without
  launch/sync overhead.

---

## 4. GPU architecture

### 4.1 Data residency
- Target DB on device: Cα coordinates (decode `Coordinate16` in-kernel), AA and 3Di numeric
  sequences, padded/offset layout (follow libmarv conventions). Hit lists from the (GPU) prefilter.
- Per query (shared by all its targets): coordinates, AA/3Di, **Q×Q neighbor bitmask** (d ≤ 20 Å;
  31 KB for Q=500 → shared memory; fall back to global/L2 for long queries), `qqScore`, query-side
  `lolProb` contact data.
- Distances are **never stored**; compute d from coordinates (in shared memory) on the fly.
- Constant memory: MLP weights, 21×21 AA table, 20×20 3Di table, gap constants, homology-MLP weights.

### 4.2 Kernel 1 — Seeding (one CTA per pair)
- Full Q×T FwBw with on-the-fly `S0` (`go=-6, ge=-3, T=2`), with the temperature-retry rule.
- **No P matrix storage:** seed selection = block-level **top-K** (K≈70 suffices: each of 10 picks
  zeroes ≤ 7 cells) over the valid index range, then sequentially emulate the 10 picks including the
  7-cell zeroing and tie-break order.
- Diagonal rescoring (+200, asymmetric offsets, Kadane) for 10 candidates; output top 3 seeds
  (+ ranking needed for multi-domain slot copies).

### 4.3 Kernel 2 — Refinement megakernel (one persistent CTA per (pair, seed))
The three seeds are independent → 3× parallelism. Each iteration fully on-chip:

1. **Rectangles:** anchor masks in shared memory; one warp reproduces `calcGap` enumeration
   (ballot + prefix scans, or a straight serial port — Q is small). Store rectangle list in smem.
2. **Fused LoL update** (cell-centric, no atomics): warps own rows j of a rectangle, lanes own columns;
   for each new anchor (compacted list) with `bit(aq, j)` set, accumulate g in registers; one RMW per
   cell per iteration. Precompute `d_t(at, ·)` rows for the new anchors in smem (or compute with rsqrt).
   Track min/max LoL row indices exactly like the CPU.
3. **FwBw over all rectangles:**
   - Tiny/medium rectangles: **one warp per rectangle**, many rectangles concurrently per CTA.
     Rows sequential; lanes hold k columns each; M/F from previous-row registers + `__shfl_up`;
     E as a warp-level linear-recurrence scan (decay `a = e^{ge/T}`, powers `a^{k·Δlane}`); for ge=0
     it is a plain inclusive scan.
   - Large rectangles: column strips per warp, **pipelined wavefront** (warp w processes row i after
     warp w−1 publishes its strip-boundary M/E/F for row i via smem flags/ring buffer).
   - Precompute `exp(S/T)` once per cell (1 MUFU), reuse in fwd/bwd/posterior.
   - Rescale per row (or per strip, closer to CPU), log-scales in a small array.
   - Forward buffer: rectangles ≤ ~32k cells in shared memory; larger in a global scratch slab
     (fp32 first; fp16 + per-row scale as an optimization).
4. **No posterior matrix storage:** posterior row sums ≤ 1 and the threshold is ≥ 0.4 (iteration 0)
   / ≥ 0.6 (later) ⇒ at most **2 qualifying cells per row** (1 after iteration 0). The backward pass
   computes P on the fly and keeps per row the top-2 (col, P) plus a CTA-wide max. Then one warp
   walks rows in order and applies the CPU greedy rule exactly (first column ascending, both free,
   ≤ 1 per row).
5. Termination, multi-domain `addSeq` branch (add `S0` to the whole LoL matrix, save anchor-mask
   copy into the extra slot), temperature retry — all on device.

LoL matrix: Q×T fp32 per (pair, seed) in a global scratch pool (L2-resident when concurrency is bounded).
**Alternative for very long proteins / low memory:** recompute S_jl from *all* anchors within 20 Å
each iteration instead of storing it — exact (rectangles only shrink, so every live cell has seen every
anchor), ~20× more compute, zero matrix storage.

### 4.4 Kernel 3 — Final scoring (one CTA per pair)
A² LoL passes for up to 6 slots + self-hit, DiScore, `eval` formula, CIGAR/backtrace + trimming,
LDDT, the 40-feature extraction and 40→32→16→1 MLP. Embarrassingly parallel.

### 4.5 Scheduling & host integration
- Persistent grid, atomic job queue, jobs sorted by Q·T descending (LPT); 2–3 size classes with
  different CTA configs (e.g. 128 / 256 / 512 threads). Keep ≥ a few hundred pairs in flight; batch
  across queries.
- Integrate behind `--gpu 1` in `runStructureAligner` (`tmalign.cpp`) for `lolalign` /
  `--alignment-type 3`, honoring `--lolalign-multidomain`, `--candidate-seeds`, `--refine-seeds`,
  coverage/accept/reject options (note: `maxAccept`/`maxRejected` chunking in the CPU driver).
- Output must be byte-compatible `Matcher::result_t` records (`eval`, `score`=prob·10000, cov, seqId,
  positions, backtrace).
- Fallback to CPU for pairs exceeding device limits (configurable length cap).

---

## 5. Milestones & acceptance criteria

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Build Foldseek normally; add instrumentation + dump mode (seeds, anchor masks per iteration, P maxima, final scores) | Golden dumps for SCOPe40 subset + AFDB subset |
| M1 | Standalone CUDA FwBw (generic score matrix + on-the-fly score functor; warp and pipelined variants) | Posteriors match CPU within ~1e-4 abs on random + real matrices, both parameter sets; unit tests |
| M2 | Seed kernel | Same seed (i,j) as CPU for ≥ 99% of pairs; diff report for the rest |
| M3 | Refinement megakernel | Per-iteration anchor sets match CPU for the large majority of homologous pairs (see §6) |
| M4 | Final scoring kernel | eval/prob within 1e-3 of CPU given identical anchor sets |
| M5 | Foldseek integration (`--gpu 1`), end-to-end `easy-search --alignment-type 3` | Benchmark-level equivalence (§6) |
| M6 | Performance: fp16 forward buffer, piecewise-linear MLP, smem tiling, size classes, (clusters on H100) | Targets in §7 |

Build: CMake option (e.g. `-DENABLE_CUDA_LOLALIGN=1`), target `sm_90` (H100) and `sm_120`
(RTX 50 series). Keep the CPU code path unchanged and default.

---

## 6. Numerics & validation (important)

LoL-align is **numerically sensitive**: changing only the CPU FwBw block length 16→32 changed 95/756
pair outputs, including 91/650 globin–globin (homologous) pairs — mostly ±1–2 aligned residues,
occasionally large (eval 0.557 → 0.448). Threshold decisions (`P > maxP − 0.1`) flip on rounding.
Therefore:

- Do **not** target bitwise identity. Validate on **benchmark metrics**:
  - SCOPe40 (11,211 domains, 3,566 queries): ROC1 sensitivity at family/superfamily/fold, weighted
    precision–recall AUC (paper §Evaluation). GPU must be within noise of CPU.
  - AFDB full-length benchmark: relative LDDT G-score sensitivity / quality curves (paper Fig. 2d–f).
- Also report: % pairs with identical CIGAR, |Δeval| and |Δprob| distributions, split homologous vs
  non-homologous.
- Use deterministic reductions and fixed tie-breaking so GPU results are reproducible run-to-run.
- Keep a debug mode that mimics CPU per-block (blocklen) rescaling to narrow down divergences.

---

## 7. Performance model & targets

Work per Q·T cell (from §3): FwBw ~7 cells × ~45 instr at ~70% lane utilization ≈ 420; LoL ~14 × ~15
≈ 280 (with piecewise-linear MLP); final scoring ≈ 80; misc ≈ 50 ⇒ **~0.8–1.1k lane-instructions
per Q·T cell**. Memory traffic for large rectangles ≈ 100–150 B per Q·T cell (fp32), roughly halved
with fp16 forward buffers.

| | H100 SXM | RTX 5070 (12 GB) | RTX 5070 Ti (16 GB) |
|---|---|---|---|
| SMs / mem BW | 132 / 3.35 TB/s | 48 / 672 GB/s | 70 / 896 GB/s |
| Relative to H100 (est.) | 1× | ~0.3–0.45× (bandwidth-bound on large rects) | ~0.4–0.6× |
| Q·T cells/s (est.) | 0.8–1.8 × 10¹⁰ | 0.24–0.8 × 10¹⁰ | 0.3–1.1 × 10¹⁰ |
| AFDB-typical pairs (~350 aa)/s | ~65–150k | ~20–65k | ~26–90k |
| vs 128-core EPYC node | ~15–30× | ~5–12× | ~7–17× |
| vs 16-core desktop CPU | — | ~25–70× | ~30–100× |
| vs 1 CPU core | ~2,000–4,000× | ~600–1,800× | ~800–2,400× |
| Paper AFDB benchmark (~3–4 M alignments) | ~2–4 min | ~5–10 min | ~4–8 min |

Notes: estimates assume 30–50% of FP32 issue peak; a first version will likely reach 20–40% of these
numbers until profiled. Consumer Blackwell has ~half the per-SM shared memory of H100 → fewer
rectangles on-chip; fp16 forward buffers and the fused LoL update are essential there. Very long
proteins (> ~1500 aa) are the main risk (use global scratch or the recompute path; H100 can use
thread-block clusters / DSMEM). Memory capacity is not a limit (≤ 2 GB scratch for hundreds of
in-flight jobs; AFDB50 coordinates + sequences ≈ 5–6 GB).

---

## 8. Quick standalone harness (optional, for fast CPU-side experiments)

A full Foldseek build needs Rust (block-aligner). For quick profiling, `LoLAlign.cpp` + `Fwbw.cpp`
can be compiled standalone from the repo root:

```bash
M=lib/mmseqs
INC="-I$M/src/commons -I$M/src/alignment -I$M/src/prefiltering -I$M/src/util -I$M/lib/simd \
     -I$M/lib -I$M/lib/simde -I$M/lib/alp -I$M/lib/xxhash -I$M/lib/zstd/lib -I$M/lib/ksw2 \
     -Isrc/commons -Isrc/strucclustutils -Isrc -Ilib -Ilib/tmalign"
# copy Fwbw.cpp and drop the trailing `int fwbw(int argc, ...)` command function
FILES="main.cpp LoLAlign.cpp Fwbw_trimmed.cpp $M/src/commons/Sequence.cpp \
       $M/src/commons/SubstitutionMatrix.cpp $M/src/commons/BaseMatrix.cpp \
       $M/src/commons/LambdaCalculation.cpp $M/src/commons/Util.cpp $M/src/commons/Debug.cpp \
       src/commons/LDDT.cpp"
g++ -O3 -std=c++14 -mavx2 -mfma -DAVX2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
    $INC $FILES -o lolbench
```

`main.cpp` must define `std::string Matcher::compressAlignment(const std::string&)` (a stub returning
the input is fine), build a `SubstitutionMatrix`, `Sequence` objects, one `LoLAlign` and one
`FwBwAligner(-10,-2,1,0,maxL,maxL,blockLen,0)`, then call `initQuery` / `align` per pair.
Instrument `FwBwAligner::runFwBw<false,0>` and `LoLAlign::lolMatrix` with counters/timers.

Caveat: that harness used `mini3di` (Python) for 3Di strings and the BLOSUM alphabet for 3Di
numbering, so absolute scores differ slightly from production. **For parity work, use real
`foldseek createdb` databases and the real `lolalign` module.**

---

## 9. Suggested first tasks for the coding session

1. Build Foldseek from source (Release, AVX2) and run `foldseek lolalign` on `example/` and a SCOPe40
   subset to produce golden outputs.
2. Add a `--lolalign-dump` debug path (seeds, per-iteration anchor masks, rectangle lists, maxP) behind
   a compile flag.
3. Implement and unit-test the CUDA FwBw kernel (M1) against `FwBwAligner` on random and real score
   matrices for both parameter sets (seed: go=-6, ge=-3, T=2; refinement: go=-1.5, ge=0, T=4).
4. Only then move on to the seed and refinement kernels.
