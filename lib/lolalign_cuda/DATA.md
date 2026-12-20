# Data locations

Nothing below is in the repository (`work/` is gitignored). Server: GWDG `ngs01`
(`ssh -i ~/.ssh/gwdg ngs01`).

## AFDB full-length benchmark (LoL-align paper Fig. 2d-f)

| what | server | local copy (workstation) |
|---|---|---|
| Foldseek DBs: `queryDB` (2,000 queries), `targetDB` (2.3M AFDB structures) | `/cbscratch/rad/e_bench/db/` | `work/afdb/db/` (`tsub` = the 816,791 targets that occur in the pairs) |
| C-alpha coordinates for the scorer (`<id>.npz`, (L,12) + valid_mask) | `/cbscratch/rad/e_bench/alphafold_coords/` | `work/afdb/cache/alphafold_coords/` |
| pLDDT per residue (`<id>.npy`) | `/cbscratch/rad/e_bench/alphafold_plddt_scores/` | `work/afdb/cache/alphafold_plddt_scores/` |
| AFDB PDB files, query PDB files | `/cbscratch/rad/e_bench/alphafold_data/`, `/cbscratch/rad/e_bench/query/` | - |
| pair list (query, target; 1,825,772 pairs) | from the paper's Foldseek run (`--max-seqs 2000`) | `work/afdb/qt_all.tsv` (+ `qt_q100.tsv`, `qt_q200.tsv` subsets) |
| paper results / scorer tables (`*_calc_full`, `tm_aln_*_final`) | `/cbscratch/rad/e_bench_archive/{lol_aln,tm_aln,dali,foldseek}/`, `/cbscratch/lolalignBenchmark/` | `../lolalign_analysis/SCOPe_allvsall/data/` (TM-align table), `work/afdb/*.perq` |
| paper runtimes (logs, sacct, plots.ipynb) | `/cbscratch/rad/e_bench_archive/{lol_aln/logs,logs,sacct_log_run_*.txt,plots.ipynb}` | `docs/NOTES.md` 30 |
| scorer (`score_calc_prallel.py`, `plots_full.py`) | - | `~/Desktop/LoLalign-analysis/full_length_benchmark/` |

Scripts (in the repo, `work/afdb/` is ignored except `gt/`): `score_chunks.py`, `to_scorer.py`,
`perq.awk` in `work/afdb/` on the workstation; GTalign runner in `work/afdb/gt/`.

## SCOPe40

| what | location (workstation) |
|---|---|
| Foldseek DB of the 11,211 SCOPe40 domains | `~/Desktop/Projects/foldseek/scope/target_db*` |
| SCOP lookup, benchmark awk | `~/Desktop/Projects/foldseek/scope/data/scop_lookup.fix.tsv`, `.../scope/bench.noselfhit.awk` |
| prefilter pair list (6.77M), 60k sample | `work/scop/pref_pairs.tsv`, `work/scop/p60k.tsv` |
| results per query (`*.rocx`) of the GPU runs | `work/scop/` |
| paper results of CPU LoL-align, TM-align, Dali, Foldseek (all-vs-all) | `~/Desktop/Projects/lolalign_analysis/SCOPe_allvsall/*.rocx` |
| GTalign results | `work/gtalign/` |

## Parity test data (exact mode vs CPU)

| what | location |
|---|---|
| Foldseek example DB (28 structures) | `work/fs/exdb*` (built from Foldseek's `example/` with `foldseek createdb`) |
| CPU references (bug-fixed CPU, multi-/single-domain) | `work/fs/ref_fix_md1.tsv`, `work/fs/ref_fix_md0.tsv` (`lolref_run` output) |

Check: `lolgpu_run <foldseek> work/fs/exdb work/fs/exdb out.tsv` must equal `ref_fix_md1.tsv`
byte for byte (`--multidomain 0`: `ref_fix_md0.tsv`).

## CPU reference code

`ref/` builds Foldseek's LoL-align (`src/strucclustutils/LoLAlign.cpp/.h`) from `../foldseek`. The
fixes the GPU port matches are not committed in that tree; they are in
`docs/foldseek_lolalign_fixes.patch` (apply in the Foldseek repository with `git apply`).

## Other tools

GTalign 1.1.0: `github.com/minmarg/gtalign_alpha`, built locally in `~/Desktop/Projects/gtalign/`
(CUDA, `-gencode arch=compute_120,code=sm_120`).
