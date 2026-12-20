#!/usr/bin/env python3
"""Figures for the LoL-align GPU manuscript (vector PDF). All values are read from the benchmark
result files (work/), runtimes come from the run logs / NOTES (see RUNTIME below)."""
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L = '/home/lasse/Desktop/Projects/lolalign_cuda'
OLD = '/home/lasse/Desktop/Projects/lolalign_analysis/SCOPe_allvsall'
OUT = f'{L}/paper/figs'

# ---- palette (validated: adjacent CVD dE >= 9.1, normal-vision >= 19.6; light surface) ----
SURF, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
C = {'gpu': '#2a78d6', 'cpu': '#eb6834', 'tm': '#1baf7a', 'dali': '#eda100', 'gt': '#e87ba4', 'fs': '#008300'}
GRAY = '#a9a7a0'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.6, 'axes.labelcolor': INK2, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'text.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'grid.linestyle': '-', 'lines.linewidth': 1.5, 'lines.solid_capstyle': 'round',
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

def rocx(path):
    d = pd.read_csv(path, sep='\t')
    return d[['NAME', 'FAM', 'SFAM', 'FOLD']].set_index('NAME')

def perq(path, queries):
    d = pd.read_csv(path, sep='\t', header=None, names=['q', 'cum', 'aq', 'n']).set_index('q')
    return d.reindex(queries).fillna(0)

# ---------------------------------------------------------------- data
SCOPE = {  # SCOPe40 all-vs-all, 125.7M pairs, bench.noselfhit.awk (3,566 counted queries)
    'LoL-align GPU (turbo)': (f'{L}/work/scop/avs_final.rocx', 'gpu', 'GPU'),
    'LoL-align CPU': (f'{OLD}/allvsall_lol.rocx', 'cpu', 'CPU'),
    'Dali': (f'{OLD}/dali_sorted.rocx', 'dali', 'CPU'),
    'TM-align': (f'{OLD}/allvsall_tmsort.rocx', 'tm', 'CPU'),
    'GTalign (default)': (f'{L}/work/gtalign/gtf_s9.m2.rocx', 'gt', 'GPU'),
    'Foldseek': (f'{OLD}/allvsall_fs.rocx', 'fs', 'CPU'),
}
SCOPE_EXTRA = {
    'turbo, pre-score 133': f'{L}/work/scop/avs_pre133.rocx',
    'turbo, pre-score 166': f'{L}/work/scop/avs_pre166.rocx',
    'GTalign (speed 13)': f'{L}/work/gtalign/gtf_s13.m2.rocx',
}
# all-vs-all runtimes in seconds: GPU = this work (RTX 5070 Ti, wall time); CPU = LoL-align paper
RUN_SCOPE = {'LoL-align GPU (turbo)': 1392.8, 'turbo, pre-score 133': 1128.1, 'turbo, pre-score 166': 880.3,
             'GTalign (default)': 3228.3, 'GTalign (speed 13)': 1802.6,
             'LoL-align CPU': 18120, 'TM-align': 62240, 'Dali': 123010, 'Foldseek': 42}

A = f'{L}/work/afdb'
AFDB = {  # name: (perq, colour key, hardware, runtime s)
    'LoL-align GPU (turbo)': (f'{A}/gpu_turbo2.perq', 'gpu', 'GPU', 262.2),
    'LoL-align GPU (fast)': (f'{A}/gpu_fast.perq', 'gpu', 'GPU', None),
    'LoL-align CPU': (f'{A}/lol_calc_full_md_f.perq', 'cpu', 'CPU', 38 * 60 + 39),
    'TM-align': (f'{A}/tm_aln_qtm.perq', 'tm', 'CPU', 167 * 3600 / 128),
    'Dali': (f'{A}/dali_calc_full.perq', 'dali', 'CPU', 826 * 3600 / 128),
    'GTalign (exhaustive)': (f'{A}/gt/gt_s0p0.perq', 'gt', 'GPU', 3372.3),
    'GTalign (default)': (f'{A}/gt/gt_s9.perq', 'gt', 'GPU', 439.5),
    'GTalign (speed 13)': (f'{A}/gt/gt_s13.perq', 'gt', 'GPU', 193.2),
    'Foldseek': (f'{A}/fs_calc_full.perq', 'fs', 'CPU', 32),
}
fl = f'{A}/gpu_fast4.log'  # best-fit build; output identical to gpu_fast3.tsv
if os.path.exists(fl):
    m = re.search(r'GPU align ([0-9.]+) s', open(fl).read().replace('\r', '\n'))
    if m: AFDB['LoL-align GPU (fast)'] = AFDB['LoL-align GPU (fast)'][:3] + (float(m.group(1)),)
if AFDB['LoL-align GPU (fast)'][3] is None:
    AFDB['LoL-align GPU (fast)'] = AFDB['LoL-align GPU (fast)'][:3] + (346.0,)

def style(ax, grid_axis='y'):
    ax.grid(True, which='major', axis=grid_axis); ax.grid(False, which='minor'); ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)

# ---------------------------------------------------------------- Fig: SCOPe per-query sensitivity
def fig_scope_curves():
    D = {k: rocx(v[0]) for k, v in SCOPE.items()}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    for ax, lev, title in zip(axs, ['FAM', 'SFAM', 'FOLD'], ['Family', 'Superfamily', 'Fold']):
        for k, (path, ck, hw) in SCOPE.items():
            v = np.sort(D[k][lev].values)[::-1]
            x = np.arange(1, len(v) + 1) / len(v)
            ax.plot(x, v, color=C[ck], lw=1.6 if ck == 'gpu' else 1.2, zorder=3 if ck == 'gpu' else 2,
                    label=f'{k}')
        ax.set_title(title, color=INK, loc='left', fontweight='bold')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel('Fraction of queries')
        style(ax, 'both')
    axs[0].set_ylabel('Sensitivity up to the 1st FP')
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.2)
    fig.savefig(f'{OUT}/fig_scope_sensitivity.pdf')
    plt.close(fig)
    return {k: D[k].mean() for k in D}

# ---------------------------------------------------------------- Fig: sensitivity vs runtime (both benchmarks)
def label_points(ax, pts, offsets):
    for (name, x, y), (dx, dy, ha) in zip(pts, offsets):
        far = abs(dx) + abs(dy) > 14  # labels set away from their point get a thin leader line
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=6.8, color=INK2,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.5, shrinkA=1, shrinkB=3) if far else None)

def fig_pareto():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    # SCOPe: superfamily sensitivity vs all-vs-all runtime
    sc = {k: rocx(v[0])['SFAM'].mean() for k, v in SCOPE.items()}
    for k, p in SCOPE_EXTRA.items(): sc[k] = rocx(p)['SFAM'].mean()
    names = ['LoL-align GPU (turbo)', 'turbo, pre-score 133', 'turbo, pre-score 166', 'GTalign (default)',
             'GTalign (speed 13)', 'LoL-align CPU', 'TM-align', 'Dali', 'Foldseek']
    pts = []
    for n in names:
        gpu = n.startswith('LoL-align GPU') or n.startswith('turbo') or n.startswith('GTalign')
        ours = n.startswith('LoL-align GPU') or n.startswith('turbo')
        a1.scatter(RUN_SCOPE[n], sc[n], s=34 if ours else 26, marker='s' if gpu else 'o',
                   color=C['gpu'] if ours else GRAY, edgecolor=SURF, linewidth=1.2, zorder=3)
        pts.append((n, RUN_SCOPE[n], sc[n]))
    label_points(a1, pts, [(14, 16, 'left'), (16, -22, 'left'), (-14, -14, 'right'), (8, 0, 'left'), (-8, -4, 'right'),
                           (8, 0, 'left'), (8, -3, 'left'), (8, 3, 'left'), (8, 0, 'left')])
    a1.set_xscale('log'); a1.set_xlim(20, 4e5); a1.set_ylim(0.45, 0.75)
    a1.set_xlabel('All-vs-all runtime (s, log)'); a1.set_ylabel('Superfamily sensitivity (mean)')
    a1.set_title('SCOPe40 all-vs-all (125.7M pairs)', loc='left', fontweight='bold'); style(a1, 'both')
    # AFDB: mean cumulative G vs runtime
    qs = pd.read_csv(f'{A}/gpu_turbo2.perq', sep='\t', header=None)[0]
    pts = []
    for n, (p, ck, hw, t) in AFDB.items():
        v = perq(p, qs)['cum'].mean()
        ours = n.startswith('LoL-align GPU')
        a2.scatter(t, v, s=34 if ours else 26, marker='s' if hw == 'GPU' else 'o',
                   color=C['gpu'] if ours else GRAY, edgecolor=SURF, linewidth=1.2, zorder=3)
        pts.append((n, t, v))
    label_points(a2, pts, [(-12, 12, 'right'), (12, 12, 'left'), (8, -8, 'left'), (8, 9, 'left'), (8, 6, 'left'),
                           (6, -17, 'left'), (0, 17, 'center'), (0, -15, 'center'), (8, 0, 'left')])
    a2.set_xscale('log'); a2.set_xlim(15, 1.5e5); a2.set_ylim(7, 24.5)
    a2.set_xlabel('Runtime of the alignment step (s, log)'); a2.set_ylabel('Mean cumulative G-score')
    a2.set_title('AFDB full-length benchmark (1.83M pairs)', loc='left', fontweight='bold'); style(a2, 'both')
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], marker='s', ls='', color=C['gpu'], label='LoL-align GPU (this work)'),
          Line2D([], [], marker='s', ls='', color=GRAY, label='other tool, GPU (RTX 5070 Ti)'),
          Line2D([], [], marker='o', ls='', color=GRAY, label='other tool, CPU (reported runtime)')]
    fig.legend(handles=hl, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f'{OUT}/fig_pareto.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig: AFDB relative sensitivity / alignment quality
def fig_afdb_relative():
    qs = pd.read_csv(f'{A}/gpu_turbo2.perq', sep='\t', header=None)[0]
    names = list(AFDB)
    P = {n: perq(AFDB[n][0], qs) for n in names}
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    order = None
    for ax, col, title in zip(axs, ['cum', 'aq'], ['Relative sensitivity (cumulative G)', 'Relative alignment quality']):
        M = pd.DataFrame({n: P[n][col] for n in names})
        mx = M.max(axis=1) + 1e-10
        rel = (M.div(mx, axis=0)).mean()
        if order is None: order = rel.sort_values().index  # both panels in the order of the left one
        rel = rel[order]
        res[col] = rel
        y = np.arange(len(rel))
        colors = [C['gpu'] if n.startswith('LoL-align GPU') else GRAY for n in rel.index]
        ax.barh(y, rel.values, height=0.62, color=colors, edgecolor=SURF, linewidth=1.0)
        for yi, v in zip(y, rel.values):
            ax.text(v + 0.01, yi, f'{v:.2f}', va='center', fontsize=6.8, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels(rel.index); ax.set_xlim(0, 1.0)
        ax.set_title(title, loc='left', fontweight='bold'); style(ax, 'x')
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('mean over queries of tool / best tool')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig_afdb_relative.pdf'); plt.close(fig)
    return res

# ---------------------------------------------------------------- Fig: speed-up and GPU time per phase
def avs_mode_times():
    """wall times (s) of the --fast / exact all-vs-all runs (work/scop/avs_modes.txt), if done"""
    t = {}
    f = f'{L}/work/scop/avs_modes.txt'
    if os.path.exists(f):
        for l in open(f):
            m = re.match(r'(fast|exact): .*wall ([0-9.]+) s', l)
            if m: t[m.group(1)] = float(m.group(2))
    return t

def fmt_time(sec):
    return f'{sec / 3600:.1f} h' if sec >= 3600 else (f'{sec / 60:.1f} min' if sec >= 60 else f'{sec:.0f} s')

def fig_speed():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={'width_ratios': [1.25, 1.0]})
    tm = avs_mode_times()
    rows = [('Dali (64 threads)', 123010, False), ('TM-align (64 threads)', 62240, False),
            ('LoL-align CPU (64 threads)', 18120, False)]
    if 'exact' in tm: rows.append(('LoL-align GPU, exact', tm['exact'], True))
    if 'fast' in tm: rows.append(('LoL-align GPU, --fast', tm['fast'], True))
    rows += [('LoL-align GPU, --turbo', 1392.8, True), ('  + pre-score 133', 1128.1, True),
             ('  + pre-score 166', 880.3, True), ('GTalign, default (GPU)', 3228.3, False),
             ('GTalign, speed 13 (GPU)', 1802.6, False), ('Foldseek (64 threads)', 42, False)]
    y = np.arange(len(rows))[::-1]
    a1.barh(y, [r[1] for r in rows], height=0.62, color=[C['gpu'] if r[2] else GRAY for r in rows],
            edgecolor=SURF, linewidth=1.0)
    for yi, (n, v, ours) in zip(y, rows):
        a1.text(v * 1.12, yi, fmt_time(v), va='center', fontsize=6.8, color=INK2)
    a1.set_yticks(y); a1.set_yticklabels([r[0] for r in rows]); a1.tick_params(axis='y', length=0)
    a1.set_xscale('log'); a1.set_xlim(10, 1e6); a1.set_xlabel('Runtime (s, log)')
    a1.set_title('SCOPe40 all-vs-all, 125.7M pairs', loc='left', fontweight='bold'); style(a1, 'x')
    # phases (share of warp time, --turbo)
    phases = ['seed FwBw', 'candidate seeds', 'LoL update', 'refinement FwBw', 'selection', 'setup + final']
    data = {'SCOPe all-vs-all': [13.3, 3.9, 32.0, 44.9, 4.1, 1.9],
            'AFDB (multi-domain)': [21.9, 0.8, 30.0, 42.0, 2.7, 2.7]}
    pc = [C['gpu'], C['cpu'], C['tm'], C['dali'], C['gt'], C['fs']]
    for i, (k, v) in enumerate(data.items()):
        left = 0
        for j, s_ in enumerate(v):
            a2.barh(i, s_, left=left, height=0.5, color=pc[j], edgecolor=SURF, linewidth=1.0,
                    label=phases[j] if i == 0 else None)
            if s_ >= 8: a2.text(left + s_ / 2, i, f'{s_:.0f}%', ha='center', va='center', fontsize=6.8, color='white')
            left += s_
    a2.set_yticks([0, 1]); a2.set_yticklabels(['SCOPe\nall-vs-all', 'AFDB\n(multi-domain)']); a2.invert_yaxis()
    a2.tick_params(axis='y', length=0)
    a2.set_xlim(0, 100); a2.set_xlabel('Share of GPU warp time (%)')
    a2.set_title('Where the GPU time goes (--turbo)', loc='left', fontweight='bold'); style(a2, 'x')
    a2.legend(loc='upper center', bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False, handlelength=1.0)
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig_speed.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig: pre-score trade-off
def fig_prescore():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    s = [('off', 85360, rocx(f'{L}/work/scop/avs_clean.rocx')['SFAM'].mean()),  # same build as the pre-score runs
         ('133', 111451, rocx(f'{L}/work/scop/avs_pre133.rocx')['SFAM'].mean()),
         ('166', 142848, rocx(f'{L}/work/scop/avs_pre166.rocx')['SFAM'].mean())]
    a1.plot([p[1] / 1e3 for p in s], [p[2] for p in s], color=C['gpu'], marker='s', ms=5, mec=SURF, mew=1.2)
    for n, x, y in s:
        a1.annotate(f'θ = {n}', (x / 1e3, y), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=6.8, color=INK2)
    a1.set_xlabel('Throughput (k pairs/s)'); a1.set_ylabel('Superfamily sensitivity')
    a1.set_xlim(75, 155); a1.set_ylim(0.684, 0.706)
    a1.set_title('SCOPe40 all-vs-all, --turbo', loc='left', fontweight='bold'); style(a1, 'both')
    qs = pd.read_csv(f'{A}/gpu_turbo2.perq', sep='\t', header=None)[0]
    t = [('off', 6964, f'{A}/gpu_turbo2.perq'), ('133', 7068, f'{A}/gpu_pre133.perq'),  # best-fit build,
         ('166', 7234, f'{A}/gpu_pre166.perq'), ('300', 8325, f'{A}/gpu_pre300.perq')]   # same outputs
    pts = [(n, x, perq(p, qs)['cum'].mean()) for n, x, p in t if os.path.exists(p)]
    a2.plot([p[1] for p in pts], [p[2] for p in pts], color=C['gpu'], marker='s', ms=5, mec=SURF, mew=1.2)
    for (n, x, y), dy in zip(pts, (8, -11, 8, 8)):
        a2.annotate(f'θ = {n}', (x, y), xytext=(0, dy), textcoords='offset points', ha='center', fontsize=6.8, color=INK2)
    a2.set_xlabel('Throughput (pairs/s)'); a2.set_ylabel('Mean cumulative G-score')
    a2.set_xlim(6800, 8500); a2.set_ylim(22.25, 22.47)
    a2.set_title('AFDB candidates, --turbo', loc='left', fontweight='bold'); style(a2, 'both')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig_prescore.pdf'); plt.close(fig)

if __name__ == '__main__':
    means = fig_scope_curves()
    for k, v in means.items(): print(f'SCOPe {k:24s} fam {v.FAM:.4f} sfam {v.SFAM:.4f} fold {v.FOLD:.4f}')
    fig_pareto()
    rel = fig_afdb_relative()
    for k in rel['cum'].index: print(f'AFDB {k:24s} rel. cumG {rel["cum"][k]:.3f} rel. aq {rel["aq"][k]:.3f}')
    fig_speed(); fig_prescore()
    print('fast AFDB runtime used:', AFDB['LoL-align GPU (fast)'][3])
