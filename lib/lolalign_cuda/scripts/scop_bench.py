#!/usr/bin/env python3
"""SCOPe40 sensitivity (ROC1 up to the first false positive) for LoL-align result TSVs
(lolref_run / lolgpu_run format), plus pairwise output identity between runs.

usage: scop_bench.py scop_lookup.tsv queries.txt ref.tsv [other.tsv ...]

Per query, hits are ranked by eval (desc, ties by target name). TPs: family = same family,
superfamily = same superfamily but different family, fold = same fold but different superfamily.
FP = different fold. Sensitivity = TPs ranked before the first FP / all such domains in the DB
(self excluded), averaged over the queries that have at least one domain of that class.
"""
import collections
import sys


def load_lookup(p):
    return {a: b for a, b in (l.split() for l in open(p))}


def load(p):
    d = {}
    for l in open(p):
        f = l.rstrip('\n').split('\t')
        d[(f[0], f[1])] = (float(f[2]), f[12], l)
    return d


def roc1(res, queries, scop):
    fam_n = collections.Counter(scop.values())
    sf_n = collections.Counter('.'.join(v.split('.')[:3]) for v in scop.values())
    fold_n = collections.Counter('.'.join(v.split('.')[:2]) for v in scop.values())
    hits = collections.defaultdict(list)
    for (q, t), (ev, _, _) in res.items():
        hits[q].append((-ev, t))
    sens = {'family': [], 'superfamily': [], 'fold': []}
    for q in queries:
        c = scop[q]
        fam, sf, fold = c, '.'.join(c.split('.')[:3]), '.'.join(c.split('.')[:2])
        tot = {'family': fam_n[fam] - 1, 'superfamily': sf_n[sf] - fam_n[fam], 'fold': fold_n[fold] - sf_n[sf]}
        tp = {'family': 0, 'superfamily': 0, 'fold': 0}
        for _, t in sorted(hits.get(q, [])):
            if t == q or t not in scop:
                continue
            tc = scop[t]
            if tc == fam:
                tp['family'] += 1
            elif tc.split('.')[:3] == fam.split('.')[:3]:
                tp['superfamily'] += 1
            elif tc.split('.')[:2] == fam.split('.')[:2]:
                tp['fold'] += 1
            else:
                break
        for k in sens:
            if tot[k] > 0:
                sens[k].append(tp[k] / tot[k])
    return {k: sum(v) / len(v) for k, v in sens.items()}


def main():
    scop = load_lookup(sys.argv[1])
    queries = [l.strip() for l in open(sys.argv[2]) if l.strip() in scop]
    runs = [(p, load(p)) for p in sys.argv[3:]]
    ref_name, ref = runs[0]
    print(f'queries: {len(queries)}, pairs: {len(ref)}')
    print(f'{"run":40s} {"family":>8s} {"superfam":>8s} {"fold":>8s} {"identical to first":>20s}')
    for name, r in runs:
        s = roc1(r, queries, scop)
        same = sum(1 for k, v in r.items() if k in ref and v[2] == ref[k][2])
        cig = sum(1 for k, v in r.items() if k in ref and v[1] == ref[k][1])
        print(f'{name.split("/")[-1]:40s} {s["family"]:8.4f} {s["superfamily"]:8.4f} {s["fold"]:8.4f} '
              f'{same:>9d} ({100.0 * same / len(ref):5.2f}%)  cigar {100.0 * cig / len(ref):5.2f}%')


if __name__ == '__main__':
    main()
