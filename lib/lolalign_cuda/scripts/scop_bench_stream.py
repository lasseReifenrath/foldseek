#!/usr/bin/env python3
"""Streaming SCOPe40 sensitivity (ROC1 up to the first false positive) for large result TSVs
(exhaustive all-vs-all), same rules as scop_bench.py but one query in memory at a time.

usage: scop_bench_stream.py scop_lookup.tsv queries.txt result.tsv

The TSV must be grouped by query (lolgpu_run / lolref_run write whole queries per chunk).
Per query, hits are ranked by eval (desc, ties by target name). TPs: family = same family,
superfamily = same superfamily but different family, fold = same fold but different superfamily.
FP = different fold. Sensitivity = TPs ranked before the first FP / all such domains in the DB
(self excluded), averaged over the queries that have at least one domain of that class.
"""
import collections
import sys


def main():
    scop = {a: b for a, b in (l.split() for l in open(sys.argv[1]))}
    queries = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    qset = set(queries)
    fam_n = collections.Counter(scop.values())
    sf_n = collections.Counter('.'.join(v.split('.')[:3]) for v in scop.values())
    fold_n = collections.Counter('.'.join(v.split('.')[:2]) for v in scop.values())
    per_query = {}
    seen = set()

    def finish(q, hits):
        if q not in qset:
            return
        if q in seen:
            sys.exit(f"query {q} is not contiguous in the input")
        seen.add(q)
        c = scop[q]
        fam, sf, fold = c, '.'.join(c.split('.')[:3]), '.'.join(c.split('.')[:2])
        tot = {'family': fam_n[fam] - 1, 'superfamily': sf_n[sf] - fam_n[fam], 'fold': fold_n[fold] - sf_n[sf]}
        tp = {'family': 0, 'superfamily': 0, 'fold': 0}
        for _, t in sorted(hits):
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
        per_query[q] = (tot, tp)

    cur, hits, n = None, [], 0
    with open(sys.argv[3]) as f:
        for l in f:
            q, t, ev = l.split('\t', 3)[:3]
            if q != cur:
                if cur is not None:
                    finish(cur, hits)
                cur, hits = q, []
            hits.append((-float(ev), t))
            n += 1
    if cur is not None:
        finish(cur, hits)

    sens = {'family': [], 'superfamily': [], 'fold': []}
    for q in queries:
        if q not in scop:
            continue
        if q in per_query:
            tot, tp = per_query[q]
        else:  # no hits at all
            c = scop[q]
            fam, sf, fold = c, '.'.join(c.split('.')[:3]), '.'.join(c.split('.')[:2])
            tot = {'family': fam_n[fam] - 1, 'superfamily': sf_n[sf] - fam_n[fam], 'fold': fold_n[fold] - sf_n[sf]}
            tp = {'family': 0, 'superfamily': 0, 'fold': 0}
        for k in sens:
            if tot[k] > 0:
                sens[k].append(tp[k] / tot[k])
    res = {k: sum(v) / len(v) for k, v in sens.items()}
    print(f"queries: {len(queries)} (with hits: {len(per_query)}), pairs: {n}")
    print(f"{'run':<42} {'family':>8} {'superfam':>8} {'fold':>8}")
    print(f"{sys.argv[3].split('/')[-1]:<42} {res['family']:8.4f} {res['superfamily']:8.4f} {res['fold']:8.4f}")


if __name__ == '__main__':
    main()
