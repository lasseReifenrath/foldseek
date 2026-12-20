#!/usr/bin/env python3
"""Compare a lolref/lolgpu TSV (query target eval score seqId qcov dbcov qstart qend tstart tend
alnlen cigar; 0-based positions) with a Foldseek easy-search m8 produced by make_golden.sh
(query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,prob,cigar)."""
import sys

def load_tsv(p):
    d = {}
    for line in open(p):
        f = line.rstrip('\n').split('\t')
        d[(f[0], f[1])] = dict(eval=float(f[2]), score=int(f[3]), seqId=float(f[4]),
                               qstart=int(f[7]) + 1, qend=int(f[8]) + 1, tstart=int(f[9]) + 1,
                               tend=int(f[10]) + 1, cigar=f[12])
    return d

def load_m8(p):
    d = {}
    for line in open(p):
        f = line.rstrip('\n').split('\t')
        d[(f[0], f[1])] = dict(eval=float(f[10]), score=int(f[11]), seqId=float(f[2]),
                               qstart=int(f[6]), qend=int(f[7]), tstart=int(f[8]), tend=int(f[9]), cigar=f[13])
    return d

def main():
    a, g = load_tsv(sys.argv[1]), load_m8(sys.argv[2])
    keys = sorted(set(g) & set(a))
    print(f"pairs: tsv {len(a)}  golden {len(g)}  common {len(keys)}")
    bad = 0
    for k in keys:
        x, y = a[k], g[k]
        ok = (x['cigar'] == y['cigar'] and abs(x['eval'] - y['eval']) <= 1e-3 * max(1.0, abs(y['eval']))
              and abs(x['score'] - y['score']) <= 1 and abs(x['seqId'] - y['seqId']) <= 1e-3
              and (x['qstart'], x['qend'], x['tstart'], x['tend']) == (y['qstart'], y['qend'], y['tstart'], y['tend']))
        if not ok:
            bad += 1
            if bad <= 10:
                print('DIFF', k, x, y)
    print(f"mismatching pairs: {bad}")
    return 1 if bad else 0

if __name__ == '__main__':
    sys.exit(main())
