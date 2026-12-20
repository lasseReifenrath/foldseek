#!/usr/bin/env python3
"""Stream a query-grouped result TSV and print each query's hits as 'query<TAB>target<TAB>score',
ranked by score (column 3) descending, ties by target name (same order as scop_bench.py).
Feeds bench.noselfhit.awk without sorting the whole file."""
import sys

cur, hits = None, []
out = sys.stdout
def flush():
    hits.sort()
    out.write(''.join(f"{cur}\t{t}\t{-s}\n" for s, t in hits))
for l in open(sys.argv[1]):
    q, t, s = l.split('\t', 3)[:3]
    if q != cur:
        if cur is not None:
            flush()
        cur, hits = q, []
    hits.append((-float(s), t))
if cur is not None:
    flush()
