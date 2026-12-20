#!/usr/bin/env bash
# Regenerates golden CPU LoL-align outputs from a Release Foldseek build.
#   scripts/make_golden.sh [foldseek_binary] [structure_dir] [out_dir]
set -euo pipefail
FOLDSEEK=${1:-../foldseek/build-release/src/foldseek}
STRUCT=${2:-../foldseek/example}
OUT=${3:-golden/example}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
"$FOLDSEEK" createdb "$STRUCT" "$TMP/db" > "$TMP/createdb.log"
"$FOLDSEEK" easy-search "$STRUCT" "$TMP/db" "$OUT/lolalign_allvsall.m8" "$TMP/tmp" \
    --alignment-type 3 --exhaustive-search 1 -e inf --threads 8 \
    --format-output "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,prob,cigar" \
    > "$TMP/search.log"
"$FOLDSEEK" version > "$OUT/FOLDSEEK_VERSION" 2>/dev/null || true
echo "wrote $OUT/lolalign_allvsall.m8 ($(wc -l < "$OUT/lolalign_allvsall.m8") lines)"
