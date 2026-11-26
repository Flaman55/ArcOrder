#!/bin/bash
# Runs ArcGap on the first 1e12 numbers of floors 20..28, with each floor's min gap set to
# the threshold Prime Gap Scout chose there (auto policy), so the gap lists can be compared.
# A finished floor (summary present) is skipped, an interrupted one resumes.
# Usage: run_floors.sh <primeAtlas dir> <output dir>
set -u
ATLAS="$1"
OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
declare -A MIN=([20]=946 [21]=992 [22]=1040 [23]=1086 [24]=1134 [25]=1182 [26]=1228 [27]=1276 [28]=1322)
for F in 20 21 22 23 24 25 26 27 28; do
    D="$OUT/10p$F"
    mkdir -p "$D"
    if [ -f "$D/arcgap_summary.txt" ]; then echo "floor $F already done, skipped"; continue; fi
    echo "===== floor $F, min gap ${MIN[$F]} ====="
    python3 "$HERE/arcgap.py" --atlas-dir "$ATLAS" --start "1e$F" --length 1e12 \
        --min-gap "${MIN[$F]}" --out "$D" 2>&1 | tee -a "$D/arcgap.log"
done
