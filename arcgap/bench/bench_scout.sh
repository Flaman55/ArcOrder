#!/bin/bash
# bench_scout.sh [SCOUT_RESULTS_DIR] -- ArcGap on Prime Gap Scout's own benchmark ranges.
# For every completed Scout run of 1e14 numbers in the folder (Scout's Benchmark-Floors.cmd
# makes one per floor, 1e20 .. 1e28), on the same GPU:
#   1. arcgap search on the whole range, Scout's min gap; gap list compared with Scout's report;
#   2. arcgap certify (proof that the list is complete) on its first 1e13, where that is a proof
#      (below 3.317e24);
#   3. arcgap sieve (exact sieve, no primality tests) on its first 1e12, every floor.
# Steps already done are skipped, so a stopped run continues where it was. A sieve result from an
# older arcgap_sieve version is kept as sieve_<version>_<range> (shown next to the new one) and
# the sieve is run again. At the end
# bench/report.py writes bench/results/REPORT.md. About 3-4 hours for the 9 floors on an RTX 5070.
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1
SCOUT="${1:-/mnt/c/Users/Artur/Downloads/PrimeGapScout-1.3.5-Windows-x64/PrimeGapScout/Windows/results}"
R=bench/results
mkdir -p $R
exec > >(tee -a $R/bench.log) 2>&1
echo "== started $(date)"
bash ./build.sh || exit 1
{
    echo "date: $(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
    echo "nvcc: $(nvcc --version | tail -2 | head -1)"
    echo "scout results: $SCOUT"
} > $R/env.txt
python3 bench/scout_runs.py "$SCOUT" > $R/scout_runs.txt
[ -s $R/scout_runs.txt ] || { echo "no completed Scout runs of 1e14 numbers in $SCOUT"; exit 1; }
cat $R/scout_runs.txt | awk '{print "   Scout run:", $1, "min gap", $4, "active", $5, "s"}'
run() {   # run LOG CMD...: retried while the GPU is busy (WSL), wall time to $R/runs.tsv
    local L=$1 kind=$2 lab=$3; shift 3
    for TRY in 1 2 3 4 5; do
        local S=$(date +%s.%N)
        "$@" > $L 2>&1 < /dev/null
        local E=$(date +%s.%N)
        if ! grep -q "busy or unavailable" $L; then
            printf "%s\t%s\t%s\n" $kind $lab $(awk -v s=$S -v e=$E 'BEGIN { printf "%.3f", e - s }') >> $R/runs.tsv
            return
        fi
        sleep 10
    done
}
below() { python3 -c "import sys; sys.exit(0 if $1 + $2 < 3317044064679887385961981 else 1)"; }
echo
echo "######## 1. search on Scout's ranges"
while read -u 3 L S LEN G ACT TESTS DIR; do
    grep -q "^  verdict" $R/search_$L.log 2>/dev/null && { echo "-- $L done"; continue; }
    echo "-- $L: [$S, +$LEN), gaps >= $G  ($(date +%H:%M))"
    run $R/search_$L.log search $L bash ./arcgap search --start $S --length $LEN --min-gap $G --out $R/search_$L.csv
    grep -E "^search|verdict" $R/search_$L.log
done 3< $R/scout_runs.txt
echo
echo "######## 2. certify the first 1e13 (below 3.317e24)"
while read -u 3 L S LEN G ACT TESTS DIR; do
    below $S 10000000000000 || { echo "-- $L: above 3.317e24, no proof by Miller-Rabin bases (sieve below)"; continue; }
    grep -q "certify:" $R/certify_$L.log 2>/dev/null && { echo "-- $L done"; continue; }
    echo "-- $L  ($(date +%H:%M))"
    run $R/certify_$L.log certify $L bash ./arcgap certify --start $S --length 1e13 --min-gap $G --out $R/certify_$L.csv
    grep -E "certify:" $R/certify_$L.log
done 3< $R/scout_runs.txt
echo
echo "######## 3. exact sieve on the first 1e12"
CUR=$(grep -o 'arcgap_sieve v[0-9.]*' src/arcgap_sieve.cu | head -1)
while read -u 3 L S LEN G ACT TESTS DIR; do
    OLD=$(head -1 $R/sieve_$L/arcgap_sieve_summary.txt 2>/dev/null)
    if [ -n "$OLD" ] && [ "$OLD" != "$CUR" ] && [ ! -e "$R/sieve_${OLD#arcgap_sieve }_$L" ]; then
        V=${OLD#arcgap_sieve }
        mv $R/sieve_$L $R/sieve_${V}_$L && mv $R/sieve_$L.log $R/sieve_${V}_$L.log
        echo "-- $L: $OLD result kept as sieve_${V}_$L, sieve again with $CUR"
    fi
    [ -s $R/sieve_$L/arcgap_sieve_summary.txt ] && { echo "-- $L done"; continue; }
    echo "-- $L  ($(date +%H:%M))"
    mkdir -p $R/sieve_$L
    run $R/sieve_$L.log sieve $L bash ./arcgap sieve --start $S --length 1e12 --min-gap $G --out $R/sieve_$L
    grep -E "^(primes|GPU time)" $R/sieve_$L/arcgap_sieve_summary.txt
done 3< $R/scout_runs.txt
echo
python3 bench/report.py $R "$SCOUT" > $R/REPORT.md && cat $R/REPORT.md
echo "== finished $(date)"
