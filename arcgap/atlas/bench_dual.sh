#!/bin/bash
# bench_dual.sh [PRIMEATLAS_DIR] -- the dual generator (GPU + CPU at once) against the GPU alone.
#  1. correctness: floor 25, windows 0..2999 written by the GPU path and by prime_sieve_v7_4.py
#     into two scratch portals; every PGS2 file must be the same bytes (generation time aside);
#  2. correctness of a long GPU run (only with CHECK_LONG=1; passed 2026-11-27): floor 28,
#     windows 0..9999 (1e11 numbers in one GPU run) against prime_sieve_v7_4.py, the same way;
#  3. GPU run length (only with SPAN_TEST=1): arcgap_sieve alone, one run of 3e10, 1e11, 2e11
#     and the longest that fits in the card's memory (--span max), floors 22, 25, 28;
#  3b. floor 28, one GPU run of 2.0 .. 2.8e11: where the long run stops paying (per-run lines
#     of arcgap_sieve: time of each sieve tier);
#  4. speed, count only, 1e12 numbers: GPU alone and dual (queue), floors 22, 25, 28;
#  5. speed with files written, floor 25, 3e11 numbers: GPU alone and dual (queue).
# Scratch portals live in /tmp (the WSL disk) and are removed after each step.
# Log: ../bench/results/dual.log. About 35 minutes.
HERE="$(cd "$(dirname "$0")" && pwd)"
ATLAS="${1:-/mnt/h/OneDrive/Desktop/AI Agent Ollama/primeAtlas}"
PY="${PY:-python3}"
R="$HERE/../bench/results"
SIEVE="$HERE/../bin/arcgap_sieve"
mkdir -p "$R"
exec > >(tee -a "$R/dual.log") 2>&1
echo "== started $(date)"
lscpu -e 2>/dev/null | head -30
free -g 2>/dev/null; df -h /dev/shm /tmp 2>/dev/null
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null
bash "$HERE/../build.sh" || exit 1
T=/tmp/atlas_dual_bench
D="$PY $HERE/atlas_dual.py --atlas $(printf %q "$ATLAS")"
run() { echo; echo "-- $*"; eval "$D $*" | grep -E '^\[(=|\*|gpu|cpu)\]'; }
same() {   # same FLOOR LAST: GPU path and v7.4 write the same windows 0..LAST
    rm -rf $T; mkdir -p $T/gpu $T/cpu
    eval "$D --portal $T/gpu --floor $1 --first 0 --last $2 --mode gpu" | grep -E '^\[(=|gpu)\]'
    eval "$D --portal $T/cpu --floor $1 --first 0 --last $2 --mode cpu" | grep -E '^\[(=|cpu)\]'
    $PY "$HERE/compare_portals.py" $T/gpu $T/cpu $1
    rm -rf $T
}
echo; echo "######## 1. same windows from the GPU path and from prime_sieve_v7_4.py (floor 25, 0..2999)"
same 25 2999
if [ "$CHECK_LONG" = 1 ]; then
    echo; echo "######## 2. the same for one long GPU run (floor 28, 0..9999 = 1e11 numbers)"
    same 28 9999
fi
[ "$SPAN_TEST" = 1 ] && echo && echo "######## 3. GPU run length: arcgap_sieve alone, one run, count only"
[ "$SPAN_TEST" = 1 ] && for F in 22 25 28; do
    for S in 30000000000 100000000000 200000000000 max; do
        rm -rf $T; mkdir -p $T
        L=$S
        if [ $S = max ]; then
            L=$("$SIEVE" --start 1e$F --length 1e12 --span max --plan 2>/dev/null | awk '/^span_fit/ {print $2}')
            L=$((L - 30 * 32768))
        fi
        for k in 1 2 3; do   # WSL can refuse a new CUDA context right after another process
            "$SIEVE" --start 1e$F --length $L --span max --min-gap 1000000000 --out $T > $T/log 2>&1 && break
            grep -q "busy or unavailable" $T/log || break; sleep 5
        done
        awk -v f=$F -v l=$L '/^GPU time/ {t=$3} /^primes/ {p=$2} END {printf "floor %d, one run of %.3e: GPU time %.2f s -> %.3f G/s, %d primes\n", f, l, t, l/t/1e9, p}' $T/arcgap_sieve_summary.txt
    done
done
rm -rf $T
echo; echo "######## 3b. floor 28: one GPU run of 2.0 .. 2.8e11, count only"
for L in 200000000000 220000000000 240000000000 260000000000 280000000000; do
    rm -rf $T; mkdir -p $T
    for k in 1 2 3; do
        "$SIEVE" --start 1e28 --length $L --span max --min-gap 1000000000 --out $T > $T/log 2>&1 && break
        grep -q "busy or unavailable" $T/log || break; sleep 5
    done
    echo "-- one run of $L"
    grep -E "^\[\*\]|^\[\+\]|^GPU time|^error" $T/log
done
rm -rf $T
echo; echo "######## 4. count only, 1e12 numbers: GPU alone and dual (queue)"
for F in 22 25 28; do
    for M in gpu dual; do
        mkdir -p $T; run --portal $T --floor $F --first 0 --last 99999 --mode $M --write 0; rm -rf $T
    done
done
echo; echo "######## 5. with files: floor 25, 3e11 numbers: GPU alone and dual (queue)"
for M in gpu dual; do
    mkdir -p $T; run --portal $T --floor 25 --first 0 --last 29999 --mode $M --write 1; rm -rf $T
done
echo "== finished $(date)"
