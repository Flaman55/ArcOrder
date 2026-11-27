#!/bin/bash
# run_cpu_tests.sh -- CPU-emulation tests (no GPU needed; run "./build.sh emul" first, or "./build.sh test-cpu"):
#   divq and the gear port against their references, then search, certify and sieve against an
#   independent numpy sieve (tests/ref_gaps.py) on several floors, then the arithmetic self-test.
#   --quick skips the self-test (about 3 minutes).
QUICK="$1"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1
B=bin
T=$(mktemp -d)
fail=0
ok()  { echo "OK   $*"; }
bad() { echo "FAIL $*"; fail=1; }
$B/test_divq | tail -1
$B/test_gear_port | tail -1
for c in "1000000000000 300000000 250 70000000" "10000000000000000 100000000 300 30000000" \
         "2305843009213693952 50000000 300 20000000"; do
    set -- $c
    python3 tests/ref_gaps.py $1 $2 $3 $T/ref.csv > $T/ref.txt
    for M in "" "--certify"; do
        $B/arcgap_search_emul --start $1 --length $2 --min-gap $3 --span $4 --sieve-max 20000 $M \
            --out $T/s.csv > $T/s.log
        if cmp -s $T/s.csv $T/ref.csv && grep -q "verdict: every gap listed is proved" $T/s.log \
            && { [ -z "$M" ] || grep -q "exact and complete" $T/s.log; }; then
            ok "search $M $1 +$2 G=$3: $(($(wc -l < $T/ref.csv) - 1)) gaps"
        else
            bad "search $M $1 +$2 G=$3"; tail -4 $T/s.log
        fi
    done
    rm -rf $T/sv; mkdir -p $T/sv
    $B/arcgap_sieve_emul --start $1 --length $2 --min-gap $3 --span $4 --out $T/sv > $T/sv.log
    cut -d, -f1,2 $T/sv/arcgap_sieve_gaps.csv > $T/sv.csv
    P=$(grep "^primes" $T/sv/arcgap_sieve_summary.txt | awk '{print $2}')
    if cmp -s $T/sv.csv $T/ref.csv && grep -q "^primes $P " $T/ref.txt; then
        ok "sieve $1 +$2 G=$3: $P primes"
    else
        bad "sieve $1 +$2 G=$3"; cat $T/ref.txt; tail -3 $T/sv.log
    fi
done
for c in "1000000000007 300000000 70000000" "10000000000000003 100000000 30000000"; do
    set -- $c
    rm -rf $T/bm; mkdir -p $T/bm
    $B/arcgap_sieve_emul --start $1 --length $2 --span $3 --min-gap 100000 --out $T/bm --bitmap-out $T/bm.bin > /dev/null
    python3 tests/bitmap_check.py $1 $2 $T/bm.bin > $T/bm.txt && ok "sieve --bitmap-out $1 +$2: $(cat $T/bm.txt)" || bad "sieve --bitmap-out $1 +$2"
done
if [ "$QUICK" != "--quick" ]; then
    $B/arcgap_search_emul --mode selftest && ok "selftest" || bad "selftest"
fi
rm -rf $T
[ $fail = 0 ] && echo "all CPU tests passed" || { echo "SOME CPU TESTS FAILED"; exit 1; }
