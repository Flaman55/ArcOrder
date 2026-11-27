#!/bin/bash
# run_gpu_tests.sh -- GPU checks (run "./build.sh" first, or "./build.sh test-gpu"): the arithmetic self-test,
# search, certify and sieve against an independent numpy sieve, search against sieve on one
# full run at 1e22, and long sieve runs (the default, up to 2.6e11) against 3e10 runs. A start that cannot open the GPU (WSL right after another process) is retried.
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE" || exit 1
B=bin
T=$(mktemp -d)
fail=0
ok()  { echo "OK   $*"; }
bad() { echo "FAIL $*"; fail=1; }
run() {   # run LOG CMD...: retried while the GPU is busy
    local L=$1; shift
    for TRY in 1 2 3 4 5; do
        "$@" > $L 2>&1
        grep -q "busy or unavailable" $L || return 0
        sleep 5
    done
}
run $T/self.log $B/arcgap_search --mode selftest
grep -q "0 mismatches" $T/self.log && ! grep -q WRONG $T/self.log && ok "selftest" || { bad "selftest"; cat $T/self.log; }
for c in "1000000000000 3000000000 250" "10000000000000000 1000000000 300"; do
    set -- $c
    python3 tests/ref_gaps.py $1 $2 $3 $T/ref.csv > $T/ref.txt
    for M in "" "--certify"; do
        run $T/s.log $B/arcgap_search --start $1 --length $2 --min-gap $3 $M --out $T/s.csv
        cmp -s $T/s.csv $T/ref.csv && ok "search $M $1 +$2 G=$3" || { bad "search $M $1 +$2"; tail -4 $T/s.log; }
    done
    rm -rf $T/sv; mkdir -p $T/sv
    run $T/sv.log $B/arcgap_sieve --start $1 --length $2 --min-gap $3 --out $T/sv
    cut -d, -f1,2 $T/sv/arcgap_sieve_gaps.csv > $T/sv.csv
    P=$(grep "^primes" $T/sv/arcgap_sieve_summary.txt | awk '{print $2}')
    cmp -s $T/sv.csv $T/ref.csv && grep -q "^primes $P " $T/ref.txt && ok "sieve $1 +$2: $P primes" || { bad "sieve $1 +$2"; cat $T/ref.txt; }
done
L=29940449280
rm -rf $T/sv; mkdir -p $T/sv
run $T/s.log $B/arcgap_search --start 1e22 --length $L --min-gap 700 --certify --out $T/s.csv
run $T/sv.log $B/arcgap_sieve --start 1e22 --length $L --min-gap 700 --out $T/sv
cut -d, -f1,2 $T/sv/arcgap_sieve_gaps.csv > $T/sv.csv
N=$(($(wc -l < $T/s.csv) - 1))
cmp -s $T/s.csv $T/sv.csv && grep -q "exact and complete" $T/s.log && ok "certify = sieve at 1e22 +$L G=700: $N gaps" \
    || { bad "certify against sieve at 1e22"; tail -3 $T/s.log; }
# long runs: one default run (the longest that fits, at most 2.6e11) against 3e10 runs; certify
# against the long run at 1e22
FIT=$($B/arcgap_sieve --start 1e25 --length 1e12 --plan | awk '/^span_fit/ {print $2}')
[ -n "$FIT" ] && [ "$FIT" -gt 30000000000 ] && ok "--plan: longest run that fits $FIT" || bad "--plan: $FIT"
run $T/big.log $B/arcgap_sieve --start 1e25 --length 1e15 --span 1e15 --out $T/big
grep -q "the longest run that fits" $T/big.log && ok "a run too long for the card is refused" \
    || { bad "too long a run"; tail -2 $T/big.log; }
for c in "1e22 700" "1e25 900"; do
    set -- $c
    L=$((FIT < 260000000000 ? FIT - 2 * 983040 : 260000000000))
    rm -rf $T/a $T/b; mkdir -p $T/a $T/b
    run $T/a.log $B/arcgap_sieve --start $1 --length $L --min-gap $2 --out $T/a
    run $T/b.log $B/arcgap_sieve --start $1 --length $L --min-gap $2 --span 30000000000 --out $T/b
    RA=$(grep -o "[0-9]* run(s)" $T/a.log); RB=$(grep -o "[0-9]* run(s)" $T/b.log)
    PA=$(grep "^primes" $T/a/arcgap_sieve_summary.txt); PB=$(grep "^primes" $T/b/arcgap_sieve_summary.txt)
    cmp -s $T/a/arcgap_sieve_gaps.csv $T/b/arcgap_sieve_gaps.csv && [ "$PA" = "$PB" ] && [ "$RA" = "1 run(s)" ] \
        && ok "sieve $1 +$L: $RA = $RB, ${PA//  / }" || { bad "long run at $1: $RA $PA / $RB $PB"; }
    if [ $1 = 1e22 ]; then
        run $T/s.log $B/arcgap_search --start $1 --length $L --min-gap $2 --certify --out $T/s.csv
        cut -d, -f1,2 $T/a/arcgap_sieve_gaps.csv > $T/a.csv
        cmp -s $T/s.csv $T/a.csv && grep -q "exact and complete" $T/s.log && ok "certify = long sieve run at 1e22 +$L" \
            || { bad "certify against the long run"; tail -3 $T/s.log; }
    fi
done
rm -rf $T
[ $fail = 0 ] && echo "all GPU tests passed" || { echo "SOME GPU TESTS FAILED"; exit 1; }
