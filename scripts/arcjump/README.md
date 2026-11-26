# ArcJump prototype (jump walk over a partial v7 sieve)

Gap search for gaps >= G by the jump walk Prime Gap Scout uses (candidate_walk.cuh), on a
wheel-30 bitmap sieved only to a bound B, with the PrimeAtlas pt1 primality tests
(engine_pt_core.h). Two modes:

- det (full = 1): every prime the walk stands on gets 13-base MR (deterministic below
  3.317e24), so no gap >= G can be missed.
- fast (full = 0): walk primes on base 2 only, as Scout does; endpoints of every reported
  gap get the full test.

Status: core only (arcjump_walk.c); not yet driven by the v7 sieve.

Correctness: test_walk.py compares both modes with the exact gap list of a fully sieved
range (1e12, 1e15, 2^61; 1 and 7 slices): identical.

Speed of the walk alone at 1e22, G = 1040, one thread (container CPU, bench_walk.py):

| B | fast | det | numbers per test |
|---|---|---|---|
| 8e4 | 269 M/s | 48 M/s | 394 |
| 3.2e5 | 327 M/s | 51 M/s | 442 |
| 2e6 | 439 M/s | 48 M/s | 506 |
| 1e7 | 445 M/s | 58 M/s | 561 |

Build (WSL): gcc -O3 -march=native -shared -fPIC -I<primeAtlas>/prime_sieve arcjump_walk.c -o arcjump_walk.so -lm
License: Apache-2.0
