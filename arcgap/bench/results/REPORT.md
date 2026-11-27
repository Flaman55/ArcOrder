# Prime Gap Scout's benchmark ranges, re-run with ArcGap

An independent re-run of Scout's own benchmark (its `Benchmark-Floors.cmd`: 1e14 numbers per floor, merit-20.5 minimum gap) on the same GPU with three different tools, to cross-check the gap lists and to see what each method adds: a jump-walk search, a proof that the list is complete, and an exact sieve.

```
date: 2026-11-27 19:00 UTC
gpu: NVIDIA GeForce RTX 5070, 621.24, 12227 MiB
cpu: AMD Ryzen 9 5900X 12-Core Processor
nvcc: Cuda compilation tools, release 13.3, V13.3.73
scout results: /mnt/c/Users/Artur/Downloads/PrimeGapScout-1.3.5-Windows-x64/PrimeGapScout/Windows/results
```

## 1. Search: gap lists and speed

Scout: numbers / its `active_seconds` (worker time, initialization included). ArcGap: numbers / wall time of the whole process (start-up, GPU, Miller-Rabin of the gap ends on the CPU). Gap lists compared over the whole 1e14.

| range | bits | min gap | gaps Scout | gaps ArcGap | lists | Scout G/s | ArcGap search G/s |
|---|---|---|---|---|---|---|---|
| 1e20 | 67 | 946 | 337 | 337 | identical | 1,034.1 | 231.4 |
| 1e21 | 70 | 992 | 398 | 398 | identical | 962.7 | 226.5 |
| 1e22 | 74 | 1040 | 328 | 328 | identical | 157.3 | 218.9 |
| 3e22 | 75 | 1062 | 428 | 428 | identical | 814.7 | 216.3 |
| 1e23 | 77 | 1086 | 446 | 446 | identical | 139.9 | 212.4 |
| 1e24 | 80 | 1134 | 432 | 432 | identical | 787.7 | 208.4 |
| 1e25 | 84 | 1182 | 454 | 454 | identical | 111.7 | 201.2 |
| 1e26 | 87 | 1228 | 405 | 405 | identical | 100.7 | 195.8 |
| 1e27 | 90 | 1276 | 445 | 445 | identical | 93.8 | 186.5 |
| 1e28 | 94 | 1322 | 426 | 426 | identical | 83.0 | 176.9 |

The two searches meet the same gaps everywhere. Their speeds vary differently with the bit width; these are measurements on one card (RTX 5070) only.

Every gap ArcGap lists is proved below 3.317e24: both ends prime by 13-base Miller-Rabin, every inner number composite by a sieve factor or a failed Fermat test. Scout's lists rest on the same kind of tests. Neither search alone proves that no gap was missed.

## 2. Certify: proof that the list is complete (first 1e13 of each range)

`arcgap certify` stores every prime the walk accepts (an anchor) and proves each one by strong Miller-Rabin with the first 12 or 13 prime bases, a proof of primality below 3.317e24; a base-2 pseudoprime taken by the walk is marked composite and the run walked again. With every anchor prime, consecutive anchors are less than the minimum gap apart, so no gap of that size can hide.

| range | ArcGap certify G/s | anchors proved | pseudoprimes caught | verdict | gaps | vs Scout |
|---|---|---|---|---|---|---|
| 1e20 | 38.5 | 11,559,356,070 | 0 | gap list exact and complete | 32 | identical |
| 1e21 | 39.3 | 11,056,103,125 | 0 | gap list exact and complete | 38 | identical |
| 1e22 | 39.8 | 10,542,495,596 | 0 | gap list exact and complete | 32 | identical |
| 3e22 | 39.6 | 10,380,753,934 | 0 | gap list exact and complete | 37 | identical |
| 1e23 | 39.5 | 10,122,485,349 | 0 | gap list exact and complete | 52 | identical |
| 1e24 | 36.5 | 9,754,108,789 | 0 | gap list exact and complete | 45 | identical |
| 1e25 | above 3.317e24: no Miller-Rabin proof; see the sieve | | | | | |
| 1e26 | above 3.317e24: no Miller-Rabin proof; see the sieve | | | | | |
| 1e27 | above 3.317e24: no Miller-Rabin proof; see the sieve | | | | | |
| 1e28 | above 3.317e24: no Miller-Rabin proof; see the sieve | | | | | |

## 3. Sieve: exact sieve, no primality tests (first 1e12 of each range)

`arcgap sieve` finds every prime of the range by sieving with all primes up to its square root (PrimeAtlas v7.4's jump gear, on the GPU), so its gap list is exact and complete at any height. Since v0.13 one GPU run is as long as the card's memory allows, at most 2.6e11 numbers: each run pays the gear once for every prime up to the square root, so on high floors long runs are much faster. Where an earlier v0.12 run (runs of 3e10) is kept, its speed is shown, and its prime count must be the same.

| range | runs | ArcGap sieve G/s (GPU time) | v0.12, 3e10 runs | primes | gaps | vs Scout | vs ArcGap search |
|---|---|---|---|---|---|---|---|
| 1e20 | 4 x 2.50e+11 | 33.9 | 33.7 | 21,714,761,893 | 2 | identical | identical |
| 1e21 | 4 x 2.50e+11 | 27.9 | 26.3 | 20,680,578,740 | 3 | identical | identical |
| 1e22 | 4 x 2.50e+11 | 23.2 | 16.4 | 19,740,708,632 | 3 | identical | identical |
| 3e22 | 4 x 2.50e+11 | 21.4 | 12.8 | 19,321,716,014 | 3 | identical | identical |
| 1e23 | 4 x 2.50e+11 | 18.8 | 10.2 | 18,882,417,884 | 1 | identical | identical |
| 1e24 | 4 x 2.50e+11 | 12.1 | 7.22 | 18,095,715,858 | 6 | identical | identical |
| 1e25 | 4 x 2.50e+11 | 8.15 | 5.32 | 17,371,895,992 | 2 | identical | identical |
| 1e26 | 4 x 2.50e+11 | 6.06 | 2.79 | 16,703,663,321 | 1 | identical | identical |
| 1e27 | 4 x 2.50e+11 | 4.72 | 1.23 | 16,084,849,646 | 3 | identical | identical |
| 1e28 | 4 x 2.50e+11 | 3.35 | 0.44 | 15,510,552,975 | 3 | identical | identical |

## Reproduce

```
cd ArcOrder/arcgap
./build.sh
bench/bench_scout.sh <Scout results folder>
```
