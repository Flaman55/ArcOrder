# ArcGap

Prime gaps on NVIDIA GPUs, in three tools that share one wheel-30 bitmap and one sieve:

| tool | what it does | what it proves |
|---|---|---|
| `arcgap search` | finds every gap >= G by the jump walk | every gap listed is real (below 3.317e24) |
| `arcgap certify` | the same search, plus a proof for every prime the walk stood on | the list is also complete: no gap >= G was missed (below 3.317e24) |
| `arcgap sieve` | exact sieve of the range, every prime found by sieving | exact and complete gap list at any height, prime count of the range |

Numbers up to 2^95 (search, certify); the sieve goes as high as its square-root bound allows
(floors up to 1e28 measured). Part of [ArcOrder](../README.md).

## Build

Linux or WSL2 with the CUDA toolkit (`nvcc` in `PATH`), g++ and Python 3 with numpy for the tests.

```
./build.sh                 # bin/arcgap_search, bin/arcgap_sieve for sm_120 (RTX 50xx)
ARCH=sm_86 ./build.sh      # other GPUs: their compute capability
./build.sh test-gpu        # self-test and checks against an independent numpy sieve, on the GPU
./build.sh test-cpu        # the same in CPU emulation, no GPU needed (a few minutes)
```

## Use

```
./arcgap search  --start 1e22 --length 1e14 --min-gap auto --out gaps.csv
./arcgap certify --start 1e22 --length 1e13 --min-gap 1040 --out gaps.csv
./arcgap sieve   --start 1e26 --length 1e12 --min-gap 1228 --out sieve_dir
./arcgap selftest
```

`--min-gap auto` takes the smallest even G >= 20.5 ln(start) (`--merit M` to change 20.5), the
policy Prime Gap Scout uses by default. Search and certify write `gap,p1` lines; the sieve writes
`arcgap_sieve_gaps.csv` (`gap,p1,merit`) and `arcgap_sieve_summary.txt` into its folder, keeps a
checkpoint after every GPU run and resumes from it when started again with the same command
(`--restart` starts over; a resumed range keeps the run length it was started with). A run is
as long as the card's free memory allows, at most 2.6e11 numbers (about 8.7 GB of bitmap);
`--span S` sets it, `--span max` lifts the 2.6e11 cap, `--plan` only prints the longest run that
fits. `--bitmap-out FILE` also writes the sieve's wheel-30 bitmap in PrimeAtlas's layout (see
docs/atlas_dual.md). Every program ends with what it proved.

## How it works

**Search.** Each run of 2^33 numbers is sieved by the primes up to 80,000 into a wheel-30 bitmap.
From a prime p the walk tests the last sieve survivor at or below p + G - 1 and walks down; the
first probable prime met is the next anchor, and if none is met before p, the walk closes a gap
>= G by walking up to the next prime. That costs about one base-2 Fermat test per 375 numbers.
The walk runs in waves: every slice of the run is a small state machine, each kernel launch
gives every live walker up to 16 tests, and the walkers still alive are packed into a dense
list for the next launch, so the 32 lanes of a warp run the costly test together. The sieve of
the next run fills a second bitmap in a low-priority stream meanwhile. Both ends of every gap
found get 13-base Miller-Rabin on the CPU, a proof of primality below 3.317e24; the inner
numbers of a gap are composite by a sieve factor or by a failed Fermat test, which is a proof
too.

**Certify.** A gap can only be missed where the walk stood on a base-2 pseudoprime and jumped
over the true gap. `--certify` stores every anchor and, after each run, proves each one prime by
strong Miller-Rabin with the first 11, 12 or 13 prime bases (proofs below 3.825e18, 3.187e23 and
3.317e24), in a separate dense kernel. An anchor that fails is marked composite and the run is
walked again. With every anchor prime, consecutive anchors lie less than G apart, so no gap of
G or more can hide between them.

**Sieve.** Every prime of the range, by three tiers of sieving primes: small ones in shared
memory; mid-size ones generated on the GPU in chunks, the smaller of them marking the run one
L2-sized segment at a time (`--seg-q`, `--seg-bytes`); the large ones through the jump gear of
PrimeAtlas v7.4 (ported in `src/gear_gpu.cuh`, checked landing by landing against the CPU engine
by `tests/test_gear_port.cpp`), with its block length and its start set apart
(`--gear-cost-ratio`, `--gear-start-ratio`). Gaps come straight from the bitmap; no primality
test is involved.

**Run length.** The mid-size and large sieving primes are set up once per GPU run, whatever its
length, so on high floors a run costs mostly that setup: near 1e28 one run of 3e10 numbers takes
66 s and one of 2e11 takes 72 s. That is why the sieve takes the longest run the card holds. The
cap at 2.6e11 is measured: near 1e28 the gear took 45 s for one run of 2.0 to 2.6e11 numbers and
90 s for 2.8e11, with the same number of blocks and landings, so past about 8.7 GB of bitmap its
scattered writes cost twice as much (RTX 5070, 12 GB; the cause is not pinned down).

## Measured (RTX 5070, CUDA 13.x, Ryzen 9 5900X host, WSL2)

| floor | search G/s | certify G/s | sieve G/s, runs of 3e10 (v0.12) | sieve G/s (v0.13) |
|---|---|---|---|---|
| 1e20 | 231 (1e14) | 38.5 (1e13) | 33.7 | 33.9 |
| 1e22 | 219 (1e14) | 39.8 (1e13) | 16.4 | 23.2 |
| 1e23 | 212 (1e14) | 39.5 (1e13) | 10.2 | 18.8 |
| 1e24 | 208 (1e14) | 36.5 (1e13) | 7.22 | 12.1 |
| 1e25 | 201 (1e14) | no proof above 3.317e24 | 5.32 | 8.15 |
| 1e26 | 196 (1e14) | | 2.79 | 6.06 |
| 1e27 | 187 (1e14) | | 1.23 | 4.72 |
| 1e28 | 177 (1e14) | | 0.44 | 3.35 (3.46 in one run of 2.6e11) |

Search and certify: numbers / wall time of the whole process, on Prime Gap Scout's benchmark
ranges (1e14 from each floor; certify on the first 1e13). Sieve: GPU time on the first 1e12 of
the same ranges, v0.13 in 4 runs of 2.5e11; below 1e24 the gear has no primes to take, and the
gain there comes from the mid-size tier, which also generates its primes once per run (none at
1e20, where they are few). Agreement checks behind
these numbers: on every range the search and Prime Gap Scout give the same gap list, and on the
first 1e12 the sieve gives the same list as both; certify proves the list complete below
3.317e24; v0.12 and v0.13 count the same primes on every range; near 1e25 (3e10 numbers) and
near 1e28 (1e11 numbers in one run) the sieve's bitmap gives the same PGS2 windows, byte for
byte, as PrimeAtlas v7.4's CPU sieve.
`bench/bench_scout.sh` runs the whole comparison with Prime Gap Scout on its own benchmark
ranges and writes `bench/results/REPORT.md`.

## Layout

```
arcgap                  entry point: search | certify | sieve | selftest
build.sh                build (GPU or CPU emulation) and tests
src/arcgap_search.cu    search and certify (also diagnostic modes: test, sieve, sievetest, walk)
src/arcgap_sieve.cu     exact sieve
src/gear_gpu.cuh        the jump gear on the GPU
src/divq.cuh            exact 128/64 division by a reciprocal
src/cuda_emul.h         runs the kernels on the CPU for the tests
tests/                  CPU and GPU tests, numpy reference, gear and division checks
bench/                  benchmark against Prime Gap Scout's runs, report
atlas/                  dual generation for PrimeAtlas: GPU and CPU at once (prototype)
docs/atlas_dual.md      its design, and the handoff for integration into PrimeAtlas
```

## License

Apache-2.0. The jump gear and the sieve method come from PrimeAtlas v7.4; its mathematics is
formalized in Lean in GearProof.
