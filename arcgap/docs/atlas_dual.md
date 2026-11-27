# Dual generation for PrimeAtlas: the GPU and the CPU at once

Design and prototype, built and measured here in ArcOrder/arcgap; integration into PrimeAtlas is
for the session that develops PrimeAtlas. This file is the handoff.

## Goal

The job `prime_sieve_v7_4.py` does today -- the PGS2 windows of a floor -- done by the GPU and
the CPU at the same time on different windows, so their speeds add up. It turned out (see
Measurements) that the GPU path alone, with long GPU runs, is 3.3x to 7.5x faster than v7.4 on
an RTX 5070 against a 24-thread Ryzen 9 5900X, so dual on one job adds about 10% on floors 22-25
and pays on high floors only on long jobs. The bigger use is two independent jobs at once: the
GPU path generating storage on one floor while the CPU runs v7.4 on another floor or analysis
(constellations, gaps); the GPU sieve does not slow down while the CPU is busy.

The name is "dual", not "hybrid": PrimeAtlas already has `hybrid_sieve.py` for something else
(the tuple-filter extension of a MAIN base).

## What makes it simple

`arcgap_sieve` sieves into the same wheel-30 bitmap PrimeAtlas uses (`wheel30_layout.py`): byte
b covers [base + 30 b, base + 30 b + 30), bit j (little bit order) is base + 30 b +
{1, 7, 11, 13, 17, 19, 23, 29}[j], base = the range start rounded down to 30, a set bit means
composite. So the GPU only has to deliver that buffer; the PGS2 files come from PrimeAtlas's own
`wheel30_writer.write_windows`, the code v7.4 uses -- same bytes, same paths, same sharding.

`arcgap_sieve --bitmap-out FILE` writes that buffer for [start, start + length) to FILE (each
GPU run copies its bytes to their place; a byte shared by two runs is exact in both). `tests/bitmap_check.py` checks such a file against an independent numpy sieve.

## The prototype: `atlas/atlas_dual.py`

    python3 atlas/atlas_dual.py --atlas PRIMEATLAS_DIR --portal OUT_DIR --floor F --first I --last J
                                [--mode dual|gpu|cpu] [--write 0|1]

- **Work split** (`--sched queue`, the default). A worker that is idle plans the rest of the job:
  it splits the windows left between itself and the other worker so that both end as early as
  possible, each call costing c0 + n s seconds for n windows (in pieces of at most `--gpu-piece`
  and `--piece` windows; the other worker's piece in hand is counted), and takes the first piece
  of that plan, cut into equal parts. A worker whose best share is nothing stops. The model
  starts from measured values per floor (`COST_GPU`, `COST_CPU`; other floors interpolated) and
  is refitted on every call. Both engines have a large c0 on high floors -- the GPU's gear and
  v7.4's base primes go over all primes up to sqrt(N) once per call -- so a short tail piece is
  not cut where its c0 would cost more than it saves. GPU piece: the longest run that fits in
  the card's memory (`arcgap_sieve --plan`), at most 2.6e11 numbers, and when writing, no more
  than two bitmaps in /dev/shm; CPU piece: 1e11 (the window width v7.4 is built for).
  `--sched split` keeps the first prototype (GPU from the front, CPU from the back).
- **GPU worker.** `arcgap_sieve --span <piece> --bitmap-out` into /dev/shm (one GPU run per
  piece), then `wheel30_writer.write_windows` on a writer thread while the GPU sieves the next
  piece (at most one bitmap waiting). Count only: no bitmap is copied off the card.
- **CPU worker.** `prime_sieve_v7_4.py F i0 i1 THREADS 1 WRITE 0 1e7`, unchanged, with
  `CONSTELLATION_PORTAL_DIR` set to the output folder.
- **Cores.** The GPU side (its host thread and the writer threads) gets one whole physical core,
  both SMT threads (`taskset`, by default the last core); the CPU engine the other cores, so
  the GPU's host thread never waits behind a sieve thread on its own core or shares its caches.
  Measured before: a CPU kept busy by another job slowed the GPU's gear, whose many short
  launches each need the host thread.
- **Count only** (`--write 0`): no files; for measuring the sieve itself.

## Checks

- `tests/run_cpu_tests.sh`: the bitmap file against numpy (CPU emulation).
- `atlas/compare_portals.py A B F`: every PGS2 file of floor F in two portals must be the same
  bytes, except the 4-byte generation time of the header. `atlas/bench_dual.sh` writes floor 25,
  windows 0..2999, once through the GPU path and once through `prime_sieve_v7_4.py`, and
  compares them (`CHECK_LONG=1`: also floor 28, windows 0..9999, 1e11 numbers in one GPU run).
  Both passed on 2026-11-27: 3000/3000 and 10000/10000 windows identical.

## Measurements

RTX 5070 (12 GB) and Ryzen 9 5900X (24 threads), WSL2, 2026-11-27; `atlas/bench_dual.sh`,
results in `bench/results/dual.log`. G numbers/s, count only unless said otherwise; "v7.4" is
`prime_sieve_v7_4.py` on all 24 threads, measured on 1e11 (its speed per call does not grow
with the job); GPU pieces of 2e11.

| job | v7.4 alone | GPU alone | dual | dual split GPU / CPU |
|---|---|---|---|---|
| floor 22, 1e12 | 5.3 | 22.3 | 24.3 | 81 / 19 |
| floor 25, 1e12 | 1.6 | 7.68 | 8.52 | 83 / 17 |
| floor 28, 1e12 | 0.46 | 2.76 | 2.77 | 90 / 10 |
| floor 25, 3e11, files written | 1.41 | 4.67 | 4.79 | 81 / 19 |

One GPU run, `arcgap_sieve` alone, by run length (GPU time):

| floor | 3e10 | 1e11 | 2e11 | 2.6e11 | 2.8e11 |
|---|---|---|---|---|---|
| 22 | 16.7 | 22.5 | 23.4 | | 23.5 (2.84e11) |
| 25 | 5.38 | 6.88 | 7.84 | | 8.44 (2.835e11) |
| 28 | 0.455 | 1.47 | 2.78 | 3.46 | 2.29 |

What follows from them:

- **Run length is the main lever of the GPU.** Each run pays the gear once for every prime up to
  sqrt(N): near 1e28 a run takes 66 s for 3e10 numbers and 75 s for 2.6e11. Past about 8.7 GB of
  bitmap (2.8e11) the gear's time doubles with the same work, hence the 2.6e11 cap (floor 28:
  3.46 G/s, 7.5x v7.4; the dual rows above were measured with 2e11 pieces).
- **Cost per call** (seconds = c0 + n s, from these runs): GPU c0 about 1 s at floor 22, 2.5 s
  at 25, 65 s at 28; v7.4 about 2 s, 23 s and 133 s. v7.4 rebuilds its base primes on every call.
- **No contention.** The GPU sieve takes the same time with v7.4 running on the other 22 threads
  (floor 28: 72.05 s against 71.87 s for a 2e11 run).
- **Dual on one job** adds about 10% on floors 22-25; on floor 28 a 1e12 job is a draw (v7.4 can
  do one 1e11 piece while the GPU does the rest), longer jobs gain more (about +15% expected at
  3e12 from the model). With files the gain is small (+3%): v7.4 writes its own files on its
  threads, and the GPU side spends about 5 s per 1.5e11 piece on the bitmap copy and writing.
- **Count only vs files on the GPU side:** count only copies nothing off the card (0.4 s per
  call besides the sieve); writing needs the bitmap in /dev/shm and the writer threads.

## For the PrimeAtlas session: what integration takes

1. **Engine entry.** A new generation mode (e.g. "v7.4 dual") in the orchestrator, beside v7.4,
   running the logic of `atlas_dual.py`; the CPU part stays `prime_sieve_v7_4.py` as is.
2. **GPU binary.** `arcgap_sieve` (source `ArcOrder/arcgap/src/arcgap_sieve.cu`, built by
   `ArcOrder/arcgap/build.sh`, CUDA toolkit in WSL) installed where PrimeAtlas keeps native tools,
   like the Pseudosquares Prime Sieve; the mode is offered only when it and a GPU are present.
3. **Benchmark log.** One row per run like v7.4's, engine "v7.4 dual", with the split
   (numbers and seconds of each side) in its fields; GPU-only runs as their own engine name.
4. **Stop and resume.** v7.4 writes complete windows only; the dual run does the same (the
   writer writes whole windows of a finished bitmap), so "only missing complete windows are
   written" holds for a resumed run.
5. **Floors below 12.** Not covered: the GPU sieve needs start > sqrt(end); low floors stay on
   v7.4.
6. **Independent jobs** (likely the most useful mode): GPU storage generation on one floor while
   the CPU runs v7.4 on another floor or constellation and gap analysis on its 22 threads. The
   GPU side needs one physical core and /dev/shm for two bitmaps (piece / 30 bytes each).
7. **Defaults to keep:** GPU piece = longest run that fits (`arcgap_sieve --plan`), at most
   2.6e11; CPU piece 1e11.
8. **Possible v7.4 item** (for the PrimeAtlas session to decide): keeping v7.4's base primes
   across calls would cut its c0 (about 23 s at floor 25, 133 s at floor 28), alone and in dual.
