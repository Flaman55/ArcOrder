# ArcGap

Exact prime-gap search built on the PrimeAtlas v7.4 sieve. Author: Artur Flamandzki.
License: Apache-2.0.

`arcgap.py` sieves [start, start + length) in runs of 1e11 with engine v7.4 (small sieving
primes by the segmented sieve, large ones by the jump gear, whose landings are found arc by
arc: see ArcOrder and GearProof), scans each run's bitmap with `arcgap_scan.c` and keeps
only the gaps. Nothing is written per prime. Gaps across run borders are counted, so the
output is the exact gap sequence of the range, with no primality tests and no pseudoprimes.

Outputs: `arcgap_hist.csv` (every gap size), `arcgap_gaps.csv` (gap, p1, merit for every gap
>= --min-gap, ordered by p1), `arcgap_summary.txt`. A checkpoint is written after every run;
rerunning the same command resumes, `--restart` starts over.

Requirements: the PrimeAtlas WSL environment (engine `prime_sieve_engine_v7_4.so` built,
libprimesieve, numpy) and gcc for the scan helper (built automatically on first use).

    python3 arcgap.py --atlas-dir /path/to/primeAtlas --start 1e22 --length 1e12 \
        --min-gap 1040 --out /path/to/out

Checked against an independent numpy sieve (3e8 numbers at 1e12: identical histogram and
gap list), against the PrimeAtlas prime count at 1e20 (21,710,426 primes in 1e9 numbers),
with the largest gap verified by deterministic Miller-Rabin, and for identical output with
one run, five runs, and an interrupted and resumed run.
