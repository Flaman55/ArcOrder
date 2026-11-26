# ArcOrder: order of prime rings by arcs

Lean 4.35.0 + Mathlib v4.35.0. Author: Artur Flamandzki. License: Apache-2.0.

Every p is a ring turning one step per unit of N; at position N its marker sits at `N % p`,
and its arc is `N / p` (the number of full turns). `ArcOrder/Arcs.lean` proves:

1. **Order inside an arc** (`arc_marker_shift`, `arc_marker_strictAnti`): for p < p' in the
   same arc k, `N % p = N % p' + k * (p' - p)`; for k >= 1 the markers strictly decrease.
2. **The Bertrand band** (`bertrand_arc_one`, `bertrand_marker`, `bertrand_strictAnti`):
   for N < 2p <= 2N the arc is 1, the marker is `N - p`, and the band is fully ordered.
   `bertrand_band_maximal`: for N >= 4 the pair N/2, N/2 + 1 breaks the order, so no band
   reaching N/2 is fully ordered.
3. **Hits in a window** (`hit_unique`, `hit_exists`): a window [N, N + L) holds at most one
   multiple of p when L <= p and at least one when p <= L.
4. **Hits as ordered sequences** (`hit_in_arc`, `arc_hits_strictMono`): every hit p | n is
   (k p, p) with k = n / p, and inside each arc the hits k p increase strictly with p.

The statements hold for every positive p; primes are the case the PrimeAtlas ring
visualisation draws.

## Empirical rule (not formalised)

Arc k holds about N / (k^2 ln(N/k)) primes. Arcs stay visibly ordered while they hold at
least m primes, which puts the edge of the disordered band at p^2 = m N ln p, with m ~ 28
fitted at N = 10^4 and matched at N = 10^3 and N = 10^5 in the PrimeAtlas ring view.

## Note

`latex/arc_order.pdf` states every theorem with its Lean name and records the empirical rule.

## Gap scripts

`scripts/` holds research tools that use the same vocabulary for an exact search for prime gaps
(`arcgap.py`, built on the PrimeAtlas v7.4 sieve and the jump gear of
[GearProof](https://github.com/Flaman55/GearProof)) and for the study of residue classes and covers
of gaps (`gap_classes.py`, `gap_cover.py`, `wheel_anchor.py`, `arcjump/`). See `scripts/README.md`.
Their results are not part of the formalization.

## Citation

See `CITATION.cff`.

## Build

    lake exe cache get
    lake build
