#!/usr/bin/env python3
"""
gap_classes.py -- two-stage gap search, measured on known gaps: a small lcm picks candidate
residue classes, the rest of the gap (the "tail") is left to larger primes.

Stage 1. M = lcm(2..Pmax) = the primorial of Pmax. A gap with W composites in a row,
n+1 .. n+W, puts every one of them on a number that is either a multiple of a prime <= Pmax or
a "hole" (coprime to M), which only a larger prime can make composite. For each start class
r = (n+1) mod M the number of holes H(r) in the window is fixed by M alone (period M). Classes
with few holes need few lucky large primes: they are the candidates.

Stage 2 (not run here, only counted). Each candidate's holes are sieved by larger primes, the
survivors tested. Its cost per candidate grows with H(r).

This script takes a list of known gaps (gap,p1 per line) and, for each M, reports which
fraction of them a search restricted to the best classes would have found, against the
fraction of the work it would have done:
  - classes are ranked by H(r), fewest holes first;
  - a gap of length g contains g - W window starts (W = --window composites, by default the
    smallest gap in the list minus 1); it is found when one of them falls in a chosen class;
  - work = candidates x holes per candidate, relative to scanning every class.
The baseline is the same number of classes picked at random (a gap with many window starts is
found by any large enough set of classes): "gain vs random" above 1 means ranking the classes by
holes finds more gaps per unit of work than chance.

Usage:
  python3 gap_classes.py --csv gaps.csv [--pmax 13,17,19,23] [--window W] [--spread 8,16,32]
  python3 gap_classes.py --complete 1e12 1e8 260 --pmax 13,17 --spread 8,16,32,64
                                     (exhaustive schemes with exact costs, see complete_schemes)
  python3 gap_classes.py --make-truth 1e12 2e9 300 truth.csv   (numpy sieve: exact gap list
                                                               of [start, start+length), gap >= g)

License: Apache-2.0
"""
import argparse
import math
import sys

import numpy as np


def primes_upto(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.flatnonzero(s)


def make_truth(start, length, min_gap, out, chunk=200_000_000):
    """Exact gaps >= min_gap of [start, start+length) by a segmented numpy sieve."""
    end = start + length
    base = primes_upto(math.isqrt(end) + 1)
    rows, prev = [], None
    lo = start
    while lo < end:
        hi = min(end, lo + chunk)
        seg = np.ones(hi - lo, dtype=bool)
        for p in base.tolist():
            f = (-lo) % p
            if lo + f == p:
                f += p
            seg[f::p] = False
        pr = lo + np.flatnonzero(seg).astype(np.int64)
        if len(pr):
            if prev is not None and pr[0] - prev >= min_gap:
                rows.append((int(pr[0] - prev), int(prev)))
            d = np.diff(pr)
            for i in np.flatnonzero(d >= min_gap):
                rows.append((int(d[i]), int(pr[i])))
            prev = int(pr[-1])
        lo = hi
    with open(out, "w") as f:
        f.write("gap,p1\n")
        for g, p in rows:
            f.write(f"{g},{p}\n")
    print(f"{len(rows)} gaps >= {min_gap} in [{start}, {end}) -> {out}")


def holes_per_class(M, primes, W):
    """H[r] = number of t in [0, W) with gcd(r + t, M) = 1, for r in [0, M)."""
    cop = np.ones(M, dtype=np.int32)
    for p in primes:
        cop[::p] = 0
    ext = np.tile(cop, (M + W) // M + 1)[:M + W]   # circular window, any W
    cs = np.concatenate([[0], np.cumsum(ext, dtype=np.int64)])
    return (cs[W:W + M] - cs[:M]).astype(np.int32)


def analyse(gaps, pmax, W, fractions):
    primes = [int(p) for p in primes_upto(pmax)]
    M = math.prod(primes)
    H = holes_per_class(M, primes, W)
    order = np.argsort(H, kind="stable")
    rank = np.empty(M, dtype=np.int64)
    rank[order] = np.arange(M)
    holes_sorted = H[order].astype(np.int64)
    cum_holes = np.cumsum(holes_sorted)
    total_holes = cum_holes[-1]

    # for each gap: the best rank among its window starts s = p1+1 .. p1+g-W, under the
    # ranking by holes and under random rankings (the baseline: a gap with many starts is
    # found by any large enough set of classes)
    rng = np.random.default_rng(7)
    rand_ranks = []
    for _ in range(5):
        perm = rng.permutation(M)
        rr = np.empty(M, dtype=np.int64)
        rr[perm] = np.arange(M)
        rand_ranks.append(rr)
    best, best_rand = [], [[] for _ in rand_ranks]
    for g, p1 in gaps:
        n_starts = g - W
        if n_starts <= 0:
            continue
        s0 = (p1 + 1) % M
        idx = (s0 + np.arange(n_starts)) % M
        best.append(int(rank[idx].min()))
        for i, rr in enumerate(rand_ranks):
            best_rand[i].append(int(rr[idx].min()))
    best = np.array(best)
    best_rand = [np.array(b) for b in best_rand]
    lines = [f"lcm = primorial({pmax}) = {M} ({len(primes)} primes); window W = {W} composites; "
             f"holes per class: min {H.min()}, median {int(np.median(H))}, max {H.max()}; "
             f"gaps used: {len(best)}"]
    lines.append(f"  {'classes kept':>13} {'holes/cand':>10} {'work':>8} {'found':>8} "
                 f"{'random':>8} {'random work':>11} {'gain vs random':>14}")
    mean_h = total_holes / M
    for fr in fractions:
        k = max(1, int(round(fr * M)))
        work = cum_holes[k - 1] / total_holes
        found = (best < k).mean()
        found_r = float(np.mean([(b < k).mean() for b in best_rand]))
        work_r = k * mean_h / total_holes
        # gain: found per unit of work, against random classes of the same count
        g = (found / work) / (found_r / work_r) if found_r > 0 and work > 0 else float("nan")
        lines.append(f"  {fr:13.4%} {holes_sorted[:k].mean():10.1f} {work:8.4%} {found:8.1%} "
                     f"{found_r:8.1%} {work_r:11.4%} {g:14.2f}")
    return "\n".join(lines)


def analyse_spread(gaps, pmax, W, blocks):
    """One candidate class per block of B consecutive classes: the one with the fewest holes
    ("best in block"), against every B-th class ("regular") and B-th-of-random ("random")."""
    primes = [int(p) for p in primes_upto(pmax)]
    M = math.prod(primes)
    H = holes_per_class(M, primes, W).astype(np.int64)
    rng = np.random.default_rng(11)
    starts = []
    for g, p1 in gaps:
        n = g - W
        if n > 0:
            starts.append((p1 + 1 + np.arange(n)) % M)
    lines = [f"lcm = primorial({pmax}) = {M}; window W = {W}; gaps used {len(starts)}; "
             f"mean holes {H.mean():.1f}",
             f"  {'B':>5} {'cand.':>8} | {'best-in-block':>22} | {'regular (every B-th)':>22} | "
             f"{'random':>22}",
             f"  {'':>5} {'':>8} | {'holes  found   gaps/work':>22} | "
             f"{'holes  found   gaps/work':>22} | {'holes  found   gaps/work':>22}"]
    for B in blocks:
        nb = M // B
        Hb = H[:nb * B].reshape(nb, B)
        best = np.argmin(Hb, axis=1) + np.arange(nb) * B
        regular = np.arange(nb) * B
        random = rng.choice(M, size=nb, replace=False)
        row = f"  {B:5} {nb:8} |"
        for chosen in (best, regular, random):
            mask = np.zeros(M, dtype=bool)
            mask[chosen] = True
            found = np.mean([mask[idx].any() for idx in starts])
            holes = H[chosen].mean()
            work = len(chosen) * holes
            row += f" {holes:5.1f} {found:6.1%} {found / work * 1e6:9.2f} |"
        lines.append(row)
    lines.append("  (gaps/work: fraction of gaps found per million hole checks)")
    return "\n".join(lines)


def complete_schemes(start, length, G, pmax, blocks):
    """Exhaustive search for gaps >= G in [start, start+length), two schemes, exact costs.

    regular:       a window start every B positions, window of W = G - B composites;
    best-in-block: in every block of B consecutive classes mod M the class with the fewest
                   holes, window of W = G - 2B + 1 composites (two chosen starts are at most
                   2B - 1 apart, so every gap >= G contains a whole block and its start).
    Both find every gap >= G (checked). Cost of a candidate window, both schemes alike:
      holes  = its numbers coprime to M (what a sieve by larger primes and the tests work on);
      tests  = holes tested from the right end until the first prime (all of them if none):
               the walk that rejects a window that holds a prime.
    """
    primes = [int(p) for p in primes_upto(pmax)]
    M = math.prod(primes)
    end = start + length
    # exact primes of the range (plus a margin) and helper arrays
    span = length + G + 2 * M % 1 + G
    seg = np.ones(span, dtype=bool)
    for p in primes_upto(math.isqrt(start + span) + 1).tolist():
        f = (-start) % p
        seg[f::p] = False
    idx = np.arange(span, dtype=np.int64)
    prev = np.where(seg, idx, -1)
    np.maximum.accumulate(prev, out=prev)                 # last prime at or before x (offset)
    nxt = np.where(seg, idx, span)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]          # first prime at or after x (offset)
    cop = np.ones(span, dtype=np.int32)
    for p in primes:
        cop[(-start) % p::p] = 0
    cop_cs = np.concatenate([[0], np.cumsum(cop, dtype=np.int64)])

    pr = np.flatnonzero(seg)
    d = np.diff(pr)
    big = [(int(pr[i]), int(d[i])) for i in np.flatnonzero(d >= G) if pr[i] + d[i] < length]
    lines = [f"[{start}, {end}), gaps >= {G}: {len(big)}; lcm = primorial({pmax}) = {M}",
             f"  {'B':>4} {'scheme':>13} {'W':>5} {'candidates':>11} {'holes':>12} {'tests':>11} "
             f"{'windows hit':>11} {'gaps found':>10}",
             "  (tests: holes tested until a prime rejects the window, plus the outward walk that "
             "turns each hit into its gap)"]
    for B in blocks:
        for scheme in ("regular", "best-in-block"):
            if scheme == "regular":
                W = G - B
                cand = np.arange(0, length, B, dtype=np.int64)
            else:
                W = G - 2 * B + 1
                Hc = holes_per_class(M, primes, W)
                nb = -(-M // B)
                pad = np.full(nb * B - M, 1 << 30, dtype=np.int64)
                Hb = np.concatenate([Hc.astype(np.int64), pad]).reshape(nb, B)
                chosen = np.sort(np.argmin(Hb, axis=1) + np.arange(nb) * B)
                r0 = start % M
                reps = -(-(length + M) // M) + 1
                absr = (chosen[None, :] + M * np.arange(reps)[:, None]).ravel() - r0
                cand = absr[(absr >= 0) & (absr < length)]
            if W <= 0:
                continue
            e = cand + W - 1
            holes = cop_cs[e + 1] - cop_cs[cand]
            last = prev[e]
            has_prime = last >= cand
            tests = np.where(has_prime, cop_cs[e + 1] - cop_cs[np.maximum(last, 0) + 1] + 1, holes)
            hit = ~has_prime
            hit_pos = cand[hit]
            # a hit is extended to its gap: holes tested outward up to the prime on each side
            hs, he = hit_pos, hit_pos + W - 1
            left = prev[np.maximum(hs - 1, 0)]
            right = nxt[np.minimum(he + 1, span - 1)]
            ext = (cop_cs[hs] - cop_cs[np.maximum(left, 0)]) + (cop_cs[right + 1] - cop_cs[he + 1])
            tests_total = int(tests.sum()) + int(ext.sum())
            found = 0
            for p1, g in big:                        # p1 is an offset from start
                lo, hi = p1 + 1, p1 + g - W
                k = np.searchsorted(hit_pos, lo)
                if k < len(hit_pos) and hit_pos[k] <= hi:
                    found += 1
            lines.append(f"  {B:4} {scheme:>13} {W:5} {len(cand):11} {int(holes.sum()):12} "
                         f"{tests_total:11} {int(hit.sum()):11} {found:6}/{len(big)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Small-lcm candidate classes against known gaps")
    ap.add_argument("--csv", help="gap list, header line then gap,p1,...")
    ap.add_argument("--pmax", default="13,17,19", help="largest prime of the lcm, comma list")
    ap.add_argument("--window", type=int, help="composites in the window (default: min gap - 1)")
    ap.add_argument("--make-truth", nargs=4, metavar=("START", "LENGTH", "MIN_GAP", "OUT"))
    ap.add_argument("--spread", default="", help="block sizes B for one class per block, e.g. 8,16,32,64")
    ap.add_argument("--complete", nargs=3, metavar=("START", "LENGTH", "G"),
                    help="exhaustive schemes on an exactly sieved range; block sizes from --spread")
    args = ap.parse_args()
    if args.complete:
        st, ln, g = args.complete
        for pm in [int(x) for x in args.pmax.split(",")]:
            print(complete_schemes(int(float(st)), int(float(ln)), int(g), pm,
                                   [int(b) for b in (args.spread or "8,16,32,64").split(",")]))
            print()
        return
    if args.make_truth:
        s, l, g, o = args.make_truth
        make_truth(int(float(s)), int(float(l)), int(g), o)
        return
    gaps = []
    with open(args.csv) as f:
        next(f)
        for line in f:
            g, p1 = line.strip().split(",")[:2]
            gaps.append((int(g), int(p1)))
    W = args.window or (min(g for g, _ in gaps) - 1)
    fractions = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    print(f"{len(gaps)} known gaps, lengths {min(g for g, _ in gaps)}..{max(g for g, _ in gaps)}")
    for pm in [int(x) for x in args.pmax.split(",")]:
        print()
        if args.spread:
            print(analyse_spread(gaps, pm, W, [int(b) for b in args.spread.split(",")]))
        else:
            print(analyse(gaps, pm, W, fractions))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
