#!/usr/bin/env python3
"""
gap_cover.py -- which numbers erase the points of a prime gap, and what is the lcm of a set
that erases all of them.

A gap (p, p + G) between consecutive primes has G - 1 inner points, all composite. Each inner
point n is erased by every divisor d > 1 of n (n is a multiple of d). This script:
  1. factors every inner point (trial division, then Pollard-Brent rho; Miller-Rabin with the
     13 bases 2..41, deterministic below 3.317e24, so up to there every factorization is proven);
  2. lists, for each inner point, its prime factors (any divisor that erases n is a product of
     them, so its prime factors erase n as well);
  3. finds a smallest set of numbers that erases all inner points and keeps both endpoints
     (a set cover: exact search within a node budget, greedy otherwise; among sets of the same
     size the smaller numbers are taken) and the lcm of that set;
  4. counts the "holes" of the small-prime pattern: inner points that no prime <= --small
     erases (they need a larger prime).

Usage:
  python3 gap_cover.py --p 1327 --gap 34
  python3 gap_cover.py --p 10000000000794243503177 --gap 1116 --small 30030
  python3 gap_cover.py --csv arcgap_gaps.csv            (every gap of a gap list: gap,p1,...)
Output: a report on stdout; --out FILE also writes it as text.

License: Apache-2.0
"""
import argparse
import math
import random
import sys
from collections import defaultdict

MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
MR_DET_BOUND = 3317044064679887385961981
SMALL_PRIMES = [p for p in range(2, 10000) if all(p % q for q in range(2, int(p ** 0.5) + 1))]


def is_prime(n):
    """Miller-Rabin with 13 bases: deterministic below MR_DET_BOUND, strong probable above."""
    if n < 2:
        return False
    for p in MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """A nontrivial factor of composite n (Pollard-Brent)."""
    if n % 2 == 0:
        return 2
    while True:
        y, c, m = random.randrange(1, n), random.randrange(1, n), 128
        g, r, q = 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if g != n:
            return g


def factor(n, out):
    """Prime factors of n into the dict out (prime -> exponent)."""
    for p in SMALL_PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        d = rho(m)
        stack += [d, m // d]
    return out


def min_cover(points, erasers, budget=200000):
    """Smallest set of primes erasing every point. points: offsets; erasers[o]: primes erasing o.
    Points with a single eraser force it; the rest is searched exactly (branch and bound) while
    the search stays within budget nodes, otherwise the greedy set is returned."""
    cover_of = defaultdict(set)
    for o in points:
        for q in erasers[o]:
            cover_of[q].add(o)
    forced = {next(iter(erasers[o])) for o in points if len(erasers[o]) == 1}
    left = set(points) - set().union(*(cover_of[q] for q in forced)) if forced else set(points)

    greedy, rest = [], set(left)
    while rest:
        q = max(cover_of, key=lambda q: (len(cover_of[q] & rest), -q))
        greedy.append(q)
        rest -= cover_of[q]
    best = [list(greedy)]
    nodes = [0]

    def search(rest, chosen):
        nodes[0] += 1
        if nodes[0] > budget or len(chosen) >= len(best[0]):
            return
        if not rest:
            best[0] = list(chosen)
            return
        o = min(rest, key=lambda o: len(erasers[o]))          # hardest point first
        for q in sorted(erasers[o], key=lambda q: (-len(cover_of[q] & rest), q)):
            search(rest - cover_of[q], chosen + [q])

    search(frozenset(left), [])
    exact = nodes[0] <= budget
    chosen = set(forced) | set(best[0])
    # equal count, smallest numbers: a member that alone erases a single point is replaced by
    # that point's smallest eraser (a point n = 139 * (large prime) needs 139, not the large one)
    changed = True
    while changed:
        changed = False
        for d in sorted(chosen, reverse=True):
            own = [o for o in cover_of[d] if not any(x in chosen and x != d for x in erasers[o])]
            if len(own) == 1:
                m = min(erasers[own[0]])
                if m < d:
                    chosen.discard(d)
                    chosen.add(m)
                    changed = True
                    break
    return sorted(chosen), exact


def analyse(p, gap, small):
    q = p + gap
    lines = []
    ok_p, ok_q = is_prime(p), is_prime(q)
    proof = "proven (deterministic MR)" if q < MR_DET_BOUND else "probable (MR, 13 bases)"
    lines.append(f"gap {gap} after p = {p}  (p prime: {ok_p}, p + {gap} prime: {ok_q}; {proof})")
    erasers, fact = {}, {}
    inner_primes = []
    for o in range(1, gap):
        f = factor(p + o, {})
        fact[o] = f
        if len(f) == 1 and next(iter(f.values())) == 1:
            inner_primes.append(o)
        erasers[o] = set(f)
    if not (ok_p and ok_q) or inner_primes:
        lines.append(f"NOT A PRIME GAP: inner primes at offsets {inner_primes[:10]}")
        return "\n".join(lines)

    # erasers that also hit an endpoint are useless for a gap pattern (they would erase p or q)
    def keeps_ends(d):
        return p % d != 0 and q % d != 0

    usable = {o: {d for d in erasers[o] if keeps_ends(d)} for o in erasers}
    small_primes = [x for x in SMALL_PRIMES if small % x == 0] if small else []
    holes = [o for o in range(1, gap) if not any((p + o) % x == 0 for x in small_primes)]

    cover, exact = min_cover(list(range(1, gap)), usable)
    lcm = math.prod(cover)
    by_size = defaultdict(int)
    for d in cover:
        by_size[len(str(d))] += 1

    lines.append(f"inner points: {gap - 1}, all composite")
    lines.append(f"distinct prime factors over the inner points: {len(set().union(*erasers.values()))}")
    lines.append(f"smallest erasing set: {len(cover)} primes ({'exact' if exact else 'greedy, search budget hit'})")
    lines.append(f"  primes <= {gap}: {[d for d in cover if d <= gap]}")
    big = [d for d in cover if d > gap]
    lines.append(f"  primes > {gap} (each erases exactly one point): {len(big)}"
                 + (f", from {min(big)} to {max(big)}" if big else ""))
    lines.append(f"  digits of those primes: {dict(sorted(by_size.items()))}")
    lines.append(f"lcm of the erasing set: {len(str(lcm))} digits (log10 = {math.log10(lcm):.1f})")
    if small:
        lines.append(f"small-prime pattern mod {small} ({small_primes}): "
                     f"{len(holes)} holes (inner points no prime of it erases)")
    lines.append("")
    lines.append("offset  smallest prime factor  all prime factors")
    for o in range(1, gap):
        f = fact[o]
        if o in holes:
            lines.append(f"{o:6}  {min(f):>21}  {' * '.join(f'{x}^{e}' if e > 1 else str(x) for x, e in sorted(f.items()))}")
    lines.append(f"(listed: the holes of the small-prime pattern mod {small}; every other point has a factor in it)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Erasing sets and their lcm for prime gaps")
    ap.add_argument("--p", type=int, help="lower prime of the gap")
    ap.add_argument("--gap", type=int, help="gap size")
    ap.add_argument("--csv", help="gap list with columns gap,p1 (header line first)")
    ap.add_argument("--small", type=int, default=30030,
                    help="modulus of the small-prime pattern for the hole count (default 30030)")
    ap.add_argument("--out", help="also write the report to this file")
    args = ap.parse_args()
    random.seed(1)
    jobs = []
    if args.csv:
        with open(args.csv) as f:
            next(f)
            for line in f:
                g, p1 = line.strip().split(",")[:2]
                jobs.append((int(p1), int(g)))
    elif args.p is not None and args.gap:
        jobs.append((args.p, args.gap))
    else:
        ap.error("give --p and --gap, or --csv")
    reports = [analyse(p, g, args.small) for p, g in jobs]
    text = ("\n\n" + "=" * 78 + "\n\n").join(reports) + "\n"
    sys.stdout.write(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
