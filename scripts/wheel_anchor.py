#!/usr/bin/env python3
"""
wheel_anchor.py -- the longest run of consecutive integers that the first n primes can cover
(every number in the run divisible by one of them), built the anchored way:

  1. the small wheel 2, 3, 5 is fixed: x = 0 mod 30, so x+2 .. x+6 are covered for free (the
     longest stretch the small wheel covers alone) and the run must contain them (the anchor);
  2. the numbers of the run coprime to 30 are the holes; each further prime p (7, 11, 13, ...)
     is one more wheel: choosing x mod p (any choice is possible, by CRT) makes p kill the holes
     t with t = -x mod p, i.e. one residue class of holes;
  3. a run of length L is possible when some window of L numbers around the anchor has all its
     holes killed by one class per prime. The search tries the windows and, for each, assigns
     classes to primes by depth-first search: take the uncovered hole with the fewest primes
     able to kill it, try each of them, prune when the remaining primes cannot cover the
     remaining holes even at their best.

The result h(n) = longest run + 1 (the Jacobsthal function of the primorial). Its known values
serve as the judge.

Usage: python3 wheel_anchor.py --nmax 15
License: Apache-2.0
"""
import argparse
import math
import time

import numpy as np

KNOWN_H = {1: 2, 2: 4, 3: 6, 4: 10, 5: 14, 6: 22, 7: 26, 8: 34, 9: 40, 10: 46, 11: 58,
           12: 66, 13: 74, 14: 90, 15: 100, 16: 106, 17: 118, 18: 132, 19: 152, 20: 174}


def first_primes(n):
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


class Search:
    """wild: primes p >= the window length L. Within the window each of their residue classes
    holds at most one hole, and by CRT each can be set to any hole: they are interchangeable
    and need no search, only counting. The search runs over the primes below L."""

    def __init__(self, big_primes):
        self.all_big = big_primes
        self.nodes = 0

    def set_window(self, L):
        self.big = [p for p in self.all_big if p < L]
        self.wild = len(self.all_big) - len(self.big)

    def coverable(self, holes):
        """True when one residue class per prime kills every hole."""
        self.assign = {}
        return self._dfs(frozenset(holes))

    def _options(self, t):
        """primes that can still kill hole t (unassigned, or assigned to t's class)"""
        out = []
        for p in self.big:
            c = self.assign.get(p)
            if c is None or c == t % p:
                out.append(p)
        return out

    def _bound_ok(self, left):
        """the unassigned primes, each at its best class, must reach len(left)"""
        best = []
        for p in self.big:
            if p in self.assign:
                continue
            cnt = {}
            for t in left:
                cnt[t % p] = cnt.get(t % p, 0) + 1
            best.append(max(cnt.values()) if cnt else 0)
        best.sort(reverse=True)
        return sum(best) + self.wild >= len(left)

    def _dfs(self, left):
        self.nodes += 1
        if not left:
            return True
        # holes already killed by assigned primes
        left = frozenset(t for t in left
                         if not any(t % p == c for p, c in self.assign.items()))
        if len(left) <= self.wild:              # one interchangeable large wheel per hole
            return True
        if not self._bound_ok(left):
            return False
        t = min(left, key=lambda h: len(self._options(h)))
        for p in sorted(self._options(t)):
            if p in self.assign:
                continue                      # an assigned prime would already have killed t
            self.assign[p] = t % p
            if self._dfs(left):
                return True
            del self.assign[p]
        return False


class SearchBigFirst(Search):
    """The wheels in the other order: the largest prime is set first (it decides which of the
    few holes it can reach it kills), the smaller wheels follow and fill in where they line up
    with it. Depth = the next unset prime, largest first; its branches are its residue classes
    that hold an uncovered hole, most holes first, then "this wheel kills none of them"."""

    def coverable(self, holes):
        self.assign = {}
        self.order = sorted(self.big, reverse=True)
        return self._dfs_big(frozenset(holes), 0)

    def _dfs_big(self, left, i):
        self.nodes += 1
        if len(left) <= self.wild:
            return True
        if i == len(self.order):
            return False
        if not self._bound_ok(left):
            return False
        p = self.order[i]
        cnt = {}
        for t in left:
            cnt[t % p] = cnt.get(t % p, 0) + 1
        for c in sorted(cnt, key=lambda c: -cnt[c]):
            self.assign[p] = c
            if self._dfs_big(frozenset(t for t in left if t % p != c), i + 1):
                return True
            del self.assign[p]
        self.assign[p] = -1                     # this wheel kills none of the holes left
        ok = self._dfs_big(left, i + 1)
        if not ok:
            del self.assign[p]
        return ok


def longest_anchored(n, start_len=1, order="hole"):
    """Longest run containing the anchor x+2 .. x+6, x = 0 mod 30, covered by the first n
    primes. Returns (length, window, assignment, search nodes)."""
    ps = first_primes(n)
    small = [p for p in ps if p <= 5]
    big = [p for p in ps if p > 5]
    srch = SearchBigFirst(big) if order == "big-first" else Search(big)
    best = (0, None, None)
    L = max(start_len, 5)
    while True:
        found = None
        srch.set_window(L)
        for a in range(6 - L + 1, 3):          # window [a, a+L-1] contains 2..6
            holes = [t for t in range(a, a + L) if all(t % q for q in small)]
            if srch.coverable(holes):
                found = (a, dict(srch.assign))
                break
        if not found:
            return best[0], best[1], best[2], srch.nodes
        best = (L, (found[0], found[0] + L - 1), found[1])
        L += 1


def covered_mask(primes):
    """period M = prod(primes); mask[r] = r is divisible by one of them"""
    M = math.prod(primes)
    m = np.zeros(M, dtype=bool)
    for p in primes:
        m[::p] = True
    return M, m


def window_counts(mask, L):
    """cnt[r] = covered numbers in [r, r+L) on the circular period"""
    M = len(mask)
    ext = np.tile(mask, L // M + 2)[:M + L].astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(ext)])
    return cs[L:L + M] - cs[:M]


def longest_walk(n, small_primes, start_len=1):
    """The walking version: the big wheel (all primes not in small_primes) is walked position by
    position over its whole period; a position y is kept only if the big wheel covers enough of
    the window [y, y+L) that the small wheel can still close it (big >= L - best small: a safe
    filter, nothing is skipped); at the kept positions the small wheel is tried densely, every
    one of its positions. Cost grows with the period of the big wheel."""
    ps = first_primes(n)
    S = [p for p in ps if p in small_primes]
    B = [p for p in ps if p not in small_primes]
    MS, ms = covered_mask(S)
    MB, mb = covered_mask(B) if B else (1, np.zeros(1, dtype=bool))
    checked = 0
    L = max(start_len, 1)
    best = 0
    while True:
        cs_small = window_counts(ms, L)
        best_small = int(cs_small.max())
        cb = window_counts(mb, L)
        cand = np.flatnonzero(cb >= L - best_small)
        # dense small-wheel windows, one row per small position
        idx = (np.arange(MS)[:, None] + np.arange(L)[None, :]) % MS
        small_win = ms[idx]
        ok = False
        for y in cand.tolist():
            big_win = mb[(y + np.arange(L)) % MB]
            need = L - int(cb[y])
            rows = np.flatnonzero(cs_small >= need)
            checked += len(rows)
            if (big_win[None, :] | small_win[rows]).all(axis=1).any():
                ok = True
                break
        if not ok:
            return best, MB, checked
        best = L
        L += 1


def longest_anchored_small(n, small_set, start_len=1):
    """longest_anchored() with any fixed small wheel: x = 0 mod prod(small_set), the run must
    contain one of the longest stretches the small wheel covers alone (every occurrence of such
    a stretch in its period is tried as the anchor), the other primes are set by the search."""
    ps = first_primes(n)
    S = [p for p in ps if p in small_set]
    big = [p for p in ps if p not in small_set]
    MS = math.prod(S)
    cov = [any(r % p == 0 for p in S) for r in range(MS)]
    runs, r = [], 0
    ext = cov + cov
    while r < MS:                                   # maximal covered stretches, start in [0, MS)
        if ext[r] and not ext[r - 1]:
            e = r
            while ext[e + 1]:
                e += 1
            runs.append((r, e))
        r += 1
    Rmax = max(e - s0 + 1 for s0, e in runs)
    anchors = [(s0, e) for s0, e in runs if e - s0 + 1 == Rmax]
    srch = Search(big)
    best = (0, None)
    L = max(start_len, Rmax)
    while True:
        found = None
        srch.set_window(L)
        for (u, v) in anchors:
            for a in range(v - L + 1, u + 1):
                holes = [t for t in range(a, a + L) if not cov[t % MS]]
                if srch.coverable(holes):
                    found = (a, a + L - 1)
                    break
            if found:
                break
        if not found:
            return best[0], best[1], srch.nodes, Rmax, len(anchors)
        best = (L, found)
        L += 1


def main():
    ap = argparse.ArgumentParser(description="Anchored wheel search for Jacobsthal's h(n)")
    ap.add_argument("--nmax", type=int, default=15)
    ap.add_argument("--nmin", type=int, default=3)
    ap.add_argument("--start", type=int, default=5, help="run length to start from (h(nmin-1) - 1)")
    ap.add_argument("--method", choices=["settings", "walk"], default="settings",
                    help="settings: choose each wheel's position (search); walk: walk the big "
                         "wheel's period, rare positions first, then the small wheel densely")
    ap.add_argument("--small", default="2,3,5",
                    help="primes of the small wheel (walk; and settings when not 2,3,5)")
    ap.add_argument("--hybrid", action="store_true",
                    help="the fast symmetric search (small wheel 2,3,5,7) gives a lower bound, the "
                         "exact search (small wheel 2,3,5) starts from it")
    ap.add_argument("--order", choices=["hole", "big-first"], default="hole",
                    help="hole: the hardest uncovered hole first; big-first: largest wheel first")
    args = ap.parse_args()
    prev = args.start
    print(f"{'n':>3} {'p_n':>4} {'h(n) anchored':>14} {'known h(n)':>11} {'match':>6} "
          f"{'nodes':>10} {'seconds':>8}  window (offsets from x = 0 mod 30)")
    if args.method == "walk":
        small = {int(x) for x in args.small.split(",")}
        print(f"{'n':>3} {'p_n':>4} {'h(n) walk':>10} {'known':>6} {'match':>6} "
              f"{'big period':>12} {'small checks':>12} {'seconds':>8}")
        for n in range(args.nmin, args.nmax + 1):
            t0 = time.time()
            L, MB, checked = longest_walk(n, small, start_len=prev)
            dt = time.time() - t0
            known = KNOWN_H.get(n)
            ok = "yes" if known == L + 1 else ("?" if known is None else "NO")
            print(f"{n:3} {first_primes(n)[-1]:4} {L + 1:10} {str(known):>6} {ok:>6} {MB:12} "
                  f"{checked:12} {dt:8.2f}", flush=True)
            prev = L
        return
    if args.hybrid:
        print(f"{'n':>3} {'p_n':>4} {'bound 2357':>10} {'s':>6} {'h(n) exact':>10} {'known':>6} "
              f"{'match':>6} {'s':>8} {'total s':>8}")
        prev_fast = prev
        for n in range(max(args.nmin, 4), args.nmax + 1):
            t0 = time.time()
            L0 = longest_anchored_small(n, {2, 3, 5, 7}, start_len=prev_fast)[0]
            t1 = time.time()
            L, win, assign, nodes = longest_anchored(n, start_len=max(prev, L0))
            t2 = time.time()
            known = KNOWN_H.get(n)
            ok = "yes" if known == L + 1 else ("?" if known is None else "NO")
            print(f"{n:3} {first_primes(n)[-1]:4} {L0 + 1:10} {t1 - t0:6.2f} {L + 1:10} "
                  f"{str(known):>6} {ok:>6} {t2 - t1:8.2f} {t2 - t0:8.2f}", flush=True)
            prev, prev_fast = L, L0
        return
    small = {int(x) for x in args.small.split(",")}
    if small != {2, 3, 5}:
        print(f"{'n':>3} {'p_n':>4} {'h(n)':>6} {'known':>6} {'match':>6} {'nodes':>10} "
              f"{'seconds':>8}  small wheel {sorted(small)}")
        for n in range(args.nmin, args.nmax + 1):
            if not small <= set(first_primes(n)):
                continue
            t0 = time.time()
            L, win, nodes, Rmax, na = longest_anchored_small(n, small, start_len=prev)
            dt = time.time() - t0
            known = KNOWN_H.get(n)
            ok = "yes" if known == L + 1 else ("?" if known is None else "NO")
            print(f"{n:3} {first_primes(n)[-1]:4} {L + 1:6} {str(known):>6} {ok:>6} {nodes:10} "
                  f"{dt:8.2f}  anchor run {Rmax} ({na} places), window {win}", flush=True)
            prev = L
        return
    for n in range(args.nmin, args.nmax + 1):
        t0 = time.time()
        L, win, assign, nodes = longest_anchored(n, start_len=prev, order=args.order)
        dt = time.time() - t0
        h = L + 1
        known = KNOWN_H.get(n)
        ok = "yes" if known == h else ("?" if known is None else "NO")
        print(f"{n:3} {first_primes(n)[-1]:4} {h:14} {str(known):>11} {ok:>6} {nodes:10} {dt:8.2f}"
              f"  {win}", flush=True)
        prev = L


if __name__ == "__main__":
    main()
