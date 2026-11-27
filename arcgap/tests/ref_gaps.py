"""Exact reference for arcgap_gpu tests: primes, gap count, gaps >= G, largest gap of
[start, start + length) by a plain numpy sieve (primes up to sqrt)."""
import math, sys
import numpy as np
start, length, G = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
end = start + length
lim = math.isqrt(end - 1)
s = np.ones(lim + 1, dtype=bool); s[:2] = False
for i in range(2, math.isqrt(lim) + 1):
    if s[i]: s[i*i::i] = False
seg = np.ones(length, dtype=bool)
for p in np.flatnonzero(s).tolist():
    f = (-start) % p
    seg[f::p] = False
pr = np.flatnonzero(seg).astype(np.int64)
d = np.diff(pr)
big = [(int(d[i]), start + int(pr[i])) for i in np.flatnonzero(d >= G)]
k = int(np.argmax(d))
print(f"primes {len(pr)} gaps {len(d)} listed {len(big)} max {int(d[k])} after {start + int(pr[k])}")
with open(sys.argv[4], "w") as f:
    f.write("gap,p1\n")
    for g, p in big: f.write(f"{g},{p}\n")
