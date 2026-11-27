"""bitmap_check.py START LENGTH FILE -- an arcgap_sieve --bitmap-out file against an independent numpy sieve,
in PrimeAtlas's wheel-30 layout (byte b, bit j: base + 30 b + RES[j], set = composite)."""
import sys, math, numpy as np
start, length, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
end = start + length
RES = np.array([1, 7, 11, 13, 17, 19, 23, 29])
base = start - start % 30
buf = np.fromfile(path, dtype=np.uint8)
assert len(buf) == (end - base + 29) // 30, (len(buf), (end - base + 29) // 30)
bits = np.unpackbits(buf, bitorder='little')
free = np.flatnonzero(bits == 0)
nums = base + 30 * (free >> 3) + RES[free & 7]
got = nums[(nums >= start) & (nums < end)]
# reference
L = math.isqrt(end) + 1
sv = np.ones(L + 1, bool); sv[:2] = False
for i in range(2, math.isqrt(L) + 1):
    if sv[i]: sv[i*i::i] = False
ps = np.flatnonzero(sv)
seg = np.ones(length, bool)
for p in ps:
    f = (-start) % p
    seg[f::p] = False
ref = start + np.flatnonzero(seg)
print(f"bitmap primes {len(got)}, reference {len(ref)}, identical: {np.array_equal(got, ref)}")
sys.exit(0 if np.array_equal(got, ref) else 1)
