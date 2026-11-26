"""Checks walk_gaps against the exact gap list of a fully sieved range."""
import ctypes, math, sys, time
import numpy as np

RES = np.array([1, 7, 11, 13, 17, 19, 23, 29], dtype=np.int64)

def primes_upto(n):
    s = np.ones(n + 1, dtype=bool); s[:2] = False
    for i in range(2, math.isqrt(n) + 1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)

def bitmap(lo, hi, B):
    """wheel-30 bitmap of [base, ...) covering [lo, hi); bit set = has a prime factor < B."""
    base = lo - lo % 30
    nb = (hi - base + 29) // 30
    off = 30 * np.arange(nb, dtype=np.int64)[:, None] + RES[None, :]
    flat = np.zeros(nb * 30, dtype=bool)
    for p in primes_upto(B - 1):
        if p < 7: continue
        first = int((-base) % int(p))
        flat[first::p] = True
    comp = flat[off]
    bits = np.packbits(comp, axis=1, bitorder="little").ravel()
    return base, nb, bits

def exact_gaps(lo, hi, G):
    full = bitmap(lo, hi, math.isqrt(hi) + 1)
    base, nb, bits = full
    comp = np.unpackbits(bits, bitorder="little").reshape(nb, 8).astype(bool)
    vals = base + 30 * np.arange(nb, dtype=np.int64)[:, None] + RES[None, :]
    pr = vals[~comp]
    pr = pr[(pr >= lo) & (pr < hi)]
    d = np.diff(pr)
    i = np.flatnonzero(d >= G)
    return [(int(pr[k]), int(d[k])) for k in i], len(pr)

lib = ctypes.CDLL(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "arcjump_walk.so"))
class St(ctypes.Structure):
    _fields_ = [("tests", ctypes.c_uint64), ("full_tests", ctypes.c_uint64),
                ("jumps", ctypes.c_uint64), ("endpoint_fail", ctypes.c_uint64), ("n_listed", ctypes.c_int64), ("error", ctypes.c_int64)]
P = ctypes.POINTER(ctypes.c_int64)
lib.walk_gaps.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, P, P, ctypes.c_int64,
    ctypes.c_int, ctypes.POINTER(St)]
lib.walk_gaps.restype = ctypes.c_int64

def run(lo, hi, G, B, n_slices, mode=1):
    margin = 4096
    base, nb, bits = bitmap(lo, hi + margin, B)
    n_slots = nb * 8
    def slot_ge(v):  # first slot with value >= v
        rel = v - base
        b, r = divmod(rel, 30)
        j = int(np.searchsorted(RES, r))
        return b * 8 + j if j < 8 else (b + 1) * 8
    s_lo, s_hi = slot_ge(lo), slot_ge(hi)
    cuts = [s_lo + (s_hi - s_lo) * i // n_slices for i in range(n_slices + 1)]
    out_p = np.zeros(100000, dtype=np.int64); out_g = np.zeros(100000, dtype=np.int64)
    res, tests, full = [], 0, 0
    buf = bits.ctypes.data
    for i in range(n_slices):
        st = St()
        n = lib.walk_gaps(buf, n_slots, base >> 64, base & (2**64 - 1), cuts[i], cuts[i+1],
                          hi - base, G, out_p.ctypes.data_as(P), out_g.ctypes.data_as(P),
                          100000, mode, ctypes.byref(st))
        assert st.error == 0
        res += [(base + int(out_p[k]), int(out_g[k])) for k in range(n)]
        tests += st.tests; full += st.full_tests
    return res, tests, full

for lo, length, G, B in [(10**12, 3 * 10**7, 200, 1000), (10**12, 3 * 10**7, 300, 50000),
                         (10**15 + 12345, 2 * 10**7, 300, 3000), (10**15, 2 * 10**7, 250, 200000),
                         (2**61 - 10**6, 3 * 10**6, 200, 2000)]:
    hi = lo + length
    t = time.time()
    ex, npr = exact_gaps(lo, hi, G)
    ok_all = True
    for ns, mode in ((1, 1), (7, 1), (7, 0)):
        got, tests, full = run(lo, hi, G, B, ns, mode)
        ok = got == ex
        ok_all &= ok
        print(f"lo={lo} len={length} G={G} B={B} slices={ns} full={mode}: exact {len(ex)} got {len(got)} "
              f"{'OK' if ok else 'MISMATCH'}; tests {tests} = 1 per {length / tests:.0f} numbers, "
              f"full tests {full}")
    if not ok_all: sys.exit(1)
print("all OK")
