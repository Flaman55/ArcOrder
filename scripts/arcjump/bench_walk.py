import ctypes, time, sys
import numpy as np
sys.argv=[""]
exec(open("test_walk.py").read().split("for lo, length, G, B in")[0])
lo = 10**22; length = 10**8; G = 1040
for B in (80000, 320000, 2_000_000, 10_000_000):
    t0 = time.time(); base, nb, bits = bitmap(lo, lo + length + 4096, B); tb = time.time() - t0
    n_slots = nb * 8
    out_p = np.zeros(1000, dtype=np.int64); out_g = np.zeros(1000, dtype=np.int64)
    for mode in (0, 1):
        st = St(); t = time.time()
        lib.walk_gaps(bits.ctypes.data, n_slots, base >> 64, base & (2**64-1), 0,
                      (length // 30) * 8, lo + length - base, G, out_p.ctypes.data_as(P),
                      out_g.ctypes.data_as(P), 1000, mode, ctypes.byref(st))
        dt = time.time() - t
        print(f"B={B:>10,} mode={'det ' if mode else 'fast'}: {length/dt/1e6:7.1f} M numbers/s/thread, "
              f"1 test per {length/st.tests:.0f}, full tests {st.full_tests}, jumps {st.jumps}, "
              f"gaps {st.n_listed}, {dt/st.tests*1e9:.0f} ns/test avg", flush=True)
