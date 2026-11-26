#!/usr/bin/env python3
"""
arcgap.py -- ArcGap v0: exact prime-gap search on top of the PrimeAtlas v7.4 sieve.

The range [start, start + length) is sieved in runs of --run-width numbers by engine v7.4
(small sieving primes by the segmented sieve, large ones by the jump gear, landings found arc
by arc; see ArcOrder and GearProof). No primes are written to disk: each run's wheel-30
bitmap is scanned by a small C helper (arcgap_scan.c) that takes the gaps between consecutive
primes straight from it, and the run is dropped. Gaps across run borders are counted, so the
result is the exact gap sequence of the whole range. There are no primality tests, hence no
pseudoprimes.

Outputs in --out:
  arcgap_hist.csv          gap,count       every gap size in the range
  arcgap_gaps.csv          gap,p1,merit    every gap >= --min-gap, ordered by p1
  arcgap_summary.txt       totals, largest gap, best merit, timing
  arcgap.checkpoint.json   state after each run; rerun the same command to resume

A gap belongs to its lower prime p1 (Prime Gap Network rule). The first gap starts at the
first prime >= start; the last ends at the last prime < start + length.

Usage (inside the PrimeAtlas WSL environment):
  python3 arcgap.py --atlas-dir /path/to/primeAtlas --start 1e22 --length 1e12 \
      --min-gap 1040 --out /path/to/out

License: Apache-2.0
"""
import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

VERSION = "arcgap v0"
HIST_LEN = 1 << 16
OUT_CAP = 1_000_000          # listed gaps per scan piece
HERE = os.path.dirname(os.path.abspath(__file__))


def exact_int(text):
    """Exact integer from '1e22', '2.5e21', '10000' or '10**22' without float rounding."""
    t = text.strip().replace("_", "").replace(",", "")
    if "**" in t:
        b, e = t.split("**")
        return int(b) ** int(e)
    if "e" in t.lower():
        mant, exp = t.lower().split("e")
        exp = int(exp)
        if "." in mant:
            ip, fp = mant.split(".")
            digits, exp = int(ip + fp), exp - len(fp)
        else:
            digits = int(mant)
        if exp < 0:
            q, r = divmod(digits, 10 ** -exp)
            if r:
                raise argparse.ArgumentTypeError(f"{text} is not an integer")
            return q
        return digits * 10 ** exp
    return int(t)


class ScanState(ctypes.Structure):
    _fields_ = [("prev_rel", ctypes.c_int64), ("primes", ctypes.c_int64),
                ("gaps", ctypes.c_int64), ("n_listed", ctypes.c_int64),
                ("overflow", ctypes.c_uint64), ("max_gap", ctypes.c_int64),
                ("max_gap_rel", ctypes.c_int64), ("best_merit", ctypes.c_double),
                ("best_gap", ctypes.c_int64), ("best_rel", ctypes.c_int64),
                ("first_rel", ctypes.c_int64)]


STATE_FIELDS = [f for f, _ in ScanState._fields_]


def load_scan_lib():
    src = os.path.join(HERE, "arcgap_scan.c")
    so = os.path.join(HERE, "arcgap_scan.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        print("[*] building arcgap_scan.so", flush=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", src, "-o", so, "-lm"],
                       check=True)
    lib = ctypes.CDLL(so)
    p64 = ctypes.POINTER(ctypes.c_int64)
    lib.scan_gaps.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                              ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ScanState),
                              ctypes.POINTER(ctypes.c_uint64), ctypes.c_int64, ctypes.c_int64,
                              ctypes.c_double, ctypes.c_double, p64, p64, ctypes.c_int64]
    lib.scan_gaps.restype = None
    return lib


def load_atlas(atlas_dir):
    sieve_dir = os.path.join(atlas_dir, "prime_sieve")
    if not os.path.isfile(os.path.join(sieve_dir, "prime_sieve_v7_4.py")):
        sys.exit(f"error: {sieve_dir} does not contain prime_sieve_v7_4.py")
    sys.path.insert(0, sieve_dir)
    import prime_sieve_v7_4 as v7      # noqa: E402
    import wheel30_layout               # noqa: E402
    import work_plan_v7_2               # noqa: E402
    return v7, wheel30_layout, work_plan_v7_2


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="Exact prime-gap search on PrimeAtlas v7.4")
    ap.add_argument("--atlas-dir", required=True, help="PrimeAtlas repository folder")
    ap.add_argument("--start", required=True, type=exact_int)
    ap.add_argument("--length", required=True, type=exact_int)
    ap.add_argument("--min-gap", type=int, default=1000)
    ap.add_argument("--out", default=".")
    ap.add_argument("--run-width", type=exact_int, default=10 ** 11,
                    help="numbers sieved per run (default 1e11, v7's design width)")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--restart", action="store_true", help="ignore an existing checkpoint")
    args = ap.parse_args()

    start, length = args.start, args.length
    end = start + length
    if start < 7 or length <= 0:
        sys.exit("error: start must be >= 7 and length > 0")
    if length >= 1 << 62:
        sys.exit("error: length must be below 2^62")
    if not os.path.isdir(args.out):
        sys.exit(f"error: output folder {args.out} does not exist")

    scan = load_scan_lib()
    v7, layout, plan = load_atlas(args.atlas_dir)
    v7.MAX_WORKERS = args.threads

    n_runs = -(-length // args.run_width)
    params = {"start": str(start), "length": str(length), "min_gap": args.min_gap,
              "run_width": str(args.run_width)}
    ck_path = os.path.join(args.out, "arcgap.checkpoint.json")
    gaps_path = os.path.join(args.out, "arcgap_gaps.csv")

    st = ScanState(prev_rel=-1, max_gap_rel=-1, best_rel=-1, first_rel=-1)
    hist = np.zeros(HIST_LEN, dtype=np.uint64)
    next_run, listed, t_sieve_total, t_scan_total = 0, 0, 0.0, 0.0
    overflow_gaps = {}

    if not args.restart and os.path.exists(ck_path):
        with open(ck_path) as f:
            d = json.load(f)
        if d.get("params") != params:
            sys.exit("error: checkpoint was made with other settings; rerun with --restart")
        for k in STATE_FIELDS:
            setattr(st, k, d["state"][k])
        for g, c in d["hist"].items():
            hist[int(g)] = c
        overflow_gaps = {int(k): v for k, v in d["overflow_gaps"].items()}
        next_run, listed = d["next_run"], d["listed"]
        t_sieve_total, t_scan_total = d["sieve_seconds"], d["scan_seconds"]
        with open(gaps_path, "r+b") as f:
            f.truncate(d["gaps_bytes"])
        print(f"[*] resuming at run {next_run + 1} of {n_runs}", flush=True)
    else:
        with open(gaps_path, "w") as f:
            f.write("gap,p1,merit\n")
        if os.path.exists(ck_path):
            os.remove(ck_path)

    ln_origin, inv_origin = math.log(start), 1.0 / start
    p64 = ctypes.POINTER(ctypes.c_int64)
    print(f"[*] {VERSION}: [{start}, {end}), {n_runs} run(s) of {args.run_width}, "
          f"min gap {args.min_gap}, {args.threads} threads", flush=True)

    while next_run < n_runs:
        r = next_run
        lo = start + r * args.run_width
        hi = min(end, lo + args.run_width)
        size = hi - lo
        base = layout.buffer_base(lo)
        n_bytes = layout.buffer_bytes(lo, hi)
        L_final = math.isqrt(hi) + 1

        print(f"\n[*] run {r + 1}/{n_runs}: [{lo}, {hi})", flush=True)
        v7._init_shared_buffer(n_bytes)
        v7._load_lib()
        t0 = time.perf_counter()
        errors = v7._run_sieve(base, n_bytes * 8, L_final, size, plan.DEFAULT_SEGMENT_KB,
                               plan.DEFAULT_REGION_KB, plan.DEFAULT_BUCKET_MB,
                               plan.DEFAULT_PIECES_PER_THREAD, plan.DEFAULT_JUMP_MODEL_PCT,
                               plan.DEFAULT_JUMP_BLOCK_COST,
                               plan.DEFAULT_JUMP_LANDING_COST_PCT,
                               plan.DEFAULT_BLOCK_MODEL_PCT)
        t_sieve = time.perf_counter() - t0
        if errors:
            v7._shm_mmap.close()
            sys.exit(f"error: engine reported {errors} errors in run {r + 1}; the checkpoint "
                     f"stays at the previous run")

        t1 = time.perf_counter()
        buf = (ctypes.c_ubyte * n_bytes).from_buffer(v7._shm_mmap)
        addr = ctypes.addressof(buf)
        n_pieces = max(1, min(args.threads, n_bytes // 65536 or 1))
        cuts = [n_bytes * i // n_pieces for i in range(n_pieces + 1)]
        pieces = []
        for i in range(n_pieces):
            ps = ScanState(prev_rel=-1, max_gap_rel=-1, best_rel=-1, first_rel=-1)
            ph = np.zeros(HIST_LEN, dtype=np.uint64)
            pr = np.zeros(OUT_CAP, dtype=np.int64)
            pg = np.zeros(OUT_CAP, dtype=np.int64)
            pieces.append((cuts[i], cuts[i + 1], ps, ph, pr, pg))

        def _scan(piece):
            b0, b1, ps, ph, pr, pg = piece
            scan.scan_gaps(addr, b0, b1, base + 30 * b0 - start, lo - start, hi - start,
                           ctypes.byref(ps), ph.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                           HIST_LEN, args.min_gap, ln_origin, inv_origin,
                           pr.ctypes.data_as(p64), pg.ctypes.data_as(p64), OUT_CAP)

        with ThreadPoolExecutor(max_workers=n_pieces) as pool:
            list(pool.map(_scan, pieces))
        del buf
        v7._shm_mmap.close()

        # stitch the pieces in order: their own gaps, plus the gap from the previous
        # prime (earlier piece or earlier run) to each piece's first prime
        rows = []
        n_run_listed = 0
        for b0, b1, ps, ph, pr, pg in pieces:
            if ps.n_listed > OUT_CAP:
                sys.exit(f"error: more than {OUT_CAP} gaps >= {args.min_gap} in one scan piece; "
                         f"raise --min-gap (the checkpoint stays at the previous run)")
            if ps.first_rel < 0:
                continue
            if st.prev_rel >= 0:
                g = ps.first_rel - st.prev_rel
                st.gaps += 1
                if g < HIST_LEN:
                    hist[g] += 1
                else:
                    st.overflow += 1
                if g > st.max_gap:
                    st.max_gap, st.max_gap_rel = g, st.prev_rel
                m = g / (ln_origin + st.prev_rel * inv_origin)
                if m > st.best_merit:
                    st.best_merit, st.best_gap, st.best_rel = m, g, st.prev_rel
                if g >= args.min_gap:
                    rows.append((st.prev_rel, g))
            hist += ph
            st.primes += ps.primes
            st.gaps += ps.gaps
            st.overflow += ps.overflow
            if ps.max_gap > st.max_gap:
                st.max_gap, st.max_gap_rel = ps.max_gap, ps.max_gap_rel
            if ps.best_merit > st.best_merit:
                st.best_merit, st.best_gap, st.best_rel = ps.best_merit, ps.best_gap, ps.best_rel
            rows.extend(zip(pr[:ps.n_listed].tolist(), pg[:ps.n_listed].tolist()))
            st.prev_rel = ps.prev_rel
        with open(gaps_path, "a") as f:
            for rel, g in rows:
                p1 = start + int(rel)
                if g >= HIST_LEN:
                    overflow_gaps[g] = overflow_gaps.get(g, 0) + 1
                f.write(f"{g},{p1},{g / math.log(p1):.6f}\n")
            f.flush()
            os.fsync(f.fileno())
            gaps_bytes = f.tell()
        st.n_listed = len(rows)
        listed += st.n_listed
        t_scan = time.perf_counter() - t1

        t_sieve_total += t_sieve
        t_scan_total += t_scan
        next_run = r + 1
        nz = np.flatnonzero(hist)
        write_json_atomic(ck_path, {
            "version": VERSION, "params": params, "next_run": next_run, "listed": listed,
            "gaps_bytes": gaps_bytes, "sieve_seconds": t_sieve_total,
            "scan_seconds": t_scan_total,
            "state": {k: getattr(st, k) for k in STATE_FIELDS},
            "hist": {str(int(g)): int(hist[g]) for g in nz},
            "overflow_gaps": {str(k): v for k, v in overflow_gaps.items()}})
        print(f"[+] run {r + 1}/{n_runs} done: sieve {t_sieve:.1f} s "
              f"({size / t_sieve / 1e9:.2f} G/s), gap scan {t_scan:.2f} s; primes so far "
              f"{st.primes:,}, gaps >= {args.min_gap}: {listed}", flush=True)

    if st.overflow and st.overflow != sum(overflow_gaps.values()):
        print(f"[!] {st.overflow} gaps >= {HIST_LEN} were not listed (min gap above them)")

    with open(os.path.join(args.out, "arcgap_hist.csv"), "w") as f:
        f.write("gap,count\n")
        for g in np.flatnonzero(hist).tolist():
            f.write(f"{g},{int(hist[g])}\n")
        for g in sorted(overflow_gaps):
            f.write(f"{g},{overflow_gaps[g]}\n")

    max_p1 = start + st.max_gap_rel if st.max_gap_rel >= 0 else None
    best_p1 = start + st.best_rel if st.best_rel >= 0 else None
    best_exact = st.best_gap / math.log(best_p1) if best_p1 else 0.0
    total = t_sieve_total + t_scan_total
    lines = [
        VERSION,
        f"range               [{start}, {end})",
        f"numbers             {length}",
        f"primes              {st.primes}",
        f"gaps                {st.gaps}",
        f"gaps >= {args.min_gap:<11} {listed}",
        f"largest gap         {st.max_gap} after {max_p1}",
        f"best merit          {best_exact:.6f} (gap {st.best_gap} after {best_p1})",
        f"sieve time          {t_sieve_total:.1f} s "
        f"({length / max(t_sieve_total, 1e-9) / 1e9:.2f} G numbers/s)",
        f"gap scan time       {t_scan_total:.1f} s",
        f"total               {total:.1f} s ({length / max(total, 1e-9) / 1e9:.2f} G numbers/s)",
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "arcgap_summary.txt"), "w") as f:
        f.write(text)
    print("\n" + text, end="")
    os.remove(ck_path)


if __name__ == "__main__":
    main()
