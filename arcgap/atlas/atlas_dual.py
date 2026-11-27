"""atlas_dual.py -- PrimeAtlas window generation on the GPU and the CPU at once (prototype).

The same job as prime_sieve_v7_4.py -- PGS2 windows of a floor, window indices FIRST..LAST --
split between two workers that take chunks of windows from the two ends of the range:
  - GPU worker: arcgap_sieve sieves the chunk into a wheel-30 bitmap file (--bitmap-out, the
    layout of PrimeAtlas's wheel30_layout.py); PrimeAtlas's own wheel30_writer turns it into
    PGS2 windows, on a writer thread, while the GPU already sieves the next chunk;
  - CPU worker: PrimeAtlas's prime_sieve_v7_4.py on the chunk, as it runs today.
The GPU's host thread and the writer threads get one whole physical core (both SMT threads),
the CPU engine the rest, so they do not share a core's caches. Two schedules:
  - queue (default): the range is cut into pieces of --piece windows (1e11 numbers, the
    window width v7.4 is built for); a worker that is done takes the next piece;
  - split: the GPU takes short chunks from the front (--gpu-chunk); the CPU engine takes long
    ones from the back (--cpu-chunk), but no more than its share of what is left, by the
    measured (or prior) speeds, so both finish at about the same time.

Windows go to --portal (CONSTELLATION_PORTAL layout: 10p{F}/source_primes/shard_NNNNN/). The
script never writes to PrimeAtlas's own portal unless that folder is given explicitly.

  python3 atlas_dual.py --atlas PRIMEATLAS_DIR --portal OUT_DIR --floor F --first I --last J
                        [--mode dual|gpu|cpu] [--sched queue|split] [--piece W] [--write 0|1]
                        [--gpu-chunk W] [--cpu-chunk W]
                        [--gpu-cpus LIST] [--cpu-threads N] [--write-threads N]
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIEVE = os.path.join(HERE, "..", "bin", "arcgap_sieve")
WINDOW_M = 10 ** 7
SPAN_UNIT = 30 * 32768           # arcgap_sieve rounds --span down to a multiple of 30 * SEG_BYTES


def siblings(cpu):
    """The logical CPUs sharing a physical core with `cpu` (Linux topology)."""
    p = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        out = []
        for part in open(p).read().strip().split(","):
            a, _, b = part.partition("-")
            out += range(int(a), int(b or a) + 1)
        return sorted(out)
    except OSError:
        return [cpu]


def cpu_sets(gpu_arg):
    """(cpus for the GPU side, cpus for the CPU engine): by default the last physical core
    for the GPU side, everything else for the CPU engine."""
    allc = sorted(os.sched_getaffinity(0))
    gpu = [int(c) for c in gpu_arg.split(",")] if gpu_arg else siblings(allc[-1])
    cpu = [c for c in allc if c not in gpu]
    return gpu, cpu


def window_jobs(floor_dir, floor, i0, i1):
    """(path, lo, hi) of windows i0..i1, the paths prime_sieve_v7_4.py writes."""
    import window_sharding
    from prime_sieve_v1 import format_offset
    base = 10 ** floor
    jobs = []
    for i in range(i0, i1 + 1):
        off = i * WINDOW_M
        d = window_sharding.shard_dir(floor_dir, window_sharding.shard_index_for_offset(off, WINDOW_M))
        jobs.append((os.path.join(d, f"PRIME_WINDOW_10p{floor}_off_{format_offset(off)}.bin"),
                     base + off, base + off + WINDOW_M))
    return jobs


# Prior speeds (G numbers/s) for floors without a cost model below: PrimeAtlas v7.4 on a
# 24-thread Ryzen 9 5900X (benchmarks/2026-11-16_engines, 1e11 windows) and arcgap_sieve on an
# RTX 5070 from 3e10 runs (ArcOrder/arcgap/bench).
PRIOR_CPU = {18: 7.92, 20: 7.84, 21: 6.83, 22: 5.04, 23: 3.74, 24: 2.38, 25: 1.59, 26: 1.12, 27: 0.75, 28: 0.46}
PRIOR_GPU = {20: 33.7, 21: 26.3, 22: 16.4, 23: 10.2, 24: 7.22, 25: 5.32, 26: 2.84, 27: 1.26, 28: 0.45}
# Cost of one call, seconds = c0 + n * s for n numbers, whole call included (bench/results/
# dual.log, 2026-11-27): GPU from one run of 3e10, 1e11 and 2e11 (count only; writing adds
# about 5.5e-11 s per number for the bitmap copy); CPU from v7.4 calls of two lengths on 22
# threads. Both engines pay a large c0 on high floors: the GPU's gear and v7.4's base primes
# go over all primes up to sqrt(N) once per call, whatever its length.
COST_GPU = {22: (1.0, 3.98e-11), 25: (2.5, 1.17e-10), 28: (65.2, 3.54e-11)}
COST_CPU = {22: (2.0, 1.75e-10), 25: (22.8, 4.13e-10), 28: (132.8, 9.42e-10)}
GPU_WRITE_S = 5.5e-11


def cost_prior(cost, speed, ref_n, floor):
    """(c0, s) for a floor: measured, or c0 interpolated in log over the measured floors and s
    from the prior speed at ref_n numbers per call."""
    if floor in cost:
        return cost[floor]
    ks = sorted(cost)
    lo = max([k for k in ks if k < floor], default=ks[0])
    hi = min([k for k in ks if k > floor], default=ks[-1])
    if lo == hi:
        lo, hi = (ks[0], ks[1]) if floor < ks[0] else (ks[-2], ks[-1])
    c_lo, c_hi = math.log(cost[lo][0]), math.log(cost[hi][0])
    c0 = math.exp(c_lo + (c_hi - c_lo) * (floor - lo) / (hi - lo))
    t = ref_n / (prior(speed, floor) * 1e9)
    return c0, max(t - c0, 0.2 * t) / ref_n


# Longest GPU piece used by default, even where more fits: on floor 28 (RTX 5070, 2026-11-27)
# the gear tier took 45 s for one run of 2.0 .. 2.6e11 and 90 s for 2.8e11 with the same work
# (blocks, candidates), so past about 8.7 GB of bitmap its scattered writes cost twice as much.
GPU_PIECE_MAX = 26 * 10 ** 10


def prior(table, floor):
    keys = sorted(table)
    return table[min(keys, key=lambda k: abs(k - floor))]


class Model:
    """Seconds for one call of n windows: c0 + n * s. Starts from a prior; refitted on the
    calls seen (least squares once two lengths differ by 20%, else both terms scaled)."""

    def __init__(self, c0, s):
        self.c0, self.s, self.seen = c0, s, []

    def t(self, n):
        return self.c0 + n * self.s

    def add(self, n, t):
        self.seen.append((n, t))
        ns = [x for x, _ in self.seen]
        if max(ns) > 1.2 * min(ns):
            k = len(self.seen)
            mx = sum(ns) / k
            my = sum(y for _, y in self.seen) / k
            vx = sum((x - mx) ** 2 for x in ns)
            sl = sum((x - mx) * (y - my) for x, y in self.seen) / vx
            if sl > 0 and my - sl * mx >= 0:
                self.c0, self.s = my - sl * mx, sl
                return
        f = sum(y for _, y in self.seen) / sum(self.t(x) for x in ns)
        self.c0, self.s = self.c0 * f, self.s * f


class Work:
    """The windows still to do, [lo, hi].

    queue (default): an idle worker plans the rest: it splits what is left between itself and
    the other worker so that both end as early as possible, with each call costing c0 + n s
    (pieces of at most --gpu-piece / --piece windows, the other's piece in hand included), and
    takes its first piece of that plan. A worker whose best share is nothing stops. So no short
    tail piece is cut where its c0 would cost more than it saves.
    split: GPU short chunks from the front, CPU long chunks from the back (the first prototype).
    """

    def __init__(self, lo, hi, gpu_chunk, cpu_chunk, cpu_min, prior_share=0.5, sched="queue",
                 pieces=None, models=None, workers=("gpu", "cpu")):
        self.lo, self.hi = lo, hi
        self.gpu_chunk, self.cpu_chunk, self.cpu_min = gpu_chunk, cpu_chunk, cpu_min
        self.prior_share = prior_share
        self.sched = sched
        self.pieces = pieces or {}          # windows per piece, per worker
        self.models = models or {}          # Model per worker
        self.active = set(workers)
        self.busy_until = {}                # worker -> expected end of the piece in hand
        self.rate = {}
        self.lock = threading.Lock()

    def seq(self, w, m):
        """Seconds for worker w to do m windows in equal pieces of at most its piece size."""
        if m <= 0:
            return 0.0
        if w not in self.active:
            return math.inf
        k = -(-m // self.pieces[w])
        return k * self.models[w].c0 + m * self.models[w].s

    def take(self, who):
        with self.lock:
            left = self.hi - self.lo + 1
            if left <= 0:
                self.active.discard(who)
                return None
            if self.sched == "queue":
                now = time.time()
                others = [o for o in self.active if o != who]
                b = {o: max(now, self.busy_until.get(o, now)) for o in others}

                def end(x):   # who takes x of what is left, the other worker the rest
                    e = now + self.seq(who, x)
                    for o in others:
                        e = max(e, b[o] + self.seq(o, left - x))
                    if not others and x < left:
                        e = math.inf
                    return e
                cand = {0, left} | {left * i // 400 for i in range(401)}
                for w, sign in ((who, 1), *((o, -1) for o in others)):
                    for k in range(1, left // self.pieces[w] + 2):
                        x = k * self.pieces[w] if sign > 0 else left - k * self.pieces[w]
                        if 0 <= x <= left:
                            cand |= {x, min(left, x + 1), max(0, x - 1)}
                x = min(sorted(cand), key=lambda v: (end(v), -v))
                if x < max(1, min(self.cpu_min if who == "cpu" else 1, left)):
                    self.active.discard(who)
                    return None
                k = -(-x // self.pieces[who])
                n = -(-x // k)                # equal pieces: no short remainder
                i0, self.lo = self.lo, self.lo + n
                self.busy_until[who] = now + self.models[who].t(n)
                return i0, i0 + n - 1
            if who == "gpu":
                n = min(self.gpu_chunk, left)
                i0, self.lo = self.lo, self.lo + n
                return i0, i0 + n - 1
            n = min(self.cpu_chunk, left)
            if "gpu" in self.rate and "cpu" in self.rate:
                share = self.rate["cpu"] / (self.rate["cpu"] + self.rate["gpu"])
                n = min(n, int(left * share))
            elif "gpu_active" in self.rate:
                n = min(n, int(left * self.prior_share))
            if n < min(self.cpu_min, left):
                return None               # too short for the CPU engine: the GPU finishes it
            i1, self.hi = self.hi, self.hi - n
            return i1 - n + 1, i1

    def done(self, who, windows, seconds):
        with self.lock:
            r = windows / max(seconds, 1e-9)
            self.rate[who] = r if who not in self.rate else 0.5 * (self.rate[who] + r)
            if who in self.models:
                self.models[who].add(windows, seconds)


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []          # (worker, i0, i1, sieve seconds, primes, wall seconds)

    def add(self, *row):
        with self.lock:
            self.rows.append(row)
            w, i0, i1, ts, pr, tw = row
            n = (i1 - i0 + 1) * WINDOW_M
            print(f"[{w}] windows {i0}..{i1}: sieve {ts:.2f} s ({n / max(ts, 1e-9) / 1e9:.3f} G/s), "
                  f"{pr:,} primes, {tw:.2f} s in all", flush=True)


def gpu_worker(a, work, stats, gpu_cpus):
    """Sieves chunks on the GPU; a writer thread writes the previous chunk's windows."""
    import numpy as np
    import wheel30_writer
    floor_dir = os.path.join(a.portal, f"10p{a.floor}", "source_primes")
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else a.tmp
    pending = []        # (bitmap path, i0, i1, base) waiting for the writer
    cv = threading.Condition()
    done = [False]

    def writer():
        while True:
            with cv:
                while not pending and not done[0]:
                    cv.wait()
                if not pending:
                    return
                path, i0, i1, base = pending.pop(0)
            if a.write:
                buf = np.memmap(path, dtype=np.uint8, mode="r")
                wheel30_writer.write_windows(buf, base, window_jobs(floor_dir, a.floor, i0, i1),
                                             int(time.time()), a.write_threads, progress=lambda line: None)
                del buf
            os.remove(path)
            with cv:
                cv.notify_all()

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    k = 0
    while True:
        got = work.take("gpu")
        if got is None:
            break
        i0, i1 = got
        with cv:                      # at most two bitmaps on disk: one written, one sieved
            while len(pending) >= 1:
                cv.wait()
        lo = 10 ** a.floor + i0 * WINDOW_M
        n = (i1 - i0 + 1) * WINDOW_M
        bm = os.path.join(shm, f"atlas_dual_{os.getpid()}_{k % 2}.bin")
        out = os.path.join(a.tmp, "gpu_run")
        os.makedirs(out, exist_ok=True)
        span = -(-n // SPAN_UNIT) * SPAN_UNIT   # the whole piece in one GPU run
        cmd = ["taskset", "-c", ",".join(map(str, gpu_cpus)), SIEVE, "--start", str(lo), "--length", str(n),
               "--span", str(span), "--min-gap", "1000000000", "--restart", "--out", out]
        if a.write:                   # count only: no bitmap to copy off the card
            cmd += ["--bitmap-out", bm]
        t0 = time.time()
        for attempt in range(5):     # WSL can refuse a new CUDA context right after another process
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 or "busy or unavailable" not in r.stdout + r.stderr:
                break
            time.sleep(5)
        if r.returncode != 0:
            sys.exit(f"[gpu] arcgap_sieve failed on windows {i0}..{i1}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        summ = open(os.path.join(out, "arcgap_sieve_summary.txt")).read()
        ts = float(re.search(r"^GPU time\s+([\d.]+)", summ, re.M).group(1))
        pr = int(re.search(r"^primes\s+(\d+)", summ, re.M).group(1))
        if a.write:
            with cv:
                pending.append((bm, i0, i1, lo - lo % 30))
                cv.notify_all()
        stats.add("gpu", i0, i1, ts, pr, time.time() - t0)
        work.done("gpu", i1 - i0 + 1, time.time() - t0)
        k += 1
    with cv:
        done[0] = True
        cv.notify_all()
    wt.join()


def gpu_piece_auto(a, gpu_cpus):
    """Windows per GPU piece: the longest run the card's free memory holds (arcgap_sieve --plan),
    and when writing, no more than two bitmaps (one written, one sieved) fit in /dev/shm."""
    r = subprocess.run(["taskset", "-c", ",".join(map(str, gpu_cpus)), SIEVE, "--start", str(10 ** a.floor),
                        "--length", str(10 ** 12), "--span", "max", "--plan"], capture_output=True, text=True)
    m = re.search(r"^span_fit (\d+)", r.stdout, re.M)
    if not m:
        sys.exit(f"[gpu] arcgap_sieve --plan failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    fit = int(m.group(1)) - SPAN_UNIT
    if a.write:
        st = os.statvfs("/dev/shm" if os.path.isdir("/dev/shm") else a.tmp)
        fit = min(fit, int(st.f_bavail * st.f_frsize * 0.9 / 2) * 30)
    return max(1, min(fit, GPU_PIECE_MAX) // WINDOW_M)


def cpu_worker(a, work, stats, cpu_cpus):
    """PrimeAtlas's prime_sieve_v7_4.py on chunks, as it runs today, on the CPU engine's cores."""
    env = dict(os.environ, CONSTELLATION_PORTAL_DIR=a.portal)
    script = os.path.join(a.atlas, "prime_sieve", "prime_sieve_v7_4.py")
    threads = a.cpu_threads or len(cpu_cpus)
    while True:
        got = work.take("cpu")        # from the far end: the GPU and the CPU meet in the middle
        if got is None:
            break
        i0, i1 = got
        cmd = ["taskset", "-c", ",".join(map(str, cpu_cpus)), sys.executable, script, str(a.floor),
               str(i0), str(i1), str(threads), "1", str(int(a.write)), "0", str(WINDOW_M)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=os.path.dirname(script))
        if r.returncode != 0:
            sys.exit(f"[cpu] prime_sieve_v7_4.py failed on windows {i0}..{i1}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        ts = float(re.search(r"Batch sieve done in ([\d.]+)s", r.stdout).group(1))
        pr = int(re.search(r"TOTAL PRIMES FOUND this run: ([\d,]+)", r.stdout).group(1).replace(",", ""))
        stats.add("cpu", i0, i1, ts, pr, time.time() - t0)
        work.done("cpu", i1 - i0 + 1, time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--atlas", required=True, help="PrimeAtlas folder (its prime_sieve/ is used)")
    ap.add_argument("--portal", required=True, help="output storage folder (CONSTELLATION_PORTAL layout)")
    ap.add_argument("--floor", type=int, required=True)
    ap.add_argument("--first", type=int, required=True, help="first window index")
    ap.add_argument("--last", type=int, required=True, help="last window index (inclusive)")
    ap.add_argument("--mode", choices=("dual", "gpu", "cpu"), default="dual")
    ap.add_argument("--write", type=int, default=1, help="1: write PGS2 windows, 0: count only")
    ap.add_argument("--sched", choices=("queue", "split"), default="queue",
                    help="queue: pieces of --piece windows, whoever finishes takes the next; "
                         "split: GPU from the front in --gpu-chunk, CPU from the back sized by speed")
    ap.add_argument("--piece", type=int, default=10000, help="windows per CPU piece (10000 = 1e11 numbers)")
    ap.add_argument("--gpu-piece", type=int, default=0,
                    help="windows per GPU piece (default: the longest run that fits in the card's memory, "
                         "at most 2.6e11 numbers)")
    ap.add_argument("--gpu-chunk", type=int, default=3000, help="windows per GPU chunk (3000 = 3e10 numbers)")
    ap.add_argument("--cpu-chunk", type=int, default=10000, help="windows per CPU chunk (10000 = 1e11 numbers)")
    ap.add_argument("--cpu-min", type=int, default=1000,
                    help="shortest CPU piece taken (queue: the cost model decides above it)")
    ap.add_argument("--gpu-cpus", default="", help="CPUs for the GPU side (default: the last physical core)")
    ap.add_argument("--cpu-threads", type=int, default=0, help="CPU engine threads (default: its CPUs)")
    ap.add_argument("--write-threads", type=int, default=2, help="PGS2 writer threads of the GPU side")
    ap.add_argument("--tmp", default="", help="scratch folder (default: under --portal)")
    a = ap.parse_args()
    if a.floor < 12:
        sys.exit("floors below 12 are not supported here (low-floor windows: prime_sieve_v7_4.py)")
    a.tmp = a.tmp or os.path.join(a.portal, ".atlas_dual_tmp")
    os.makedirs(a.tmp, exist_ok=True)
    sys.path.insert(0, os.path.join(a.atlas, "prime_sieve"))

    gpu_cpus, cpu_cpus = cpu_sets(a.gpu_cpus)
    if a.mode == "cpu":
        cpu_cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, gpu_cpus if a.mode != "cpu" else cpu_cpus)  # writer threads stay on the GPU core
    if a.mode == "gpu":
        a.cpu_chunk = 0
    if a.mode == "cpu":
        a.gpu_chunk = a.cpu_chunk
    pc = prior(PRIOR_CPU, a.floor) * (a.cpu_threads or len(cpu_cpus)) / 24
    pg = prior(PRIOR_GPU, a.floor)
    if a.mode != "cpu" and a.sched == "queue" and not a.gpu_piece:
        a.gpu_piece = gpu_piece_auto(a, gpu_cpus)
    workers = {"dual": ("gpu", "cpu"), "gpu": ("gpu",), "cpu": ("cpu",)}[a.mode]
    gc0, gs = cost_prior(COST_GPU, PRIOR_GPU, 3e10, a.floor)
    cc0, cs = cost_prior(COST_CPU, PRIOR_CPU, 1e11, a.floor)
    cs *= 22 / (a.cpu_threads or len(cpu_cpus))
    models = {"gpu": Model(gc0, (gs + (GPU_WRITE_S if a.write else 0)) * WINDOW_M),
              "cpu": Model(cc0, cs * WINDOW_M)}
    work = Work(a.first, a.last, a.gpu_chunk, a.cpu_chunk, a.cpu_min if a.mode == "dual" else 1,
                prior_share=pc / (pc + pg), sched=a.sched,
                pieces={"gpu": a.gpu_piece, "cpu": a.piece}, workers=workers, models=models)
    print(f"[*] floor {a.floor}, windows {a.first}..{a.last} ({(a.last - a.first + 1) * WINDOW_M:.3e} numbers), "
          f"mode {a.mode} ({a.sched}" + (f", pieces GPU {a.gpu_piece}, CPU {a.piece} windows)" if a.sched == "queue" else ")") +
          f", write {a.write}; GPU side on CPUs {gpu_cpus}, CPU engine on {len(cpu_cpus)} CPUs",
          flush=True)
    if a.mode == "dual":
        work.rate["gpu_active"] = 1   # before the threads start: the CPU's first chunk is its prior share
    stats = Stats()
    t0 = time.time()
    ts = []
    if a.mode in ("dual", "gpu"):
        ts.append(threading.Thread(target=gpu_worker, args=(a, work, stats, gpu_cpus)))
    if a.mode in ("dual", "cpu"):
        ts.append(threading.Thread(target=cpu_worker, args=(a, work, stats, cpu_cpus)))
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - t0
    total = (a.last - a.first + 1) * WINDOW_M
    for w in ("gpu", "cpu"):
        rows = [r for r in stats.rows if r[0] == w]
        if rows:
            n = sum((r[2] - r[1] + 1) * WINDOW_M for r in rows)
            print(f"[=] {w}: {len(rows)} chunks, {n:.3e} numbers ({100 * n / total:.0f}%), "
                  f"{sum(r[4] for r in rows):,} primes")
    print(f"[=] {a.mode}: {total:.3e} numbers in {wall:.1f} s wall -> {total / wall / 1e9:.3f} G numbers/s, "
          f"{sum(r[4] for r in stats.rows):,} primes", flush=True)
    shutil.rmtree(a.tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
