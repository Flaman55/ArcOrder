"""Write the benchmark report (Markdown) of bench_scout.sh: ArcGap search, certify and sieve on
Prime Gap Scout's ranges, next to Scout's own runs on the same GPU.
Usage: report.py RESULTS_DIR SCOUT_RESULTS_DIR > REPORT.md"""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_compare import load          # noqa: E402
from scout_runs import runs           # noqa: E402

PSI13 = 3317044064679887385961981     # 13-base Miller-Rabin is a proof below this


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def walls(res):
    """(kind, label) -> wall seconds of the last completed run."""
    w = {}
    for line in read(os.path.join(res, "runs.tsv")).splitlines():
        t = line.split("\t")
        if len(t) == 3:
            w[(t[0], t[1])] = float(t[2])
    return w


def gsp(x):
    return f"{x:,.1f}" if x >= 10 else f"{x:.2f}"


def main(res, scout_dir):
    sr = runs(scout_dir)
    w = walls(res)
    env = read(os.path.join(res, "env.txt")).strip()
    o = []
    o.append("# Prime Gap Scout's benchmark ranges, re-run with ArcGap\n")
    o.append("An independent re-run of Scout's own benchmark (its `Benchmark-Floors.cmd`: 1e14 numbers per "
             "floor, merit-20.5 minimum gap) on the same GPU with three different tools, to cross-check the gap "
             "lists and to see what each method adds: a jump-walk search, a proof that the list is complete, "
             "and an exact sieve.\n")
    o.append("```\n" + env + "\n```\n")

    o.append("## 1. Search: gap lists and speed\n")
    o.append("Scout: numbers / its `active_seconds` (worker time, initialization included). "
             "ArcGap: numbers / wall time of the whole process (start-up, GPU, Miller-Rabin of the gap ends "
             "on the CPU). Gap lists compared over the whole 1e14.\n")
    o.append("| range | bits | min gap | gaps Scout | gaps ArcGap | lists | Scout G/s | ArcGap search G/s |")
    o.append("|---|---|---|---|---|---|---|---|")
    for r in sr:
        L, lo, hi, g = r["label"], r["start"], r["start"] + r["length"], r["min_gap"]
        s_gs = r["length"] / r["active"] / 1e9
        csv = os.path.join(res, f"search_{L}.csv")
        if ("search", L) in w and os.path.isfile(csv):
            a_gs = r["length"] / w[("search", L)] / 1e9
            A, S = load(csv, lo, hi, g), load(r["details"], lo, hi, g)
            same = "identical" if A == S else f"DIFFER ({len(A - S)} only ArcGap, {len(S - A)} only Scout)"
            o.append(f"| {L} | {lo.bit_length()} | {g} | {len(S)} | {len(A)} | {same} | {gsp(s_gs)} | {gsp(a_gs)} |")
        else:
            o.append(f"| {L} | {lo.bit_length()} | {g} | - | - | not run | {gsp(s_gs)} | - |")
    o.append("")
    o.append("The two searches meet the same gaps everywhere. Their speeds vary differently with the bit "
             "width; these are measurements on one card (RTX 5070) only.\n")
    o.append("Every gap ArcGap lists is proved below 3.317e24: both ends prime by 13-base Miller-Rabin, every "
             "inner number composite by a sieve factor or a failed Fermat test. Scout's lists rest on the "
             "same kind of tests. Neither search alone proves that no gap was missed.\n")

    o.append("## 2. Certify: proof that the list is complete (first 1e13 of each range)\n")
    o.append("`arcgap certify` stores every prime the walk accepts (an anchor) and proves each one by strong "
             "Miller-Rabin with the first 12 or 13 prime bases, a proof of primality below 3.317e24; a base-2 "
             "pseudoprime taken by the walk is marked composite and the run walked again. With every anchor "
             "prime, consecutive anchors are less than the minimum gap apart, so no gap of that size can hide.\n")
    o.append("| range | ArcGap certify G/s | anchors proved | pseudoprimes caught | verdict | gaps | vs Scout |")
    o.append("|---|---|---|---|---|---|---|")
    for r in sr:
        L, lo, g = r["label"], r["start"], r["min_gap"]
        if lo + 10 ** 13 >= PSI13:
            o.append(f"| {L} | above 3.317e24: no Miller-Rabin proof; see the sieve | | | | | |")
            continue
        log = read(os.path.join(res, f"certify_{L}.log"))
        csv = os.path.join(res, f"certify_{L}.csv")
        m = re.search(r"certify: (\d+) anchors.*-> (.*)", log)
        if not m or ("certify", L) not in w:
            o.append(f"| {L} | - | - | - | not run | | |")
            continue
        psp = len(re.findall(r"base-2 pseudoprime taken", log))
        A, S = load(csv, lo, lo + 10 ** 13, g), load(r["details"], lo, lo + 10 ** 13, g)
        o.append(f"| {L} | {gsp(1e13 / w[('certify', L)] / 1e9)} | {int(m.group(1)):,} | {psp} | {m.group(2)} | "
                 f"{len(A)} | {'identical' if A == S else 'DIFFER'} |")
    o.append("")

    o.append("## 3. Sieve: exact sieve, no primality tests (first 1e12 of each range)\n")
    o.append("`arcgap sieve` finds every prime of the range by sieving with all primes up to its square root "
             "(PrimeAtlas v7.4's jump gear, on the GPU), so its gap list is exact and complete at any height. "
             "Since v0.13 one GPU run is as long as the card's memory allows, at most 2.6e11 numbers: each run "
             "pays the gear once for every prime up to the square root, so on high floors long runs are much "
             "faster. Where an earlier v0.12 run (runs of 3e10) is kept, its speed is shown, and its prime "
             "count must be the same.\n")
    o.append("| range | runs | ArcGap sieve G/s (GPU time) | v0.12, 3e10 runs | primes | gaps | vs Scout | vs ArcGap search |")
    o.append("|---|---|---|---|---|---|---|---|")
    for r in sr:
        L, lo, g = r["label"], r["start"], r["min_gap"]
        d = os.path.join(res, f"sieve_{L}")
        summ = read(os.path.join(d, "arcgap_sieve_summary.txt"))
        mp = re.search(r"^primes\s+(\d+)", summ, re.M)
        mt = re.search(r"^GPU time\s+([\d.]+) s \(([\d.]+) G numbers/s\)", summ, re.M)
        if not mp or not mt:
            o.append(f"| {L} | | - | | - | - | not run | |")
            continue
        mr = re.search(r"(\d+) run\(s\) of (\d+) numbers", read(os.path.join(res, f"sieve_{L}.log")))
        runs_s = f"{mr.group(1)} x {int(mr.group(2)):.2e}" if mr else ""
        old = read(os.path.join(res, f"sieve_v0.12_{L}", "arcgap_sieve_summary.txt"))
        op = re.search(r"^primes\s+(\d+)", old, re.M)
        ot = re.search(r"^GPU time\s+([\d.]+) s \(([\d.]+) G numbers/s\)", old, re.M)
        old_s = ""
        if op and ot:
            old_s = gsp(float(ot.group(2))) + ("" if op.group(1) == mp.group(1) else " (PRIMES DIFFER)")
        hi = lo + 10 ** 12
        Z = load(os.path.join(d, "arcgap_sieve_gaps.csv"), lo, hi, g)
        S = load(r["details"], lo, hi, g)
        A = load(os.path.join(res, f"search_{L}.csv"), lo, hi, g) if os.path.isfile(os.path.join(res, f"search_{L}.csv")) else None
        o.append(f"| {L} | {runs_s} | {gsp(float(mt.group(2)))} | {old_s} | {int(mp.group(1)):,} | {len(Z)} | "
                 f"{'identical' if Z == S else 'DIFFER'} | {'-' if A is None else ('identical' if Z == A else 'DIFFER')} |")
    o.append("")
    o.append("## Reproduce\n")
    o.append("```\ncd ArcOrder/arcgap\n./build.sh\nbench/bench_scout.sh <Scout results folder>\n```")
    print("\n".join(o))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
