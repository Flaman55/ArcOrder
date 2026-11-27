"""List Prime Gap Scout's completed runs of a results folder (one session folder per run, each
with run.json and GapReport_details_ge<G>.txt). Prints one line per run of exactly --positions
numbers, sorted by start: label start length min_gap active_seconds tests folder
Usage: scout_runs.py SCOUT_RESULTS_DIR [--positions 100000000000000]"""
import json, os, sys


def label(n):
    """10^22 -> 1e22, 3*10^22 -> 3e22; other numbers as they are."""
    e = len(str(n)) - 1
    m, r = divmod(n, 10 ** e)
    return f"{m}e{e}" if r == 0 else str(n)


def runs(root, positions=10 ** 14):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "run.json")
        if not os.path.isfile(p):
            continue
        try:
            j = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tp = j.get("threshold_policy") or {}
        if j.get("status") != "COMPLETE" or int(j.get("positions") or 0) != positions:
            continue
        start, end = int(tp["start"]), int(tp["end"])
        g = int(j["count_gap"])
        det = os.path.join(root, d, f"GapReport_details_ge{g}.txt")
        if not os.path.isfile(det):
            continue
        out.append(dict(label=label(start), start=start, length=end - start, min_gap=g,
                        active=float(j["active_seconds"]), tests=int(j.get("tests") or 0),
                        folder=os.path.join(root, d), details=det,
                        gpu=(j.get("selected_gpu") or {}).get("model", "")))
    return sorted(out, key=lambda r: r["start"])


if __name__ == "__main__":
    pos = int(sys.argv[sys.argv.index("--positions") + 1]) if "--positions" in sys.argv else 10 ** 14
    for r in runs(sys.argv[1], pos):
        print(r["label"], r["start"], r["length"], r["min_gap"], f'{r["active"]:.3f}', r["tests"], r["folder"])
