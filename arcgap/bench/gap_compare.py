"""Compare gap lists: arcgap_search CSV (gap,p1), arcgap_sieve CSV (gap,p1,merit) and Prime Gap
Scout's GapReport_details_ge*.txt (lines 'gap merit lower_prime'). Usage:
  gap_compare.py LO HI MIN_GAP NAME=FILE [NAME=FILE ...]
Only gaps with LO <= p1 < HI and gap >= MIN_GAP are compared (LO, HI as integers or like 1e22)."""
import sys


def num(s):
    s = str(s)
    if "e" in s:
        m, e = s.split("e")
        return int(m) * 10 ** int(e)
    return int(s)


def load(path, lo, hi, g):
    """Set of (gap, p1) with lo <= p1 < hi and gap >= g."""
    out = set()
    csv = path.endswith(".csv")
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.replace(",", " ").split()
        if len(t) < 2 or not t[0].isdigit():
            continue
        p = t[1] if csv else (t[2] if len(t) >= 3 else "")
        if not p.isdigit():
            continue
        gap, p = int(t[0]), int(p)
        if lo <= p < hi and gap >= g:
            out.add((gap, p))
    return out


def main(argv):
    lo, hi, g = num(argv[1]), num(argv[2]), int(argv[3])
    sets = {}
    for a in argv[4:]:
        name, path = a.split("=", 1)
        sets[name] = load(path, lo, hi, g)
    names = list(sets)
    print(f"range [{argv[1]}, {argv[2]}), gaps >= {g}: " + ", ".join(f"{n} {len(sets[n])}" for n in names))
    ref, ok = sets[names[0]], True
    for n in names[1:]:
        a, b = sorted(ref - sets[n]), sorted(sets[n] - ref)
        same = not a and not b
        ok &= same
        print(f"  {names[0]} vs {n}: {'identical' if same else 'DIFFER'}"
              + ("" if same else f"; only {names[0]}: {a[:5]}; only {n}: {b[:5]}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
