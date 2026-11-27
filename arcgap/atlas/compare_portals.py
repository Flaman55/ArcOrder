"""compare_portals.py A B FLOOR -- the PGS2 windows of floor FLOOR in two portals must be the same
bytes, except the 4-byte generation time of the header. Prints counts and the first differences."""
import os
import sys


def files(portal, floor):
    root = os.path.join(portal, f"10p{floor}", "source_primes")
    out = {}
    for d, _, names in os.walk(root):
        for n in names:
            if n.endswith(".bin"):
                out[os.path.relpath(os.path.join(d, n), root)] = os.path.join(d, n)
    return out


def masked(path):
    b = bytearray(open(path, "rb").read())
    assert b[:4] == b"PGS2", path
    at = 5 + b[4] + 4                     # magic, base length, base prime, count -> time
    b[at:at + 4] = b"\0\0\0\0"
    return bytes(b)


def main(a, b, floor):
    fa, fb = files(a, int(floor)), files(b, int(floor))
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    common = sorted(set(fa) & set(fb))
    diff = [n for n in common if masked(fa[n]) != masked(fb[n])]
    print(f"floor {floor}: {len(fa)} windows in A, {len(fb)} in B, {len(common)} in both, "
          f"{len(common) - len(diff)} identical, {len(diff)} differ, {len(only_a)} only in A, {len(only_b)} only in B")
    for n in (diff + only_a + only_b)[:5]:
        print("   ", n)
    return 0 if not diff and not only_a and not only_b and common else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
