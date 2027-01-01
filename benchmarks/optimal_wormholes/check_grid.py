"""Different implementation. Enumerate every small body, never use the envelope formula."""
import csv
import itertools
import sys
from collections import Counter


def enumerate_plans(data, e, regime):
    # If an observed target never exceeds two and the anchor is nonnegative,
    # clipping a component at two cannot increase any absolute error or cost.
    budget = 23 if regime == 0 else 32
    rent = 12 if regime == 2 else 0
    for k in (0, 1):
        for mask in range(8):
            chosen = [r for i, r in enumerate(data) if mask & (4 >> i)]
            m = len(chosen)
            if not m and k:
                continue
            for a, b in itertools.product(range(3), repeat=2):
                if any(abs(x-(x+a)) > e or abs(y-(x+b)) > e for x, y in chosen):
                    continue
                body = 2 + a + b
                duration = 16 + 3 + (1+body+2*k if m else 0)
                size = 4 + 16*(3-m) + 8*m
                size += (rent+body+m) if k else m*body
                if duration <= budget:
                    yield size, k, mask, a, b, duration


def main(path):
    counts = Counter()
    with open(path, newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == "matrix,e,regime,mask,retain,f0,f1,bits,work".split(",")
        for ident, e, mode in itertools.product(range(729), range(2), range(3)):
            idx, tol, regime, mask, keep, f0, f1, bits, work = map(int, next(reader))
            assert (idx, tol, regime) == (ident, e, mode)
            digits = [(idx // (3**j)) % 3 for j in range(6)]
            data = list(zip(digits[::2], digits[1::2]))
            expect = min(enumerate_plans(data, e, mode))
            got = bits, keep, mask, f0, f1, work
            assert got == expect, (ident, e, mode, expect, got)
            outcome = "literal" if not mask else "retained" if keep else "temporary"
            counts[outcome] += 1
        assert next(reader, None) is None
    print("Exhaustive agreement", sum(counts.values()), dict(sorted(counts.items())))


if __name__=="__main__":
    main(sys.argv[1])
