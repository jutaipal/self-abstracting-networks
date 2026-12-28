"""Independent checks using bit counts, a closed-form optimum and state enumeration."""
import csv
from itertools import product
from statistics import mean
import sys

if not __debug__:
    raise RuntimeError("Run without Python optimization so all checks execute.")

MASKS = range(64)


def enabled(a):
    return a if (a & 3) == 3 else a & ~3


def score(w, a):
    mask = enabled(a)
    return 54 + 4 * a.bit_count() + mask.bit_count() - 8 * (mask & w).bit_count()


def lower_score(x, seen):
    dst = enabled(x)
    lower = 0
    for src, residual in seen:
        cap = 7 * (dst & ~src).bit_count() + (src & ~dst).bit_count()
        lower = max(lower, residual - cap)
    return 6 + 4 * x.bit_count() + lower


def audit_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    grid = list(product(MASKS, (0, 3), ("false", "true")))
    assert len(rows) == len(grid)
    for row, (w, tol, rev) in zip(rows, grid):
        assert row["reverse"] == rev
        row.pop("reverse")
        data = {key: int(val) for key, val in row.items()}
        assert (data["world"], data["tol"]) == (w, tol)
        optimum = 54 - 3 * enabled(w).bit_count()
        assert min(score(w, a) for a in MASKS) == optimum == data["brute_bits"]
        greedy = w & ~3
        assert (greedy, score(w, greedy)) == (data["greedy_mask"], data["greedy_bits"])
        best = 0
        seen = [(0, 48)]
        for a in reversed(MASKS) if rev == "true" else MASKS:
            if lower_score(a, seen) + tol < score(w, best):
                seen.append((enabled(a), score(w, a) - 6 - 4 * a.bit_count()))
                if score(w, a) < score(w, best):
                    best = a
        bits = score(w, best)
        assert (best, bits, len(seen)) == (data["selected_mask"], data["selected_bits"], data["scored"])
        gap = max(0, bits - min(lower_score(a, seen) for a in MASKS))
        assert bits - optimum <= gap == data["possible_gain"] <= tol
        row.update(data, reverse=rev, loss=bits - optimum)
    greedy_losses = [r["greedy_bits"] - r["brute_bits"] for r in rows[::4]]
    print(f"Greedy misses in {sum(x > 0 for x in greedy_losses)}/64 worlds. Worst loss {max(greedy_losses)} bits.")
    for tol, rev in product((0, 3), ("false", "true")):
        subset = [r for r in rows if r["tol"] == tol and r["reverse"] == rev]
        count = [r["scored"] for r in subset]
        exact = sum(r["loss"] == 0 for r in subset)
        worst = max(r["loss"] for r in subset)
        print(f"tol={tol} reverse={rev} exact={exact}/64 worst_loss={worst} "
              f"scored_mean={mean(count):.6f} scored_range={min(count)}..{max(count)}")
    print(f"Checked {len(rows)} Lean rows including the witness, trace length and gap.")
    # Each of the five disjoint groups contributes additively. A singleton
    # inside the jointly enabled pair can only waste bits. Six calls suffice.
    win = tie = lose = 0
    for w in MASKS:
        base = score(w, 0)
        chosen = sum(a for a in (3, 4, 8, 16, 32) if score(w, a) < base)
        best = rows[4*w]["brute_bits"]
        assert score(w, chosen) == best
        # One common switch bit for both literal and mask alternatives cancels.
        win += int(best < 48)
        tie += int(best == 48)
        lose += int(best > 48)
    print("Additive control with known groups matches 64/64 optima in six scores each.")
    print(f"Best mask vs 48 raw bits before the common switch bit: {win} wins, {tie} ties, {lose} losses.")


def audit_barriers():
    cases = 0
    for d, g, j, h in product(range(1, 13), (1, 1000), range(6), range(13)):
        def cost(i):
            return i + 1 + (d + g if i < d else 0)
        states = {0}
        for t in range(14):
            improved = any(cost(i) < cost(0) for i in states)
            assert improved == (d <= t * j and d <= h + j), (d, g, j, h, t)
            cases += 1
            states = {k for i in states for k in range(max(0, i - j), i + j + 1)
                      if cost(k) <= cost(0) + h}
    print(f"Checked {cases} reachability cases by exhaustive expansion.")


if __name__ == "__main__":
    audit_rows(sys.argv[1])
    audit_barriers()
