"""Plan benchmark ladders without running or changing any training jobs."""
import argparse
import json
from math import isqrt


def make_plan(minimum, maximum, mode="data", refine=()):
    """Return integer rungs anchored at maximum, including both endpoints.

    refine contains adjacent original rung pairs to bisect in log space.
    """
    density = {"data": 2, "checkpoint": 4}
    if mode not in density:
        raise ValueError("mode must be data or checkpoint")
    if not (type(minimum) is int and type(maximum) is int and 0 < minimum <= maximum):
        raise ValueError("endpoints must be positive integers with minimum <= maximum")

    rungs = {minimum, maximum}
    step = 1
    while True:
        rung = round(maximum * 10.0 ** (-step / density[mode]))
        if rung <= minimum:
            break
        rungs.add(rung)
        step += 1

    original = sorted(rungs)
    intervals = set(zip(original, original[1:]))
    for low, high in refine:
        if (low, high) not in intervals or high - low < 2:
            raise ValueError(f"cannot refine {low}..{high}: need adjacent rungs with room")
        # Nearest integer to sqrt(low * high), with exact integer arithmetic.
        product = low * high
        midpoint = isqrt(product)
        rungs.add(midpoint + int(product > midpoint * (midpoint + 1)))

    return {
        "mode": mode,
        "default_log10_step": 1 / density[mode],
        "rungs": sorted(rungs),
        "training_runs_per_seed": len(rungs) if mode == "data" else 1,
        "training_work_vs_full": sum(rungs) / maximum if mode == "data" else 1.0,
        "assumptions": ("Fixed epochs and linear cost per example" if mode == "data"
                        else "One training trajectory") + ". Excludes evaluation and I/O.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("data", "checkpoint"))
    parser.add_argument("minimum", type=int)
    parser.add_argument("maximum", type=int)
    parser.add_argument("--refine", nargs=2, type=int, action="append", default=[],
                        metavar=("LOW", "HIGH"), help="bisect adjacent rungs, repeatable")
    args = parser.parse_args()
    try:
        plan = make_plan(args.minimum, args.maximum, args.mode, args.refine)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
