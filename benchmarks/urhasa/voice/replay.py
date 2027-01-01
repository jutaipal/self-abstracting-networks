"""Learn seven opaque action correspondences, then test fresh compositions."""
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from san.hasa.urhasa import Untranslated, UrHASA

HERE = Path(__file__).resolve().parent
PITCH = {"down": -300, "up": 400}
VOWELS = tuple("aeiou")
ACTIONS = (*PITCH, *VOWELS)
TOL = (10, None, 0)  # cents, exact vowel, samples
MAX_ERRORS = 35  # up to one mismatched coordinate on half of 70 calibration edits


def target(row, actions):
    return (sum(PITCH.get(a, 0) for a in actions),
            next((a for a in actions if a in VOWELS), row["source"]), row["samples"])


def fit(rows, *, mask_vowel=False, slack=0):
    left, right = {}, {}
    for group, r in rows.items():
        if r["stage"] != "fit":
            raise ValueError("fit accepts calibration cases only")
        left[group] = {a: target(r, [a]) for a in ACTIONS}
        right[group] = {code: (cents, None if mask_vowel else v, n)
                        for code, (cents, v, n) in r["effects"].items()}
    return UrHASA.interventions(left, right, tolerances=TOL, max_errors=MAX_ERRORS,
                               slack=slack)


def dictionary(model):
    result = {}
    for a in ACTIONS:
        try:
            result[a], = model.translate([a])
        except Untranslated:
            result[a] = None
    return result


def evaluate(bridge, group, row, actions, key):
    expected = target(row, actions)
    def render(codes):
        # Only legal pre-rendered acoustic programs can be played back.
        # A cross-family misassignment has no compound in this table.
        return row["effects"].get(" ".join(codes), (None, None, None))

    record = dict(group=group, request=list(actions), expected=expected)
    try:
        chk = bridge.check(actions, group=group, expected=expected, measure=render)
    except Untranslated:
        return dict(record, status="abstain")
    if bridge.translate(chk.proposed, reverse=True) != tuple(actions):
        raise AssertionError("dictionary round trip")
    extra = {}
    if row["stage"] == "compound":
        def separated(codes):
            cents, _, n = render(codes)
            vowel = row["alt"].get(" ".join(codes), (None, None))[0]
            return cents, vowel, n
        second = bridge.check(actions, group=group, expected=expected, measure=separated)
        extra["separate_release"] = second.released is not None
        extra["both_release"] = bool(second.released and chk.released)
    # The hidden controller key is first used here, after fitting and measurement.
    intended = tuple(key[c] for c in chk.proposed) == tuple(actions)
    return dict(record, status="release" if chk.released else "reject", passed=chk.passed,
                proposed=chk.proposed, observed=chk.observed, key_match=intended,
                unedited_pass=all((abs(row["unchanged"][0]-expected[0]) <= TOL[0],
                                  tuple(row["unchanged"][1:]) == expected[1:])), **extra)


def summary(rows):
    scored = [r for r in rows if "passed" in r]
    cents = [abs(r["observed"][0]-r["expected"][0]) for r in scored
             if r["observed"][0] is not None]
    return dict(requests=len(rows), abstained=len(rows)-len(scored),
                key_match=sum(r["key_match"] for r in scored),
                independent_passes=[sum(r["passed"][i] for r in scored) for i in range(3)],
                released=sum(r["status"] == "release" for r in scored),
                unedited=sum(r["unedited_pass"] for r in scored),
                median_abs_cents=median(cents) if cents else None,
                max_abs_cents=max(cents, default=None))


def run(data):
    rows = data["rows"]
    calibration = {k: v for k, v in rows.items() if v["stage"] == "fit"}
    bridge = fit(calibration)
    partial = fit(calibration, mask_vowel=True)
    wider = fit(calibration, slack=1)
    trials = {"pitch": [], "vowel": [], "compound": [], "identity_vowel": []}
    for group, row in rows.items():
        if row["stage"] == "fit":
            continue
        if row["stage"] == "single":
            programs = [(a,) for a in ACTIONS]
        elif row["stage"] == "compound":
            programs = [(p, v) for p in PITCH for v in VOWELS]
        else:
            raise ValueError("unknown split")
        for program in programs:
            kind = ("pitch" if program[0] in PITCH else "vowel") if len(program) == 1 else "compound"
            if program[-1] == row["source"]:
                kind = "identity_vowel"
            trials[kind].append(evaluate(bridge, group, row, program, data["key"]))

    # Negative control. Permute the meaning of each vowel as a single block
    # across every take and pitch. Keep all original requests and observations.
    def hits(perm):
        table = dict(zip(VOWELS, perm))
        return sum(r["passed"][0] and r["passed"][2] and
                   r["observed"][1] == table[r["expected"][1]]
                   for r in trials["compound"] if "passed" in r)

    # Sensitivity only. Never recalibrate the map using either extra observer.
    alternate = {}
    for i, name in enumerate(("separate_templates", "speech_critic")):
        def alt_hits(perm):
            table = dict(zip(VOWELS, perm))
            return sum(r["passed"][0] and r["passed"][2] and
                       rows[r["group"]]["alt"].get(" ".join(r["proposed"]), [None]*2)[i]
                       == table[r["expected"][1]] for r in trials["compound"] if "passed" in r)
        alt_counts = [alt_hits(p) for p in permutations(VOWELS)]
        alternate[name] = dict(
            raw_correct=sum(r["alt_raw"][i] == r["source"] for r in rows.values()
                            if r["stage"] == "compound"),
            changed_correct=alt_counts[0],
            fraction_at_least_observed=sum(n >= alt_counts[0] for n in alt_counts)/len(alt_counts),
            permutation_counts=alt_counts)

    counts = [hits(perm) for perm in permutations(VOWELS)]
    return dict(both_release=sum(t.get("both_release", False) for t in trials["compound"]),
                alternate=alternate, calibration_errors=bridge.errors, cells=bridge.observations,
                maps=len(bridge.maps), translation=dictionary(bridge),
                within_one_error=dict(maps=len(wider.maps), translation=dictionary(wider)),
                missing_vowel=dict(maps=len(partial.maps), translation=dictionary(partial)),
                raw_vowel_hits=sum(r["raw"][1] == r["source"] for r in rows.values()
                                   if r["stage"] != "fit"),
                summary={name: summary(rs) for name, rs in trials.items()},
                by_target={v: summary([r for r in trials["compound"] if r["expected"][1] == v])
                           for v in VOWELS},
                permutation_counts=counts, null_mean=sum(counts)/len(counts),
                fraction_at_least_observed=sum(n >= counts[0] for n in counts)/len(counts),
                trials=trials)


if __name__ == "__main__":
    print(json.dumps(run(json.loads((HERE / "effects.json").read_text())),
                     indent=2, sort_keys=True, allow_nan=False))
