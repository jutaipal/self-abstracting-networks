"""Does the predicted margin identify costly decision changes? Frozen archive audit."""
from pathlib import Path
import gzip
import hashlib
import json
import sys

import numpy as np
from scipy.stats import rankdata
from san.hasa import logit_stream, part_rule

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results"
SEEDS = list(range(46001, 46100))
BUDGETS = (36, 90)  # about 10 and 25 percent of 357, per recipient


def sha(x):
    return hashlib.sha256(x).hexdigest()


def recover(group, row):
    def stream(name, digest):
        raw = (ROOT / f"{group}_{name}.bin").read_bytes()
        assert sha(raw) == digest
        return raw
    side = stream("parts", row["splits"]["centre"]["part_sha"])
    parts = []
    for _ in range(2):
        size = int.from_bytes(side[:4], "little")
        parts.append(logit_stream.decode(side[4:4+size]))
        side = side[4+size:]
    assert not side
    p = np.stack(parts, axis=2)
    # The predictor only sees the calibration prefix. Never use correction bytes.
    guesses = {}
    for name in ("linear", "one", "writer"):
        cost = row["splits"]["centre"]["costs"][name]
        packet = stream(name, cost["sha"])
        end = 2 + int.from_bytes(packet[:2], "little")
        assert end == cost["calibration"]
        guesses[name] = part_rule.predict(packet[2:end], p)
    whole = logit_stream.decode(stream("direct", row["direct"]["logistic"]["sha"]))
    with gzip.open(ROOT / (group + ".json.gz")) as handle:
        log = json.load(handle)
    refs = log["trials"]["centre"]
    assert sha(p.tobytes()) == refs["part_hash"]
    assert sha(whole.tobytes()) == refs["target_hash"]
    for name, guess in guesses.items():
        assert sha(guess.tobytes()) == refs["prediction_hash"][name]
    return guesses, whole.astype(float), np.asarray(log["labels"])


def margin(x):
    top = np.sort(x, axis=-1)[..., -2:]
    return top[..., 1] - top[..., 0]


def order(x):
    return np.argsort(np.argsort(margin(x), axis=1, kind="stable"), axis=1)


def auc(x, event):
    # Small margins predict disagreements.
    n = int(event.sum())
    assert 0 < n < event.size
    return float((rankdata(-x.ravel())[event.ravel()].sum()-n*(n+1)/2)/(n*(event.size-n)))


def profile(guess, whole, y, permutations):
    priority = order(guess)
    gap = margin(guess)
    winner = whole.argmax(2)
    pred = guess.argmax(2)
    mismatch = pred != winner
    lost = mismatch & (winner == y)
    gain = mismatch & (pred == y)
    errors = abs(whole-guess)
    squared = (errors**2).sum(2)
    # Necessary condition for a flip. The actual sup error is only for auditing.
    assert not (mismatch & (gap > 2*errors.max(2))).any()
    result = dict(changes=int(mismatch.sum()), lost=int(lost.sum()), gained=int(gain.sum()),
                  correct=int((pred==y).sum()), reference_correct=int((winner==y).sum()),
                  images=int(mismatch.any(0).sum()), auc=auc(gap, mismatch),
                  p99_abs=float(np.quantile(errors, .99)), mse=float((errors**2).mean()),
                  max_gap_on_flip=float(gap[mismatch].max()), checks={})
    for k in BUDGETS:
        flagged = priority < k
        assert (flagged.sum(1)==k).all()
        hit = int((mismatch & flagged).sum())
        # Keep all model outcomes for a single image together under each shuffle.
        null = (flagged[:, None, :] & mismatch[:, permutations]).sum(axis=(0, 2))
        patched = np.where(flagged, winner, pred)
        delta = (patched != winner)
        result["checks"][str(k)] = dict(
            flagged=int(flagged.sum()), hits=hit, missed=int(delta.sum()),
            misses_by_model=delta.sum(1).tolist(), missed_images=int(delta.any(0).sum()),
            lost_outside=int((lost & ~flagged).sum()), gained_outside=int((gain & ~flagged).sum()),
            correct_if_queried=int((patched==y).sum()),
            flagged_error_share=float(squared[flagged].sum()/squared.sum()),
            random_mean=float(null.mean()), random_hits=null.tolist(),
            permutation_rank=(1+int((null>=hit).sum()))/(1+len(null)))
    return result


def run():
    # An orthogonal perturbation can change the winner.
    u, v = np.array([2, 1]), np.array([-1, 2])
    assert u @ v == 0 and u.argmax() != (u+v).argmax()
    assert order(np.array([[[0., 2.], [1., 1.], [2., 3.]]])).tolist() == [[2, 0, 1]]
    costs = json.loads((ROOT / "costs.json").read_text())
    result = dict(base="a345e57641267919abf4848cdbb8a4d00723534f", seeds=SEEDS, panels={})
    for group in ("trained", "exchanged", "permuted"):
        guesses, whole, labels = recover(group, costs[group])
        assert whole.shape[1:] == (357, 10) and len(labels) == 357
        rng = np.stack([np.random.default_rng(seed).permutation(357) for seed in SEEDS])
        result["panels"][group] = {k:profile(g, whole, labels, rng) for k,g in guesses.items()}
    return result


if __name__ == "__main__":
    json.dump(run(), sys.stdout, sort_keys=True, indent=1, allow_nan=False)
    print()
