"""Follow-up after finding that per-problem routing explains the initial gain."""
import json
import sys
from pathlib import Path
import numpy as np
from algebra import D, F, construct, evaluate
from tasks import dataset, check
from abstract import ZERO, learn, optimal, score, header, encode, decode
from routing import separate

NEW = (73001, 73003, 73007, 73009, 73013, 73019)


def combined(seed, bank, seen, cross):
    rng = np.random.default_rng(seed+int(cross)*1000)
    data, origins = [], []
    powers = [bank[0], bank[1] @ F]
    # Draw distinct unordered pairs across contexts. Context is a new constant.
    for _ in range(10000):
        s = 0 if cross else int(rng.integers(2))
        t = 1 if cross else s
        i, j = map(int, rng.integers(8, size=2))
        if not cross and i==j:
            continue
        v = powers[s][i] + powers[t][j]
        c = int(rng.integers(-24, 25))
        v[0] += c
        key = tuple(v)
        if key in seen:
            continue
        seen.add(key)
        data.append(v)
        origins.append([s, i, t, j, c])
        if len(data)==512:
            break
    assert len(data)==512
    return np.array(data), origins


def cross_check(test, lib):
    """What if each task executes entirely in the residual basis?

    Store each body once in its cheaper basis, translate it to the task basis on
    expansion. The task still pays for a single basis flag and reference.
    """
    rhs = [score(test, lib, s) for s in (0, 1)]
    price = np.minimum(*rhs)
    setup = header(lib[1:], 2)
    overhead = setup+len(test)*(1+(len(lib)-1).bit_length())
    body = (score(lib, ZERO, 0)-score(lib, ZERO, 1)).ravel()
    preference = rhs[0]-rhs[1]
    # Forbid translations during use. Tied stored definitions use power here.
    fixed = np.where(body[None,:]<=0, rhs[0], rhs[1])
    fixed[:, 0] = price[:, 0]
    ids = price.argmin(1)
    signs = np.sign(body)[ids]*np.sign(preference[np.arange(len(ids)), ids])
    return dict(expand_then_route=int(overhead+price.min(1).sum()),
                fixed_body_basis=int(overhead+fixed.min(1).sum()),
                strict_cross=int((signs<0).sum()), calls=int((ids>0).sum()))


def trial(seed):
    bank, data = dataset(seed)
    seen = {tuple(a) for _, rows, _, _ in data for a in rows}
    train = construct(data[0][0])
    a, b, lib = [learn(train, mode)[0] for mode in range(3)]
    record = dict(seed=seed, bank=bank.tolist(), dictionary=lib[:, 0].tolist())
    for cross, label in [(False, "within"), (True, "between")]:
        truth, origins = combined(seed, bank, seen, cross)
        test = construct(evaluate(truth, np.arange(D)))
        result = dict(origins=origins, **cross_check(test, lib))
        for name, vocab, mode in [("power", a, 0), ("falling", b, 1),
                                  ("translate_power", lib, 0), ("translate_falling", lib, 1),
                                  ("mixed", lib, 2), ("flat_mixed", ZERO, 2)]:
            ids = optimal(test, vocab, mode)
            stream = encode(test, vocab, mode, ids)
            check(decode(stream, len(test)), truth)
            result[name] = len(stream)
        assert result["expand_then_route"] == result["mixed"]
        result["routed"] = separate(train, test, True)
        result["separate"] = separate(train, test, False)
        record[label] = result
    return record


if __name__=="__main__":
    out = Path(sys.argv[1])
    rows = [trial(s) for s in NEW]
    (out/"compositions.json").write_text(json.dumps(rows, separators=(",", ":"))+"\n")
    for r in rows:
        for label in ("within", "between"):
            d = r[label]
            print(r["seed"], label, d["mixed"]/512, d["routed"]["total"]/512,
                  d["fixed_body_basis"]/512, d["strict_cross"], d["calls"])
