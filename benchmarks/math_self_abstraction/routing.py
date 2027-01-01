"""Post hoc falsification. Could simple routing explain the shared language result?"""
import json
from pathlib import Path
import sys
import numpy as np
from abstract import ZERO, score, learn, optimal, bits, encode, decode, header
from algebra import construct
from tasks import dataset
from run import SEEDS


def separate(train, test, split):
    # Two independent single-language dictionaries. Select cheaper per test form.
    choice = (score(train, ZERO, 1)<score(train, ZERO, 0)).ravel().astype(int)
    tables, libs = [], []
    for side in (0, 1):
        lib, _ = learn(train[choice==side] if split else train, side)
        ids = optimal(test, lib, side)
        tables.append(bits(test, lib, side, ids))
        libs.append((lib, ids))
    route = np.argmin(tables, axis=0)
    # One branch bit per polynomial, then the two substreams in input order.
    total = len(route)
    for side, (lib, ids) in enumerate(libs):
        rows = route==side
        stream = encode(test[rows], lib, side, ids[rows])
        assert np.array_equal(decode(stream, sum(rows)), test[rows, 0])
        total += len(stream)
    return dict(total=int(total), counts=[len(v[0])-1 for v in libs],
                setup=sum(header(v[0][1:], s) for s,v in enumerate(libs)),
                routed_to_power=int(sum(route==0)), route=route.tolist())


def trial(seed):
    _, data = dataset(seed)
    train, test = [construct(data[i][0]) for i in (0, 3)]
    lib, _ = learn(train, 2)
    ids = optimal(test, lib, 2)
    def preference(z):
        return np.sign(score(z, ZERO, 0)-score(z, ZERO, 1)).ravel()
    body = preference(lib)[ids]
    residual = preference(test-lib[ids])
    return dict(seed=seed, separate=separate(train, test, False),
                routed=separate(train, test, True), calls=int(sum(ids>0)),
                strict_cross=int(sum(body*residual<0)), tie=int(sum((ids>0)&(body*residual==0))),
                same=int(sum(body*residual>0)))


if __name__=="__main__":
    rows = [trial(s) for s in SEEDS]
    Path(sys.argv[1], "routing.json").write_text(json.dumps(rows, separators=(",", ":"))+"\n")
    for row in rows:
        print(row["seed"], row["separate"]["total"]/512, row["routed"]["total"]/512,
              row["routed"]["counts"], row["strict_cross"], row["calls"])
