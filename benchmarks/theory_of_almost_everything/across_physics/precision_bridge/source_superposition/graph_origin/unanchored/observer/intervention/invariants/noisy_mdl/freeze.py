"""Fit and select. Writes all winners before generating AC outcomes."""
import gzip
import json
from data import read,ROOT,SEEDS,MODES
from relations import affine,candidates,choose
import forward


def fit(seed,mode,sigma):
    train,select = (read(seed,s,mode,sigma) for s in ("fit","select"))
    vector = candidates(train,select,"vector")
    v = choose(vector,"vector")
    v2 = choose(vector,"vector",price=2)
    scalar = candidates(train,select,"scalar",affine(v))
    g = choose(scalar,"scalar")
    g2 = choose(scalar,"scalar",price=2)
    full = forward.fit(train,select,True,v)
    blind = forward.fit(train,select,False,v)
    return dict(seed=seed,mode=mode,sigma=sigma,vector=v,scalar=g,vector_double=v2,
                scalar_double=g2,forward=full,blind=blind)


def main():
    assert not list(ROOT.glob("test*.npz")), "use a clean development directory"
    models = []
    for seed in SEEDS:
        for mode,sigma in MODES:
            q = fit(seed,mode,sigma)
            models.append(q)
            act = q["forward"]["best"]
            print(seed,mode,sigma,q["vector"]["packet"][:10],q["scalar"]["packet"][:10],
                  act["kind"],act["gain"],flush=True)
        payload = json.dumps(models,allow_nan=False,separators=(",",":")).encode()
        (ROOT/"models.json.gz").write_bytes(gzip.compress(payload,mtime=0))


if __name__=="__main__":
    main()
