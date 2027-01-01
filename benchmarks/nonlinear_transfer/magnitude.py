"""Exploratory test of ReLU geometry and the size of the response edits."""
from pathlib import Path
import sys

import numpy as np
from benchmarks.recipient_transfer.prepare import PANELS, blocks, exchange, read, store
from san.hasa.switch_reader import decode


def interaction(b, u, v):
    """Mixed difference of the positive part from bias and two input increments."""
    low = b+np.minimum(u, 0)+np.minimum(v, 0)
    high = b+np.maximum(u, 0)+np.maximum(v, 0)
    size = np.maximum(0, np.minimum(np.minimum(abs(u), abs(v)), np.minimum(-low, high)))
    return np.sign(u)*np.sign(v)*size


def verify():
    b,u,v = np.ogrid[-8:9,-8:9,-8:9]
    def f(x):
        return np.maximum(0,x)
    expected = f(b+u+v)-f(b+u)-f(b+v)+f(b)
    assert np.array_equal(expected,interaction(b,u,v))
    assert np.all(expected <= abs(b))
    assert np.all(interaction(0,u,v) <= 0)


def measure(net, x, y, old):
    stim = x.astype(float)/net.divisor
    left = stim.copy().reshape(-1,8,8)
    left[:,:,4:] = 0
    left = left.reshape(-1,64)
    w = net.weights[0].astype(float)
    u,v = left@w,(stim-left)@w
    b = net.biases[0].astype(float)
    def f(x):
        return np.maximum(x,0)
    obs = f(b+u+v)
    delta = obs-f(b+u)-f(b+v)+f(b)
    np.testing.assert_allclose(interaction(b,u,v),delta,rtol=0,atol=1e-10)
    if np.any(delta > abs(b)+1.e-10) or np.any(interaction(0,u,v)>0):
        raise ArithmeticError("positive interaction bound")
    # Use actual changes after enforcing nonnegative responses in both arms.
    neg = f(obs-np.minimum(delta,0))-obs
    pos = f(obs-f(delta))-obs
    def size(a):
        return np.linalg.norm(a,axis=1)
    small = np.minimum(size(neg),size(pos))
    def equal(a):
        denom = size(a)
        return a*np.divide(small,denom,out=np.zeros_like(small),where=denom>0)[:,None]
    sm,su = equal(neg),equal(pos)
    np.testing.assert_allclose(size(sm),size(su),rtol=0,atol=1.e-12)
    def logits(h):
        z = f(h@net.weights[1]+net.biases[1])
        return z@net.weights[2]+net.biases[2]
    ref = logits(obs)
    baseline = ref.argmax(1)
    def evaluate(edit):
        if (obs+edit).min() < -1e-12:
            raise ArithmeticError("negative response")
        out = logits(f(obs+edit))
        p = out.argmax(1)
        ce = np.logaddexp.reduce(out,axis=1)-out[np.arange(len(y)),y]
        return dict(correct=int((p==y).sum()),changed=int((p!=baseline).sum()),
                    predictions=p.tolist(),loss=ce.tolist(),
                    logit_norm=size(out-ref).tolist(),response_norm=size(edit).tolist())
    trials = dict(actual=evaluate(0*obs),no_negative=evaluate(neg),no_positive=evaluate(pos),
                  equal_negative=evaluate(sm),equal_positive=evaluate(su))
    for name in ("actual","no_negative","no_positive"):
        if any(trials[name][k]!=old[name][k] for k in ("changed","correct")):
            raise ArithmeticError("inconsistent trial")
    return dict(trials=trials,negative=int((delta < -1e-10).sum()),
                positive=int((delta > 1e-10).sum()),n=len(y),y=y.tolist())


def run(out):
    verify()
    old = read(out/"specificity.json.gz")["rows"]
    rows = {}
    for panel, keys in PANELS.items():
        x,y = (blocks() if panel in ("original","repeat") else exchange())[0]["test"]
        nets = decode((out/(panel+".bin")).read_bytes())
        for k,m in zip(keys,nets,strict=True):
            rows[k] = measure(m,x,y,old[str(k)])
        store(out/("magnitude_"+panel+".json.gz"),{k:rows[k] for k in keys})
    for random in (False,True):
        group = [r for k,r in rows.items() if (k in PANELS["random_labels"])==random]
        print("random labels",random,"negative and positive counts",
              [sum(r[k] for r in group) for k in ("negative","positive")])
        for method in group[0]["trials"]:
            cases = [r["trials"][method] for r in group]
            print(method,{k:sum(r[k] for r in cases) for k in ("correct","changed")},
                  {k:float(np.mean([r[k] for r in cases])) for k in ("response_norm","logit_norm","loss")},
                  "nonzero edits",int(np.count_nonzero([r["response_norm"] for r in cases])))


if __name__=="__main__":
    run(Path(sys.argv[1]))
