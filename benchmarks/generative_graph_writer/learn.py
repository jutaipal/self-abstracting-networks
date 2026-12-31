"""Learn from completed whole problems. Run before opening any transfer results."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from arena import BAR, KINDS, Writer, evidence, problem
from layer_cake import layer_cake_fit_gaussian

SOURCE = KINDS[:-1]


def history(start, count, label, log):
    g = Writer(3,False)
    vectors, outcomes = [], []
    for seed in range(start,start+count):
        world = SOURCE[(seed-start)%len(SOURCE)]
        _,(train,valid,_) = problem(seed,3,world)
        names,X,_,_ = evidence(g,train)
        # Same starting graph and data. Try all competing interventions.
        gain = g.gain(valid,g.fit(train))
        log.writerow([label,seed,world]+list(np.round(gain,8)))
        vectors.append(X)
        outcomes.append(gain)
    return names,np.array(vectors),np.array(outcomes)


def center(x):
    return x - x.mean(axis=1,keepdims=True)


def learn(source,dev):
    names,X,gains = source
    _,V,val_gain = dev
    # Learn relative edit utility. Equalize easy and hard tasks, with a floor.
    def targets(x):
        return (center(x)/np.maximum(BAR,np.max(np.abs(x),axis=1,keepdims=True))).ravel()
    x = np.vstack(center(X))
    v = np.vstack(center(V))
    sd = np.maximum(1e-10,x.std(axis=0))
    model = layer_cake_fit_gaussian(x/sd,targets(gains),v/sd,targets(val_gain),
                                    max_layers=6,per_layer_k=1,l2_reg=1.,
                                    n_null=39,alpha=.05,hypersphere_compress=False,
                                    max_corr=.995,seed=1230)
    weights = np.zeros(len(names))
    ids = np.asarray(model['active_ids'],int)
    weights[ids] = model['weights']/sd[ids]
    # Check that the extracted formula reproduces all within-task score differences.
    pred = model['predict'](v/sd).reshape(val_gain.shape)
    np.testing.assert_allclose(center(pred),center(V@weights),atol=1e-8)
    return {names[i]:float(weights[i]) for i in ids}


if __name__ == '__main__':
    with open('history.csv','w',newline='') as f:
        log = csv.writer(f,lineterminator='\n')
        log.writerow(['split','seed','world']+[str(t) for t in Writer(3,False).actions])
        source = history(43000,200,'source',log)
        dev = history(44000,80,'dev',log)
    names,x,y = source
    rng = np.random.default_rng(556)
    # Break links between problem descriptions and whole intervention records.
    permuted = (names,x,y[rng.permutation(len(y))])
    policies = dict(san=learn(source,dev),permuted=learn(permuted,dev))
    out = dict(policies=policies,source=200,development=80,
               layer_cake_sha256=hashlib.sha256(Path('layer_cake.py').read_bytes()).hexdigest())
    print(out)
    Path('rules.json').write_text(json.dumps(out,indent=2)+'\n')
