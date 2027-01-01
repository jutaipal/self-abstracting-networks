"""Score frozen functions in independently generated AC impacts and examine controls."""
import csv
import io
import gzip
import json
import numpy as np
from learn import OUT,TERMS,features,matrix
from generate import masses


def save(name,data):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=list(data[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    raw = buf.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(raw,mtime=0) if name.endswith(".gz") else raw)


def independent(seed,m):
    # Different mechanism from the training impact formula. Redraw the relative
    # orientation in the centre frame. Shift and stretch the incoming velocities.
    rng = np.random.default_rng(seed)
    a,b = rng.uniform(-3.,3.,size=(2,256,3))+np.array([.35,.75,-.85])
    z = rng.normal(size=a.shape)
    rel = z*np.linalg.norm(a-b,axis=1,keepdims=True)/np.linalg.norm(z,axis=1,keepdims=True)
    w = m[0]/(m[0]+m[2])
    cm = w*a+(1-w)*b
    return np.column_stack((np.zeros(256),np.full(256,2),a,b,cm+(1-w)*rel,cm-w*rel))


def reference(m):
    # Construct the reference subspace only here, after freezing all models.
    obs = np.zeros((4,3,len(TERMS)))
    for j in range(3):
        obs[j,:,TERMS.index((j,))] = m
        obs[3,:,TERMS.index((j,j))] = m/2
    return np.linalg.qr(obs.reshape(4,-1).T)[0].T


def control_check(raw,fit,seed):
    # Independent scaling diagnostic. Reference each column to the amplitude
    # before impact so an exact zero change cannot normalize its own roundoff.
    records = []
    for mode in ("elastic","lossy","within"):
        x = raw[(raw[:,0]==str(seed))&(raw[:,1]==mode),2:].astype(float)
        d = matrix(x)
        prior = np.zeros_like(d)
        for k in range(2):
            vel = x[:,2+3*k:5+3*k]
            prior[np.arange(len(x)),x[:,k].astype(int)] += np.column_stack(
                [np.prod(vel[:,p],axis=1) for p in TERMS])
        stats = []
        for degree in (0,1,2,3,4):
            use = [k for k,v in enumerate(TERMS) if degree==0 or len(v)==degree]
            scaled = d[:,:,use]/np.linalg.norm(prior[:,:,use],axis=0)
            singular = np.linalg.svd(scaled.reshape(len(d),-1),compute_uv=False)
            count = int((singular<=1e-10*max(1.,singular[0])).sum())
            stats.append(count)
            records.append(dict(seed=seed,mode=mode,degree=degree,
                       change_scaled=fit[mode][str(degree)]["nullity"],input_scaled=count))
        assert stats=={"elastic":[4,3,1,0,0],"lossy":[3,3,0,0,0],"within":[12,9,3,0,0]}[mode]
    return records


def main():
    assert __debug__
    fit = json.loads(gzip.decompress((OUT/"basis.json.gz").read_bytes()))
    with gzip.open(OUT/"train.tsv.gz","rt") as f:
        raw = np.loadtxt(f,skiprows=1,dtype=str)
    scores,controls,checks = [],[],[]
    for seed in range(76101,76109):
        model = fit[str(seed)]
        controls.extend(control_check(raw,model,seed))
        el = model["elastic"]
        assert [el[str(i)]["nullity"] for i in range(5)]==[4,3,1,0,0]
        m = masses(seed)
        rel = m/m[0]
        wlin,wquad,wall = [np.array(el[str(i)]["weights"]) for i in (1,2,0)]
        relative_error = max(np.max(abs(w/rel-1)) for w in [wlin,wquad,wall])
        truth,basis = reference(m),np.array(el["0"]["basis"])
        space_error = np.linalg.norm(truth.T@truth-basis.T@basis,ord=2)
        assert max(relative_error,space_error)<1e-10
        test = independent(seed+100,m)
        a,b,u,v = np.hsplit(test[:,2:],4)
        # Hold back v until the other three velocities give the prediction.
        expected = b+(wlin[0]/wlin[2])*(a-u)
        equal = b+a-u
        lin = features(test)@model["regression"]
        reverse = v+(wlin[0]/wlin[2])*(u-a)
        drifts = matrix(test).reshape(len(test),-1)@basis.T
        assert max(abs(expected-v).max(),abs(b-reverse).max(),abs(drifts).max())<1e-10
        for case in ("noisy","shuffle"):
            assert model[case]["0"]["nullity"]==0
        def rmse(prediction):
            return float(np.mean((v-prediction)**2)**.5)
        scores.append(dict(seed=seed,holdout=seed+100,n=len(test),B=rel[1],C=rel[2],
            linear_B=wlin[1],linear_C=wlin[2],quadratic_B=wquad[1],quadratic_C=wquad[2],
            relative_error=relative_error,space_error=space_error,max_drift=abs(drifts).max(),
            max_reverse=abs(b-reverse).max(),rmse=rmse(expected),equal_rmse=rmse(equal),
            regression_rmse=rmse(lin),**{k:model[k]["0"]["nullity"] for k in
                                      ("elastic","lossy","within","noisy","shuffle")}))
        for j,row in enumerate(np.column_stack([a,b,u,v,expected,equal,lin])):
            checks.append(dict(seed=seed+100,index=j,**dict(zip(
                [f"{key}_{d}" for key in ("A","C","outA","outC","prediction","equal","linear") for d in "xyz"],row))))
    save("scores.tsv",scores)
    save("scaling.tsv",controls)
    save("predictions.tsv.gz",checks)
    print(len(scores),"mass systems,",len(checks),"unseen AC collisions")
    for col in ("relative_error","space_error","max_drift","max_reverse"):
        print(col,"maximum",max(s[col] for s in scores))
    for col in ("rmse","equal_rmse","regression_rmse"):
        print(col,"pooled",np.sqrt(np.mean([s[col]**2 for s in scores])))


if __name__=="__main__":
    main()
