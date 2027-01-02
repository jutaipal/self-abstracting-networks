"""Check shell assignment without target-derived labels, and dependence in AME."""
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def hydrogen():
    t = np.loadtxt(HERE/'nist_HI_levels.csv',delimiter=',',skiprows=1,dtype=str)
    n = t[:,0].astype(int)
    y = t[:,1].astype(float)
    bare = t[:,2]=='other'
    # Compare estimates only after constructing the ground truth from configuration.
    z = n<=25
    estimate = np.rint(1/np.sqrt(1-y[z]/109678.77))
    dist = abs(y[z]-109678.77*(1-1/n[z]**2))
    out = dict(levels=int(z.sum()),misassignments=int(np.sum(estimate!=n[z])),
               max_reference_offset=float(max(dist)),above_threshold=int(np.sum(dist>=5)))
    for key,mask in [('all',z),('without_brackets_or_parentheses',z & bare)]:
        shells = np.unique(n[mask])
        samples = [y[mask & (n==i)] for i in shells]
        mean = np.array([a.mean() for a in samples])
        sd = np.array([max(a.std(),0.02) for a in samples])
        test = shells>10
        models = {}
        for order in [2,3,4]:
            X = np.stack([1-1/shells.astype(float)**k for k in range(2,order+1)],axis=1)
            beta = np.linalg.lstsq(X[~test]/sd[~test,None],
                                   mean[~test]/sd[~test],rcond=None)[0]
            errors = X[test]@beta-mean[test]
            models['M'+str(order-1)] = dict(rms=float(np.sqrt(np.mean(errors**2))),
                                           residuals=errors.tolist())
        out[key] = dict(dev=shells[~test].tolist(),test=shells[test].tolist(),models=models)
    return out


def nuclei(path):
    # Reproduce inclusion and split. Count immediate isotope neighbours by Z,N.
    a = []
    for line in path.read_text().splitlines()[36:]:
        if len(line)<78 or '#' in line[54:78]:
            continue
        n,z,m = int(line[4:9]),int(line[9:14]),int(line[14:19])
        if n>=6 and z>=6 and m>=12 and float(line[68:78])>0:
            a.append((z,n))
    order = np.random.default_rng(42).permutation(len(a))
    training = set(a[i] for i in order[:1740])
    held = [a[i] for i in order[1740:]]
    assert len(training)==1740 and len(held)==747 and not training.intersection(held)
    seen = {z for z,n in training}
    return dict(test=len(held),seen_element=sum(z in seen for z,n in held),
                adjacent_training_isotope=sum((z,n-1) in training or (z,n+1) in training
                                              for z,n in held))


if __name__=='__main__':
    out = dict(hydrogen=hydrogen(),nuclei=nuclei(Path(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
