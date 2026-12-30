"""Algebraic check and 500-seed fixed-rank projected signal test."""
import numpy as np
import csv,sys
from pathlib import Path
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
out.mkdir(exist_ok=True)
def top(A):
    return np.linalg.eigh(A)[1][:,-1]
def agreement(A,truth):
    return (top(A)@truth)**2
def run():
    A=np.diag([4.,3.]);B=np.array([[7.,1.],[1.,4.]])
    print('2A-B',2*A-B,top(2*A-B))
    records=[]; d=63
    # Orthogonal coordinates within the centered 64-row space. P selects the first r.
    # Gaussian noise is invariant to the choice of centered orthonormal row basis.
    truth=np.array([1.,1.,0.,0.,0.,0.])/np.sqrt(2.)
    for seed in range(145001,145501):
        rng=np.random.default_rng(seed)
        Z=rng.normal(size=(d,len(truth)))
        for law,sds in [('isotropic',np.repeat(.7,6)),('anisotropic',np.array([.3,.3,2.,.3,.3,.3]))]:
            Y=Z*sds;Y[0,:]+=np.sqrt(d)*truth
            B=Y.T@Y
            for r in (8,32,62):
                A=Y[:r].T@Y[:r]
                S=A-r/(d-r)*(B-A)
                assert np.allclose(S,(A-r/d*B)/(1-r/d))
                oracle=A-r*np.diag(sds**2)
                records.append(dict(seed=seed,law=law,r=r,
                    raw=agreement(A,truth),corrected=agreement(S,truth),
                    known_noise=agreement(oracle,truth),
                    raw_signal=truth@A@truth,corrected_signal=truth@S@truth,
                    max_corrected=np.linalg.eigvalsh(S)[-1]))
    with (out/'matrix.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader(); w.writerows(records)
    for law in ['isotropic','anisotropic']:
        for r in [8,32,62]:
            g=[row for row in records if row['law']==law and row['r']==r]
            print(law,r,{k:round(np.mean([row[k] for row in g]).item(),4) for k in list(g[0])[3:]})
if __name__=='__main__':run()
