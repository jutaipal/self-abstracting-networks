"""Check whether the directional residual persists, and test a different observable."""
import numpy as np
from particles import CASES,scatter,sample,counts,flux,CUBE
from bench import N,NORMALS,save,PAIRS


def main():
    normals = np.asarray(NORMALS,dtype=float)
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    def deviation(c):
        return np.sqrt(np.mean((np.sum((normals@c)*normals,axis=1)-1)**2))
    beta = (N-2)/(2*(N-1))
    raw,summary,extra = [],[],[]
    for i,signs in enumerate(CASES):
        hist = counts(signs)
        # With probability one half stop, otherwise scale by sqrt(2).
        # Matched by construction for every stress tensor, not only isotropic ones.
        v = np.repeat(CUBE,hist,axis=0)
        alt = np.vstack([np.zeros((N//2,3)),np.sqrt(2)*np.repeat(CUBE,hist//2,axis=0)])
        diff = np.max(abs(flux(v,NORMALS)-flux(alt,NORMALS)))
        assert diff<1e-11
        extra.append(dict(case=i,max_pressure_change=diff,
                          crossing=float(np.mean(abs(v[:,0]))),other=float(np.mean(abs(alt[:,0])))))
    save("crossings.tsv",extra)
    for seed in range(75901,75909):
        for i,signs in enumerate(CASES):
            rng = np.random.default_rng([seed,i])
            v = sample(rng,signs)
            thermal = rng.normal(size=(N,3))
            thermal -= thermal.mean(axis=0)
            thermal /= np.sqrt(np.mean(thermal**2))
            for r in range(10):
                u = v if r<=8 else thermal
                c = u.T@u/N
                assert abs(np.trace(c)-3)<1e-12 and np.max(abs(u.mean(axis=0)))<1e-12
                # Never use the known class to make a scalar forecast.
                obs = np.array([c[a,b] for a,b in PAIRS])
                residual = deviation(c)
                projected = obs@signs/3
                raw.append(dict(seed=seed,case=i,round=r if r<=8 else -1,
                       pressure=np.trace(c)/3,rms=residual,aligned=projected,
                       predicted=.25*beta**r if r<=8 else 0.,
                       **{f"c{a}{b}":c[a,b] for a in range(3) for b in range(a,3)}))
                if r<8:
                    v = scatter(v,rng)
    for r in [*range(9),-1]:
        group = [row for row in raw if row["round"]==r]
        a = np.array([row["aligned"] for row in group]).reshape(8,8).mean(axis=1)
        s = [row["rms"] for row in group]
        summary.append(dict(round=r,n=len(s),aligned_mean=a.mean(),aligned_se=a.std(ddof=1)/np.sqrt(8),
                     predicted=group[0]["predicted"],mean_rms=np.mean(s),max_rms=np.max(s),
                     above_005=sum(x>.05 for x in s)))
    save("relaxation.tsv",raw)
    save("mixing.tsv",summary)


if __name__=="__main__":
    main()
