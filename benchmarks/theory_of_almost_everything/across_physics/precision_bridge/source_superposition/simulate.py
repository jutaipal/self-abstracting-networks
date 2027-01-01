"""Independent branch construction, local dephasing and binomial counts."""
import json
import numpy as np
from tables import G,HBAR,OUT,dump,save,read

I = np.eye(2,dtype=complex)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
YZ,ZY = np.kron(Y,Z),np.kron(Z,Y)
SIGNS = np.array([1,-1])


def centered(matrix):
    return matrix-matrix.mean(axis=-1,keepdims=True)-matrix.mean(axis=-2,keepdims=True)+matrix.mean(axis=(-2,-1),keepdims=True)


def branch(d,l):
    a = np.array([0,l])
    b = np.array([d,d+l])
    return b[None,:]-a[:,None]


def correlations(theta,va,vb,da,db):
    phases = theta+(da[...,None,None]*SIGNS[:,None]+db[...,None,None]*SIGNS[None,:])/2
    psi = np.exp(1j*phases.reshape(*da.shape,4))/2
    rho = psi[...,None]*psi.conj()[...,None,:]
    i = np.arange(4)
    mask = i[:,None]^i[None,:]
    rho *= np.where(mask&2,va[...,None,None],1)*np.where(mask&1,vb[...,None,None],1)
    return np.stack([np.einsum("...ij,ji->...",rho,a).real for a in (YZ,ZY)],axis=-1)


def decide(w,err,bound):
    return np.column_stack([abs(w[:,0])>1+err,abs(w[:,0]-w[:,1])>bound+2*err,
                            abs(w[:,0]-w[:,2])>bound+2*err])


def main():
    plan = json.loads((OUT/"plan.json").read_text())
    settings = read(OUT/"experiment.tsv")
    t = np.array([float(r["seconds"]) for r in settings])
    R = np.stack([branch(float(r["spacing_m"]),float(r["arm_m"])) for r in settings])
    tau = t[:,None,None]
    U = G*plan["mass"]**2*tau/(HBAR*R)
    # Direct expectation-field evolution for equal branch probabilities.
    mf = U.mean(axis=1,keepdims=True)+U.mean(axis=2,keepdims=True)-U.mean(axis=(1,2),keepdims=True)
    assert np.max(abs(centered(mf)))<1e-14
    for j,r in enumerate(settings):
        p = float(r["phi"])
        assert np.max(abs(centered(U[j])-SIGNS[:,None]*SIGNS[None,:]*p/4))<1e-14
    def mimic(power):
        template = centered(tau/R**power)
        return template/abs(template[0,0,0])/4
    P3,P7 = mimic(3),mimic(7)
    assert np.max(abs(P3[0]-P3[1]))<1e-13 and np.max(abs(P7[0]-P7[2]))<1e-13
    n0 = plan["shots_per_correlator"]
    n1 = 2**int(np.ceil(np.log2(plan["sufficient_n"])))
    raw,summary,draws,means = [],[],[],[]
    for seed in range(74901,74909):
        rng = np.random.default_rng(seed)
        def draw(a,b):
            return rng.uniform(a,b,(128,3))
        va,vb = draw(plan["vis_min"],1),draw(plan["vis_min"],1)
        da,db = draw(-.15,.15),draw(-.15,.15)
        err = draw(-.1,.1)
        delta = err[...,None,None]*SIGNS[:,None]*SIGNS[None,:]/4
        strength = rng.uniform(-8*np.pi,8*np.pi,(128,1,1,1))
        # Challenge the calibration assumption by changing the coupling of
        # the same inverse-cube law between settings. Deliberate scale mimic.
        drift = centered(U)[:,0,0]/P3[:,0,0]
        worlds = {"coherent":centered(U)+delta,"product":centered(mf)+np.zeros_like(delta),
                  "cube":strength*P3+delta,"seventh":strength*P7+delta,
                  "inverse_distance":centered(U)+delta,"bad_visibility":centered(U)+delta,
                  "changing_cube":drift[:,None,None]*P3+delta}
        def vector(x):
            return json.dumps(x.tolist(),separators=(",",":"))
        for i in range(128):
            draws.append(dict(seed=seed,index=i,strength=strength[i,0,0,0],
                              vA=vector(va[i]),vB=vector(vb[i]),localA=vector(da[i]),
                              localB=vector(db[i]),error_draw=vector(err[i])))
        for world,theta in worlds.items():
            a,b = (va,vb) if world!="bad_visibility" else (va*.45,vb*.45)
            pred = correlations(theta,a,b,da,db)
            w = pred.sum(axis=2)
            if world=="coherent":
                true = pred.copy()
                assert np.all(w>=[float(r["lower_W"]) for r in settings])
                assert np.all(w<=[float(r["upper_W"]) for r in settings])
            if world in ("inverse_distance","changing_cube"):
                np.testing.assert_allclose(true,pred,atol=1e-12,rtol=0)
            if world in ("cube","seventh"):
                j = 1 if world=="cube" else 2
                assert max(abs(w[:,0]-w[:,j]))<=plan["bound"]
            if world=="product":
                assert np.max(abs(w))<1e-14
            for i in range(128):
                means.append(dict(seed=seed,index=i,world=world,expectations=vector(pred[i].ravel())))
            for n in (n0,n1):
                counts = rng.binomial(n,(1+pred)/2)
                estimated = 2*counts.sum(axis=2)/n-2
                eps = np.sqrt(4*np.log(6/.01)/n)
                tests = decide(estimated,eps,plan["bound"])
                joint = tests.all(axis=1)
                for i in range(len(w)):
                    # Setting order in every vector is reference, cubic, seventh.
                    raw.append(dict(seed=seed,index=i,world=world,shots=n,counts=vector(counts[i].ravel()),
                        witness=int(tests[i,0]),reject3=int(tests[i,1]),reject7=int(tests[i,2]),all_pass=int(joint[i])))
    for n in (n0,n1):
        for k in worlds:
            sub = [r for r in raw if r["shots"]==n and r["world"]==k]
            summary.append(dict(shots=n,world=k,runs=len(sub),
                         **{a:sum(r[a] for r in sub) for a in ("witness","reject3","reject7","all_pass")}))
    save("draws.tsv.gz",draws)
    save("means.tsv.gz",sorted(means,key=lambda r:(r["seed"],r["index"],r["world"])))
    save("counts.tsv.gz",raw)
    save("discrimination.tsv",summary)


if __name__=="__main__":
    main()
