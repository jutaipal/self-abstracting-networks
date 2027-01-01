"""Operation discovery, then tests on graph structures of increasing size."""
import json
import numpy as np
from extract import translate,derive,kernel
from terrain import SEEDS,ring,ports,scramble,layout,dump,save


def main():
    fixtures = dict(path=[(i,i+1) for i in range(7)],triangle=[(0,1),(1,2),(0,2)],
        chord=ring(3)+[(0,5)],dense=[(i,j) for i in range(3) for j in range(3,6)],
        disconnected=ring(2)+[(i+4,j+4) for i,j in ring(3)],
        cube=ring(4)+[(i,4+(i+2)%4) for i in range(4)])
    details,results = {},[]
    for seed in SEEDS:
        obs,ops = ports(seed)
        translation = translate(obs)
        data = dict(observations=obs,translation=translation,cases={})
        rng = np.random.default_rng(2*seed)
        for i,name in enumerate(["ring2","ring3","ring4",*fixtures]):
            edges,order,B = (layout(seed,i+2,ops) if i<3 else
                             scramble(fixtures[name],ops,seed*11+i,flip=True))
            basis = derive(edges,translation)
            d,m = B.shape
            z = np.array(basis,dtype=int).reshape(-1,m)
            # Independent oracle uses only the hidden directed incidences.
            assert np.all(B@z.T==0)
            assert len(z)==m-np.linalg.matrix_rank(B)
            if len(z):
                assert np.linalg.matrix_rank(z)==len(z)
            raw = rng.uniform(-np.pi,np.pi,(128,m))
            alt = raw+rng.normal(size=(128,d))@B
            change = np.abs(np.exp(1j*raw@z.T)-np.exp(1j*alt@z.T))
            Err = float(change.max(initial=0))
            assert Err<1e-12
            # The same undirected connections with the first incidence reversed.
            # If the returned space changes, topology without the action is ambiguous.
            rev = B.copy()
            rev[:,0] *= -1
            changed = int(np.any(rev@z.T!=0))
            independent = kernel(np.vstack((B,np.eye(m,dtype=int))).tolist())
            assert not independent
            data["cases"][name] = dict(edges=edges,basis=basis)
            results.append(dict(seed=seed,case=name,vertices=d,edges=m,dim=len(z),
                maps=len(translation["maps"]),max_shift_error=Err,
                orientation_matters=changed,independent_dim=len(independent)))
        details[str(seed)] = data
    dump("invariants.json",details)
    save("topology.tsv",results)


if __name__=="__main__":
    main()
