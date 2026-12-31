"""Finite smoke tests for the SAN resource geometry proposal. No fitting on SAN data."""
from pathlib import Path
import csv, ctypes as ct, itertools, sys
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, depth_first_order

SEEDS = range(20261231, 20261239)
SIZES = (64,128,256,512,1024)
lib = ct.CDLL(str(Path(sys.argv[1]).resolve()))
shorten = lib.shorten
shorten.argtypes = [np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS"),
                    ct.c_int, np.ctypeslib.ndpointer(np.intc, ndim=1, flags="C_CONTIGUOUS, WRITEABLE")]
shorten.restype = None

def length(d,p):
    return float(d[p,np.roll(p,-1)].sum())

def measure(d):
    n = len(d)
    # No duplicate rows in the sampling design. Use CSR to avoid dense rounding.
    assert np.count_nonzero(d)==n*(n-1)
    tree = minimum_spanning_tree(csr_matrix(d))
    mst = float(tree.sum())
    p = np.array(depth_first_order(tree,0,directed=False,return_predecessors=False),
                 dtype=np.intc,order="C",copy=True)
    initial = length(d,p)
    shorten(d,n,p)
    assert np.array_equal(np.sort(p),np.arange(n))
    L = length(d,p)
    assert mst <= L+1.e-9 and L <= initial+1.e-9 and initial <= 2*mst+1.e-9
    if n==8:
        orders=np.array([(0,)+perm for perm in itertools.permutations(range(1,n))])
        best=d[orders,np.roll(orders,-1,axis=1)].sum(1).min()
        assert mst <= best+1.e-10 and best <= L+1.e-10
    # The original IID sample order is the random-tour control.
    return L,mst,length(d,np.arange(n))

def check_partitions():
    f = np.array([0,2,3,5])
    parts = {}
    for z in itertools.product(range(4),repeat=4):
        if z[0] or any(z[i]>1+max(z[:i]) for i in (1,2,3)): continue
        vals=[f[np.array(z)==j] for j in range(max(z)+1)]
        parts[z]=(len(vals),max(int(np.ptp(a)) for a in vals))
    assert len(parts)==15
    for e,want in enumerate([(0,1,2,3),(0,1,1,2),(0,0,1,1)]):
        k=min(k for k,d in parts.values() if d<=e)
        opt=[z for z,(q,d) in parts.items() if d<=e and q==k]
        assert opt==[want]
        print("state tolerance",e,"unique optimum",opt[0])

def distances(x):
    yield "input_6",squareform(pdist(x,"euclidean"))
    for b in (1,2,3,6):
        # V(x) consists of g(x) plus paired +/- (x_j-0.5)/2 actions, j <= b.
        # Taking the range of action-value differences gives sup distance.
        z=x[:,:b]
        d=squareform(pdist(z,"chebyshev"))
        if len(x)==8:
            v=np.c_[(z-0.5)/2,-(z-0.5)/2]+x[:,5:6]**2
            assert np.allclose(d,np.ptp(v[:,None,:]-v[None,:,:],axis=2))
        yield "actions_"+str(b),d

def main():
    check_partitions()
    rows=[]
    for seed in SEEDS:
        x=np.random.default_rng(seed).random((max(SIZES),6))
        for tag,d in distances(x[:8]):
            measure(d)
        for n in SIZES:
            for tag,d in distances(x[:n]):
                L,m,rnd=measure(d)
                if tag=="actions_1": assert abs(L-2*np.ptp(x[:n,0]))<1.e-9
                rows.append((seed,n,tag,L,m,rnd))
    print("40 eight-point cases checked against exact tours")
    with open("lengths.tsv","w",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["seed","n","metric","tour","mst","random"])
        w.writerows(rows)
    print("metric   median_d_tour   min_d   max_d   median_d_mst   median_random_slope")
    for tag in sorted({row[2] for row in rows}):
        vals=[]
        for seed in SEEDS:
            y=np.array([row[3:] for row in rows if row[0]==seed and row[2]==tag])
            a=np.polyfit(np.log(SIZES),np.log(y),1)[0]
            assert a[0]<1 and a[1]<1
            vals.append((1/(1-a[0]),1/(1-a[1]),a[2]))
        v=np.array(vals)
        med=np.median(v,axis=0)
        print(f"{tag:10s} {med[0]:.4f} {v[:,0].min():.4f} {v[:,0].max():.4f} {med[1]:.4f} {med[2]:.4f}")

if __name__=="__main__":
    main()
