"""Anonymous terminal groups from normalised overlaps of incoming edges."""
from pathlib import Path
import sys,numpy as np
from scipy import sparse as sp
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage,fcluster
from rank import boundaries,arms
def groups(file,out):
    g=np.load(file);n=int(g['n']);A=sp.csr_matrix((g['w'].astype(float),(g['i'],g['j'])),shape=(n,n))
    sources,sinks=boundaries(A)
    rows=np.flatnonzero(sinks)
    X=A[:,rows].T.tocsr()
    X=sp.diags(1/np.sqrt(np.asarray(X.power(2).sum(1)).ravel()))@X
    d=np.maximum(1-(X@X.T).toarray(),0)
    partition=fcluster(linkage(squareform(d,checks=False),method='average'),.80,criterion='distance')
    clusters,sizes=np.unique(partition,return_counts=True)
    # Recover candidate bridges for *every* terminal group of 4+ cells in parallel.
    keep=clusters[sizes>=4]
    ma=np.isin(partition,keep)
    M=sp.csr_matrix((np.ones(ma.sum()),(rows[ma],np.searchsorted(keep,partition[ma]))),shape=(n,len(keep)))
    inc=arms(A,sources,sinks)[1]
    den=sp.diags(1/np.maximum(A@np.ones(n),1))
    one=A@M;two=A@(den@one);three=A@(den@two)
    P=(sp.diags(inc)@(one+.5*two+.25*three)).tocsc()
    P.eliminate_zeros()
    top=np.full((len(keep),200),-1,int)
    for k in range(len(keep)):
        sl=slice(P.indptr[k],P.indptr[k+1])
        h=P.indices[sl];v=P.data[sl];chosen=h[np.lexsort((h,-v))[:200]]
        top[k,:len(chosen)]=chosen
    np.savez(out,rows=rows,partition=partition,keep=keep,top=top)
    print(len(clusters),len(keep),sizes.max())
if __name__=='__main__':groups(*map(Path,sys.argv[1:]))
