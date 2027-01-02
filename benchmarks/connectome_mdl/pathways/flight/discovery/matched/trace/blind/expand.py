"""Materialise second-tier predictions for every retained first-tier sender."""
from recover import candidates,label,matrix,factors,short
from pathlib import Path
import numpy as np,sys,json
def expand(work,scores):
    g=np.load(scores/'retrieval.npz')
    name=json.loads((scores/'walk.json').read_text())['term']
    t=next(x for x in candidates()[1] if label(x)==name)
    A=matrix(work/'masked.npz').tocsc()
    ps=g['parents']
    top=short(A,t,factors(A),ps)
    np.savez(scores/'secondary.npz',units=ps,top=top)
    print(top.shape,flush=True)
if __name__=='__main__':expand(*map(Path,sys.argv[1:]))
