"""Search for common movement despite translations, rotations and time offsets."""
from pathlib import Path
from records import raw
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
import numpy as np,sys
def audit(folder):
    step,data=raw(folder)
    rows=[];names=[];offsets=[]
    for k,kind,q,_ in data:
        if not kind.endswith('original'):continue
        r=R.from_quat(q[:,[4,5,6,3]])
        v=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
        # Displacement and rotation magnitudes over six consecutive 5 ms windows.
        dp=np.linalg.norm(q[25:,:3]-q[:-25,:3],axis=1)
        dr=(r[:-25].inv()*r[25:]).magnitude()
        sig=np.hstack([np.lib.stride_tricks.sliding_window_view(z,126)[:,::25] for z in [dp,dr]])
        rows.append(sig);names.extend([int(k)]*len(sig));offsets.extend(range(len(sig)))
    X=np.vstack(rows);tree=cKDTree(X)
    pairs=tree.query_pairs(.0003,output_type='ndarray')
    i,j=pairs.T
    names=np.array(names);offsets=np.array(offsets)
    ok=names[i]!=names[j];i,j=i[ok],j[ok]
    unique=np.unique(np.c_[names[i],names[j]],axis=0)
    out=[]
    for a,b in unique:
        matched=(names[i]==a)&(names[j]==b)
        x,y=i[matched],j[matched]
        out.append(dict(episodes=[int(a),int(b)],matches=len(x),min_distance=float(np.linalg.norm(X[x]-X[y],axis=1).min()),
                        median_offset=int(np.median(offsets[x]-offsets[y]))))
    return out
if __name__=='__main__':print(audit(Path(sys.argv[1])))
