"""Regression for CONN-R02. Compare two independent replays on shared endpoints."""
import numpy as np, pandas as pd, json,sys
from pathlib import Path
from benchmark import heading_matrix, AXES
def verify(folder):
    for a in (np.array([np.pi/2]),np.array([0.,-np.pi/3]),np.linspace(-np.pi,np.pi,807)):
        R=heading_matrix(a)
        assert R.shape==(len(a),3,3)
        np.testing.assert_allclose(R.swapaxes(1,2)@R,np.tile(np.eye(3),(len(a),1,1)),atol=1e-12)
    assert (folder/'folds.json').read_bytes()==Path('results/folds.json').read_bytes()
    old=pd.read_csv('results/autonomous.csv.gz')
    new=pd.read_csv(folder/'errors.csv.gz')
    old=old.loc[old.horizon=='end'].sort_values(['id','method'])
    q=new.loc[(new.horizon=='end')&(new.fold<5)].sort_values(['id','method'])
    assert np.array_equal(old[['id','method','fold']],q[['id','method','fold']])
    a=np.column_stack([old.X+old.Y,old.Z,old.roll,old.pitch,old.yaw])
    b=np.column_stack([q.forward+q.lateral,q.vertical,q.roll,q.pitch,q.yaw])
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-6)
    print('max abs squared component differences',np.max(abs(a-b),axis=0))
    print('rolling origins',new[(new.horizon=='30')&(new.method=='full')&(new.fold<5)].n.sum())
if __name__=='__main__':verify(Path(sys.argv[1]))
