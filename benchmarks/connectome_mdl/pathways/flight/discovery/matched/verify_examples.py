"""Compare the serialised angular observations with two independent movie exports."""
from pathlib import Path
from records_matched import splines
from scipy.io import loadmat
from inputs import save
import numpy as np,sys
def run(dat,out):
    root=dat/'dat/controller_fit_data'
    data=loadmat(next(root.glob('combined_chronic*/*Pitch.mat')),simplify_cells=True)
    table=data['controller_fit_struct_all'];ss=splines(data)
    checks={}
    for e,m in [(89,17),(93,55)]:
        path=root/'example_movie_data'/f'Expr_{e}_mov_{m:03d}_example_struct.mat'
        r=loadmat(path,simplify_cells=True)['data']
        i,=[i for i,w in enumerate(table) if w['ExprNum']==e and w['MovNum']==m]
        raw=ss[i];w=table[i]
        tx,ix,jx=np.intersect1d(np.round(raw.breaks[:-1]*1000,6),np.round(r['tms'],6),return_indices=True)
        b=raw.coefs[ix,-1]
        actual=r['bodyAngles'][0,jx]
        checks[f'{e}_{m}']=dict(shared_knots=len(b),peak_angle_difference=float(np.max(np.abs(actual-b))),
            knot_correlation=np.corrcoef(actual,b)[0,1],
            peak_wing_difference=np.max(abs(w['deltaPhiFront']-r['controlResponseVar'])),
            peak_timing_difference=np.max(abs(w['fwdFlipTimes']-r['controlResponseTimes'])))
    print(checks);save(out/'example_check.json',checks)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
