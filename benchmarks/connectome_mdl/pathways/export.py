"""Build and independently test a distributable NumPy-only model set."""
from pathlib import Path
import numpy as np,sys,json,zipfile,shutil
from routes import load,solve
import predict
from tempfile import TemporaryDirectory
def run(root,path):
    with TemporaryDirectory() as tmp:
        td=Path(tmp);predict.ROOT=td
        for name in ('predict.py','USAGE.md','results/adult.json','results/larva.json','results/stress.json',
                     'results/eyes.csv.gz','results/eyes.json','results/guarded.npz','results/middle10.npz','results/larva10.npz'):
            shutil.copyfile(name,td/Path(name).name)
        report=json.loads((td/'adult.json').read_text())
        for k,f,photos,dn in load(root):
            ids,src,dst,out,inc,q,t,depth,check=solve(f)
            np.savez_compressed(td/(k+'.npz'),src=ids[src],dst=ids[dst],T=t)
            a,b,fn=predict.visual(k)
            assert (a==ids[src]).all() and (b==ids[dst]).all()
            np.testing.assert_allclose(fn(np.ones(len(a))),inc[dst],atol=1e-12,rtol=0)
            assert len(b)==report['domains'][k]['motors']
            if k=='ml':
                x=np.random.default_rng(270306).normal(size=len(a))
                for method,file in [('two','middle10'),('guarded','guarded')]:
                    i,j,forward=predict.visual(k,method)
                    assert (i==a).all() and (j==b).all()
                    with np.load(td/(file+'.npz')) as z:
                        tt=z['left']@z['right']
                        if method=='guarded':tt[:,z['ix']]+=z['residual']
                        np.testing.assert_allclose(tt@x,forward(x),atol=1e-13,rtol=0)
                        err=np.linalg.norm(t-tt,axis=0)/np.linalg.norm(t,axis=0)
                        if method=='guarded':assert err.max()<.1
                        else:assert .77<err.max()<.78
        i,j,forward=predict.larval()
        with np.load(td/'larva10.npz') as z:
            kernels=z['U']@z['M']@z['V'].T
            for k in range(len(i)):
                response=forward(np.eye(len(i))[[k]])
                np.testing.assert_array_equal(response[0],0)
                np.testing.assert_allclose(response[1:],kernels[:,:,k],atol=1e-14,rtol=0)
        with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(td.iterdir()):
                item=zipfile.ZipInfo('Visual-models/'+f.name,date_time=(2027,1,1,0,0,0))
                z.writestr(item,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:assert z.testzip() is None and len(z.namelist())==21
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
