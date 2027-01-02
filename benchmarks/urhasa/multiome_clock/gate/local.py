"""A variance-adaptive second policy frozen on neural calibration only."""
from rule import *
def local_basis():
    def objective(u,v):
        a,b=u/2,v/2
        return (a+b)*(a+b)-(a-b)*(a-b)
    L=Language('paired',(Op('contrast',2,objective),))
    w=UrHASA.fit(L,BASIS,symbols=generators,rounds=0,max_ops=3,budget=2000).forward
    term=w.write(('contrast',0,1))
    return term,dict(formula=term,writer_bits=len(w.encode()),attempts=w.history[0].attempts)

def contrasts(term,b,d,y,ab):
    i,j=ab.T
    e=y-b
    u,v=e[i]-e[j],d[i]-d[j]
    a=BASIS.evaluate(term,u,v).sum(1)/e.size
    np.testing.assert_allclose(a,((u+v)**2-(u-v)**2).sum(1)/(4*e.size),atol=1e-13)
    return a

def standardise(term,b,d,y,ab,g,values):
    a=contrasts(term,b,d,y,ab)
    mu=g-a.sum()
    sd=np.linalg.norm(a)
    return mu,sd,(values-mu)/sd if sd>1e-14 else np.zeros_like(values)

def calibrate(root,dest):
    s=Study(root,'NE',0)
    term,report=local_basis()
    gain,_=derive()
    rows=[]
    with np.load(dest/'neural_null.npz') as ref:
        for k,t in enumerate(s.times):
            tr,te=s.split(k)
            X,_=s.panels(str(t),tr)
            R=s.centred(tr,X)
            for m in (0,1):
                B,F=s.maps(tr,R,m)
                x,y=R[k][m],R[k][1-m]
                b=x@B;d=x@F-b
                g=gain(y-b,d)
                v=ref[f'n{k}_{m}']*np.mean((y-b)**2)
                mu,sd,z=standardise(term,b,d,y,pairs(s.depth[k],b),g,v)
                rows.append(dict(day=t,direction=NAMES[m],z=(g-mu)/sd,null_peak=z.max()))
    report.update(calibration=rows,cutoff=max(r["null_peak"] for r in rows))
    (dest/'local.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('paired',term,report['cutoff'],flush=True)
    return report['cutoff']

if __name__=='__main__':
    calibrate(*map(Path,sys.argv[1:3]))
