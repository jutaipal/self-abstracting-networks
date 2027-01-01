"""Two measurement channels sampling cold quantum pressure against gravity."""
import numpy as np
from extend import data,task,SEED,OUT,write,rms
from collect import WD

# Nominal solar GM (m^3 s^-2), radius (m) and exact c (m/s). Proxy in km/s.
V_SUN=1.3271244e20/6.957e8/299792458./1000


def cold(r):
    u=(r/.0112)**2
    return 1.433*(2/(u+np.sqrt(u*u+4)))**1.5


def run(dest):
    stars=[task(d) for d in data() if d["name"] in WD]
    assert [s.name for s in stars]==list(WD)
    full=[]
    for j,t in enumerate(stars):
        r,temp=t.x.T
        factor=np.ones(len(r)) if j==0 else V_SUN/r
        base=factor*cold(r)
        z=np.c_[np.ones(len(r)),(temp-15000.)/10000.]
        tr,va,te=t.parts(SEED)
        assert t.name==WD[j]
        full.append((tr,va,te,base,z,t))
    output=[]
    # Null: keep the response pair of CSS 41177 intact. Permute other training
    # objects within method. Controls keep inputs, gravity prior and test intact.
    for null in (0,1):
        rng=np.random.default_rng(120702)
        models=[]
        for tr,va,te,base,z,t in full:
            y=t.y.copy()
            if null:
                single=np.bincount(t.group)[t.group]==1
                idx=np.flatnonzero(tr & single)
                y[idx]=y[rng.permutation(idx)]
            models.append((z[tr],np.log(y[tr]/base[tr])))
        common=np.linalg.lstsq(np.vstack([a for a,b in models]),
                               np.concatenate([b for a,b in models]),rcond=None)[0].astype("<f4")
        local=[np.linalg.lstsq(a,b,rcond=None)[0].astype("<f4") for a,b in models]
        for j,(tr,va,te,base,z,t) in enumerate(full):
            def emit(arm,pred,coef,mask,k):
                err=(pred-t.y)/t.y
                output.append(dict(channel=t.name,arm=arm,control=null,section=k,n=mask.sum(),
                    rms_fraction=rms(err[mask]),median_abs_fraction=np.median(abs(err[mask])),
                    within_ten=int(sum(abs(err[mask])<=.1)),maximum=max(abs(err[mask])),
                    weights=coef.tobytes().hex(),predicted=",".join(map(str,pred[mask]))))
            nested=np.stack(local)[j]
            for arm,w in [("fixed",np.zeros(2,dtype="<f4")),("shared",common),
                          ("separate",local[j]),("conditional",nested),("other_method",local[1-j])]:
                y=base*np.exp(z@w)
                for m,k in [(va,"validation"),(te,"test")]:
                    emit(arm,y,w,m,k)
                if arm in ("fixed","other_method"):
                    emit(arm,y,w,np.ones(len(t.y),bool),"whole_channel")
            np.testing.assert_array_equal(base*np.exp(z@nested),base*np.exp(z@local[j]))
    write(dest/"stars.tsv",output)


if __name__=="__main__":
    run(OUT)
