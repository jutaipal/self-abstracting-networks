"""Score generated PCM with a separate log filter bank, not generator features."""
import numpy as np
from scipy.spatial.distance import cdist
from .analysis import DT,RATE,TOKENS

def listen(x):
    x=x.astype(float)/32768
    y=np.lib.stride_tricks.sliding_window_view(np.pad(x,240),480)[::80]
    power=abs(np.fft.rfft(y*np.hanning(480),512))**2
    freq=np.fft.rfftfreq(512,1/RATE)
    edges=np.r_[0,np.geomspace(330,8000,19)]
    bands=np.stack([power[:,(freq>=i)&(freq<j)].sum(1) for i,j in zip(edges,edges[1:])],1)
    intensity=bands.sum(1)
    peak=np.percentile(intensity,90)
    if peak<=0:
        raise ValueError('silent')
    db=10*np.log10(intensity/peak+1.e-8)
    z=10*np.log10(bands/peak+1.e-8)
    ac=np.fft.irfft(power)
    vo=ac[:,38:115].max(1)/(ac[:,0]+peak*.0001)
    stable=db>-9
    z=z-z.mean(1,keepdims=True)
    z-=np.median(z[stable],axis=0)
    return np.c_[z/24,db.clip(-45,4)/6,vo*3]


def observations(x,r):
    z=listen(x)
    cells=np.rint(np.array(r['t'])/DT).astype(int)
    good=(cells>=36)&(cells+41<len(z))&(np.array(r['cv'])!='N')
    i=np.flatnonzero(good)
    s=z[cells[i,None]+np.arange(-36,36)]
    core=z[cells[i,None]+np.arange(13,41)]
    # Retain both absolute features and deviations from local surroundings.
    y=s.reshape(len(i),9,8,-1).mean(2)
    rel=y-.5*(y[:,:1]+y[:,-1:])
    c=np.c_[rel.reshape(len(i),-1),.5*y.reshape(len(i),-1)]
    return i,c,np.median(core[:,:,:-2],axis=1)


class Reader:
    def __init__(self,pairs):
        obs=[]
        for r,x in pairs:
            i,c,v=observations(x,r)
            obs.extend((r['cv'][j],a,b) for j,a,b in zip(i,c,v))
        self.names=[]
        self.centres=[]
        for k in [0,1]:
            names=sorted({row[0][k] for row in obs})
            self.names.append(names)
            self.centres.append(np.array([np.mean([row[k+1] for row in obs if row[0][k]==n],axis=0) for n in names]))

    def score(self,x,r):
        i,c,v=observations(x,r)
        pred=[]
        for a,n,m in zip((c,v),self.names,self.centres):
            pred.append(np.array(n)[cdist(a,m).argmin(1)])
        seq=[str(a+b) for a,b in zip(*pred)]
        target=[r['cv'][j] for j in i]
        return dict(target=target,pred=seq,n=len(i),
                    onset=sum(a[0]==b[0] for a,b in zip(target,seq)),
                    vowel=sum(a[1]==b[1] for a,b in zip(target,seq)),
                    both=sum(a==b for a,b in zip(target,seq)))


def notes(engine,x,r):
    f=engine.inspect(x.astype(float)/32768,False)
    centres=[]
    coverage=[]
    for t,n,u in zip(r['t'],r['midi'],r['t'][1:]+[r['end']]):
        hz=f[round((t+.05)/DT):round((u-.14)/DT)]
        z=1200*np.log2(hz[hz>0]/440)+6900-100*n
        coverage.append(float(len(z)/max(1,len(hz))))
        centres.append(float(np.median(z)) if len(z) else None)
    return dict(cents=centres,coverage=coverage,
                hits=sum(a is not None and abs(a)<=50 and b>=.65 for a,b in zip(centres,coverage)),
                n=len(centres))
