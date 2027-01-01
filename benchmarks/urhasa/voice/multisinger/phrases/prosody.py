"""Follow-up after locking the first comparison. Whole-phrase correlated expressive variation."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from scipy.fft import idct
from .analysis import RATE,DT,Engine,HERE,save
from .score import clock,scenarios
from .external import fresh
from .fit import Fit
from .cepstra import SP,AP
from .dynamics import dynamic_codes


def stats(engine,raw):
    vals=[]
    for r in json.loads((HERE/'inputs.json').read_text()):
        if not r['file'].endswith('.wav'):
            continue
        fs,x=wavfile.read(raw/r['file'])
        f,sp,ap=engine.inspect(resample_poly(x.astype(float)/32768,RATE,fs))
        level=10*np.log10(sp.mean(1).clip(1.e-12))
        b=(f>0)&(level>np.percentile(level,85)-12)
        z=np.interp(np.arange(len(f)),np.flatnonzero(b),np.log2(f[b])*12)
        slow=z-gaussian_filter1d(z,15)
        jump=np.abs(z-gaussian_filter1d(z,2))
        tilt=10*np.log10(sp[:,150:].mean(1).clip(1.e-12))-level
        m=np.c_[slow,level-gaussian_filter1d(level,25),tilt-gaussian_filter1d(tilt,25)]
        vals.append(dict(name=r['file'],jitter=float(np.median(jump[b])),
                noise=float(np.median(20*np.log10(ap[b,192].clip(1.e-6)))),
                covariance=np.cov(m[b].T).tolist()))
    return vals


def expressive(engine,model,s,style,st,seed,strength,mode='context'):
    # Smoothly warp a single control trajectory. No donor fragments or lyrics.
    rng=np.random.default_rng(seed)
    u=clock(s)
    edge=np.array(s['t'])
    note=np.array(s['midi'])
    age=u-edge[0]
    tail=s['end']-u
    def drift(width,n=1):
        z=gaussian_filter1d(rng.normal(size=(len(u),n)),width,axis=0)
        return (z/z.std(0)).reshape(len(u),n)
    shift=.019*strength*np.clip(drift(22)[:,0],-1.6,1.6)
    v=u+shift
    y=model.predict(s,mode,v)
    # Fresh smooth random fields with pitch, level and colour covariance
    # estimated from complete scale performances.
    covariance=np.mean([a['covariance'] for a in st],axis=0)
    z=(.74*drift(13,3)+.26*drift(5,3))@np.linalg.cholesky(covariance).T
    rate=np.median([a['rate'] for a in style])
    depth=np.median([a['depth'] for a in style])
    jitter=np.median([a['jitter'] for a in st])
    vel=np.median([a['speed'] for a in style])
    width=np.clip(abs(np.diff(note))/(4*vel),.024,.046)
    movement=(v[:,None]-edge[1:]+.033)/width
    p=note[0]+expit(movement)@np.diff(note)
    p+=strength*np.exp(-.5*((movement-1.75)/1.05)**2)@(.108*np.diff(note))
    idx=np.searchsorted(edge[1:]-.044,v)
    vibrato=np.sin(2*np.pi*(u*rate+.052*drift(33)[:,0]))
    p+=strength*(.35*z[:,0]+jitter*drift(1.1)[:,0]+depth*1.44*expit((v-edge[idx]-.18)/.071)*vibrato)
    p+=.52*y[:,-2]-1.4*np.exp(-((age+.050)/.069)**2)-1.7*expit((.078-tail)/.049)
    pitch=440*2**((p-69)/12)
    pitch[(gaussian_filter1d(y[:,-3],.8)<.54)|(age<-.113)|(tail<.045)]=0
    dyn=strength*(.86*z[:,1]+1.7*np.sin(3.22*u)+.73*(p-np.mean(note)))
    syl=expit((v-edge[idx]-.015)/.036)
    dyn+=strength*(1.8*syl*np.exp(-((v-edge[idx]-.088)/.078)**2))
    dyn+=2.25*np.sin(np.pi*u/s['end'])-3*u/s['end']
    env=expit((age+.119)/.010)*expit((tail-.046)/.055)
    level=10**((y[:,-1]+dyn).clip(-68,7)/10)*env**2
    hz=np.linspace(0,8000,513)
    # Generate correlated resonance motion. Keep the noisy onset envelope.
    cc=y[:,:SP].copy()
    cc[:,1:]*=1.12
    cc[:,1:22]+=strength*drift(10,21)*3.
    db=idct(cc,n=513,norm='ortho',axis=1)
    db+=strength*(.88*z[:,2,None]-2.8+2.5*np.cos(2.4*u[:,None]))*np.log2(1+hz/1500)
    sp=10**(db.clip(-75,25)/10)
    sp*=(level/sp.mean(1))[:,None]
    a=idct(y[:,SP:SP+AP],n=513,norm='ortho',axis=1)
    aspiration=np.median([s['noise'] for s in st])
    air=np.interp(hz,[0,650,1800,3000,8000],[-39,-30,-19,aspiration+4,0])
    release=expit((.2-tail)/.069)+expit((.093-age)/.052)
    air=air[None,:]+(release*9+drift(16)[:,0]*1.55+5*(strength-1))[:,None]
    noise=10**(np.maximum(a,air).clip(-80,0)/20)
    x=engine.synth(pitch,sp.clip(1.e-12),noise)
    return np.rint(x*27000/np.max(abs(x))).astype('<i2')


def run(raw,out):
    e=Engine(out)
    style=json.loads((out/'style.json').read_text())
    tags=json.loads((out/'alignment.json').read_text())
    d={n:np.load(out/(n+'.cep.npy')) for n in tags}
    model=Fit(tags,d,dynamic_codes,['context'])
    st=stats(e,raw)
    save(out/'motion.json',st)
    for i,s in enumerate(list(scenarios())+list(fresh())):
        for j,value in enumerate((.68,1.,1.4)):
            wavfile.write(out/f'ex-{i}-{j}.wav',RATE,expressive(e,model,s,style,st,51907+i,value))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
