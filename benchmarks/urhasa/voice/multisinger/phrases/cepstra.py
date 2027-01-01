"""Dense orthogonal representation of complete log spectra for the score model."""
from pathlib import Path
import sys
import numpy as np
from scipy.fft import dct,idct
from scipy.ndimage import gaussian_filter1d

from .analysis import Engine,marks,readmeta,pitch_style,load,save
from .score import expression

SP=72
AP=12

def project(engine,x):
    f,sp,ap=engine.inspect(x)
    voiced=f>0
    centre=np.median(f[voiced])
    level=10*np.log10(sp.mean(1).clip(1.e-14))
    norm=np.percentile(level,90)
    db=(10*np.log10(sp.clip(1.e-14))-norm).clip(-75,25)
    noise=20*np.log10(ap.clip(1.e-4,1))
    offset=12*np.log2(np.where(voiced,f/centre,1.)).clip(-1/12,1/12)
    return np.c_[dct(db,norm='ortho',axis=1)[:,:SP],dct(noise,norm='ortho',axis=1)[:,:AP],
                 voiced*1.,offset,level-norm]


def decode(engine,score,style,pred,detail=SP,flat=False):
    f,env=expression(score,style,pred,flat)
    db=idct(pred[:,:detail],n=513,norm='ortho',axis=1)
    noise=idct(pred[:,SP:SP+AP],n=513,norm='ortho',axis=1)
    # Prevent the geometric mean of log spectra from suppressing short noisy
    # attacks. Keep the independently modelled integrated intensity.
    sp=10**(db.clip(-76,25)/10)
    sp*=((10**(pred[:,-1].clip(-64,3)/10))*env/sp.mean(1))[:,None]
    ap=10**(noise.clip(-80,0)/20)
    x=engine.synth(f,sp.clip(1.e-12),ap)
    return np.rint(x*(27000/np.max(abs(x)))).astype('<i2')


def run(root,raw,out):
    meta=readmeta(raw)
    engine=Engine(out)
    rows,waves=load(root)
    labels={r['local']:dict(**marks(meta,r),bank=r['bank']) for r in rows}
    save(out/'alignment.json',labels)
    save(out/'style.json',pitch_style(engine,raw))
    for i,(r,x) in enumerate(zip(rows,waves)):
        a=project(engine,x.astype(float)/32768)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite features')
        np.save(out/(r['local']+'.cep.npy'),a)
        if (i+1)%10==0:
            print(i+1,flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
