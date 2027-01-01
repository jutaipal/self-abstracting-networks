"""Whole-take analysis. No input waveform enters the score decoder."""
import ctypes as C
from collections import defaultdict
from hashlib import sha1
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import resample_poly
from ..identity.whole import load, save, BANKS

HERE=Path(__file__).resolve().parent
RATE=16000
DT=.005
FREQ=np.linspace(0,8000,513)
BINS=np.unique(np.rint(np.geomspace(2,len(FREQ)+1,86)-2).astype(int))
READ=np.array([0,96,192,320,512])
TOKENS='bgkmnprs'
VOW='aiueoN'


class Engine:
    def __init__(self,out):
        self.lib=C.CDLL(str((out/'voice.so').resolve()))
        p=C.c_void_p
        self.lib.analysis.argtypes=[p,C.c_int,p,C.c_int,p,p]
        self.lib.render.argtypes=[p,C.c_int,p,p,p]
        self.lib.render.restype=None

    def inspect(self,x,full=True):
        x=np.ascontiguousarray(x,dtype=float)
        if x.ndim!=1 or not np.isfinite(x).all() or len(x)<1600:
            raise ValueError('mono signal required')
        n=len(x)//80+1
        pitch=np.zeros(n)
        sp=np.zeros((n,513)) if full else None
        ap=np.zeros_like(sp) if full else None
        rc=self.lib.analysis(x.ctypes.data,len(x),pitch.ctypes.data,n,
                             sp.ctypes.data if full else None,ap.ctypes.data if full else None)
        if rc:
            raise ValueError('WORLD configuration '+str(rc))
        return (pitch,sp,ap) if full else pitch

    def synth(self,f,sp,ap):
        f,sp,ap=[np.ascontiguousarray(a,dtype=float) for a in (f,sp,ap)]
        if f.ndim!=1 or len(f)<100 or sp.shape!=ap.shape or sp.shape!=(len(f),513):
            raise ValueError('shape')
        if not all(np.isfinite(a).all() for a in (f,sp,ap)) or np.any((f<0)|(f>850)):
            raise ValueError('synthesis domain')
        y=np.empty((len(f)-1)*80)
        self.lib.render(f.ctypes.data,len(f),sp.ctypes.data,ap.ctypes.data,y.ctypes.data)
        if not np.isfinite(y).all() or np.max(abs(y))<1e-9:
            raise ValueError('invalid output')
        return y


def marks(meta,r):
    # Score grid used only to interpolate missing annotations and reject
    # non-grid aliases. These time points are never sample extraction points.
    a=r['bank']
    fn=Path(r['path']).name
    raw=np.array(sorted(meta[a][fn]))/1000
    if a=='ALYS':
        seq='aaiauae' if r['v']=='a' else 'ooNoaoi'
        grid=np.linspace(raw[0],raw[-1],7)
        tol=.27
    else:
        v=r['v']
        u,w={'a':'iu','u':'eo','e':'oa','o':'ai'}[v]
        if a=='Doro':
            seq=v+'N'+v+v+u+v+w+v
            grid=raw[-1]+.50*np.arange(-7,1)
        else:
            seq=v+v+u+v+w+v+'N'+v
            grid=raw[-1]+.607*np.arange(-7,1)
        tol=.206
    cv=[r['c']+v if v!='N' else 'N' for v in seq]
    k=np.argmin(abs(grid[:,None]-raw),axis=1)
    ok=(abs(grid-raw[k])<tol)&(np.array(list(seq))!='N')
    if not ok[0] or not ok[-1] or np.any(np.diff(raw[k[ok]])<=.20):
        raise ValueError('ambiguous alignment '+fn)
    t=np.interp(grid,grid[ok],raw[k[ok]])
    return dict(cv=cv,t=t.tolist(),interpolated=np.where(~ok)[0].tolist())


def readmeta(raw):
    meta={a:defaultdict(set) for a in BANKS}
    for v in json.loads((HERE/'inputs.json').read_text()):
        p=raw/v['file']
        u=p.read_bytes()
        if sha1(f'blob {len(u)}\0'.encode()+u).hexdigest()!=v['sha']:
            raise ValueError('input digest '+p.name)
        if p.suffix=='.ini':
            for line in u.decode('cp932').splitlines():
                cells=line.split(',')
                if len(cells)>=6:
                    meta[p.stem][cells[0].split('=')[0]].add(round(float(cells[1])+float(cells[4])))
    return meta


def acoustic(engine,x):
    f,sp,ap=engine.inspect(x)
    # One feature row every 5 ms. Relative energy and log envelope in dB.
    db=10*np.log10(np.maximum(sp,1e-12))
    e=10*np.log10(np.maximum(sp.mean(1),1e-12))
    level=np.percentile(e,90)
    return np.c_[np.clip(db[:,BINS]-level,-64,23),20*np.log10(ap[:,READ].clip(1e-4,1)),
                 (f>0).astype(float),f,e-level]


def pitch_style(engine,raw):
    # Robust dispersion around a moving centre and note-change time.
    stats=[]
    for a in json.loads((HERE/'inputs.json').read_text()):
        if not a['file'].endswith('.wav'):
            continue
        fs,s=wavfile.read(raw/a['file'])
        x=resample_poly(s.astype(float)/32768.,RATE,fs)
        f=engine.inspect(x,False)
        k=np.flatnonzero((f>=120)&(f<800))
        m=69+12*np.log2(np.interp(np.arange(len(f)),k,f[k])/440)
        c=median_filter(m,9)
        drift=gaussian_filter1d(c,16)
        residual=c-drift
        energies=np.abs(np.fft.rfft((residual[k[0]:k[-1]+1])*np.hanning(k[-1]-k[0]+1)))**2
        hz=np.fft.rfftfreq(k[-1]-k[0]+1,DT)
        band=(hz>=4.1)&(hz<=7.5)
        vel=abs(np.gradient(gaussian_filter1d(c,3),DT))
        stats.append(dict(name=a['file'],frames=len(f),voiced=len(k),span=np.percentile(c[k],[5,95]).tolist(),
            rate=float(hz[band][energies[band].argmax()]),depth=float(np.median(abs(residual[k]))),
            speed=float(np.percentile(vel[k],90))))
    return stats


def run(root,raw,out):
    e=Engine(out)
    m=readmeta(raw)
    rows,waves=load(root)
    labels={r['local']:dict(**marks(m,r),bank=r['bank']) for r in rows}
    save(out/'alignment.json',labels)
    save(out/'style.json',pitch_style(e,raw))
    for r,w in zip(rows,waves):
        q=acoustic(e,w.astype(float)/32768)
        if not np.isfinite(q).all():
            raise ValueError(r['local'])
        np.save(out/(r['local']+'.npy'),q)
    print('whole trajectories',len(rows),'bins',len(BINS))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
