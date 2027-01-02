"""Read only named partitions, aggregate disjoint time bins and fit without test inputs."""
from pathlib import Path
from hashlib import sha1,sha256
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA
import language as L

HERE=Path(__file__).resolve().parent
FILES={f:h for h,f in (row.split() for row in (HERE/'inputs.git').read_text().splitlines())}
TRAIN=[f for f in FILES if f.startswith('angle')]
TEST=[f for f in FILES if f not in TRAIN]
assert len(TRAIN)==9 and len(TEST)==6 and len(set(FILES.values()))==15
SEED=872343


def read(folder,names,start):
    data=[]
    for f in names:
        path=folder/f
        raw=path.read_bytes()
        assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==FILES[f]
        assert raw.splitlines()[0].split(b',')[2]==b'Linear Acceleration y (m/s^2)'
        time,y=np.loadtxt(path,delimiter=',',skiprows=1,usecols=(0,2),unpack=True)
        assert np.all(np.diff(time)>0) and time[0]<start and time[-1]>start+10
        idx=(time*10).astype(int)
        use=slice(start*10,start*10+100)
        counts=np.bincount(idx)[use]
        assert counts.min()>=18 and counts.max()<=22
        bins=np.rint(1000*np.bincount(idx,y)[use]/counts).astype(np.int64)
        windows=np.lib.stride_tricks.sliding_window_view(bins,7)
        data.append(windows)
    a=np.stack(data)
    assert a.shape==(len(names),94,7)
    return a[:,:,5::-1].copy(),a[:,:,6].copy()


def terms(x):
    # Lag zero is the latest completed bin. Additional lag probes are composed.
    def observe(i):
        v=x[:,:,i].ravel()
        return v,v
    p=ExperimentalUrHASA.probes(0,{'earlier':lambda i:i+1},{'acceleration':observe},depth=5)
    assert len(p)==6 and all(z.word==('earlier',)*i for i,z in enumerate(p))
    return np.column_stack([z.low for z in p]).reshape(x.shape)


def predictions(x,op,w):
    if op==0:
        q=np.zeros_like(x[:,:,0])
    elif op==1:
        q=x[:,:,0]
    elif op==2:
        q=2*x[:,:,0]-x[:,:,1]
    else:
        q=(x@np.asarray(w,dtype=np.int64)+2048)//4096
    return q.clip(-L.ZERO,L.ZERO-1)


def fit(x,y):
    # Each fold omits a recording, including every history in that recording.
    design=terms(x)
    assert np.array_equal(x,design)
    assert np.all((-L.ZERO<=x[:,:,0])&(x[:,:,0]<L.ZERO))
    rows=[]
    for op in range(66):
        w=np.zeros(6,dtype=np.int64)
        if op>2:
            cols=[j for j in range(6) if (op-2)&(1<<j)]
            fold=np.empty_like(y)
            accepted=True
            for i in range(-1,len(x)):
                use=np.arange(len(x))!=i
                a=design[use][:,:,cols].reshape(-1,len(cols))
                beta=np.rint(4096*np.linalg.lstsq(a,y[use].ravel(),rcond=None)[0])
                if np.any((beta < -32768)|(beta>32767)):
                    accepted=False
                    break
                c=np.zeros(6,dtype=np.int64)
                c[cols]=beta.astype(np.int64)
                if i<0:
                    w=c.copy()
                else:
                    fold[i]=predictions(x[i:i+1],op,c)[0]
            if not accepted:
                continue
        q=predictions(x,op,w)
        if op<=2:
            fold=q
        refit=int(abs(q-y).max())
        cross=abs(fold-y).max(axis=1).tolist()
        rows.append(dict(op=op,w=w.tolist(),sse=int(((q-y)**2).sum()),fit_max=refit,
                         fold_max=cross,r=max([refit]+cross)))
    return rows


def source_bits():
    # Literal program under a 32-bit byte length, Python runtime shared.
    s=(HERE/'language.py').read_bytes()
    return 32+8*len(s),sha256(s).hexdigest()
