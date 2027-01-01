"""Locked future evaluation. Runs only after the paired fit seal."""
import json
import math
import time
import zlib
import numpy as np
from inputs import dump, load, save, sha
from learn import series, predict, encode, parameter_bytes
from papers import family


def pack(row,m,h):
    x,_=series(row)
    start=h+max(m['lags'],default=0)
    idx=np.arange(start,len(x))
    r=x.copy()
    r[idx]-=predict(m,x,idx,h)
    head=zlib.compress(dump(dict(scale=row['scale'],missing=row['missing'],h=h,model=m)),9)
    return len(head).to_bytes(4,'big')+head+encode(r)


def unroll(packet):
    size=int.from_bytes(packet[:4],'big')
    header=json.loads(zlib.decompress(packet[4:4+size]))
    m,h=header.pop('model'),header.pop('h')
    r=np.frombuffer(zlib.decompress(packet[4+size:]),dtype='<i8').tolist()
    for i in range(h+max(m['lags'],default=0),len(r)):
        x=r[i-h]
        a=[float(r[i-h-l]-x) for l in m['lags']]
        vals=a+[a[j]*a[k] for j,k in m['pairs']]
        y=float(x)+m['intercept']
        for b,v in zip(m['coef'],vals,strict=True):
            y+=b*v
        r[i]+=round(max(-2**48,min(2**48,y)))
    return dict(header,values=r)


def score(row,task,unit):
    h=task['h']
    x,ok=series(row)
    i=np.arange(int(.80*len(x)),len(x))
    i=i[ok[i]&ok[i-h]]
    trial=unit['fit']
    assert trial['idx'][4]<i.min()
    models={name:trial['models'][key] for name,key in trial['names'].items()}
    null=unit['rotated']
    models['rotated']=null['models'][null['names']['sift']]
    err={name:x[i]-predict(m,x,i,h) for name,m in models.items()}
    period=task['annual']
    if period>1 and min(i)>=period*math.ceil(h/period):
        err['seasonal']=x[i]-x[i-period*math.ceil(h/period)]
    losses={name:val**2 for name,val in err.items()}
    rms={name:math.sqrt(float(v.mean()))/row['scale'] for name,v in losses.items()}
    best=min((k for k in ('persistence','ridge','seasonal') if k in rms),key=rms.get)
    gain=100*(1-rms['sift']/max(rms[best],1e-12))
    blocks=max(1,len(i)//max(12,2*h))
    delta=losses[best]-losses['sift']
    sums=[float(v.sum()) for v in np.array_split(delta,blocks)]
    cb={n:8*(len(encode(err[n]))+parameter_bytes(m)) for n,m in models.items()}
    cb['persistence']=8*len(encode(err['persistence']))
    if 'seasonal' in err:
        cb['seasonal']=8*len(encode(err['seasonal']))
    # A harsher reference for compression than for mean squared error.
    saving=min(cb[k] for k in ('persistence','ridge','seasonal') if k in cb)-cb['sift']
    m=models['sift']
    packet=pack(row,m,h)
    if unroll(packet)!=row:
        raise AssertionError('residue failed round trip')
    extra={}
    if 'field' in unit:
        from field import evaluate_field
        extra['field']=evaluate_field(unit['field'],x,i,h,row['scale'])
    return dict(**extra,id=task['id'],h=h,arm=task['arm'],n=len(i),rmse=rms,reference=best,
        gain=gain,saved_bits=saving,encoded_bits=cb,block_sums=sums,
        wins=sum(v>0 for v in sums),model=m,family=family(m,h,period),
        bytes=len(packet),residue_sha256=sha(packet),sc_installed=bool(m['pairs']),
        reused_lags=sorted(set(m['lags']) & set(trial['bank'])),
        prior=trial['hints'],seed=trial['seed']), packet


def randomization(rows,gpu=False,draws=8192):
    """Paired, fixed-block sign flips. Descriptive under dependent errors.
    CUDA only if requested and available, single shared queue and timed duty cap.
    """
    use=False
    if gpu:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(.20)
                free,total=torch.cuda.mem_get_info()
                use=free>max(2*1024**3,total//2)
            if not use:
                print('CUDA unavailable or insufficient free VRAM. Using CPU.',flush=True)
        except (ImportError,OSError,RuntimeError,AttributeError,AssertionError) as exc:
            print('CUDA initialisation failed. Using CPU.',type(exc).__name__,flush=True)
    for row in rows:
        s=np.array(row['block_sums'])
        if len(s)<8 or sum(s)<=0:
            row['screen_p']=1.
            continue
        rng=np.random.default_rng(row['seed']+101)
        count=0
        for start in range(0,draws,1024):
            signs=2*rng.integers(0,2,size=(min(1024,draws-start),len(s)),dtype=np.int8)-1
            if use:
                # Single, synchronous burst. Match every active interval with idle time.
                t=time.monotonic()
                try:
                    val=(torch.as_tensor(signs,dtype=torch.float64,device='cuda')@
                         torch.as_tensor(s,device='cuda')).cpu().numpy()
                except (RuntimeError,AssertionError,OSError) as exc:
                    print('CUDA failed. Replaying all sign flips on CPU.',type(exc).__name__,flush=True)
                    return randomization(rows,False,draws)
                time.sleep(max(.005,time.monotonic()-t))
            else:
                val=signs@s
            count+=int((val>=s.sum()-1e-10*max(1,abs(s.sum()))).sum())
        row['screen_p']=(count+1)/(draws+1)
    for row in rows:
        row['adjusted']=min(1.,len(rows)*row['screen_p'])
    return 'cuda-paced' if use else 'cpu'


def evaluate(root,cache,tasks,gpu):
    lock=load(root/'seal.json')
    results=[]
    for task in tasks:
        arm,key=task['arm'],task['key']
        fitfile=root/arm/(key+'.json')
        if sha(fitfile.read_bytes())!=lock['fits'][arm+'/'+key]:
            raise ValueError('fit changed after seal')
        row=load(cache/(task['id']+'.full'))
        if sha(dump(row))!=task['series_sha256']:
            raise ValueError('observation drift')
        r,packet=score(row,task,load(fitfile))
        save(cache/arm/(key+'.residue'),packet)
        results.append(r)
    mode=randomization(results,gpu)
    save(root/'scores.json',dict(rows=results,backend=mode,seal=sha(dump(lock))))
    print('Evaluation frozen.',len(results),'round trips, randomization on',mode,flush=True)
