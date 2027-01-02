from gate_trial import *
from gate_check import counts
from statistics import median

def signal(seed,on):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(2800,8))
    context,term=map(int,rng.choice(8,size=2,replace=False))
    high=x[:,context]>0
    x[:,term]*=np.where(high,2.,.65)
    y=x[:,term]*(high if on else 1)+rng.normal(0,.15,len(x))
    split=np.repeat(np.arange(5),[1000,400,500,400,500])
    d=trial(x,y,[split==i for i in range(5)],.01,seed,0,anchor=True)
    r=d['rows'][d['plans']['1.05_paid']]
    parent=d['rows'][r['parent']]
    a=Switch.decode(r['word'],len(parent['terms']))
    recovered=bool(a and a.policy=='high' and a.column==context and parent['terms'][a.term]==f'linear_{term}')
    print('signal',seed,on,context,term,r['word'],recovered,d['rows'][d['plans']['1.05_native']]['test'],r['test'])
    return d

if __name__=='__main__':
    folder=Path(sys.argv[2])
    folder.mkdir()
    panels=[[],[]]
    for key,x,y,parts,u,cols,digest in datasets(sys.argv[1]):
        for seed,shift in [(32003,0),(33113,0),(34303,0),(32003,1)]:
            r=trial(x,y,parts,u,seed,shift,anchor=True)
            r.update(columns=cols,unit=u,digest=digest)
            panels[shift].append(r)
            (folder/f'{key}_{seed}_{shift}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
    for i,ds in enumerate(panels):
        for mode in ['native','paid','free']:
            print(i,mode,counts(ds,1.05,mode))
        print('CPU',median(d['native_seconds'] for d in ds),median(d['paid_seconds'] for d in ds))
    for seed in [35023,36007,37013,38011]:
        for on in [True,False]:
            result=signal(seed,on)
            (folder/f'signal_{seed}_{on}.json').write_text(json.dumps(result,allow_nan=False)+'\n')
