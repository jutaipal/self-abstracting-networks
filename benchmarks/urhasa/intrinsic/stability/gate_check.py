"""Reproduce the screen choices, count costly gates and test a known switch."""
from gate_trial import *
from gates_data import datasets
from statistics import median
from collections import Counter

def counts(ds,e,mode):
    c=Counter()
    for d in ds:
        i=d['plans'][f'{e}_{mode}']
        j=d['plans'][f'{e}_native']
        if i is None or j is None:
            c['missing']+=1
            continue
        a,b=d['rows'][i],d['rows'][j]
        c['W' if a['test']<b['test'] else 'L' if a['test']>b['test'] else 'T']+=1
        c['accepted']+=a['accepted']
        c['under_e']+=a['test']<=e*d['rows'][0]['screen']
        c['cat']+=a['cat']
        c['gate']+=a['word'].startswith('11')
        c['muted']+=a['word'].startswith('10')
    return dict(c)

def verify():
    for n in range(1,33):
        codes=['0']+[Switch(j,0,'mute').encode(n) for j in range(n)]
        codes+=[Switch(j,k,p).encode(n) for j in range(n) for k in range(8) for p in ('low','high')]
        assert sum(2**-len(w) for w in codes)<=1
        for a,b in zip(sorted(codes),sorted(codes)[1:]):assert not b.startswith(a)
        for w in codes[1:]:assert Switch.decode(w,n).encode(n)==w
    for rot in [0,1]:
        ds=[json.loads(p.read_text()) for p in sorted(Path('gates').glob(f'*_{rot}.json'))]
        assert len(ds)==(4 if rot else 12)
        for d in ds:
            assert len(d['rows'])==(8 if rot else 32)
            for e in [.95,1.,1.05,1.2]:
                eligible=[(r['base']+len(r['word']),r['word']!='0',r['screen'],i)
                    for i,r in enumerate(d['rows']) if i!=7 and r['screen']<=e*d['rows'][0]['screen']]
                assert (min(eligible)[-1] if eligible else None)==d['plans'][f'{e}_paid']
        print('shift',rot,'median CPU',*[median(d[k+'_seconds'] for d in ds) for k in ['native','paid']])
        for e in [.95,1.,1.05,1.2]:
            for mode in ['native','prefix','free','mute','paid']:print(e,mode,counts(ds,e,mode))

def control(seed,on):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((2800,8))
    # Conditional variance balances signal exposure, sign of first port controls second.
    high=x[:,0]>0
    x[:,1]*=np.where(high,2.,.65)
    y=x[:,1]*(high if on else 1)+rng.normal(0,.15,len(x))
    parts=[m==i for m in [np.repeat(np.arange(5),[1000,400,500,400,500])] for i in range(5)]
    d=trial(x,y,parts,.01,seed,0)
    for m in ['native','paid']:
        r=d['rows'][d['plans']['1.05_'+m]]
        print('truth',on,seed,m,r['view'],r['word'],r['test'],r['accepted'])
if __name__=='__main__':
    verify()
    for seed in [29009,30307]:
        for on in [True,False]:control(seed,on)
    k,x,y,parts,u,cols,digest=next(datasets(sys.argv[1]))
    d=trial(x,y,parts,u,24103,0)
    d.update(columns=cols,unit=u,digest=digest)
    old=json.load(open('gates/Auto_24103_0.json'))
    for a in [d,old]:
        for key in ['native_seconds','paid_seconds']:a.pop(key)
    assert json.dumps(d,sort_keys=True)==json.dumps(old,sort_keys=True)
    print('Auto canonical repeat matched')
