from shared_trial import *
from collections import Counter
from statistics import median
from shared_data import split

def selection(d,m,e=1.05):
    i=d['plans'][f'{e}_{m}']
    return None if i is None else d['rows'][i]

def summarize(ds):
    for e in [.95,1.,1.05,1.2]:
        for mode in ['native','individual','prefix','whole','repeat','nomute']:
            c=Counter()
            for d in ds:
                a,b=selection(d,'shared',e),selection(d,mode,e)
                if a is None or b is None:
                    c['missing']+=1
                    continue
                c['W' if a['test']<b['test'] else 'L' if a['test']>b['test'] else 'T']+=1
                c['shared_gate']+=a['word'].startswith('11')
                c['shared_pass']+=a['accepted']
                c['other_pass']+=b['accepted']
                c['shared_large']+=a['cat']
                c['other_large']+=b['cat']
                c['meets_e']+=a['test']<=e*d['rows'][0]['screen']
                c['other_meets_e']+=b['test']<=e*d['rows'][0]['screen']
            print(e,mode,dict(c))
    for k in ['native','individual','shared']:
        print('CPU',k,median(d['times'][k] for d in ds))
    print('shared searches with edits',sum(len(d['pools']['shared'])>7 for d in ds))

def verify():
    for n in range(2,11):
        words=['0']
        for m in range(1,1<<n):
            if m.bit_count()<2:continue
            for j in range(8):
                for mode in ['low','high','mute']:
                    if mode=='mute' and j:continue
                    g=Group(m,j,mode)
                    w=g.encode(n)
                    assert Group.decode(w,n)==g
                    words.append(w)
        assert sum(2**-len(w) for w in words)<=1
        words.sort()
        assert all(not b.startswith(a) for a,b in zip(words,words[1:]))
    for rot in [0,1]:
        ds=[json.loads(f.read_text()) for f in sorted(Path('joint').glob(f'*_{rot}.json'))]
        assert len(ds)==(4 if rot else 12)
        for d in ds:
            for factor in [.95,1.,1.05,1.2]:
                for mode in ['native','individual','shared']:
                    pool=d['pools'][mode]
                    chosen=selection(d,mode,factor)
                    eligible=[d['rows'][i] for i in pool if d['rows'][i]['screen']<=factor*d['rows'][0]['screen']]
                    assert (chosen is None)==(not eligible)
                    if eligible:
                        assert chosen['base']+len(chosen['word'])==min(r['base']+len(r['word']) for r in eligible)
        print('shift',rot)
        summarize(ds)

if __name__=='__main__':
    verify()
    for name,(x,y,parts,u,g),cols,h in sources(sys.argv[1]):
        if name!='txhousing':continue
        d=compare(x,y,parts,u,g,41213,0)
        old=json.load(open('joint/txhousing_41213_0.json'))
        for k in ['rows','plans','threshold','pools']:assert d[k]==old[k]
        print('Texas repeat exact')
        alt=[]
        out=Path(sys.argv[2])
        out.mkdir()
        for seed in [45007,46021,47017]:
            _,_,p,_,_=split(None,x,y,g,u,seed)
            r=compare(x,y,p,u,g,41213,0)
            r['digest']=h
            (out/f'cities_{seed}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
            alt.append(r)
        print('alternative Texas partitions, same solver seed')
        summarize(alt)
