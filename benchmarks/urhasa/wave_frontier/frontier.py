"""Finite signatures are interned executable SC programs, never samples of predictions."""
import json,sys
from pathlib import Path
from collections import Counter
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.sieve import sieve
from sieve_search import walk,price,ATOMS
from sieve_wave import label

def active(row):
    ids={i for _,indices,_,_ in row['model']['terms'] for i in indices}
    return sum(1<<j for j,(a,b) in enumerate(zip([8,16,18,28,38,39],[16,18,28,38,39,43]))
               if ids.intersection(range(a,b)))

def work(m):
    return (m|(16 if m&32 else 0)).bit_count()

def rms(r):
    return (r['sse']/r['n'])**.5

def trial(data):
    d={m:data[str(m)] for m in range(64)}
    live={m:active(r) for m,r in d.items()}
    assert all((v&m)==v for m,v in live.items())
    intern={}
    ids={m:intern.setdefault(json.dumps(r['model']),len(intern)) for m,r in d.items()}
    def prune(path):
        lang=Language('SC',tuple(Op(f'{m:02}',0,lambda i=ids[m]:i) for m in path),len(intern))
        left,removed=sieve(lang,{f'{m:02}':(price(m,'macro'),work(m)) for m in path})
        for k,v in removed.items():
            assert d[int(k)]['model']==d[int(v)]['model']
        return [int(o.name) for o in left.ops]
    left=prune(range(64))
    grid=0
    for B in range(7):
        for e in (.9,1.,1.01,1.1,float('inf')):
            def optimum(pool):
                return min((r['screen']['rice']+price(m,'macro') for m in pool
                    if work(m)<=B and rms((r:=d[m])['screen'])<=e*rms(d[0]['screen'])),default=None)
            assert optimum(left)==optimum(range(64))
            grid+=1
    arms={}
    for code in ('macro','live','weights'):
        def bits(m,part):
            return d[m][part]['rice']+price(m if code=='macro' else live[m],
                'weights' if code=='weights' else 'macro',d[m]['model']['bits'])
        def key(m):
            return bits(m,'screen'),rms(d[m]['screen']),m.bit_count(),m
        for policy in ('layers','forward','withdraw','expr_short','pair','exhaustive'):
            if policy=='pair':
                a,b=sorted(ATOMS,key=key)[:2]
                path=[0,*ATOMS,a|b]
            else:
                _,path=walk(policy,key,None)
            retained=prune(path)
            proposed=min(retained,key=key)
            assert key(proposed)[:2]==key(min(path,key=key))[:2]
            k=proposed if bits(proposed,'confirm')<bits(0,'confirm') and (
                  d[proposed]['confirm']['sse']<d[0]['confirm']['sse']) else 0
            r=d[k]['test']
            arms[policy+'_'+code]=[proposed,k,live[k],len(path),len(retained),rms(r),
                r['extreme'],r['peak'],r['bias'],r['rice'],work(k),work(live[k])]
    contrasts={}
    for name,a,b in [('Q','0','1'),('H','0','2'),('radius','0','2radius'),
        ('excess','0','2excess'),('L','0','4'),('F','0','8'),('G','0','16'),('T','16','48'),
        ('HG','16','18'),('HGT','48','50'),('allH','61','63'),('allG','15','31'),
        ('allT','31','63'),('all','0','63')]:
        contrasts[name]=[rms(data[b][s])/rms(data[a][s])-1 for s in ('screen','confirm','test')]
    # Difference in paired log RMSE effects would depend on scale. Record ratios directly.
    effects={}
    for bit in ATOMS:
        for mode in (['','radius','excess'] if bit==2 else ['']):
            values=[]
            for m in range(64):
                if m&bit: continue
                r=data[str(m|bit)+mode]
                values.append([rms(r[s])/rms(d[m][s])-1 for s in ('screen','confirm','test')])
            effects[label(bit)+mode]=values
    return dict(grid=grid,left=left,arms=arms,contrasts=contrasts,effects=effects,
                unique=len(intern),usage=Counter(label(m) for m in live.values()))

if __name__=='__main__':
    rows={p.stem:trial(json.loads(p.read_text())) for p in sorted(Path(sys.argv[1]).glob('*.json'))}
    assert len(rows)==15
    print(json.dumps(rows,separators=(',',':')))
