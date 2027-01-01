import json,sys
from pathlib import Path
from statistics import median
from itertools import product
from collections import Counter

def get(d,k,e=1.05):
    i=d['plans'][str(e)+'_'+k]
    return None if i is None else d['rows'][i]

def compare(data,k,base,e):
    pairs=[(get(d,k,e),get(d,base,e)) for d in data]
    w=Counter()
    for d,(a,b) in zip(data,pairs):
        if a is None:
            w['absent']+=1
            continue
        w['pass']+=a['accepted']
        w['under_e']+=a['test']<=d['rows'][0]['rmse']*e
        w['beats_last']+=a['test']<d['persistence']
        w['large']+=a['cat']
        if b is None:
            w['base absent']+=1
            continue
        w['changes']+=a is not b
        w[['W','T','L'][1+int(a['test']>b['test'])-int(a['test']<b['test'])]]+=1
    return dict(w)

for folder in map(Path,sys.argv[1:]):
    data=[json.loads(p.read_text())|{'key':p.stem} for p in sorted(folder.glob('*.json'))]
    print(folder,len(data))
    assert len(data)==16
    for d in data:
        for r in d['rows']:
            if folder.name=='exact': assert r['n']==24
            assert r['premium']==max(sum(x) for x in product(r['bits'],repeat=4))-sum(r['bits'])
    main=[d for d in data if d['key'].endswith('_0')]
    null=[d for d in data if d['key'].endswith('_1')]
    for arm in ('raw','views'):
        ids=[0,*range(8,15)] if arm=='raw' else range(8)
        print(arm,'worker CPU median',round(median(sum(d['rows'][i]['seconds'] for i in ids) for d in main),3))
    for d in main:
        print(d['key'],'last',round(d['persistence'],4),'e',round(1.05*d['rows'][0]['rmse'],4),
              [(k,r['id'],round(r['test'],4),r['premium'],r['accepted']) for k in
               ['raw_native','views_mean','views_robust'] for r in [get(d,k)]])
    for e in (.95,1.,1.05,1.2):
        for arm in ['raw_native','raw_robust','views_native','views_mean','views_half','views_robust','views_strict']:
            print(e,arm,compare(main,arm,'raw_native',e))
        print(e,'premium vs mean',compare(main,'views_robust','views_mean',e))
    for k in ['views_robust','raw_native']:
        print('shift control',k,compare(null,k,'raw_native',1.05))
        print('rejections',Counter(reason.split('(')[0] for d in main for reason in get(d,k)['reasons']))
