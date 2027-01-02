"""Offline diagnostic. Exhaust all nonempty masks and predicates for one parent."""
from shared_trial import *
from collections import Counter

def benchmark():
    name,(x,y,parts,u,g),cols,h=next(t for t in sources(sys.argv[1]) if t[0]=='txhousing')
    tr,va,sc,cf,te=parts
    z=Layer1(x,tr).evaluate(VIEWS['raw'])
    s=SANSession(z[tr],y[tr],z[va],y[va],seed=41213,val_groups=g[va],task='regression',
          budget=SessionBudget(max_total_candidates=4,max_rounds=1),strategy={'univariate_nl_corr_floor':0.})
    p=SymbolicASAWorker(s,rounds_per_dispatch=1,warm_start_max_features=8).run(
           z[tr],y[tr],z[sc],y[sc],z[cf],cycle_idx=1)
    d=json.load(open('joint/txhousing_41213_0.json'))
    assert [a.feature_id for a in s.active_features]==d['rows'][0]['terms']
    n=len(s.active_features)
    rows=[d['rows'][0]]
    con=contrasts(s,z[tr],z[sc])
    th=np.median(x[tr],0)
    for mask in range(1,1<<n):
        for k in range(8):
            for mode in ['low','high','mute']:
                if k and mode=='mute':continue
                op=Group(mask,k,mode)
                pred=op.apply(x[sc],th,p.pred_screen,con)
                rows.append(dict(word=op.encode(n),base=s._model_bits(s.active_features)+rice(y[sc],pred,u),
                     count=mask.bit_count(),screen=float(np.mean((pred-y[sc])**2)**.5)))
    e=1.05*rows[0]['screen']
    pool=[i for i,r in enumerate(rows) if not i or r['count']>=2]
    best=select(rows,pool,e,'shared')
    paid=d['rows'][d['plans']['1.05_shared']]
    assert any((r['base'],r['word'])==(paid['base'],paid['word']) for r in rows)
    r=rows[best]
    op=Group.decode(r['word'],n)
    pred=p.predictor_fn(z[te])
    if op:pred=op.apply(x[te],th,pred,contrasts(s,z[tr],z[te]))
    print('oracle',len(pool),r['word'],r['base']+len(r['word']),r['screen'],np.mean((pred-y[te])**2)**.5)
    print('bounded',paid['word'],paid['base']+len(paid['word']),paid['screen'],paid['test'])
    Path('oracle.json').write_text(json.dumps(rows)+'\n')

def fixed():
    for folder in ['joint','cities']:
        for rot in ([0,1] if folder=='joint' else [0]):
            files=Path(folder).glob(f'*_{rot}.json' if folder=='joint' else '*.json')
            c=Counter()
            for path in sorted(files):
                d=json.load(open(path))
                answers={}
                for mode in ['native','individual','shared','repeat']:
                    ids=d['pools'][mode]
                    if len(ids)==7:
                        ids=d['pools']['native']
                        c['fallback_'+mode]+=1
                    assert 24*min(8,len(ids))==192
                    assert len(ids) in [8,31]
                    i=select(d['rows'],ids,1.05*d['rows'][0]['screen'],mode)
                    answers[mode]=d['rows'][i]
                    c['accepted_'+mode]+=answers[mode]['accepted']
                for mode in ['native','individual','repeat']:
                    a,b=answers['shared']['test'],answers[mode]['test']
                    c[mode+('_win' if a<b else '_loss' if a>b else '_tie')]+=1
            print(folder,rot,dict(c))
if __name__=='__main__':
    benchmark()
    fixed()
