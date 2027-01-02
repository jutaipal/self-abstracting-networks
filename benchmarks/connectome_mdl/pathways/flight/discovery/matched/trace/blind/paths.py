"""Compare frozen graph-only two-tier proposals with references. Never expand from a supplied candidate."""
import pandas as pd,numpy as np,json,sys,hashlib,itertools
from pathlib import Path
from recover import factors,short,candidates,label,matrix

def evaluate(base,work,scores,out):
    ids=np.load(work/'lookup.npy');idx=pd.Index(ids)
    b=pd.read_feather(base/'body-ann.feather',columns=['bodyId','instance']).set_index('bodyId').loc[ids]
    z=pd.read_csv(out/'links.csv')
    graph=matrix(work/'masked.npz').tocsc();m=factors(graph)
    info=json.loads((scores/'walk.json').read_text())
    g=np.load(scores/'retrieval.npz');h=np.load(scores/'secondary.npz')
    for k,v in g.items():assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==info['digest'][k]
    assert np.array_equal(g['parents'],h['units'])
    y={int(v):j for j,v in enumerate(g['outputs'])}
    x={int(v):j for j,v in enumerate(h['units'])}
    pts=idx.get_indexer(z.post.unique())
    best=next(t for t in candidates()[1] if label(t)==info['term'])
    ff=next(t for t in candidates()[1] if label(t)=='FF')
    # Independent re-evaluation of reference columns and matched feedforward controls.
    chk=short(graph,best,m,pts)
    baseline=short(graph,ff,m,pts)
    lookup={q:j for j,q in enumerate(pts)}
    def rank(v,a):
        i=np.flatnonzero(v==a)
        return int(i[0]+1) if len(i) else 101
    rows=[]
    for r in z.itertuples():
        a=idx.get_loc(r.pre);q=idx.get_loc(r.post)
        v=(g['top'][y[q]] if r.stage==1 else (h['top'][x[q]] if q in x else None))
        if v is not None:assert np.array_equal(v,chk[lookup[q]])
        rows.append([r.pattern,r.stage,r.pre,r.post,r.sender,r.recipient,r.contacts,rank(v,a) if v is not None else 101,
                     rank(baseline[lookup[q]],a),r['rank'] if isinstance(r,dict) else r.rank])
    t=pd.DataFrame(rows,columns='pattern stage pre post sender recipient contacts reverse_rank FF_rank sender_given'.split())
    t.to_csv(out/'reverse.csv',index=False)
    info['parents']=len(x);info['secondary_hash']=hashlib.sha256(np.ascontiguousarray(h['top']).tobytes()).hexdigest()
    info['first_proposals']=int((g['top'][:,:20]>=0).sum());info['second_proposals']=int((h['top'][:,:20]>=0).sum())
    info['summary']={}
    for name,p in t.groupby('pattern'):
        a=p[p.stage.eq(0)];c=p[p.stage.eq(1)]
        links=a.merge(c,left_on='post',right_on='pre',suffixes=('_in','_out'))
        links.to_csv(out/(name+'_paths.csv'),index=False)
        info['summary'][name]=dict(entered=len(c),first=[int(c.reverse_rank.le(k).sum()) for k in (20,100)],
           base=[int(c.FF_rank.le(k).sum()) for k in (20,100)],chains=len(links),
           blind_chains=int((links.reverse_rank_in.le(20)&links.reverse_rank_out.le(20)).sum()),
           blind_chains_100in=int((links.reverse_rank_in.le(100)&links.reverse_rank_out.le(20)).sum()),
           base_chains=int((links.FF_rank_in.le(20)&links.FF_rank_out.le(20)).sum()))
    info['primary_proposal_counts']=[int(t.loc[t.stage.eq(1),'reverse_rank'].le(k).sum()) for k in (20,100)]
    lab=idx.get_indexer(t[t.stage.eq(1)].post.unique())
    first=g['top'][[y[v] for v in lab],:20]
    details=pd.DataFrame(dict(target=np.repeat(ids[lab],20),rank=np.tile(np.arange(1,21),len(lab)),
                  sender=np.where(first.ravel()>=0,ids[first.ravel()],-1)))
    details['sender_label']=details.sender.map(b.instance);details['target_label']=details.target.map(b.instance)
    details.to_csv(out/'motor_proposals.csv',index=False)
    print(t[t.stage.eq(0)].to_string(index=False));print(info['summary'])
    (out/'walk.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':evaluate(*map(Path,sys.argv[1:]))
