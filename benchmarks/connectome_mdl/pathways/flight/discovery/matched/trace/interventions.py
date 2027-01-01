"""Four explicit paths through the two strongest bilateral DN families. No fitted physiology."""
import sys,itertools,json
from pathlib import Path
from inspect_flight import PAIR
from san.hasa.urhasa import Schema,NoisyLanguage,Probe
from inputs import save
import numpy as np,pandas as pd

def logical(B):
    # Given a response with neither and both inputs, reveal the two single-source cells.
    left=Schema((0,1),{'response':2});right=Schema((0,1),{'or':2,'and':2})
    rows=[(n,p,y) for p in itertools.product([0,1],repeat=2) for n,y in [('and',min(p)),('or',max(p))]]
    t=NoisyLanguage.fit([('response',(0,0),0),('response',(1,1),1)],rows,
                    left=left,right=right,anchors=[(0,0),(1,1)],arities=(2,))
    menu=[Probe('left','response',p) for p in [(1,0),(0,1)]]
    plan=t.plan(2,menu);assert plan.worst_cost==2 and t.world_count==4
    states=[]
    for a,b in itertools.product([0,1],repeat=2):
        node=plan;q=t;trace=[q.world_count]
        while node.experiment:
            p=node.experiment;v=p.args[0]*a+p.args[1]*b
            node=node.after(v);q=q.observe(p,v);trace.append(q.world_count)
        assert trace==[4,2,1];states.append(trace)
    # Fixed 30-contact threshold on pooled bilateral structural signatures.
    counts=B[:,:2].sum(1),B[:,2:].sum(1)
    reveal=[]
    for i,(a,b) in enumerate(zip(*counts)):
        if a+b<30:continue
        state=t
        for probe,val in zip(menu,[a,b]):state=state.observe(probe,int(val>=30))
        assert state.world_count==1
        reveal.append(dict(output=i,raw=[int(a),int(b)],code=[int(a>=30),int(b>=30)]))
    return dict(needed=plan.worst_cost,worlds=states,threshold=30,raw_checks=reveal)

def run(root,out):
    survey=pd.read_csv(out/'survey.csv')
    hits=survey[survey.score>=20]
    assert len(hits)==4
    classes=list(hits.branch.unique());assert classes==['DNa10','DNp26']
    ids=[hits[hits.instance.eq(k+'_'+s)].bodyId.item() for k in classes for s in ['L','R']]
    a=pd.read_parquet(root/'edges.parquet')
    d=pd.read_feather(root/'body-ann.feather',columns=['bodyId','instance','type']).set_index('bodyId')
    S=['LPT27_L','LPT27_R','LPT49_L','LPT49_R']
    pre=[int(d.index[d.instance==k][0]) for k in S]
    post=sum((PAIR[k] for k in ('b3','i1','i2')),[])
    channels=[k+s for k in ('b3','i1','i2') for s in 'LR']
    def block(src,dst):
        r=a[a.pre.isin(src)&a.post.isin(dst)]
        v=r.pivot(index='post',columns='pre',values='n').reindex(index=dst,columns=src).fillna(0).values
        total=a[a.post.isin(dst)].groupby('post').n.sum().loc[dst].values
        return v,v/total[:,None]
    A,X=block(pre,ids);B,Y=block(ids,post)
    logic=logical(B)
    S+=['LPT27_both','LPT49_both']
    stim=np.vstack((np.eye(4),np.kron(np.eye(2),np.ones(2))))
    # dy = B diag(g) A x. Each row of the unrolled map measures one scalar.
    D=(stim@X.T)[:,None,:]*Y[None,:,:]
    norm=np.linalg.norm(D.reshape(-1,4),axis=0);Z=D/norm
    panels=[];chosen={}
    for p,r in [(1,4),(2,2),(4,1),(1,6),(2,4),(2,6),(6,6)]:
        options=[]
        for u in itertools.combinations(range(6),p):
            for v in itertools.combinations(range(6),r):
                G=Z[list(u)][:,list(v)].reshape(-1,4)
                s=np.linalg.svd(G,compute_uv=False)
                options.append((float(s[-1]),u,v,s))
        vmin,u,v,s=max(options,key=lambda z:z[0]);key=f'{p}x{r}'
        panels.append(dict(key=key,sigma=vmin,count=len(options),full_rank=sum(t[0]>1e-10 for t in options),
             drive=[S[i] for i in u],motor=[channels[i] for i in v],condition=float(s[0]/vmin) if vmin>1e-10 else None))
        if vmin>1e-10:chosen[key]=[6*i+j for i in u for j in v]
    # Held-out simulated gains. Queries are fixed before draws and fit only selected cells.
    z=Z.reshape(-1,4);seeds=[270646,270647,270648]
    scores=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);n=512
        g=rng.normal(size=(n,4));clean=g@z.T
        noise=rng.normal(size=clean.shape)*np.sqrt(np.mean(clean**2))*.01
        for key,ix in chosen.items():
            mat=z[ix];ref=clean[:,ix]+noise[:,ix]
            inv=np.linalg.pinv(mat)
            est=ref@inv.T
            np.testing.assert_allclose(clean[:,ix]@inv.T,g,rtol=0,atol=1e-10)
            shuffled=ref[:,::-1]@inv.T
            masked=np.setdiff1d(np.arange(36),ix)
            def err(G):return np.linalg.norm(G-g)/np.linalg.norm(g)
            rec=dict(seed=seed,key=key,gain_error=err(est),reversed_readings=err(shuffled),
                     abs99=np.quantile(abs(est-g),.99),worst=np.max(abs(est-g)))
            if len(masked):
                y=clean[:,masked]
                rec['masked_error']=np.linalg.norm(est@z[masked].T-y)/np.linalg.norm(y)
            scores.append(rec)
    # Independent signed 6-axis gain identification proof check with hidden coefficients.
    rng=np.random.default_rng(270649)
    C=rng.normal(size=(12,6));P=rng.normal(size=(6,12));T=P@C
    Q=np.linalg.qr(rng.normal(size=(12,12)))[0]
    np.testing.assert_allclose(P@Q.T@Q@C,T,atol=1e-10)
    alias=[]
    for k in range(6):
        alt=C.copy();alt[:,k]+=rng.normal(size=12)
        gap=P@alt-T
        assert np.linalg.norm(np.delete(gap,k,axis=1))<1e-10 and np.linalg.norm(gap[:,k])>0
        alias.append(float(np.linalg.norm(gap[:,k])))
    G=np.vstack((np.eye(6),-np.eye(6)))
    np.testing.assert_allclose((np.linalg.pinv(G)@(G@T.T)).T,T,atol=1e-10)
    result=dict(paths=ids,path_labels=d.loc[ids].instance.values,pre=pre,post=post,drives=S,outputs=channels,
        direct_A=A,direct_B=B,afferent_A=X,afferent_B=Y,scales=norm,panels=panels,logic=logic,simulation=scores,
        six_missing_column_gap=alias,rank_C=int(np.linalg.matrix_rank(C)),rank_P=int(np.linalg.matrix_rank(P)))
    save(out/'interventions.json',result)
    print(A,B,logic)
    for item in panels:print(item)
    print(pd.DataFrame(scores).groupby('key')[['gain_error','masked_error','reversed_readings']].mean().round(4))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
