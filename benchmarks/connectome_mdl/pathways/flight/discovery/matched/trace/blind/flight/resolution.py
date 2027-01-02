"""Exhaustive idealised experiment design. Binary path signatures are not recorded physiology."""
from pathlib import Path
import numpy as np,pandas as pd,itertools,sys
from inputs import save
from design import policy
def run(out):
    d=pd.read_csv(out/'supported.csv')
    base=pd.get_dummies(d.arm,dtype=int)
    # One channel is a tagged left member of one bilateral type. Complementary right
    # channels are redundant given the three endpoint totals in this restricted set.
    tags={}
    for k in ['first','mid','last']:
        for name,v in d.groupby(k+'_type'):
            left=d[k+'_type'].eq(name)&d[k+'_label'].str.endswith('_L')
            assert 2*int(left.sum())==len(v)
            tags[name+' L']=left.to_numpy(int)
    def rank(a):return int(np.linalg.matrix_rank(a))
    obs=np.column_stack(list(tags.values()))
    base_matrix=base.values
    single=np.c_[base_matrix,obs]
    first=list(tags)
    for i,j in itertools.combinations(first,2):
        t=tags[i]*tags[j]
        if np.any(t) and rank(np.c_[single,t])>rank(single):
            tags[i+' AND '+j]=t
    def solve(menu,identify):
        for k in range(len(menu)+1):
            ok=[]
            for c in itertools.combinations(menu,k):
                arr=np.column_stack([base_matrix]+[tags[i] for i in c])
                if (len(np.unique(arr,axis=0)) if identify else rank(arr))==len(d):ok.append(c)
            if ok:return dict(minimum=k,panels=ok)
        return None
    one=solve(first,True);mix=solve(list(tags),False)
    assert len(d)==8 and rank(base_matrix)==3 and rank(single)==7
    assert solve(first,False) is None
    assert mix['minimum']==len(d)-rank(base_matrix)
    a=np.column_stack([base_matrix]+[tags[k] for k in mix['panels'][0]])
    assert abs(round(np.linalg.det(a)))==1
    gen=np.random.default_rng(270723)
    truth=gen.normal(size=(8,100));err=float(abs(np.linalg.solve(a,a@truth)-truth).max());assert err<1e-12
    # Opposing 2 x 2 flow patterns at DNa10 have the same side totals.
    null=(np.where(d.mid_label.str.endswith('_L'),1,-1)*np.where(d.last_label.str.endswith('_L'),1,-1)*d.arm.eq('i2').astype(int)).values
    assert (single.T@null==0).all() and (a.T@null!=0).any()
    # Identify which path is active, conditional on a known endpoint type.
    plans={}
    for kind,idx in d.groupby('arm').groups.items():
        plans[kind]=policy(obs[idx],first)
    report=dict(single_active=one,mixtures=mix,rank_singles=rank(single),ambiguity=null,
            recovery_error=err,seed=270723,conditional=plans)
    print(one['minimum'],one['panels'][:1],mix['panels'][:1],[(k,q['adaptive']) for k,q in plans.items()])
    save(out/'resolution.json',report)
    pd.concat([d[['first_label','mid_label','last_label']],base,pd.DataFrame(tags)],axis=1).to_csv(out/'ideal_channels.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
