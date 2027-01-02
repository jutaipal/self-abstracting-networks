"""Rank all anonymous vertices. No annotation dependency, no withheld IDs."""
import numpy as np,sys,json,hashlib,math
from pathlib import Path
from scipy import sparse as sp
from engine import formal
from san.hasa.urhasa import Language,Op,Writer,learn
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.abstract import Code
from san.hasa.urhasa.terms import evaluate,extend
OPS={'low':(2,np.minimum),'geo':(2,lambda x,y:np.sqrt(x*y)),'avg':(2,lambda x,y:.5*(x+y))}
ENV={k:Op(k,n,fn) for k,(n,fn) in OPS.items()}
K=500

def terms():
    trees=[]
    ans,count,stop=_search(6,[tuple(range(6))],[(('never',0),)],formal(OPS,trees).ops,2,10000)
    assert not ans and not stop and count==len(trees)
    for t in trees:
        if type(t[1])!=int:continue
        if type(t[2])==int:
            if t[1]<3<=t[2]:yield t
        elif t[2][1]<t[2][2] and min(t[1],*t[2][1:])<3<=max(t[1],*t[2][1:]):yield t

def verify(t,args):
    target=formal(OPS)
    def rule(*x):return evaluate(t,x,{o.name:o for o in target.ops})
    source=Language('bridge',(Op('score',6,rule),))
    symbols=lambda n:tuple(range(n))
    wr=learn(source,target,symbols=symbols,max_ops=2,budget=10000,rounds=4)
    assert not wr.missing
    wd=Writer.decode(wr.encode(),source,target,symbols=symbols)
    assert wd.write(('score',0,1,2,3,4,5))==t
    env=extend(Language('numerical',tuple(ENV.values())),wd.program.definitions)
    np.testing.assert_array_equal(evaluate(wd.program.rules[0],args,env),evaluate(t,args,ENV))
    return wr.encode()

def arms(A,src,dst):
    def walk(W,s):
        total=W@np.ones(W.shape[1]);d=np.maximum(total,1)
        one=W@s.astype(float);two=W@(one/d);three=W@(two/d)
        mass=one+two/2+three/4
        return one,mass,mass/np.sqrt(d)
    return walk(A.T,src)+walk(A,dst)

def boundaries(A):
    x,y=strengths(A)
    return (y>=30)&(y>=8*x),(x>=30)&(x>=8*y)
def strengths(A):
    a=np.ones(A.shape[0])
    return A.T@a,A@a
def best(x):
    ids=np.argpartition(-x,K-1)[:K]; cutoff=x[ids].min()
    above=np.flatnonzero(x>cutoff)
    assert cutoff>0
    return np.r_[above,np.flatnonzero(x==cutoff)[:K-len(above)]]
def score(t,features):
    # Both arms must have some support even when the term is additive.
    return np.where((features[1]>0)&(features[4]>0),evaluate(t,features,ENV),0.)
def baselines(f,A):
    x,y=strengths(A)
    return dict(degree=np.sqrt(x*y),incoming=f[1],outgoing=f[4],direct=np.sqrt(f[0]*f[3]),pooled=np.sqrt(f[1]*f[4]))
def bits(n,k):
    return (math.lgamma(n+1)-math.lgamma(n-k+1)-math.lgamma(k+1))/math.log(2)
def fit(discovery,validation,src,dst):
    f=arms(discovery,src,dst)
    v=arms(validation,src,dst)
    truth=np.zeros(len(src),bool);truth[best(np.sqrt(v[1]*v[4]))]=True
    book=Code(formal(OPS));rows=[]
    for t in terms():
        a=int(truth[best(score(t,f))].sum())
        l=len(book.term(t,6))
        cost=l+math.ceil(math.log2(K+1))+math.ceil(bits(K,a))+math.ceil(bits(len(src)-K,K-a))
        rows.append((cost,l,a,t))
    _,_,_,t=min(rows)
    return t,f,rows

def run(graph,out,key,seed,threshold,ports=None):
    g=np.load(graph);n=int(g['n']);i,j,w=(g[k] for k in ('i','j','w'))
    take=w>=threshold;i,j,w=i[take],j[take],w[take].astype(float)
    A=sp.csr_matrix((w,(i,j)),shape=(n,n))
    assert A.nnz==len(w) and not A.diagonal().any()
    # A deterministic variate indexed by unordered pair, independent of other deletions.
    x=np.minimum(i,j).astype('uint64')*n+np.maximum(i,j).astype('uint64')
    x+=np.uint64(seed)*np.uint64(100000000003)
    x^=x>>30;x*=np.uint64(0xbf58476d1ce4e5b9);x^=x>>27;x*=np.uint64(0x94d049bb133111eb);x^=x>>31
    fold=np.minimum((x%4).astype(int),2)
    def split(k):
        sel=fold==k
        return sp.csr_matrix((w[sel],(i[sel],j[sel])),shape=(n,n))
    train,val=split(2),split(1)
    if ports:
        p=np.load(ports)
        fixed=p['source'],p['target']
        assert not (fixed[0]&fixed[1]).any()
    src,dst=fixed if ports else boundaries(train)
    t,f,rows=fit(train,val,src,dst)
    # Untouched third edge fraction first consulted after structural selection.
    test=split(0)
    assert sum(B.nnz for B in [train,val,test])==A.nnz
    for B,C in [(train,val),(train,test),(test,val)]:
        assert not B.multiply(C.T).nnz and not B.multiply(C).nnz
    h=arms(test,src,dst);actual=best(np.sqrt(h[1]*h[4]))
    test_scores=dict(learned=score(t,f),**baselines(f,train))
    def hits(v):
        # Never count arbitrary zero ties for a sparse direct baseline.
        z=best(v) if (v>0).sum()>=K else np.flatnonzero(v>0)
        return int(np.isin(z,actual).sum())
    src,dst=fixed if ports else boundaries(A)
    full=arms(A,src,dst);code=verify(t,full)
    x,y=strengths(A)
    scores=dict(learned=score(t,full),**baselines(full,A),train=test_scores['learned'],sin=x,sout=y)
    assert all(np.isfinite(v).all() for v in scores.values())
    ranks={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in scores.items()}
    np.savez(out/(key+'.npz'),**scores)
    info=dict(key=key,n=n,active=int((x+y>0).sum()),arcs=A.nnz,threshold=threshold,seed=seed,inputs=int(src.sum()),
              outputs=int(dst.sum()),port_mask=bool(ports),folds=[train.nnz,val.nnz,test.nnz],writer=code,
              term=t,validation_hits=min(rows)[2],test_hits={k:hits(v) for k,v in test_scores.items()},
              proxy_k=K,terms=len(rows),digest=ranks)
    with (out/(key+'.tsv')).open('w') as fp:
        fp.write('bits\tterm_bits\tvalidation_overlap\tformula\n')
        for v in sorted(rows):fp.write('%d\t%d\t%d\t%s\n'%v)
    (out/(key+'.json')).write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
    print(key,t,info['test_hits'],info['terms'],flush=True)
if __name__=='__main__':
    work,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
    for label,ports in [('graph',None),('ports',work/'ports.npz')]:
        for tag,g,s,c in [('', 'edges',270703,5),('_masked','masked',270703,5),('_seed','edges',270704,5),('_ten','edges',270703,10)]:
            run(work/(g+'.npz'),out,label+tag,s,c,ports)
