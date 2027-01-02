"""Reverse retrieval without a supplied source. Analysis performed after first discovery."""
import sys,hashlib,json,numpy as np
from scipy import sparse as sp
from pathlib import Path
from engine import formal
from san.hasa.urhasa import Language,Op,Writer,learn
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.abstract import Code
from san.hasa.urhasa.terms import evaluate,extend

def matrix(path):
    g=np.load(path);n=int(g['n'])
    return sp.csr_matrix((g['w'].astype(float),(g['i'],g['j'])),shape=(n,n))

def factors(A):
    def column(W):
        return (W@sp.diags(1/np.maximum(W.T@np.ones(W.shape[0]),1))).tocsc()
    return {'F':column(A),'B':column(A.T)}

def candidates():
    data=[]
    target=formal(dict(F=(1,None),B=(1,None)),data)
    got,n,stop=_search(1,[(0,)],[(('other',0),)],target.ops,3,100)
    assert n==len(data)==14 and not stop and not got
    return target,data[2:]
def label(t):
    return '' if t==0 else t[0]+label(t[1])
def apply(t,m,x):
    if t==0:return x
    return m[t[0]]@apply(t[1],m,x)
def columns(n,target):
    return sp.csc_matrix((np.ones(len(target)),(target,np.arange(len(target)))),shape=(n,len(target)))

def missing(P,A,targets,k=100):
    # Exclude known targets and self, omit unsupported zero scores.
    ans=np.full((len(targets),k),-1,np.int32)
    for j,q in enumerate(targets):
        sl=slice(P.indptr[j],P.indptr[j+1])
        u=P.indices[sl];weights=P.data[sl]
        seen=A.indices[A.indptr[q]:A.indptr[q+1]]
        ok=(u!=q)&~np.isin(u,seen)&(weights>0)
        u=u[ok];weights=weights[ok]
        if len(u)>k:
            minimum=np.partition(weights,-k)[-k];sel=weights>=minimum
            u=u[sel];weights=weights[sel]
        top=u[np.lexsort((u,-weights))[:k]]
        ans[j,:len(top)]=top
    return ans
def hits(top,y):
    ok=np.zeros_like(top,dtype=bool)
    for j in range(len(top)):
        ok[j]=np.isin(top[j],y.indices[y.indptr[j]:y.indptr[j+1]])
    return [int(ok[:,:k].sum()) for k in (20,100)]
def short(A,t,m,targets):
    chunks=[]
    for j in range(0,len(targets),40):
        parts=targets[j:j+40]
        P=apply(t,m,columns(A.shape[0],parts)).tocsc()
        chunks.append(missing(P,A,parts))
    return np.vstack(chunks)
def run(work,scores):
    A=matrix(work/'masked.npz').tocsc();n=A.shape[0]
    rng=np.random.default_rng(270706)
    g=np.load(scores/'groups_masked.npz')
    pool=g['rows'][~np.isin(g['partition'],g['keep'])]
    outputs=g['rows'][np.isin(g['partition'],g['keep'])]
    # Targets come from separate, small terminal clusters. Draw one cell per cluster.
    size=np.diff(A.indptr)
    sample=rng.permutation(np.flatnonzero(~np.isin(g['partition'],g['keep'])&(size[g['rows']]>=10)))
    _,idx=np.unique(g['partition'][sample],return_index=True)
    chosen=g['rows'][sample[np.sort(idx)[:160]]]
    val,test=np.split(chosen,2)
    assert len(chosen)==160 and not np.isin(chosen,outputs).any()
    ii,jj=A.nonzero()
    drop=(np.isin(jj,chosen)&(rng.random(len(jj))<.2))
    mask=sp.csc_matrix((np.ones(drop.sum(),bool),(ii[drop],jj[drop])),shape=A.shape)
    Y=A.multiply(mask.maximum(mask.T)).tocsc()
    D=(A-Y).tocsc();assert D.multiply(Y.T).nnz==0
    m=factors(D);language,terms=candidates()
    validation={label(t):hits(short(D,t,m,val),Y[:,val]) for t in terms}
    best=min(terms,key=lambda t:(-validation[label(t)][0],len(Code(language).term(t,1)),label(t)))
    source=Language('retrieval',(Op('rank',1,lambda x:evaluate(best,(x,),{o.name:o for o in language.ops})),))
    symbols=lambda n:tuple(range(n))
    wr=learn(source,language,symbols=symbols,max_ops=3,budget=100,rounds=4)
    assert not wr.missing
    wd=Writer.decode(wr.encode(),source,language,symbols=symbols)
    assert wd.write(('rank',0))==best
    env=extend(Language('numeric',tuple(Op(k,1,lambda x,M=M:M@x) for k,M in m.items())),wd.program.definitions)
    x=columns(n,test[:8])
    assert (evaluate(wd.program.rules[0],(x,),env)-apply(best,m,x)).nnz==0
    ff=next(t for t in terms if label(t)=='FF')
    record=dict(seed=270706,validation=validation,term=label(best),writer=wr.encode(),nval=Y[:,val].nnz,ntest=Y[:,test].nnz,
                test=hits(short(D,best,m,test),Y[:,test]),forward=hits(short(D,ff,m,test),Y[:,test]),outputs=len(outputs))
    print(record,flush=True)
    # During retrieval the original 41 missing links remain absent.
    m=factors(A)
    top=short(A,best,m,outputs)
    parents=np.unique(top[:,:20]);parents=parents[parents>=0]
    print('candidate senders',len(parents),flush=True)
    # Freeze all second-tier candidates; compute the same function on demand for scoring.
    np.savez(scores/'retrieval.npz',val=val,test=test,outputs=outputs,top=top,parents=parents)
    record['digest']={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in np.load(scores/'retrieval.npz').items()}
    (scores/'walk.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
