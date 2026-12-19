import ctypes as ct,itertools,sys
from functools import lru_cache
from pathlib import Path
import numpy as np,pandas as pd,networkx as nx
from autoseed_graph import fastmotifs as fm
from source import circuit
from train import mask
lib=ct.CDLL('./count.so')
P=np.ctypeslib.ndpointer
lib.tally.argtypes=[ct.c_int,ct.c_int,P(np.int32,flags='C_CONTIGUOUS'),P(np.int32,flags='C_CONTIGUOUS'),P(np.int64,flags='C_CONTIGUOUS')]
lib.tally.restype=None
def triad(k):
    return nx.algorithms.triads.triad_type(nx.from_numpy_array(np.array(k[1]).reshape(3,3),create_using=nx.DiGraph))
types=['021D','021U','021C','111D','111U','030T','030C','201','120D','120U','120C','210','300']
names=types+['mutual','bifan','share2','share3','share5','share1','shortcut','cycle']
lookup=np.zeros((64,13),np.int64)
for i in range(64):
    a=np.zeros((3,3),np.int8)
    for k,(u,v) in enumerate([(0,1),(1,0),(0,2),(2,0),(1,2),(2,1)]): a[u,v]=(i>>k)&1
    name=triad((None,a.ravel()))
    if name in types:lookup[i,types.index(name)]=1
def tally(n,s,t):
    r=np.zeros(72,np.int64)
    lib.tally(n,len(s),s,t,r)
    return np.r_[r[:64]@lookup,r[64:]]
def edges(a):return tuple(np.ascontiguousarray(v,np.int32) for v in np.nonzero(a))
def run(animal,level,source,seed,cut,a,lab,side,kind,draws):
    tag=f'{animal}_{level}_{source}_{seed}_{cut}_{kind}'
    file=Path('tables/'+tag+'.tsv')
    if file.exists():return
    n=len(a)
    s,t=edges(a)
    m=len(s)
    obs=tally(n,s,t)
    G=nx.from_numpy_array(a,create_using=nx.DiGraph)
    nx.set_node_attributes(G,'x','label')
    assert not a.diagonal().any()
    if kind=='degree' and n<1000:
        counts,_=fm.count_fragments(G,3,threads=1)
        assert {triad(k):v for k,v in counts.items()}=={k:v for k,v in zip(types,obs) if v}
    if kind=='recip':
        sa,sb=edges(a&~a.T)
        pa,pb=edges(np.triu(a&a.T))
    else:
        group=None
        if kind=='class':group=lambda u,v,d:(lab[u],lab[v])
        if kind=='side':group=lambda u,v,d:(side[u],side[v])
        if kind=='both':group=lambda u,v,d:(lab[u],lab[v],side[u],side[v])
        gof,order,start=fm._groups(G,list(G.edges),group,None)
    rows=[]
    for j in range(draws):
        rs=fm._seed64([733,seed,n,m,j,cut,ord(kind[0])])
        if kind=='recip':
            u,v,b,c=sa.copy(),sb.copy(),pa.copy(),pb.copy()
            acc=fm._L.null_reciprocal(len(u),u,v,len(b),b,c,15,rs)
            x,y=np.r_[u,b,c],np.r_[v,c,b]
        else:
            x,y=s.copy(),t.copy()
            acc=fm._L.null_directed(m,x,y,gof,order,start,15*m,rs)
        assert not np.any(x==y) and np.count_nonzero(np.bincount(x*n+y))==m
        assert np.array_equal(np.bincount(x),np.bincount(s)) and np.array_equal(np.bincount(y),np.bincount(t))
        if kind=='recip':
            z=np.zeros_like(a); z[x,y]=True
            assert np.array_equal((z&z.T).sum(0),(a&a.T).sum(0))
        if kind in ['class','both']:assert np.array_equal(lab[t],lab[y])
        if kind in ['side','both']:assert np.array_equal(side[t],side[y])
        rows.append([acc,*tally(n,x,y)])
    frame=pd.DataFrame([[0,*obs]]+rows,columns=['accepted']+names)
    frame.to_csv(file,sep='\t',index=False)
    print(tag,n,m,'bifan',obs[14],round(frame.bifan[1:].mean(),2),flush=True)
def biology():
    for animal,level in itertools.product(['worm','fly'],['early','higher']):
        mat,lab,side=circuit(animal,level)
        for kind in ['degree','recip','side']+(['class','both'] if animal=='fly' else []):
            run(animal,level,'bio',0,1,mat>=1,lab,side,kind,199 if kind=='degree' else 99)
    for animal,levels in [('worm',['whole','inclusiveS','inclusiveI','motor','early','higher']),('fly',['relay','core','lateral','early','higher','whole'])]:
        for level in levels:
            mat,lab,side=circuit(animal,level)
            for cut in ([2,3] if level in ['early','higher'] else [1]):
                run(animal,level,'bio',0,cut,mat>=cut,lab,side,'degree',49 if len(mat)<1000 else 24)
def ann(animal,seed):
    f=np.load('models/%s%d.npz'%(animal,seed))
    for j,level in enumerate(['early','higher']):
        mat,lab,side=circuit(animal,level)
        for source,key in [('trained',level),('init','initial'+str(j+1))]:
            for cut in ([1,3] if source=='trained' else [1]):
                a=mask(f[key],int((mat>=cut).sum()))
                for kind in (['degree','recip'] if cut==1 and source=='trained' else ['degree']):
                    run(animal,level,source,seed,cut,a,lab,side,kind,39 if cut==1 and source=='trained' else 19)
if __name__=='__main__':
    if len(sys.argv)==1:biology()
    else:ann(sys.argv[1],int(sys.argv[2]))
