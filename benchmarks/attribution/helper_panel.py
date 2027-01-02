"""Synthetic weak, rare and interacting effects. Labels and truth stay outside the learner."""
import hashlib
from pathlib import Path
import numpy as np

JASPAR="0dc530939dfba5c7183228dc0fc5c86ef01a72f0ceb48d7e548e816748cf7e01"
URL=("https://raw.githubusercontent.com/vanheeringen-lab/gimmemotifs/"
     "1811bddf39b00091b48b51a52f6dcbcb50987735/data/motif_databases/JASPAR2022_vertebrates.pfm")
NTRAIN,NVAL,NTEST=800,640,2048
STOP=NTRAIN+NVAL
N=STOP+NTEST
SPLITS=[slice(0,NTRAIN),slice(NTRAIN,STOP),slice(STOP,N)]
SUPPORT=[(0,),(1,),(2,3),(4,),(5,6)]
NAMES=['dominant','weak_single','weak_pair','rare_single','rare_pair']
CAT=1.5

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def load_bank(path):
    b=Path(path).read_bytes()
    assert hashlib.sha256(b).hexdigest()==JASPAR
    bank=[]
    for block in b.decode().split('>')[1:]:
        name,*lines=block.strip().splitlines()
        f=np.array([list(map(float,x.split())) for x in lines])
        if 8<=len(f)<=16:
            assert f.shape==(len(f),4)
            m=np.zeros((16,4))
            a=(16-len(f))//2
            m[a:a+len(f)]=np.log((f+.5)/(f.sum(1,keepdims=True)+2)*4)
            bank.append((name.split('_')[0],m))
    assert len(bank)>=500 and len(set(k for k,m in bank))==len(bank)
    return bank

def dna(seed,bank):
    # 500 distinct supplied motifs, two orientations at one central site in random 24-mers.
    # Calibration is disjoint from all fitted and scored observations.
    rng=np.random.default_rng([seed,731])
    selection=rng.choice(len(bank),500,replace=False)
    m=np.stack([bank[i][1] for i in selection])
    seq=rng.integers(0,4,size=(N+2048,24),dtype=np.uint8)
    keys=np.minimum(seq @ (4**np.arange(24)),(3-seq[:,::-1]) @ (4**np.arange(24)))
    assert len(np.unique(keys))==len(seq)
    x=np.eye(4)[seq[:,4:20]].reshape(len(seq),-1)
    score=np.maximum(x@m.reshape(500,-1).T,x@m[:,::-1,::-1].reshape(500,-1).T)
    # Common, weak-single, two pair members, rare single, two conjunction members.
    # The same transforms are also distributed across the 493 distractors.
    groups=np.r_[np.array([0,0,0,0,1,2,2]),rng.integers(0,3,size=493)]
    levels=np.quantile(score[:2048],[.5,.97,.84],axis=0)
    X=(score[2048:]>levels[groups,np.arange(500)]).astype(float)
    X[:,groups==0]=2*X[:,groups==0]-1.
    return X,dict(selection=selection.tolist(),seq_hash=digest(seq),
                  planted_accessions=[bank[i][0] for i in selection[:7]])

def panel(kind,seed,bank=None):
    pwm=kind.startswith('pwm')
    rng=np.random.default_rng([seed,99 if pwm else 98])
    if pwm:
        X,meta=dna(seed,bank)
    else:
        X=rng.normal(size=(N,12))
        X[:,1:4]=np.sign(X[:,1:4])
        X[:,4]=(rng.random(N)<.03)
        X[:,5:7]=(rng.random((N,2))<.16)
        X[:,7]=X[:,1]*np.where(rng.random(N)<.06,-1.,1.)
        X[:,8]=np.where(rng.random(N)<.85,X[:,4],(rng.random(N)<.03))
        X[:,9]=(rng.random(N)<.03)
        meta={}
    # Identical base rows and noise in the two masking conditions.
    beta=np.array([9. if kind=='masked' else 2.,.26,-.32,2.4,-3.2])
    noise=rng.normal(0.,.45,N)
    terms=np.column_stack([np.prod(X[:,list(j)],axis=1) for j in SUPPORT])
    y=terms@beta+noise
    rare=(terms[:,3]!=0)|(terms[:,4]!=0)
    assert rare[STOP:].any()
    null=kind.endswith('null')
    if null:
        # Shuffle within each split independently with intact input correlations.
        val_order=np.random.default_rng(seed+10007).permutation(NVAL)+NTRAIN
        nc=round(.35*NVAL)
        for ix in [SPLITS[0],val_order[:nc],val_order[nc:],SPLITS[-1]]:
            y[ix]=rng.permutation(y[ix])
    shift=None
    if not pwm and not null:
        # More frequent rare events and independently redrawn proxies at deployment.
        Z=X[STOP:].copy()
        Z[:,4]=(rng.random(NTEST)<.09)
        Z[:,5:7]=(rng.random((NTEST,2))<.3)
        Z[:,7]=rng.choice([-1.,1.],NTEST)
        Z[:,8]=(rng.random(NTEST)<.03)
        f=np.column_stack([np.prod(Z[:,list(j)],axis=1) for j in SUPPORT])
        shift=Z,f@beta+noise[STOP:],(f[:,3]!=0)|(f[:,4]!=0)
    perm=rng.permutation(X.shape[1])
    meta.update(kind=kind,seed=seed,perm=perm.tolist(),x_hash=digest(X),y_hash=digest(y),
                rare_counts=[int(rare[z].sum()) for z in SPLITS],beta=beta.tolist())
    return X,y,rare,perm,shift,meta

def train_screen(X,y):
    # No knowledge of the planted coordinates. Remove the strongest linear component
    # before ranking the others. Screen is repeated and billed to each strategy.
    if X.shape[1]<=12:
        return np.arange(X.shape[1])
    Z=X-X.mean(0)
    Z/=np.maximum(np.linalg.norm(Z,axis=0),1e-10)
    yc=y-y.mean()
    score=Z.T@yc
    j=int(np.argmax(np.abs(score)))
    residual=yc-Z[:,j]*score[j]
    other=np.abs(Z.T@residual)
    other[j]=-1.
    return np.sort(np.r_[j,np.argsort(-other,kind='stable')[:11]])
