"""SAN adapter, exact writer, independent scalar model and held-dose specialist."""

import os
from pathlib import Path
import sys
from types import ModuleType

for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env_name] = "1"
sys.dont_write_bytecode = True

# Preserve local source files. Avoid the optional dependencies that the full
# repository imports through its unrelated package initializers.
root = Path.cwd()
if not (root / "san/hasa/urhasa/arithmetic.py").is_file():
    raise SystemExit("Run from the pinned SAN research root.")
for subdir in ("san", "san/hasa", "san/visionary", "san/core", "san/asa",
               "san/session", "san/advisers", "san/guards", "san/eval"):
    name = subdir.replace("/", ".")
    namespace = ModuleType(name)
    namespace.__path__ = [str(root / subdir)]
    namespace.__package__ = name
    sys.modules[name] = namespace
    if "." in name:
        parent,child = name.rsplit(".",1)
        setattr(sys.modules[parent],child,namespace)

import numpy as np
from san.hasa.urhasa import UrHASA, Language, Op
from san.hasa.urhasa.arithmetic import POLAR, generators
from san.hasa.types import MissionSpec, PillarProposal
from san.hasa.orchestrator import HASAOrchestrator
from san.visionary.semantic_composer import SemanticComposer

# Source operation is a three-port log-exposure index, not the target expression.
# A single formal search learns an implementation in the restricted polar vocabulary.
# The candidate family and its physical coordinates are supplied hypotheses.
def index(x,b,t):
    return x+b*t

def bridge():
    # Factor search into two binary operations to keep exact search cheap.
    from san.hasa.urhasa.arithmetic import ARITHMETIC
    return UrHASA.fit(ARITHMETIC,POLAR,symbols=generators,max_ops=5,budget=60000).require_total()

DOSE=np.tile(np.arange(4),2)
TIME=np.repeat(np.array([24,72]),4)
BETAS=[0.,.25,.5,1.,2.]
COLUMNS=["dose","b025","b05","unit","b2"]
def languages():
    pair=bridge()
    expr=('add',0,('mul',1,2))
    polar=pair.forward.write(expr)
    back=pair.backward.write(polar)
    args=generators(3)
    assert pair.backward.target.evaluate(back,*args)==index(*args)
    coords={}
    x=DOSE.astype(float)
    t=np.log10(TIME/24)
    for name,b in zip(COLUMNS+['reverse'],BETAS+[-1.],strict=True):
        written=POLAR.evaluate(polar,x,b,t)
        np.testing.assert_allclose(written,index(x,b,t),rtol=0,atol=1e-14)
        coords[name]=(written[:,None]/.85)
    coords['time']=np.log(TIME[:,None]/24)/np.log(3.)
    coords['two']=np.column_stack([coords['dose'],coords['time']])
    return coords,dict(source=expr,polar=polar,back=back,writer_bits=len(pair.forward.encode()),
                       shifts=BETAS,coordinates={k:v.ravel().tolist() for k,v in coords.items()})

def predict(A,train,test,coords,ridge=.25):
    # A is compound x TRAINING condition x gene only. No test labels here.
    assert not set(train)&set(test) and len(train)==A.shape[1]
    out={}
    for k,v in coords.items():
        dist=v[:,None,:]-v[None,:,:]
        K=np.exp(-.5*np.sum(dist**2,axis=2))
        B=np.linalg.solve(K[np.ix_(train,train)]+ridge*np.eye(len(train)),K[np.ix_(train,test)])
        out[k]=np.einsum("st,csg->ctg",B,A,optimize=True)
    out["zero"]=np.zeros_like(out["dose"])
    return out


class ShiftWorker:
    """Single H-ASA specialist. X columns are inner out-of-fold predictions.
    The last feature is the 2D prediction. Confirm outcomes stay in the gate.
    """
    role="2A_symbolic_asa"
    def __init__(self,groups,seed):
        self.groups=groups
        self.seed=seed

    def run(self,X_train,y_train,X_screen,y_screen,X_confirm,*,cycle_idx):
        loss=np.mean((X_screen[:,:len(BETAS)]-y_screen[:,None])**2,axis=0)
        self.loss=loss
        self.j=int(loss.argmin())
        b=X_train[:,self.j]
        # The model is trained only on the donor partition. SC groups by compound.
        self.sc=SemanticComposer().compose_numeric(
            (X_train[:,-1]-b)[:,None],y_train,base_pred=b,
            feature_names=["separate_time_minus_clock"],groups=self.groups,seed=self.seed)
        base=X_screen[:,self.j]
        alt=self.apply(X_screen)
        self.use=bool(self.sc.base_injection_accepted_ and
                      np.mean((y_screen-alt)**2)<np.mean((y_screen-base)**2))
        def f(X):
            return self.apply(X) if self.use else X[:,self.j]
        return PillarProposal(name="clock_SC" if self.use else "clock",role=self.role,
            pred_screen=f(X_screen),pred_confirm=f(X_confirm),predictor_fn=f,
            struct_bits=4.,n_params=3 if self.use else 0,n_candidates_searched=2*len(BETAS))

    def apply(self,X):
        b=X[:,self.j]
        return self.sc.predict((X[:,-1]-b)[:,None],base_pred=b).mean.ravel()


def matrix(pred):
    return np.column_stack([pred[n].ravel() for n in COLUMNS+["two"]])


def nested(A,train,test,coords,seed):
    # Inner LO-dose predictions are features. No test dose, no target replicate.
    result=predict(A,train,test,coords)
    indoses=sorted(set(DOSE[train]))
    inner=[]; y=[]
    for k in indoses:
        target=DOSE[train]==k
        inner.append(predict(A[:,~target],train[~target],train[target],coords))
        y.append(A[:,target])
    inputs=matrix({name:np.concatenate([o[name] for o in inner],axis=1) for name in inner[0]})
    G=len(A)
    Y=np.concatenate(y,axis=1).reshape(G,-1)
    X=inputs.reshape(G,Y.shape[1],-1)
    fold=np.random.default_rng(37193).permutation(G)%5
    trace=[]
    for k in ["chosen","sc","gated"]:
        result[k]=np.empty_like(result["dose"])
    for i in range(5):
        test_ids=(fold==i)
        masks=[((fold-i)%5>=3),(fold==(i+1)%5),(fold==(i+2)%5)]
        assert np.all(np.sum([*masks,test_ids],axis=0)==1)
        def split(mask):
            return X[mask].reshape(-1,X.shape[-1]),Y[mask].ravel(),np.repeat(np.flatnonzero(mask),Y.shape[1])
        x0,y0,g0=split(masks[0]);x1,y1,g1=split(masks[1]);x2,y2,g2=split(masks[2])
        worker=ShiftWorker(g0,seed+int(i))
        engine=HASAOrchestrator(MissionSpec("clock","held-dose prediction",primary_metric="mse"),
            X_train=x0,y_train=y0,X_screen=x1,y_screen=y1,X_confirm=x2,y_confirm=y2,
            groups_screen=g1,groups_confirm=g2,asa_worker=worker)
        rep=engine.run(max_cycles=1)
        ch=result[COLUMNS[worker.j]][test_ids]
        alt=worker.apply(matrix({a:result[a][test_ids] for a in COLUMNS+["two"]})).reshape(ch.shape)
        result["chosen"][test_ids]=ch
        result["sc"][test_ids]=alt
        result["gated"][test_ids]=(alt if worker.use else ch) if rep.champion_name else result['dose'][test_ids]
        trace.append(dict(fold=i,selected=BETAS[worker.j],screen=worker.loss.tolist(),
                  target_indices=np.flatnonzero(test_ids).tolist(),
                  injector_accepted=bool(worker.sc.base_injection_accepted_),use=worker.use,
                  champion=rep.champion_name,reasons=list(rep.evaluations[0].rejection_reasons)))
    return result,trace
