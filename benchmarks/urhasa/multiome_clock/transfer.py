"""Fit once, then freeze the residual rule. The same test can use new cell states or cohorts."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'single_cell_clock'))
from models import bridge, generators, POLAR, SemanticComposer, HASAOrchestrator, MissionSpec, PillarProposal

def writer():
    pair=bridge()
    expr=('add',0,('mul',1,2))
    f=pair.forward.write(expr)
    b=pair.backward.write(f)
    a,d,w=generators(3)
    assert pair.backward.target.evaluate(b,a,d,w)==a+d*w
    return f,dict(source=expr,transformed=f,inverse=b)

class Worker:
    role='2A_symbolic_asa'
    def __init__(self,groups,op):
        self.groups=groups
        self.op=op
    def apply(self,X):
        b=X[:,0]
        correction=self.sc.predict((X[:,1]-b)[:,None],base_pred=b).mean.ravel()-b
        y=POLAR.evaluate(self.op,b,correction,1.)
        np.testing.assert_allclose(y,b+correction,rtol=1e-11,atol=1e-12)
        return y
    def run(self,X_train,y_train,X_screen,y_screen,X_confirm,*,cycle_idx):
        self.sc=SemanticComposer().compose_numeric((X_train[:,1]-X_train[:,0])[:,None],
             y_train,base_pred=X_train[:,0],groups=self.groups,
             feature_names=['higher_rank_correction'],seed=4819)
        p=self.apply(X_screen)
        self.use=bool(self.sc.base_injection_accepted_ and np.mean((p-y_screen)**2)<
                        np.mean((X_screen[:,0]-y_screen)**2))
        self.rule=lambda x:self.apply(x) if self.use else x[:,0]
        return PillarProposal(name="compose" if self.use else "one",role=self.role,
              pred_screen=self.rule(X_screen),pred_confirm=self.rule(X_confirm),
              predictor_fn=self.rule,struct_bits=4.,n_params=3 if self.use else 0,
              n_candidates_searched=2)
    def out(self,one,full):
        x=np.column_stack([one.ravel(),full.ravel()])
        y=np.concatenate([self.apply(v) for v in np.array_split(x,1+len(x)//65536)]).reshape(one.shape)
        return {'sc':y,'gate':y if self.take else one}

def compose(packs,op):
    def unpack(seq):
        data=[];target=[];g=[]
        for j,(a,b,y) in enumerate(seq):
            # At most 256 complete nuclei per library. Group their features together.
            take=np.random.default_rng(541+j).choice(len(a),size=min(len(a),256),replace=False)
            data.append(np.column_stack([a[take].ravel(),b[take].ravel()]))
            target.append(y[take].ravel())
            g.append(np.repeat(100000*j+take,y.shape[1]))
        return np.vstack(data),np.concatenate(target),np.concatenate(g)
    X,y,g=unpack(packs[0]);S,v,h=unpack(packs[1]);C,z,k=unpack(packs[2])
    worker=Worker(g,op)
    engine=HASAOrchestrator(MissionSpec("multiome","cross-assay prediction",primary_metric="mse"),
          X_train=X,y_train=y,X_screen=S,y_screen=v,X_confirm=C,y_confirm=z,
          groups_screen=h,groups_confirm=k,asa_worker=worker)
    report=engine.run(max_cycles=1)
    worker.take=bool(worker.use and report.champion_name)
    return worker,dict(accepted=bool(worker.sc.base_injection_accepted_),screen=worker.use,
                champion=report.champion_name,applied=worker.take,reasons=report.evaluations[0].rejection_reasons,
                fit_nuclei=len(np.unique(g)),screen_nuclei=len(np.unique(h)),confirm_nuclei=len(np.unique(k)))

def train(study):
    f,graph=writer()
    tr=[0,3,5]
    X,_=study.panels('san',tr)
    R=study.centred(tr,X)
    groups=[[1,4],[2],[6]]
    assert sorted(tr+sum(groups,[]))==list(range(7))
    out=dict(graph=graph,train=tr,groups=groups)
    workers=[]
    for m in (0,1):
        b,c=study.maps(tr,R,m)
        def pack(i):
            src=R[i][m]
            return src@b,src@c,R[i][1-m]
        w,out[str(m)]=compose([[pack(i) for i in g] for g in groups],f)
        workers.append(w)
    return workers,out

if __name__=='__main__':
    rng=np.random.default_rng(21)
    def sample():
        a,b,y=rng.standard_normal((3,160,24))
        return a,a+b,a+.2*b+y
    w,r=compose([[sample()],[sample()],[sample()]],writer()[0])
    print(r)
