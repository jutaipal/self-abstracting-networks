"""Paired, single-process CPU budgets. See RH_COMPUTE.md for interpretation."""
from copy import copy
from pathlib import Path
from time import process_time_ns,perf_counter_ns
import argparse, json, gzip, resource
import numpy as np
from san.session import SANSession, SessionBudget
from san.advisers import ReasoningHelperAdviser, AlgorithmicAdviser, AdviserBudget
from helper_panel import (NTRAIN,NVAL,STOP,CAT,SUPPORT,digest,panel,
                          train_screen,load_bank)

ROOT=Path(__file__).resolve().parent
ARMS=('native','helper','open','no_f45','old_fields','wide','algorithmic')
KINDS=('regular','masked','null','pwm','pwm_null')
BUDGETS=(80,160,320)
CAP=336
ROUNDS=14
FIRST=949300
COUNT=32
OUTPUT=ROOT/'helper_paths.jsonl.gz'

class Ablation(ReasoningHelperAdviser):
    def __init__(self,old):
        super().__init__()
        self.old=old
    def audit_context(self,context,questions=()):
        c=context.copy()
        if self.old:
            c.pop('val_metrics',None)
        else:
            c['catastrophic_rate']=0.0
        return super().audit_context(c,questions)

def adviser(arm):
    if arm in ('native','wide'):
        return None
    if arm=='algorithmic':
        return AlgorithmicAdviser()
    if arm=='open':
        return ReasoningHelperAdviser(noise_floor_r2_ceiling=1.)
    if arm=='helper':
        return ReasoningHelperAdviser()
    assert arm in ('old_fields','no_f45')
    return Ablation(arm=='old_fields')

def timed_path(X,y,perm,seed,arm,screen=train_screen):
    # The full trajectory is profiled once. Each deadline sees its completed prefix only.
    # Start the clock before any arm-specific data operation or adviser setup.
    ts=process_time_ns()
    ws=perf_counter_ns()
    budget=SessionBudget(max_rounds=ROUNDS,max_total_candidates=CAP,
                         adviser_budget=AdviserBudget(max_calls=2*ROUNDS+1,max_cost_usd=0.))
    idx=perm[screen(X[:NTRAIN,perm],y[:NTRAIN])]
    xt=X[:NTRAIN,idx]
    xv=X[NTRAIN:STOP,idx]
    s=SANSession(xt,y[:NTRAIN],xv,y[NTRAIN:STOP],seed=seed,task='regression',adviser=adviser(arm),
                 strategy={'interaction_order':2,'warp':2} if arm=='wide' else {},
                 budget=budget,cat_threshold=CAT)
    conf=s._val_confirm_idx
    assert not np.intersect1d(conf,s._val_screen_idx).size
    assert np.array_equal(conf,np.sort(np.random.default_rng(seed+10007).permutation(NVAL)[:round(.35*NVAL)]))
    path=[]
    while True:
        frozen=copy(s)
        frozen.active_features=list(s.active_features)
        frozen._feature_scales=s._feature_scales.copy()
        frozen.weights_=s.weights_.copy()
        frozen.cov_inv_=s.cov_inv_.copy()
        history=len(s.intervention_log)
        path.append((process_time_ns()-ts,perf_counter_ns()-ws,s.round_idx,
                     s.cumulative_candidates_tested,history,frozen))
        if s.status!='READY' or not s.budget.can_run_round()[0]:
            break
        s.step()
    assert s.cumulative_candidates_tested<=CAP and s.budget.adviser_budget.calls_used<2*ROUNDS+1
    return path,idx,s.intervention_log

def signed_effect(s,idx,truth):
    # First differences for singletons and mixed second differences for interactions.
    # Binary signs span two units. Presence indicators span one.
    if not set(truth).issubset(idx.tolist()):
        return 0.
    k=len(truth)
    Z=np.zeros((2**k,len(idx)))
    coef=np.ones(len(Z))
    for j,t in enumerate(truth):
        lo,hi=(-1.,1.) if t<4 else (0.,1.)
        flag=((np.arange(len(Z))>>j)&1)>0
        Z[:,np.flatnonzero(idx==t)[0]]=np.where(flag,hi,lo)
        coef*=np.where(flag,1.,-1.)/(hi-lo)
    return float(s.predict(Z).mean.ravel()@coef)

def evaluate(s,X,y,rare):
    m=s.evaluate_test(X,y,rare_mask=rare)
    pred=s.predict(X)
    mu=pred.mean.ravel()
    err=np.abs(mu-y)
    assert np.isclose(np.mean(err>CAT),m['cat_rate'])
    assert np.isclose(np.mean(err[rare]>CAT),m['rare_cat_rate'])
    q={k:m[k] for k in ('r2','rmse','nll_bits','cov90','cat_rate','cat_severity','q99_err',
                         'rare_rmse','rare_cat_rate','rare_cat_severity','rare_q99_err',
                         'effect_std_ratio','response_slope')}
    q.update(pred_hash=digest(mu),n=len(y),n_rare=int(rare.sum()),cat_n=int(sum(err>CAT)),
             rare_cat_n=int(sum(err[rare]>CAT)),cat_auc=m.get('cat_detection_auroc'),
             cat_low=float(np.mean(err>1.)),cat_high=float(np.mean(err>2.)),
             rare_low=float(np.mean(err[rare]>1.)),rare_high=float(np.mean(err[rare]>2.)),
             tail_loss=float(np.mean(np.maximum(err-CAT,0.))),
             rare_loss=float(np.mean(np.maximum(err[rare]-CAT,0.))))
    return q

def score(path,idx,interventions,batch):
    X,y,rare,perm,shift,meta=batch
    null=meta['kind'].endswith('null')
    target=set() if null else set(SUPPORT)
    available=[int(set(key).issubset(idx.tolist())) for key in SUPPORT]
    records=[]
    strategies=[]
    for cpu,wall,rd,cand,hist,s in path:
        strategies.append([cpu,wall,rd,cand,hist,[f.feature_id for f in s.active_features]])
    for position in sorted(set([len(path)-1]+[
            max((i for i,t in enumerate(path) if t[0]<=b*1000000),default=-1) for b in BUDGETS])):
        if position<0:
            # No fitting before this deadline. Report the predeclared zero predictor.
            s=copy(path[0][-1])
            s.bias_=0.
            s.resid_std_=1.
            s.cov_inv_=np.zeros((1,1))
            cpu=wall=rd=cand=hist=0
        else:
            cpu,wall,rd,cand,hist,s=path[position]
        supp=[tuple(sorted(int(idx[j]) for j in f.indices)) for f in s.active_features]
        labels=[f.feature_id for f in s.active_features]
        m=evaluate(s,X[STOP:,idx],y[STOP:],rare[STOP:])
        est=[signed_effect(s,idx,j) for j in SUPPORT]
        frac=np.array(est)/meta['beta']
        hits=[int(not null and key in supp and .5<=f<=1.5) for key,f in zip(SUPPORT,frac)]
        m.update(cpu=cpu,wall=wall,rd=rd,cand=cand,history=hist,position=position,
                 labels=labels,support=supp,estimates=est,ratios=frac.tolist(),hits=hits,
                 support_hits=[int(key in supp and not null) for key in SUPPORT],
                 wrong_sign=sum(int(f<0 and key in supp) for key,f in zip(SUPPORT,frac)) if not null else 0,
                 weak=sum(hits[1:3])/2,rare=sum(hits[3:5])/2,weak_pair=hits[2],rare_pair=hits[4],
                 weak_main=hits[1],rare_main=hits[3],dominant=hits[0],recovered=sum(hits),
                 any_feature=int(bool(supp)),extra=len(set(supp)-target),
                 decoy=int(any(not set(key)<=set(range(7)) for key in supp)),
                 precision=len(set(supp)&target)/max(1,len(set(supp))))
        if shift is not None:
            Z,z,r=shift
            m['shift']=evaluate(s,Z[:,idx],z,r)
        records.append(m)
    decisions=[[iv.round_idx,[a['action_type'] for a in iv.actions],iv.safety_passed,iv.decision,
                sorted({f for a in iv.actions for f in a['params'].get('failure_modes',[])})]
               for iv in interventions]
    return dict(columns=idx.tolist(),available=available,trace=strategies,records=records,decisions=decisions)

def one(batch,arm,screen=train_screen):
    X,y,rare,perm,shift,meta=batch
    path,idx,actions=timed_path(X[:STOP],y[:STOP],perm,meta['seed'],arm,screen)
    return score(path,idx,actions,batch)

def run(kind,seed,bank,arms):
    batch=panel(kind,seed,bank)
    data={'panel':batch[-1],'arms':{}}
    for a in np.random.default_rng([seed,123,KINDS.index(kind)]).permutation(arms).tolist():
        data['arms'][a]=one(batch,a)
    assert len({tuple(v['columns']) for v in data['arms'].values()})==1
    return data

def signature(row):
    # Round-by-round choices, terminal predictions and accuracy are timing-independent.
    return [row['panel'],{a:([step[2:] for step in t['trace']],t['decisions'],
                         t['records'][-1]['pred_hash'],t['records'][-1]['hits'])
                   for a,t in row['arms'].items()}]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--out',type=Path,default=OUTPUT)
    p.add_argument('--recheck',action='store_true')
    args=p.parse_args()
    bank=load_bank(args.bank)
    if args.pilot:
        for k in KINDS:
            r=run(k,5200,bank,ARMS)
            print(k,r['panel']['rare_counts'])
            for a,t in r['arms'].items():
                m=t['records'][-1]
                print(a,m['rd'],m['cand'],round(m['cpu']/1e6),m['hits'],round(m['cat_rate'],3),m['labels'])
            assert signature(r)==signature(run(k,5200,bank,ARMS))
        return
    if args.recheck:
        with gzip.open(args.out,'rt') as f:
            for line in f:
                r=json.loads(line)
                if r['panel']['seed']==FIRST:
                    assert signature(r)==signature(run(r['panel']['kind'],FIRST,bank,ARMS))
        print('matched first seed across panels')
        return
    for a in ARMS:
        one(panel('regular',5199),a)
    # One gzip member per dataset. A partial run retains each completed block.
    with args.out.open('xb') as out:
        for seed in range(FIRST,FIRST+COUNT):
            for k in KINDS:
                data=run(k,seed,bank,ARMS)
                out.write(gzip.compress((json.dumps(data,allow_nan=False,separators=(',',':'))+'\n').encode(),mtime=0))
                out.flush()
            print(seed,round(process_time_ns()/1e9,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

if __name__=='__main__':
    main()
