"""Paired adviser comparison at SAN 4fee2568. Read INFLUENCES.md for scope."""
from pathlib import Path
import argparse, hashlib, json, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binomtest
from san.session import SANSession, SessionBudget
from san.advisers import ReasoningHelperAdviser, AlgorithmicAdviser, AdviserBudget

ROOT=Path(__file__).resolve().parent
ARMS=('native','helper','silent','wide','algorithmic')
TASKS=('linear','contrast','product','parity','rare','shuffle')
SEEDS=list(range(712300,712320))
CAP=140
ROUNDS=6


class Silent(AlgorithmicAdviser):
    def advise(self,context,questions,budget):
        return None


class Observed(ReasoningHelperAdviser):
    """Record pre-decision screen-only diagnostics without changing advice."""
    def __init__(self):
        super().__init__()
        self.events=[]

    def advise(self,context,questions,budget):
        a=super().advise(context,questions,budget)
        m=context['val_metrics']
        flags=[] if a is None else a.metadata['audit']['triggered_failure_modes']
        self.events.append([m['r2'],m['cat_rate'],flags])
        return a


def sample(task,seed):
    rng=np.random.default_rng([seed,TASKS.index(task)])
    X=rng.normal(size=(940,8))
    X[:,1]=0.96*X[:,0]+0.28*X[:,1]
    X[:,2:5]=np.sign(X[:,2:5])
    X[:,5:7]=(X[:,5:7]>0.70)
    X[:,7]=rng.normal(size=len(X))
    tail=(X[:,5]*X[:,6])>0
    signal={'linear':3*X[:,7], 'contrast':5*(X[:,0]-X[:,1]),
            'product':2*X[:,2]*X[:,3], 'parity':2*X[:,2]*X[:,3]*X[:,4],
            'rare':4*tail,'shuffle':2*X[:,2]*X[:,3]}[task]
    y=signal+rng.normal(size=len(X))*(1.0 if task=='linear' else 0.45)
    if task=='shuffle':
        for part in [y[:300],y[300:540],y[540:]]:
            rng.shuffle(part)
    # Shuffle column positions for all arms, tracking the true supports.
    perm=rng.permutation(X.shape[1])
    return X[:,perm],y,perm,tail


def run_one(task,seed,arm):
    X,y,perm,tail=sample(task,seed)
    adviser={'native':None,'wide':None,'silent':Silent(),'helper':Observed(),
             'algorithmic':AlgorithmicAdviser()}[arm]
    budget=SessionBudget(max_rounds=ROUNDS,max_total_candidates=CAP,
                          adviser_budget=AdviserBudget(max_calls=ROUNDS,max_cost_usd=0.0))
    strategy={'interaction_order':2,'warp':2} if arm=='wide' else {}
    start=time.process_time()
    s=SANSession(X[:300],y[:300],X[300:540],y[300:540],seed=seed,
                 task='regression',strategy=strategy,cat_threshold=1.5,
                 budget=budget,adviser=adviser)
    s.run()
    cpu=time.process_time()-start
    assert not set(s._val_confirm_idx)&set(s._val_screen_idx)
    assert s.cumulative_candidates_tested<=CAP
    ids=[f.feature_id for f in s.active_features]
    supports=[set(map(int,perm[list(f.indices)])) for f in s.active_features]
    truth={'linear':{7},'contrast':{0,1},'product':{2,3},'parity':{2,3,4},
           'rare':{5,6},'shuffle':set()}[task]
    m=s.evaluate_test(X[540:],y[540:])
    pred=s.predict(X[540:]).mean.ravel()
    errors=abs(pred-y[540:])
    row={k:float(m[k]) for k in ('rmse','r2','nll_bits','cat_rate','cov90','q99_err')}
    assert np.isclose(row['rmse'],np.sqrt(np.mean(errors**2)))
    row.update(task=task,seed=seed,arm=arm,ids=ids,perm=perm.tolist(),
               support_hit=bool(truth and (truth in supports or
                   (task=='contrast' and {0} in supports and {1} in supports))),
               distractors=sum(bool(sp-truth) for sp in supports),
               n_active=len(ids),candidates=s.cumulative_candidates_tested,
               calls=s.budget.adviser_budget.calls_used,rounds=s.budget.rounds_used,
               pred_hash=hashlib.sha256(pred.astype('<f8').tobytes()).hexdigest())
    if task=='rare':
        row.update(rare_n=int(tail[540:].sum()),rare_rmse=float(np.sqrt(np.mean(errors[tail[540:]]**2))))
    if arm=='helper':
        row['events']=adviser.events
    return row,cpu


def block(inputs):
    task,seed=inputs
    return [run_one(task,seed,a) for a in np.random.default_rng(seed).permutation(ARMS).tolist()]


def summarise(rows):
    by={(x['task'],x['seed'],x['arm']):x for x in rows}
    assert len(by)==len(rows)==len(SEEDS)*len(TASKS)*len(ARMS)
    out={}
    for t in TASKS:
        stats={}
        h=[by[t,i,'helper'] for i in SEEDS]
        for a in ARMS:
            v=[by[t,i,a] for i in SEEDS]
            assert all(x['perm']==y['perm'] for x,y in zip(v,h))
            d=np.array([x['rmse']-y['rmse'] for x,y in zip(v,h)])
            wins=int((d>1e-10).sum())
            losses=int((d< -1e-10).sum())
            keys=['rmse','r2','nll_bits','cov90','q99_err','cat_rate','calls','candidates',
                  'support_hit','distractors','n_active']
            if t=='rare': keys+=['rare_rmse']
            stats[a]={k:float(np.mean([r[k] for r in v])) for k in keys}
            stats[a].update(helper_wins=wins,helper_losses=losses,identical=sum(
                x['pred_hash']==y['pred_hash'] for x,y in zip(v,h)),
                any_feature=sum(r['n_active']>0 for r in v),mean_gain=float(d.mean()),
                sign_p=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.)
        out[t]=stats
    events=[e for r in rows for e in r.get('events',[])]
    triggers=Counter(f for _,_,flags in events for f in flags)
    return dict(tasks=out,flags=dict(triggers),screens=len(events),
                f45_eligible=sum(r>=.70 and c>.05 for r,c,_ in events),
                eligible_sessions=sum(any(r>=.70 and c>.05 for r,c,_ in x.get('events',[])) for x in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    rows=[]
    timing=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for completed in pool.map(block,[(t,s) for t in TASKS for s in SEEDS]):
            for row,cpu in completed:
                rows.append(row)
                timing.append([row['task'],row['seed'],row['arm'],cpu])
            if completed[0][0]['seed']==SEEDS[-1]:
                print('finished',completed[0][0]['task'],flush=True)
    for t in TASKS:
        for r,cpu in block((t,SEEDS[0])):
            assert r in rows, 'same-seed replay'
    result=dict(summary=summarise(rows),rows=rows,seeds=SEEDS,round_cap=ROUNDS,candidate_cap=CAP)
    p=ROOT/'helper_trials.json'
    if args.save:
        result['process_seconds']=timing
        p.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    else:
        stored=json.loads(p.read_text())
        del stored['process_seconds']
        assert stored==result
    print('paired adviser replay passed')


if __name__=='__main__':
    main()
