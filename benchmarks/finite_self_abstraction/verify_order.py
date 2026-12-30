"""Replay both orders using the same seed per specialist on each task."""
import json, numpy as np
import san.hasa.recursive_runner as rr
from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task
# The runner adds the step number to its local seed. Hold it fixed during this comparison.
orig=rr.SANSession
def matched(*args,**kwargs):
 kwargs["seed"]=external_seed + 4
 return orig(*args,**kwargs)
rr.SANSession=matched
class Policy:
 def __init__(self,s):self.steps=iter(s.split()+['stop'])
 def choose_action(self,x,feasible_actions):
  a=next(self.steps)
  assert a in feasible_actions
  return a,{}
res={}
for route in ['probe_decoy representation consolidate local_rules','probe_decoy representation local_rules consolidate']:
 rows=[]
 for seed in range(810201,810241):
  external_seed=seed+200000
  task=make_synthetic_task('unseen_coupled_multi',seed,tool_prefix='source')
  o=rr.run_policy_arm(task,arm='C_hasa_neutral',director=Policy(route),budget_units=2.7,cost_weight=.08,cat_threshold=2.,seed=external_seed)
  assert abs(o.total_action_cost-2.7)<1e-6
  rows.append(dict(seed=seed,mae=o.test_mae,tail=o.test_cat_rate,chosen=o.champion_name,path=o.actions_taken))
 res[route]=rows
json.dump(res,open('matched.json','w'),indent=1)
rng=np.random.default_rng(4810)
for key in ['mae','tail']:
 a,b=[np.array([v[key] for v in vs]) for vs in res.values()]
 delta=a-b
 boot=rng.choice(delta,(10000,len(delta))).mean(1)
 print(key, 'early',a.mean(),'late',b.mean(),'wins',sum(delta>1e-9),'ties',sum(abs(delta)<=1e-9),'net gain',delta.mean(),'paired interval',np.quantile(boot,[.025,.975]))
