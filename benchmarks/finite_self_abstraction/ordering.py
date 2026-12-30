from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task, run_policy_arm
import json,numpy as np,collections
class Route:
 def __init__(self,seq):self.it=iter(seq.split()+['stop'])
 def choose_action(self,x,feasible_actions):
  a=next(self.it)
  return (a if a in feasible_actions else 'stop'),{}
out={}
for route in ['probe_decoy representation consolidate local_rules','probe_decoy representation local_rules consolidate','local_rules probe_decoy representation consolidate']:
 rows=[]
 for seed in range(810201,810241):
  task=make_synthetic_task('unseen_coupled_multi',seed,tool_prefix='source')
  o=run_policy_arm(task,arm='C_hasa_neutral',director=Route(route),budget_units=2.7,cost_weight=.08,cat_threshold=2.,seed=seed+200000)
  rows.append([seed,o.test_mae,o.baseline_test_mae,o.total_action_cost,o.net_utility,o.test_r2,o.champion_name,o.actions_taken,o.test_cat_rate])
 out[route]=rows
 print(route, np.mean([x[1:6] for x in rows],axis=0),np.mean([x[8] for x in rows]),collections.Counter(' '.join(v[-2]) for v in rows), flush=True)
json.dump(out,open('ordering.json','w'),indent=1)
a,b,c=[[v[1] for v in ar] for ar in out.values()]
print('wins',np.sum(np.array(a)>b),np.sum(np.array(a)>c))
