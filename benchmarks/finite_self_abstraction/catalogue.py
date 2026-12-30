from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task,run_policy_arm,SEED
from dataclasses import replace
import numpy as np,json
rows=[]
for k in range(20):
 seed=SEED+50000+1000+k
 task=make_synthetic_task('unseen_hidden_sign_Z',seed,tool_prefix='opaque_tool')
 name=task.human_hint_sources[0]
 source=next(p for p in task.catalogue if p.name==name)
 others=[p for p in task.catalogue if p.name!=name]
 for pos in [None,0,4]:
  array=task.catalogue if pos is None else others[:pos]+[source]+others[pos:]
  t=replace(task,catalogue=array,human_hint_action=None,human_hint_sources=None)
  r=run_policy_arm(t,arm='A_flat_neutral',seed=SEED+90000+20+k,budget_units=2.1,cost_weight=.08,cat_threshold=2.)
  rows.append(dict(seed=seed,mode=str(pos),position=array.index(source),mae=r.test_mae,net=r.net_utility,cost=r.total_action_cost))
for p in [None,0,4]:
 a=[z for z in rows if z['mode']==str(p)]
 print(p,np.mean([z['mae'] for z in a]), np.mean([z['cost'] for z in a]),sum(z['position']<3 for z in a))
json.dump(rows,open('catalogue.json','w'),indent=1)
