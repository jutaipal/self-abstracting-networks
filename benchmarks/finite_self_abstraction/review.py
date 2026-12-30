from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task, collect_director_training_experience, SelfAbstractingDirector, run_policy_arm,SEED
import json, numpy as np,collections,dataclasses
trainfamilies=['local_nonlinear','hidden_external_Z','pure_noise_stop','formulation_warp','coupled_local_plus_ext']
testfamilies=['unseen_local_xor','unseen_hidden_sign_Z','unseen_pure_noise_paired','unseen_correlated_suppressor','unseen_formulation_cubic','unseen_coupled_multi']
train=[make_synthetic_task(f,2026+1000*j+k,tool_prefix='train_tool') for j,f in enumerate(trainfamilies) for k in range(12)]
kw=dict(budget_units=2.1,cost_weight=.08,cat_threshold=2.0)
ex=collect_director_training_experience(train,**kw,seed=SEED)
def make(r,events=ex):
 d=SelfAbstractingDirector(kraft_alpha=.05,max_terms_per_rule=5,stop_safety_margin=.005,use_hint_feature=False,seed=SEED)
 for e in events:d.log_experience(e)
 d.fit_and_self_abstract(n_adversarial_rounds=r); d.freeze(); return d
d=make(3); unweighted=make(1)
blank=make(3,[dataclasses.replace(e,source='explore') for e in ex])
print('tag-independent',d.summary_dict()['rules']==blank.summary_dict()['rules'],d.total_description_bits(),flush=True)
class ProbeOnce:
 def choose_action(self,D,feasible_actions):
  if D[3]<.5: a='probe_decoy'
  elif D[5]>0:a='representation'
  elif D[7]>.15:a='formulation'
  elif D[2]>.05:a='local_rules'
  else:a='stop'
  if any(D[12:15]) or a not in feasible_actions:a='stop'
  return a,{}
def trials():
 out=[]
 for j,f in enumerate(testfamilies):
  for k in range(20):
   seed=2026+150000+1000*j+k
   t=make_synthetic_task(f,seed,tool_prefix='opaque_tool')
   for label,pol in [('frozen',d),('no_reweight',unweighted),('probe_once',ProbeOnce())]:
    row=run_policy_arm(t,arm='C_hasa_neutral',director=pol,**kw,seed=SEED+190000+j*20+k)
    out.append([f,seed,label,row.test_mae,row.total_action_cost,row.net_utility,row.test_cat_rate,row.actions_taken])
  print('finished',f,flush=True)
 return out
out=trials()
json.dump(out,open('fresh.json','w'),indent=1)
for tag in ['frozen','no_reweight','probe_once']:
 print(tag,np.mean([v[3:7] for v in out if v[2]==tag],axis=0),collections.Counter('_'.join(v[7]) for v in out if v[2]==tag))
for f in testfamilies:
 print(f,np.array([np.mean([v[3:7] for v in out if v[0]==f and v[2]==tag],axis=0) for tag in ['frozen','no_reweight','probe_once']]).round(4))
