from experiments.run_hasa_2x2_synthetic_benchmark import make_synthetic_task, collect_director_training_experience, SelfAbstractingDirector, run_policy_arm,_build_ext_pillars,TaskBundle,SEED
import json,numpy as np,collections,itertools
trainfamilies=['local_nonlinear','hidden_external_Z','pure_noise_stop','formulation_warp','coupled_local_plus_ext']
train=[make_synthetic_task(f,2026+1000*j+k,tool_prefix='train_tool') for j,f in enumerate(trainfamilies) for k in range(12)]
kw=dict(budget_units=2.1,cost_weight=.08,cat_threshold=2.0)
ex=collect_director_training_experience(train,**kw,seed=SEED)
d=SelfAbstractingDirector(kraft_alpha=.05,max_terms_per_rule=5,stop_safety_margin=.005,use_hint_feature=False,seed=SEED)
for e in ex:d.log_experience(e)
d.fit_and_self_abstract(n_adversarial_rounds=3); d.freeze()
def crossed(seed,extended,permute):
 r=np.random.default_rng(seed)
 splits=[]
 for n in [220,150,150,250]:
  X=r.normal(size=(n,5))
  E=r.choice([-1.,1.],size=(n,5))
  y=1.6*E[:,0]*E[:,1]+r.normal(0,.2,n)
  order=r.permutation(n)
  if permute:y=y[order]
  if extended:E=np.column_stack([E]+[E[:,i]*E[:,j] for i,j in itertools.combinations(range(5),2)])
  splits.append([X,E,y])
 X,E,y=zip(*splits)
 cols=r.permutation(E[0].shape[1])
 cat,_=_build_ext_pillars(*X,*E,prefix='source',perm=cols)
 return TaskBundle(task_id=str(seed),family='hidden_joint',X_train=X[0],y_train=y[0],X_screen=X[1],y_screen=y[1],X_confirm=X[2],y_confirm=y[2],X_test=X[3],y_test=y[3],catalogue=cat)
def one(t,d,seed,bud):
 o=run_policy_arm(t,arm='C_hasa_neutral',director=d,budget_units=bud,cost_weight=.08,cat_threshold=2.,seed=seed)
 return [seed,o.test_mae,o.baseline_test_mae,o.total_action_cost,o.net_utility,o.test_r2,o.champion_name,o.actions_taken]
def summary(rows):
 a=np.array([v[1:6] for v in rows])
 print('mae/init/cost/net/r2',a.mean(0).round(5),'R2 > 0.9',sum(a[:,4]>.9),'vs. baseline improves',sum(a[:,1]-a[:,0]>1e-8),'paths',collections.Counter('_'.join(v[-1]) for v in rows),flush=True)
out={}
for permute in [False,True]:
 for expanded in [False,True]:
  name='null%d_expand%d'%(permute,expanded)
  out[name]=[one(crossed(seed,expanded,permute),d,seed+200000,2.1) for seed in range(810001,810021)]
  print(name);summary(out[name])
class Route:
 def __init__(self):self.it=iter(['local_rules','probe_decoy','representation','consolidate','stop'])
 def choose_action(self,x,feasible_actions):
  a=next(self.it)
  return (a if a in feasible_actions else 'stop'),{}
for bud,forced in [(2.1,False),(2.7,False),(2.7,True)]:
 name='mixed%.1f_forced%d'%(bud,forced)
 out[name]=[one(make_synthetic_task('unseen_coupled_multi',seed,tool_prefix='source'),Route() if forced else d,seed+200000,bud) for seed in range(810101,810121)]
 print(name);summary(out[name])
json.dump(out,open('bridges.json','w'),indent=1)
