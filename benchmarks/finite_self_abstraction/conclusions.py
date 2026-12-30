"""Secondary summaries. All selections on the completed table are descriptive."""
import json,numpy as np,itertools
d=json.load(open('fresh.json'))
tags=['frozen','no_reweight','probe_once']
arr=np.array([[r[3:7] for r in d if r[2]==name] for name in tags])
print('Policy means (MAE, action cost, utility, tail frequency)')
for name,v in zip(tags,arr):
 print(name,v.mean(0))
for j in (1,2):
 for k in [0,2]:
  diff=arr[0,:,k]-arr[j,:,k]
  boot=np.random.default_rng(62026).choice(diff,(10000,len(diff))).mean(1)
  print('Three rounds minus',tags[j],'column',k,diff.mean(),'paired interval',np.quantile(boot,[.025,.975]), 'positive',sum(diff>1e-9),'negative',sum(diff< -1e-9))
print('Retrospective menu size, with free selection and known outcome table')
v=arr[:,:,2]
for eps in [0,.01,.05,.1,.2]:
 for j in [1,2,3]:
  good=[]
  for s in itertools.combinations(range(3),j):
   if (v.max(axis=0)-v[list(s)].max(axis=0)).max()<=eps+1e-10: good.append([tags[i] for i in s])
  if good:
   print(eps,j,good)
   break
