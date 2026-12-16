"""Exploratory union of common global motifs and context-guided proposals."""
from realistic_motif import *
if __name__=='__main__':
 rows=[];details=[]
 for seed in range(20261218,20261221):
  r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,f=data(r,1800,a,ms);sv,yv,fv=data(r,900,av,ms);st,yt,ft=data(r,900,at,ms);sn,yn,fn=data(r,900,an,ms);b=background(r,100);bs=[]
  for m in ms:
   q=b.copy()
   for z in q:insert(r,z,m,rate=.08)
   bs.append(q)
  ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);truth=np.stack([signal(q,ab,ms)-signal(b,ab,ms) for q in bs]);cand=propose(s,y,a,'shard');glob=propose(s,y,a,'global')
  for m in glob:
   if all(similarity(m,q)<.75 for q in cand):cand.append(m)
   if len(cand)>=28:break
  model=fit_joint(features(s,cand),gates(a),y,features(sv,cand),gates(av),yv);pr=lambda ss,aa:predict(ss,aa,cand,model);selected=set(model[0])-{0};sim=[max([similarity(m,cand[i-1]) for i in selected],default=0) for m in ms];pt=pr(st,at);pn=pr(sn,an);base=pr(b,ab);delta=np.stack([pr(q,ab)-base for q in bs]);ratio=np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9);rows.append(dict(seed=seed,method='hybrid',test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),common_delta_nrmse=np.sqrt(ratio[:3]).mean(),rare_delta_nrmse=np.sqrt(ratio[3:]).mean(),rare_recovered=np.sum(ratio[3:]<.25),common_recovered=np.sum(ratio[:3]<.25),motif_recovered=np.sum(np.array(sim)>=.75)))
  for j in range(K):details.append(dict(seed=seed,method='hybrid',motif=j,gate=G[TRUE[j]][0],freq=FREQ[j],delta_nrmse=np.sqrt(ratio[j]),similarity=sim[j]))
  pd.DataFrame(rows).to_csv('hybrid_runs.tsv',sep='\t',index=False);pd.DataFrame(details).to_csv('hybrid_detail.tsv',sep='\t',index=False);print(rows[-1],flush=True)
