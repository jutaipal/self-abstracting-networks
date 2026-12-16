from grammar import *
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=3);p.add_argument('--epochs',type=int,default=20);p.add_argument('--n',type=int,default=2600);args=p.parse_args();out=[];det=[]
 for seed in range(20261224,20261224+args.reps):
  r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,_=generate(r,args.n,a,ms);sv,yv,_=generate(r,args.n//2,av,ms);st,yt,ft=generate(r,args.n//2,at,ms);sn,yn,fn=generate(r,args.n//2,an,ms);ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);qs=interventions(r,ms);truth=contrast(lambda ss,aa:sig(ss,aa,ms),qs,ab)
  for name,train in [('CNN_context',lambda:cnn_fit(s,a,y,sv,av,yv,seed,True,args.epochs)),('CNN_gates',lambda:gated_train(s,a,y,sv,av,yv,seed,args.epochs))]:
   pr=train();pt=pr(st,at);pn=pr(sn,an);delta=contrast(pr,qs,ab);err=np.sqrt(np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9));out.append(dict(seed=seed,method=name,test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),pair_nrmse=err.mean(),pair_recovered=int(sum(err<.5))))
   for j,v in enumerate(err):det.append(dict(seed=seed,method=name,rule=j,freq=RF[j],nrmse=v))
   pd.DataFrame(out).to_csv('grammar_cnn_runs.tsv',sep='\t',index=False);pd.DataFrame(det).to_csv('grammar_cnn_detail.tsv',sep='\t',index=False);print(out[-1],flush=True)
