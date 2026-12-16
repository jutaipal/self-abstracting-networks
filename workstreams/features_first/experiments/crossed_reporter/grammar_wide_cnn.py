from grammar import *
import gated_cnn
class WideGateCNN(gated_cnn.GateCNN):
 def __init__(self):
  super().__init__();self.conv=nn.Sequential(nn.Conv1d(4,32,9,padding=4),nn.ReLU(),nn.Conv1d(32,48,5,padding=6,dilation=3),nn.ReLU(),nn.Conv1d(48,48,5,padding=10,dilation=5),nn.ReLU())
if __name__=='__main__':
 seed=20261224;n=2600;r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,_=generate(r,n,a,ms);sv,yv,_=generate(r,n//2,av,ms);st,yt,ft=generate(r,n//2,at,ms);sn,yn,fn=generate(r,n//2,an,ms);ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);qs=interventions(r,ms);truth=contrast(lambda ss,aa:sig(ss,aa,ms),qs,ab)
 gated_cnn.GateCNN=WideGateCNN;pr=gated_cnn.train(s,a,y,sv,av,yv,seed,20);pt=pr(st,at);pn=pr(sn,an);delta=contrast(pr,qs,ab);err=np.sqrt(np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9));out=dict(seed=seed,method='CNN_wide_gates',test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),pair_nrmse=err.mean(),pair_recovered=int(sum(err<.5)));pd.DataFrame([out]).to_csv('grammar_wide_runs.tsv',sep='\t',index=False);pd.DataFrame([dict(seed=seed,method=out['method'],rule=j,freq=RF[j],nrmse=v) for j,v in enumerate(err)]).to_csv('grammar_wide_detail.tsv',sep='\t',index=False);print(out,flush=True)
