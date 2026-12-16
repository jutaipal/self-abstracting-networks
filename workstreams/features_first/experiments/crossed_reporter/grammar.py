"""Composite motif discovery from raw DNA and TF vectors. Synthetic pilot."""
from realistic_motif import *
from gated_cnn import train as gated_train
from collections import defaultdict
RULES=[(0,3,0,1,2),(4,5,0,0,5),(6,7,1,0,7)]
RG=[G.index(('and',1,7)),G.index(('and',3,4)),G.index(('or',7,8))]
RA=np.array([7.,10.,13.]); RF=np.array([.085,.055,.035])
def canonical(t):
 i,j,o,p,d=t;return min(t,(j,i,1-p,1-o,d))
def mutate(r,m,rate=.10):
 a=m.copy();q=r.random(len(a))<rate;a[q]=(a[q]+r.integers(1,4,q.sum()))%4;return a
def locations(s,ms):
 out=[]
 for m in ms:
  w=np.lib.stride_tricks.sliding_window_view(s,len(m),axis=1)
  for q in (m,rc(m)):
   d=(w!=q).sum(2);out.append(np.where(d<=1,np.exp(-.85*d),0).astype('f'))
 return out
def pair_features(s,ms,keys):
 if not keys:return np.zeros((len(s),0),'f')
 a=locations(s,ms);out=[]
 for i,j,o,p,d in keys:
  vals=[]
  for k,l,u,v in [(i,j,o,p),(j,i,1-p,1-o)]:
   x,y=a[2*k+u],a[2*l+v];shift=len(ms[k])+d;n=min(x.shape[1],y.shape[1]-shift);vals.append((x[:,:n]*y[:,shift:shift+n]).max(1) if n>0 else np.zeros(len(s)))
  out.append(np.maximum(*vals))
 return np.column_stack(out).astype('f')
def pair_bank(s,ms):
 a=locations(s,ms);hits=[[] for _ in s]
 for k,v in enumerate(a):
  ii,pp=np.nonzero(v)
  for i,p in zip(ii,pp):hits[i].append((int(p),k,float(v[i,p])))
 dic=defaultdict(list)
 for i,h in enumerate(hits):
  h.sort();seen={}
  for x,(p,k,w) in enumerate(h):
   for q,l,z in h[x+1:]:
    d=q-p-len(ms[k//2])
    if d>8:break
    if d<0:continue
    t=canonical((k//2,l//2,k%2,l%2,d));seen[t]=max(seen.get(t,0),w*z)
  for t,v in seen.items():dic[t].append((i,v))
 keys=sorted(t for t,v in dic.items() if len(v)>=5);rr=[];cc=[];vv=[]
 for j,t in enumerate(keys):
  for i,v in dic[t]:rr.append(i);cc.append(j);vv.append(v)
 return keys,sparse.csc_matrix((vv,(rr,cc)),shape=(len(s),len(keys)),dtype='f')
def insert_pair(r,s,ms,t):
 i,j,o,p,d=t;l=mutate(r,ms[i] if not o else rc(ms[i]));q=mutate(r,ms[j] if not p else rc(ms[j]));
 if r.random()<.5:l,q=rc(q),rc(l)
 start=r.integers(L-len(l)-len(q)-d+1);s[start:start+len(l)]=l;st=start+len(l)+d;s[st:st+len(q)]=q
def sig(s,a,ms):return signal(s,a,ms)+(pair_features(s,ms,RULES)*RA)@gates(a)[:,RG].T
def generate(r,n,a,ms):
 s=background(r,n)
 for i,j in zip(*np.where(r.random((n,K))<FREQ)):insert(r,s[i],ms[j])
 for i,j in zip(*np.where(r.random((n,len(RULES)))<RF)):insert_pair(r,s[i],ms,RULES[j])
 f=sig(s,a,ms);gc=np.isin(s,[1,2]).mean(1);y=f+(3*(gc-.5)+4*(gc-.5)**2)[:,None]+r.normal(0,.7,(n,1))+r.normal(0,1.3,(n,len(a)))
 return s,y.astype('f'),f
def allfeat(s,ms,keys):return np.column_stack([features(s,ms),pair_features(s,ms,keys)])
def predict_model(s,a,ms,keys,model):
 i,j,w=model;F=np.column_stack([np.ones(len(s)),allfeat(s,ms,keys)]);return (F[:,i]*w)@gates(a)[:,j].T
def select_pairs(keys,x,res,a,budget=24):
 h=gates(a);h-=h.mean(0);h[:,0]=1;p=(res-res.mean(0))@h/np.sqrt(np.maximum((h*h).sum(0),1e-8));c=np.asarray(x.sum(0)).ravel();den=np.asarray(x.power(2).sum(0)).ravel()-c*c/len(res);z=abs(x.T@p)/np.sqrt(np.maximum(den[:,None],1e-8));glob=np.argsort(-z.max(1))[:budget]
 per=np.argsort(-z,axis=0)[:3];rank=[]
 for j in range(z.shape[1]):
  for k,i in enumerate(per[:,j]):rank.append((k,-z[i,j],int(i)))
 rank.sort();chosen=list(dict.fromkeys(i for _,_,i in rank))[:budget]
 return [keys[i] for i in glob],[keys[i] for i in chosen]
def interventions(r,ms):
 base=background(r,80);out=[]
 for i,j,o,p,d in RULES:
  l=ms[i] if not o else rc(ms[i]);q=ms[j] if not p else rc(ms[j]);s1=base.copy();s2=base.copy();both=base.copy();st=25+len(l)+d
  for k in range(len(base)):
   ll=mutate(r,l,.05);qq=mutate(r,q,.05);s1[k,25:25+len(l)]=ll;s2[k,st:st+len(q)]=qq;both[k,25:25+len(l)]=ll;both[k,st:st+len(q)]=qq
  out.append((both,s1,s2,base))
 return out
def contrast(pr,qs,a):return np.stack([pr(b,a)-pr(l,a)-pr(r,a)+pr(n,a) for b,l,r,n in qs])
def trial(seed,n,epochs):
 r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,_=generate(r,n,a,ms);sv,yv,_=generate(r,n//2,av,ms);st,yt,ft=generate(r,n//2,at,ms);sn,yn,fn=generate(r,n//2,an,ms)
 shard=propose(s,y,a,'shard');cand=list(shard)
 for m in propose(s,y,a,'global'):
  if all(similarity(m,q)<.75 for q in cand):cand.append(m)
  if len(cand)>=28:break
 single=fit_joint(features(s,cand),gates(a),y,features(sv,cand),gates(av),yv);selected=set(single[0])-{0};keep=sorted({i-1 for i in selected}|set(range(len(shard))));cand=[cand[i] for i in keep];single=fit_joint(features(s,cand),gates(a),y,features(sv,cand),gates(av),yv)
 residual=y-predict_model(s,a,cand,[],single);keys,x=pair_bank(s,cand);glob,local=select_pairs(keys,x,residual,a)
 print('seed',seed,'motifs',len(cand),'bank',len(keys),'similarity',np.round([max(similarity(m,q) for q in cand) for m in ms],2),flush=True)
 models={}
 for name,mm,kk in [('single',cand,[]),('global_pairs',cand,glob),('context_pairs',cand,local),('hybrid_pairs',cand,list(dict.fromkeys(local+glob))[:36]),('known_grammar',ms,RULES)]:
  model=fit_joint(allfeat(s,mm,kk),gates(a),y,allfeat(sv,mm,kk),gates(av),yv);models[name]=lambda ss,aa,mm=mm,kk=kk,model=model:predict_model(ss,aa,mm,kk,model)
  print(name,'selected grammar',[(kk[i-len(mm)-1],G[j],round(float(w),2)) for i,j,w in zip(*model) if i>len(mm)],flush=True)
 if epochs:
  models['CNN_context']=cnn_fit(s,a,y,sv,av,yv,seed,True,epochs);print('context CNN done',flush=True)
  models['CNN_gates']=gated_train(s,a,y,sv,av,yv,seed,epochs);print('gate CNN done',flush=True)
 ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);qs=interventions(r,ms);truth=contrast(lambda ss,aa:sig(ss,aa,ms),qs,ab);out=[];det=[]
 for name,pr in models.items():
  pt=pr(st,at);pn=pr(sn,an);delta=contrast(pr,qs,ab);err=np.sqrt(np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9));out.append(dict(seed=seed,method=name,test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),pair_nrmse=err.mean(),pair_recovered=int(sum(err<.5))))
  for j,v in enumerate(err):det.append(dict(seed=seed,method=name,rule=j,freq=RF[j],nrmse=v))
 print(pd.DataFrame(out).round(3).to_string(index=False),flush=True);return out,det
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=3);p.add_argument('--n',type=int,default=2600);p.add_argument('--epochs',type=int,default=20);p.add_argument('--seed',type=int,default=20261224);p.add_argument('--out',default=str(Path(__file__).with_name('grammar_runs.tsv')));args=p.parse_args();rows=[];det=[]
 for i in range(args.reps):
  a,b=trial(args.seed+i,args.n,args.epochs);rows+=a;det+=b;pd.DataFrame(rows).to_csv(args.out,sep='\t',index=False);pd.DataFrame(det).to_csv(Path(args.out).with_name('grammar_detail.tsv'),sep='\t',index=False)
 print(pd.DataFrame(rows).groupby('method').mean(numeric_only=True).round(3).to_string())
