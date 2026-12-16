"""Full-dictionary environment-specific OLS screening; independent confirmation."""
from gated_pair_discovery import *
def joint_slopes(X,y,env):
 bs=[];vs=[]
 for e in np.unique(env):
  a=X[env==e].astype(float);a-=a.mean(0);z=y[env==e];z-=z.mean();ok=(a*a).sum(0)>1e-8;A=a[:,ok];G=A.T@A;inv=np.linalg.pinv(G,rcond=1e-8);w=inv@A.T@z;r=z-A@w;lever=np.sum((A@inv)*A,axis=1)+1/len(z);r=r/np.maximum(1-lever,1e-3);var=np.diag(inv@(A.T@(A*r[:,None]**2))@inv);b=np.zeros(F);v=np.full(F,np.inf);b[ok]=w;v[ok]=np.maximum(var,1e-15);bs.append(b);vs.append(v)
 return np.array(bs),np.array(vs)
def select(b,v,V,z,ve,group):
 m,t,h,df=meta(b,v);rank=abs(t);rank[(h<.005)|(df<1)]=-np.inf
 if group:
  for i in range(P,P+2*len(pairs),2):rank[i+int(rank[i]>=rank[i+1])]=-np.inf
 s=np.flatnonzero(rank>2.5)
 if not len(s):return s
 mc,tc,hc,dfc=meta(*slopes(V,z,ve,s));p=norm.sf(np.sign(m[s])*tc);p[(hc<.005)|(dfc<1)]=1;keep=[]
 for i,j in enumerate(np.argsort(p)):
  if p[j]>.05/(len(s)-i):break
  keep.append(s[j])
 return np.array(keep,int)
def main():
 rows=[]
 for case in ('clean','shift','stable'):
  for i in range(4):
   seed=20261216+i;n=2000;X,y,_,rx,e=gen(seed*11+1,n,range(4),case);V,z,_,rv,ve=gen(seed*11+2,n,range(4),case);T,t,f,rt,te=gen(seed*11+3,2*n,range(4,6),case,True);full=stats(np.vstack([X,V]),np.r_[y,z]);b,v=joint_slopes(X,y,e);base=np.column_stack([np.ones(len(T)),T[:,truth]]);tail=truth[12:];active=np.any(T[:,tail]!=0,axis=1)
   for group in (False,True):
    s=select(b,v,V,z,ve,group);pr=pred(full,s,T);est=np.linalg.lstsq(base,pr,rcond=1e-8)[0][1:];rows.append(dict(seed=seed,case=case,method='joint_group' if group else 'joint_all',terms=len(s),exact=len(set(s)&set(truth)),tail_exact=len(set(s)&set(tail)),tail_effect=np.mean(abs(est[12:]-beta[12:])<=.25*beta[12:]),ood_mse=np.mean((t-pr)**2),causal_mse=np.mean((f-pr)**2),tail_mse=np.mean((f[active]-pr[active])**2)))
   pd.DataFrame(rows).to_csv('results/gated_pair_joint_runs.tsv',sep='\t',index=False);print(case,i,flush=True)
 df=pd.DataFrame(rows);s=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv('results/gated_pair_joint_summary.tsv',sep='\t');print(s.round(3).to_string())
if __name__=='__main__':main()
