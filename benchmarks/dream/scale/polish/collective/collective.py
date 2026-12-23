import numpy as np
# Known groups; independent discovery and confirmation.
def run(seed):
 r=np.random.default_rng(seed); n=10000; k=8; s=.15
 print('scenario\tfree\tpool\tfirm\tcollective\trare_free\trare_collective\tresidual_active')
 for name,mu,d in [('shared',.3,0),('rare',.3,.3),('strong_rare',.3,.6),('null',0,0),('wrong_group',0,.6)]:
  t=np.full(k,mu,dtype=float); t[-1]+=d
  if name=='wrong_group': t[::2]=-.6; t[1::2]=.6
  x=t+s*r.normal(size=(n,k)); v=t+s*r.normal(size=(n,k))
  m=x.mean(1,keepdims=True); e=x-m; ev=v-v.mean(1,keepdims=True)
  def firm(z,a,b): return np.sign(z)*np.minimum(abs(z),b/(b-a)*np.maximum(abs(z)-a,0))
  g=np.clip((abs(ev)-s)/(2*s),0,1); y=m+g*e
  f=firm(x,s,3*s)
  vals=[np.mean((z-t)**2) for z in (x,m,f,y)]
  print(name+'\t'+'\t'.join(f'{q:.6f}' for q in [*vals,np.mean((x[:,-1]-t[-1])**2),np.mean((y[:,-1]-t[-1])**2),np.mean(g>0)]))
if __name__=='__main__': run(1729)
