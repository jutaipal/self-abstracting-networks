"""Exact compact dictionary execution of the supported motif bank."""
import retest as m
from cnn_pwm_pilot import Net,tensor
import numpy as np, torch, time, json, ctypes, subprocess, tempfile
from pathlib import Path
from sklearn.linear_model import Ridge
C_SRC=r'''
#include <stdint.h>
void predict(const int16_t *x, const int64_t *ctx, int n, int L,
 const uint32_t *keys, const uint64_t *masks, int count,
 const double *w, double intercept, double *out) {
 for(int i=0;i<n;i++) {
  uint32_t f=0,r=0; uint64_t lo=0,hi=0;
  for(int j=0;j<L;j++) {
   uint32_t b=x[i*L+j]; f=((f<<2)|b)&262143U; r=(r>>2)|((3U-b)<<16);
   if(j<8)continue;
   uint32_t k=f<r?f:r; int a=0,z=count;
   while(a<z){int h=a+(z-a)/2;if(keys[h]<k)a=h+1;else z=h;}
   if(a<count&&keys[a]==k){lo|=masks[2*a];hi|=masks[2*a+1];}
  }
  int c=(int)ctx[i]; double y=intercept+c*w[192];const double *v=w+96*c;
  while(lo){int j=__builtin_ctzll(lo);y+=v[j];lo&=lo-1;}
  while(hi){int j=__builtin_ctzll(hi);y+=v[64+j];hi&=hi-1;}
  out[i]=y;
 }
}
'''
def run():
 r,pwm,p,beta,gate,pairs,gamma=m.construct(42006);gamma[:]=0
 lo=np.log2(np.maximum(pwm,1e-5)/.25);f=torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
 x,c=m.gen(r,9500,pwm,p,pairs);truth=m.truth(m.af(x,f),c,beta,gate,pairs,gamma);y=truth+r.normal(0,2,len(x))
 S=m.matrix(x).tocsc();bank=m.grow(S[:4500],y[:4500],c[:4500],'supported');A=m.design(m.feats(S,bank),c)
 models=[Ridge(alpha=a).fit(A[:6000],y[:6000]) for a in (1,5,20,80)]
 model=min(models,key=lambda q:np.mean((q.predict(A[6000:7500])-y[6000:7500])**2))
 d={}
 for j,g in enumerate(bank):
  for k in g:d[k]=d.get(k,0)|(1<<j)
 keys=np.array(sorted(d),dtype=np.uint32);masks=np.array([[d[int(k)]&((1<<64)-1),d[int(k)]>>64] for k in keys],dtype=np.uint64)
 w=np.ascontiguousarray(model.coef_,dtype=np.float64);intercept=float(model.intercept_)
 with tempfile.TemporaryDirectory() as tmp:
  src=Path(tmp)/'lookup.c';so=Path(tmp)/'lookup.so';src.write_text(C_SRC);subprocess.run(['gcc','-O3','-shared','-fPIC',str(src),'-o',str(so)],check=True)
  fun=ctypes.CDLL(str(so)).predict;ptr=ctypes.c_void_p;fun.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_int,ptr,ctypes.c_double,ptr];fun.restype=None
  def lookup(z,cc):
   z=np.ascontiguousarray(z,dtype=np.int16);cc=np.ascontiguousarray(cc,dtype=np.int64);out=np.empty(len(z),np.float64)
   fun(z.ctypes.data,cc.ctypes.data,len(z),z.shape[1],keys.ctypes.data,masks.ctypes.data,len(keys),w.ctypes.data,intercept,out.ctypes.data);return out
  def original(z,cc):return model.predict(m.design(m.feats(m.matrix(z).tocsc(),bank),cc))
  torch.manual_seed(42006);net=Net().eval()
  @torch.no_grad()
  def forward(z,cc):return net(z,cc).numpy()
  def neural(z,cc):return forward(tensor(z),torch.tensor(cc,dtype=torch.long))
  delta=np.max(np.abs(lookup(x[7500:],c[7500:])-original(x[7500:],c[7500:])))
  assert delta<2e-5,delta
  rows=[]
  for batch,reps in [(1,30),(256,10),(1024,3)]:
   z=x[7500:7500+batch];cc=c[7500:7500+batch];zz=tensor(z);ct=torch.tensor(cc,dtype=torch.long)
   methods={'compiled_lookup':lambda:lookup(z,cc),'original_sparse':lambda:original(z,cc),'cnn_raw':lambda:neural(z,cc),'cnn_tensor':lambda:forward(zz,ct)};times={k:[] for k in methods}
   for fn in methods.values():
    for _ in range(3):fn()
   for i in range(9):
    order=list(methods) if i%2==0 else list(methods)[::-1]
    for k in order:
     st=time.perf_counter()
     for _ in range(reps):methods[k]()
     times[k].append(1000*(time.perf_counter()-st)/reps)
   rows.append(dict(batch=batch,median_ms={k:float(np.median(v)) for k,v in times.items()},raw_ms=times))
  result=dict(seed=42006,alpha=model.alpha,unique_keys=len(keys),lookup_bytes=keys.nbytes+masks.nbytes+w.nbytes+8,cnn_weight_bytes=sum(v.numel()*v.element_size() for v in net.parameters()),max_abs_diff=float(delta),test_excess=float(np.mean((lookup(x[7500:],c[7500:])-truth[7500:])**2)),rows=rows)
  Path('lookup_results_42006.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
