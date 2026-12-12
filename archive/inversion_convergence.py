import inversion_compare as base
import torch as t, csv, argparse
from torch.nn import functional as F

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--max-steps',type=int,default=3000);p.add_argument('--patience',type=int,default=5);p.add_argument('--output',default='inversion_convergence.tsv');a=p.parse_args()
 stats=[]
 def fit(m,x,y,n):
  opt=t.optim.Adam(m.parameters(),lr=.015);best=float('inf');state=None;stale=0
  # convergence measured on full dream training objective, not held-out labels
  for step in range(1,a.max_steps+1):
   ix=t.randint(len(x),(128,));opt.zero_grad();loss=F.binary_cross_entropy_with_logits(m(x[ix]),y[ix]);loss.backward();opt.step()
   if step%100==0:
    with t.no_grad(): v=F.binary_cross_entropy_with_logits(m(x),y).item()
    if best-v>1e-5: best=v;state={k:v.detach().clone() for k,v in m.state_dict().items()};stale=0
    else: stale+=1
    if stale>=a.patience: break
  if state is not None:m.load_state_dict(state)
  stats.append((step,stale>=a.patience))
 base.fit=fit
 with open(a.output,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','parameters','test_accuracy','dream_rmse','updates','fits_plateaued','fits_total'])
  for s in range(a.seeds):
   stats.clear();rows=base.run(s,1)
   groups=[stats[:1],stats[1:2],stats[2:14],stats[14:26],stats[26:38]]
   for r,g in zip(rows,groups):
    r[5]=sum(v[0] for v in g);r.extend([sum(v[1] for v in g),len(g)]);w.writerow(r)
   f.flush();print(rows,flush=True)
if __name__=='__main__':main()
