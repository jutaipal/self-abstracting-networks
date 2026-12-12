"""Supported-dream circuit search. Python standard library only.
Gate cost = one two-input AND/OR/XOR or one NOT. Inputs free.
Search uses only supported teacher responses; heldout labels evaluated after selection.
"""
import argparse,random,csv,math

def run(seed,capacity,budget,mode):
 r=random.Random(seed); n=6; N=n*n; full=(1<<N)-1
 a=set(r.sample(range(n),3)); b=set(r.sample(range(n),3))
 truth=sum(1<<(i*n+j) for i in range(n) for j in range(n) if (i in a) != (j in b))
 hidden=set(r.sample(range(N),12)); support=full^sum(1<<k for k in hidden)
 teacher=truth&support; positives=teacher.bit_count()
 # Initial circuit: one AND per positive pair and binary OR reduction.
 original=2*positives-1
 inputs=[sum(1<<(i*n+j) for j in range(n)) for i in range(n)]+[sum(1<<(i*n+j) for i in range(n)) for j in range(n)]
 # Node records: (truth table, set of gate IDs, expression). A gate's cost includes shared ancestors once.
 nodes=[(v,frozenset(),str(i)) for i,v in enumerate(inputs)]
 archive=list(nodes); best=(teacher,original,'memoriser'); peak=original; first=-1
 # Only the memorised positive pair terms are available in the old circuit.
 for i in range(n):
  for j in range(n):
   if teacher>>(i*n+j)&1:
    archive.append((1<<(i*n+j),frozenset({len(archive)}),f'({i}&{n+j})'))
 seen={v:len(g) for v,g,e in archive}; nextid=len(archive)
 # New candidate library is a temporary reserve; each proposal combines two existing nodes.
 # Capacity bounds size of candidate circuit, not total archive memory.
 for step in range(budget):
  if mode=='prune': break
  if mode in ('bridge','bridge_balanced'):
   # Keep intermediate features small; try to connect them to the output in one step.
   p,q=r.sample(archive,2) if mode=='bridge' else (r.choice(nodes),r.choice(archive))
   v,g,e=p; w,h,f=q
   op=r.choice(('AND','OR','XOR','NOT'))
   out={'AND':v&w,'OR':v|w,'XOR':v^w,'NOT':full^v}[op]
   anc=g if op=='NOT' else g|h
   cost=len(anc)+1
   if cost>min(2,(capacity-1)//2) or seen.get(out,10**9)<=cost: continue
   new=(out,anc|{nextid},f'~{e}' if op=='NOT' else f'({e} {op} {f})'); nextid+=1
   seen[out]=cost
   for v2,g2,e2 in archive:
    c=len(new[1]|g2)+1
    if c>=best[1] or c>capacity: continue
    for op2,z in [('AND',out&v2),('OR',out|v2),('XOR',out^v2)]:
     if not ((z^teacher)&support):
      best=(z,c,f'({new[2]} {op2} {e2})'); first=step if first<0 else first
   archive.append(new); peak=max(peak,original+capacity)
   continue
  # Bias towards small circuits, but not toward particular gates or hierarchy.
  p,q=r.sample(archive,2); op=r.choice(('AND','OR','XOR','NOT'))
  v,g,e=p; w,h,f=q
  if op=='NOT': out=full^v; ancestors=g; expr=f'~{e}'
  else:
   out={'AND':v&w,'OR':v|w,'XOR':v^w}[op]; ancestors=g|h; expr=f'({e} {op} {f})'
  cost=len(ancestors)+1
  if cost>capacity or seen.get(out,10**9)<=cost: continue
  # Immediate selection rejects any intermediate which does not itself match known output.
  if mode=='immediate' and ((out^teacher)&support): continue
  seen[out]=cost; archive.append((out,ancestors|{nextid},expr)); nextid+=1
  if not ((out^teacher)&support) and cost<best[1]:
   best=(out,cost,expr); first=step if first<0 else first
  # bounded archive, keeping inputs and a random subset of proposals
  if len(archive)>180:
   k=r.randrange(12,len(archive)); archive.pop(k)
  peak=max(peak,original+cost)
 out,cost,expr=best
 return dict(seed=seed,mode=mode,capacity=capacity,budget=budget,original=original,cost=cost,heldout_accuracy=1-((out^truth)&(full^support)).bit_count()/12,escape=int(cost<original),first_escape=first,peak_candidate_plus_original=peak,expression=expr)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=20);p.add_argument('--budget',type=int,default=10000);p.add_argument('--out',default='lockin_results.tsv');args=p.parse_args()
 rows=[]
 for seed in range(args.seeds):
  for mode,cap,budget in [('prune',0,0),('immediate',12,args.budget)]+[('protected',c,b) for c in (2,4,6,12) for b in (args.budget//10,args.budget)]+[(m,c,b) for m in ('bridge','bridge_balanced') for c in (3,5,9) for b in (args.budget//10,args.budget)]:
   rows.append(run(seed,cap,budget,mode))
 with open(args.out,'w') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');wr.writeheader();wr.writerows(rows)
 for key in sorted(set((x['mode'],x['capacity'],x['budget']) for x in rows)):
  s=[x for x in rows if (x['mode'],x['capacity'],x['budget'])==key];print(key,'escape',sum(x['escape'] for x in s),'/',len(s),'mean gates',sum(x['cost'] for x in s)/len(s),'accuracy',sum(x['heldout_accuracy'] for x in s)/len(s))
