"""Replay the same random-init CNN through longer predeclared budgets."""
from pathlib import Path
src=Path(__file__).with_name('cnn_pwm_pilot.py').read_text()
def replace(old,new):
 global src
 assert src.count(old)==1,old
 src=src.replace(old,new)
replace("out=Path(f'cnn_pwm_{seed}.json')", "out=Path(f'cnn_pwm_long_{seed}.json')")
start=src.index(" ridge('frozen_seed_affinity'");stop=src.index(" for name,init in",start)
src=src[:start]+src[stop:]
replace("[('random_cnn',None),('seeded_cnn',weights)]", "[('random_cnn',None)]")
replace("best=None;trace=[];st=time.perf_counter()", "best=None;trace=[];snapshots=[];st=time.perf_counter()")
replace("range(1,25)", "range(1,193)")
replace("if epoch in (6,12,24):print(name,epoch,val,elapsed,flush=True)", "if epoch in (24,48,96,192):\n    snapshots.append((epoch,elapsed,best));print(name,epoch,val,elapsed,flush=True)")
start=src.index("  elapsed=time.perf_counter()-st+(disc if init is not None else 0);net.load_state_dict")
stop=src.index("if __name__==",start)
src=src[:start]+'''  for budget,elapsed,best in snapshots:
   net.load_state_dict(best[2]);net.eval()
   infer=lambda z,cc:predict(tensor(z),torch.tensor(cc,dtype=torch.long))
   metrics(f'{name}_{budget}',predict(X,C),infer(b,c1)-infer(a,c1),elapsed,sum(p.numel() for p in net.parameters()),infer,dict(best_epoch=best[1],best_val=best[0]))
'''+src[stop:]
exec(compile(src,'long_control_expanded.py','exec'))
