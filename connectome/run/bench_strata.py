"""Compare greedy discovery using matched rewires, three parent tests per run."""
from toy_check import run

if __name__=='__main__':
 for stratified in (False,True):
  print('stratified',stratified,flush=True)
  for seed in (731,732):
   for level in ('sparse','dense'):
    for control in (False,True):
     print(run(seed,control,level,engine='c',workers=4,draws=299,stratified=stratified),flush=True)
