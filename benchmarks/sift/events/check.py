"""Run with the cache directory argument after the replay. No network when cached."""
import sys
from pathlib import Path
from events import data,history,day,vote,before,quotes,debate,effects,mean

root=Path(sys.argv[1])
for year,cut,rival in [('08','2008-10-28','McCain'),('12','2012-10-30','Romney')]:
    market=data(root,'intrade'+year)
    polls=data(root,'polls'+year)
    observed=before(quotes(market),polls,day(cut),rival)
    for row in market:
        if row['day']>cut:
            row.update(PriceD='99',VolumeD='100')
    for row in polls:
        if (day(cut)-day(row['middate'])).days<7:
            row['Obama']='99'
    assert observed==before(quotes(market),polls,day(cut),rival)

for horizon in (7,28):
    result=vote(root,horizon)
    rows=result['rows']
    assert all(v['inputs'][2]<=result['cutoff'] for v in rows.values())
    for base in ('price','price_calibrated'):
        gain=[(r['forecasts'][base]-r['actual'])**2-(r['forecasts']['joint']-r['actual'])**2
              for r in rows.values()]
        print(horizon,base,'minimum leave-one-out gain',(sum(gain)-max(gain))/(len(gain)-1))
    print('Brier',result['brier'])

print('Gallup',debate(root)['event'])
raw=data(root,'games')
rows=history(raw)
m=effects(rows)
assert m==effects(rows)
assert not set(r[0] for r in rows if r[1]<=2017)&set(r[0] for r in rows if r[1]>2017)
print('Replayed football predictions, 499 rotations and season bootstraps exactly.')
