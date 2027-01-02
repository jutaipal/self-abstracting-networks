import json,sys
from pathlib import Path
from exact import exact,ex
name,a,u,digest=next(ex.series(Path(sys.argv[1])))
x,y,parts=ex.data(a)
old=json.loads(Path('exact/co2_13513_0.json').read_text())
new=ex.episode(x,y,parts,u,13513,False,worker=exact,cap=192)
new.update(digest=digest,unit=u)
for d in [new,old]:
    d.pop('prep')
    for r in d['rows']:r.pop('seconds')
def canonical(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))
assert canonical(new)==canonical(old)
print('CO2 exact repeat matched except clocks')
