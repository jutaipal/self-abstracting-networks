"""Necessary conditions only: omitted competitors may suppress more reported paths."""
import json,sys,zipfile
from collections import defaultdict
from replay_autoseed import screen
def bounds(d):
    groups=defaultdict(dict)
    for r in d['rows']:
        groups[tuple(r['parent'])][tuple(r['path'])]=r
    if d['parameters']['motif']!=4095:raise ValueError('clique root required')
    for parent,rows in groups.items():
        if len(parent)>2:continue
        peaks,sh,_=screen(parent,{p:round(r['excess']*d['parameters']['draws']) for p,r in rows.items()})
        passed={p for p,r in rows.items() if r['pass']}
        yield dict(parent=parent,reported=len(rows),passed=len(passed),
                   possible_peaks=sorted(peaks&passed),possible_shoulders=sorted(set(sh)&passed),
                   excluded=sorted(passed-peaks-set(sh)))
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z:d=json.loads(z.read('fly_owner12.json'))
    print(json.dumps(list(bounds(d)),indent=2))
