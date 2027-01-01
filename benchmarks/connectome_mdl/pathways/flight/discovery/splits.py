"""Recreate the locked fivefold manoeuvre partition from the filtered manifest."""
import sys,json
from pathlib import Path
import numpy as np
from inputs import SEED,save
def make(entries):
    rows=[dict(id=r['id'],kind=r['kind']) for r in entries if r['retained']]
    rng=np.random.default_rng(SEED)
    for label,offset in [('evasion',0),('saccade',2)]:
        indices=[i for i,r in enumerate(rows) if r['kind']==label]
        for j,i in enumerate(rng.permutation(indices)):
            rows[i]['fold']=(j+offset)%5
    assert len(set(r['id'] for r in rows))==135
    assert np.array_equal(np.bincount([r['fold'] for r in rows]),[27]*5)
    return rows
if __name__=='__main__':
    out=Path(sys.argv[1])
    save(out/'folds.json',make(json.loads((out/'episodes.json').read_text())))
