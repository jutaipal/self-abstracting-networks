"""Equal-example and equal-step post hoc intervention on prefix diversity."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from terrain import grammar, rows, SEEDS, PANELS, SEEN
from fit import fit, encode, outputs, Encoder, state_hash
from evaluate import metrics, DEST


def enriched(seed):
    x,y,g = rows(seed,'train')
    tok,_ = grammar(seed)
    # Lists are grouped in blocks of four (two layouts and two orientations).
    # All four share the length and unordered frequencies.
    rng = np.random.default_rng([seed,820])
    choices = rng.integers(0,2,len(g)//4)
    for block,layout in enumerate(choices):
        for twin in (0,1):
            base = (4*block+2*layout+twin)*len(SEEN)
            i,j = base+4,base+5
            assert x[i][:2]==(tok['E'],tok['A']) and x[j][:2]==(tok['F'],tok['D'])
            x[i] = (tok['E'],tok['D'])+x[i][2:]
            x[j] = (tok['F'],tok['A'])+x[j][2:]
            y[i],y[j] = y[j],y[i]
    return x,y,g


if __name__=='__main__':
    cache = Path(sys.argv[1])
    records = {}
    for seed in SEEDS:
        x,y,g = enriched(seed)
        records[seed] = fit(seed,'diverse',cache,(x,y,g))
        print('selected',seed,records[seed]['epoch'])
        (DEST/f'{seed}_diverse.json').write_text(json.dumps(records[seed],indent=1)+'\n')
    for seed in SEEDS:
        m = Encoder(True)
        state = torch.load(cache/f'{seed}_diverse.pt',weights_only=True,map_location='cpu')
        assert state_hash(state)==records[seed]['sha256']
        m.load_state_dict(state)
        scores = {}
        arrays = {}
        for panel in PANELS:
            x,y,g = rows(seed,panel)
            xr,_,_ = rows(seed,panel,reverse=True)
            for key,z in [(panel,x),(panel+'_reversed',xr)]:
                arrays[key] = outputs(m,encode(z)).double().softmax(1).numpy()
            scores[panel] = metrics(arrays[panel],arrays[panel+'_reversed'],y,g,grammar(seed)[1])
        np.savez_compressed(DEST/f'{seed}_intervention.npz',**arrays)
        records[seed]['test'] = scores
        (DEST/f'{seed}_diverse.json').write_text(json.dumps(records[seed],indent=1,allow_nan=False)+'\n')
    for panel in PANELS:
        print(panel,{k:round(float(np.mean([v['test'][panel][k] for v in records.values()])),4)
                 for k in ('seen','base_nontie','novel_joint','double_joint','novel_flip')})
