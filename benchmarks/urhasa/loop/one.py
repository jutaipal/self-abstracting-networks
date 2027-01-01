"""One active question with two competing signed source functions."""
import json
import numpy as np
from fit import OUT,load
from terrain import SEEDS
from transfer import TEST,CAL,assess,memory
from followup import prepare


def run(seed):
    _,lib,_,data = prepare(seed)
    bank,_ = memory(seed)
    _,rec = load('masked',seed,'oval')
    signs = {}
    for phase in rec['history'][1:]:
        change = phase['revision']
        if change['accepted']:
            for cell in change['attempted']:
                signs[tuple(sorted(cell['route']))] = int(np.sign(cell['amplitude']))
    hypotheses = lib[CAL:]*np.array([signs[k] for k in bank])
    role = data['roles'][CAL:]
    rows = np.arange(TEST)
    # Lock the question using only the two stored predictions on unlabelled inputs.
    disagree = hypotheses[:,:32,0]!=hypotheses[:,:32,1]
    active = disagree.argmax(1)
    target = hypotheses[rows,:,role]
    result = {}
    for tag,ix in [('first',np.zeros(TEST,dtype=int)),('chosen',active)]:
        match = hypotheses[rows,ix]==target[rows,ix,None]
        prob = ((hypotheses[:,40:]>0)*match[:,None,:]).sum(2)/match.sum(1)[:,None]
        result[tag] = dict(metrics=assess(prob,target[:,40:]>0),
            identified=int((match.sum(1)==1).sum()),index=ix.tolist(),
            compatible=match.astype(int).tolist(),roles=role.tolist())
    return result


if __name__=='__main__':
    results = [run(s) for s in SEEDS]
    (OUT/'one.json').write_text(json.dumps(results,indent=1)+'\n')
    for tag in ('first','chosen'):
        print(tag,sum(x[tag]['identified'] for x in results),
            np.mean([x[tag]['metrics']['acc'] for x in results]))
