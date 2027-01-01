"""Integration test of the frozen functions with independent numerical evidence.
Supply each consumer its own input record. Leave the raw files untouched."""
import hashlib
import json
from pathlib import Path

import numpy as np
from san.visionary.semantic_composer import SemanticComposer
from san.hasa.red_plenty import ContinuousKantorovichMixResult

from sources import plan,demonstrations,CAL
from run import score,dump,calibrate,OUT


def inputs():
    raw = OUT/'direct.json'
    calibration = json.loads((OUT/'red.json').read_text())
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==calibration['source']
    assert tuple(calibration['cal'])==CAL
    banks = json.loads(raw.read_text())
    for s,abc,p in plan():
        bank = banks[str(s)]
        evidence = []
        for j,(x,target) in enumerate(demonstrations(s,abc)):
            sc = SemanticComposer().compose_numeric(x,target,seed=s*10+j)
            state = sc.stabilizer_
            desc = [[k,list(map(int,idx)),float(w)]
                    for (k,idx),w in zip(state.term_specs_,state.term_weights_,strict=True)]
            y = sum(round(w)*x[:,idx].prod(1) for k,idx,w in desc if round(w))
            evidence.append(dict(sc_specs=desc,accepted=bool(np.max(abs(y-target))<1.e-8)))
        assert evidence==bank['learned']
        bank['evidence'] = evidence
    assert calibrate(banks)==calibration['mixers']
    return banks,{k:ContinuousKantorovichMixResult(**v) for k,v in calibration['mixers'].items()}


if __name__=='__main__':
    banks,mixers = inputs()
    dump(OUT/'results.json',score(banks,mixers))
