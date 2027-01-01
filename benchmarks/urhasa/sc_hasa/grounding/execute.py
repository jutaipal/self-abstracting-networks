"""External reference semantics for SC's two templates. Only the apparatus reads text."""
from dataclasses import replace
import json
from pathlib import Path
import re
import sys

from apparatus import concept, nonce, SEEDS, SemanticComposer, stream, target, world
from effect_fit import bit, identify_effect, infer, changed


def execute(instruction, state):
    # Exactly one concrete motif. Fail closed on other instruction templates.
    add=re.fullmatch(r"Orthogonally nest \[[^\]]+\] '([^']+)' inside residual/transitional slots of \[[^\]]+\] without altering \[.+\]'s macro target landmarks\.",instruction)
    if add:
        return state | {add[1]}
    remove=re.fullmatch(r"PEEL / SUBTRACT \[[^\]]+\]: remove '([^']+)' completely from the output\.",instruction)
    if remove:
        return state - {remove[1]}
    raise ValueError(instruction)


def apparatus(seed,mirror):
    _,modes=world(seed,mirror)
    rng=stream(seed,"effect/calibrate")
    words=[nonce(rng) for _ in range(3)]
    index=rng.randrange(len(words))
    base=concept(rng)
    donor=replace(concept(rng),injectable_motifs=(words[index],))
    def sample(q):
        state={word for j,word in enumerate(words) if bit(q,j)}
        bits=[]
        for mode in modes:
            bp=SemanticComposer().compose(base=base,inject=[donor],mode=mode,target_medium="science",
                                          use_masterpiece_vector=False,use_kintsugi_vector=False)
            instruction,=bp.nested_injection_rules
            out=execute(instruction,state)
            if out-set(words):
                raise ValueError("unexpected operand")
            bits.append(sum(1<<j for j,w in enumerate(words) if w in out))
        return bits
    return sample,index


def fit(seed,mirror):
    sample,j=apparatus(seed,mirror)
    result=identify_effect(3,sample,target())
    # Negative sensors. Keep all model tables, including nonconstant effects.
    controls={}
    for name,sense in (("blank",lambda q,y:q),("toggle",lambda q,y:q^(1<<j)),
                       ("bad_target",lambda q,y:y^(1<<j)),("bad_all",lambda q,y:y^7)):
        log=[[q,[sense(q,x) for x in y]] for q,y in result["log"]]
        count,table=infer(3,log)
        controls[name]=dict(log=log,changed=changed(table),table=table,remaining=count)
    result.update(seed=seed,mirror=mirror,controls=controls,actual_site=j)
    return result


if __name__=="__main__":
    fitted=[fit(seed,m) for seed in SEEDS for m in (0,1)]
    Path(sys.argv[1]).write_text(json.dumps(fitted,separators=(",",":"))+"\n")
    print("Compiled",sum(f["program"] is not None for f in fitted),"transition models")
