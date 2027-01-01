"""Test the precommitted paired designs on re-keyed actions and sensor losses."""
import json
from pathlib import Path
import sys

from apparatus import concept, PATHS, readout, SemanticComposer, stream, world


def infer(q, obs):
    if q is None:
        return None
    matches=[i for i,c in enumerate(q["classes"]) if obs in c]
    return matches[0] if len(matches)==1 else None


def audit(seed,modes):
    engine=SemanticComposer()
    rng=stream(seed,"fresh/untagged")
    left,right=concept(rng),concept(rng)
    reference=[]
    for mode in modes:
        checks=engine.compose(base=left,inject=[right],mode=mode,target_medium="science",
                              use_masterpiece_vector=False,use_kintsugi_vector=False).gigo_coherence_checks
        keep=any("every source concept must remain individually recognizable" in c for c in checks)
        drop=any("verify ZERO peeled motifs" in c and right.name in c for c in checks)
        if keep==drop:
            raise ValueError("ambiguous audit")
        reference.append(keep)
    if sum(reference)!=1:
        raise ValueError("expected one positive action")
    return reference.index(True)


def test(d,mirror):
    seed=d["seed"]
    slots,modes=world(seed,0)
    if stream(seed,"fresh/order").randrange(2)^mirror:
        modes.reverse()
    trials=[]
    faults=[0]+[1<<j for j in range(PATHS)]+[d["complete_loss"]]
    for fault in faults:
        record=[fault]
        for arm in ("probe","baseline"):
            q=d[arm]
            # Same nuisance variables within each comparison. The decoder
            # only sees the responses and the unmodified design.
            mask=q["mask"] & ~fault
            obs=[readout(slots,mode,mask,stream(seed,f"fresh/{mirror}/{fault}"))[0]
                 for mode in modes]
            record.append([obs,infer(q,obs)])
        trials.append(record)
    return dict(seed=seed,mirror=mirror,trials=trials,reference=audit(seed,modes))


if __name__=="__main__":
    designs=json.loads(Path(sys.argv[1]).read_text())
    results=[test(d,m) for d in designs for m in (0,1)]
    Path(sys.argv[2]).write_text(json.dumps(results,separators=(",",":"))+"\n")
    for i in (1,2):
        for sl in (slice(0,7),slice(7,8)):
            pairs=[(t[i][1],r["reference"]) for r in results for t in r["trials"][sl]]
            print(i,sl,len(pairs),sum(a==b for a,b in pairs),sum(a is None for a,_ in pairs))
