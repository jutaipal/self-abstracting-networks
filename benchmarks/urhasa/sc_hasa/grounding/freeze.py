"""Pre-test run. No stored action examples, model files or sign anchors."""
import json
import sys
from pathlib import Path

from san.hasa.urhasa.interventions import identify, channels, compile_experiment
from apparatus import SEEDS, PATHS, paired, target


def fit(seed, mirror):
    audit = identify(PATHS,paired(seed,mirror,"fit"),budget=PATHS)
    pair = compile_experiment(audit,target())
    out = dict(seed=seed,mirror=mirror,trace=audit.transcript,versions=audit.survivors,
               ports=channels(audit.supports), orientation=audit.orientation, program=None)
    if pair is not None and not pair.forward.missing:
        writer = pair.forward
        out.update(program=writer.encode(),rules=writer.rules,attempts=writer.history[-1].attempts,
                   reverse_missing=pair.backward.missing)
    return out


if __name__=="__main__":
    frozen=[fit(s,flip) for s in SEEDS for flip in (0,1)]
    Path(sys.argv[1]).write_text(json.dumps(frozen,sort_keys=True,separators=(",",":"))+"\n")
    print(frozen[0])
    print("Runs",len(frozen),"compiled",sum(f["program"] is not None for f in frozen))
