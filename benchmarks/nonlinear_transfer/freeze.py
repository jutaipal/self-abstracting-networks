"""Fit and serialize the donor writer before reading the recipient panel."""
from pathlib import Path
import sys
from benchmarks.weighted_translation.return_code.run import DONORS,get_models,PREVIOUS,store
from .discover import encoder,recover,select


def run(out):
    nets = get_models(PREVIOUS,0)
    donors = {k:nets[k] for k in DONORS}
    ops,library,trace = recover(donors)
    results,best = select(donors,encoder(),ops)
    out.mkdir(exist_ok=True,parents=True)
    store(out/"donors.json.gz",dict(details=trace,terms=ops,choices=results,best=best))
    (out/"writers.bin").write_bytes(library)
    print(len(library),results[best],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
