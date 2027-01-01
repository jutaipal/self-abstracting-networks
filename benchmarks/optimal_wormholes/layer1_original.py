"""Frozen original Wave 0 workloads. Keep grouped SC's local calibration task."""
import sys
from pathlib import Path
import numpy as np
from wave0 import SEEDS,FIT,VALID,N,W,anchor,fixture,ingest,SemanticComposer
from layer1_views import fit_peeler,oval_fit,oval_view
from layer1_fast import group_radii
from check_entry import save


def run(out,archive):
    records=[]
    known={name:np.array([list(map(int,x.split(","))) for x in rows])
           for name,e,*rows in (line.split("\t") for line in (archive/"blocks.tsv").read_text().splitlines())}
    for seed in SEEDS:
        args,truth=fixture(seed)
        evidence=ingest(*args)
        measured=anchor(evidence.raw,evidence.anchors)
        fit=FIT*N*W
        cut=FIT+VALID
        x=evidence.context.reshape(-1,3)
        # Reference context law from the original synthetic instrument.
        blanks=np.random.default_rng(331000+seed).uniform(-1,1,(256,3))
        oval=np.column_stack([x,oval_view(oval_fit(x[:fit],blanks),x)])
        groups,radii=group_radii(x[:fit],x)
        peeler=fit_peeler(x[:fit])
        assert groups==[m.dims for m in peeler.manifolds_]
        extra=peeler.generate_topology_directed_features(x)
        views=dict(original=x,oval=oval,group=np.column_stack([oval,*radii]),
                   topology=np.column_stack([oval,extra.X_features]))
        for name,v in views.items():
            model=SemanticComposer().compose_numeric(v[:fit],truth[:FIT].ravel(),
                base_pred=measured[:FIT].ravel(),groups=np.repeat(np.arange(FIT),N*W),
                seed=seed,max_common_terms=6,max_context_gates=3,max_dormant_recoveries=3)
            pred=model.predict(v[fit:],base_pred=measured[FIT:].ravel()).mean.reshape(-1,N,W)
            valid=np.mean((pred[:VALID]-truth[FIT:cut])**2)<np.mean((measured[FIT:cut]-truth[FIT:cut])**2)
            y=pred[VALID:] if valid else measured[cut:]
            for label,p,ref in zip(evidence.source[cut:],y,truth[cut:]):
                same=np.array_equal(np.rint(p).astype(int),known[label+"_sc"])
                if name=="original":
                    assert same
                records.append(dict(source=label,view=name,d=v.shape[1],selected=int(valid),
                    mse=float(np.mean((p-ref)**2)),worst=float(np.max(abs(p-ref))),same=int(same),
                    exact=int(np.array_equal(np.rint(p),ref)),terms="|".join(model.explain_terms())))
    save(out/"original.tsv",records)
    for name in views:
        rs=[r for r in records if r["view"]==name]
        print(name,"RMSE",round(float(np.sqrt(np.mean([r["mse"] for r in rs]))),7),
              "same rounded blocks",sum(r["same"] for r in rs),
              "exact vs truth",sum(r["exact"] for r in rs),"of",len(rs))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
