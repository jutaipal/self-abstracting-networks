"""Replace named tier flags with finite, data-derived commitments for this toy."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from induce import fixtures, Grammar, fit_contexts
from san.hasa.frame_consolidator import MechanismPortfolio, ProofRoute, SelfAbstractingFrameConsolidator

ROOT=Path(__file__).resolve().parent


def main():
    raw=json.loads((ROOT/"laws.json").read_text())
    X,ys,(tr,va,te),_=fixtures()
    grammars={d:Grammar(d) for d in [1,2]}
    portfolios=[]
    for j in range(3):
        choices=[]
        for d,g in grammars.items():
            model=raw["results"][str(d)]["models"][j]
            if model is None:
                continue
            p=g.predict(model,X[tr])
            # Same query means the same tuple, regardless of its context label.
            commitments={str(tuple(map(int,q))):bool(v) for q,v in zip(X[tr],p)}
            r=ProofRoute(f"{j}/{d}",f"degree-{d}",commitments,model["bits"]+1,0,
                         checker_passed=bool(np.array_equal(p,ys[j][tr])),
                         expression=" and ".join(model["clauses"]))
            choices.append(r)
        portfolios.append(choices)
    data=[]
    for spec in ((0,0,0,0),(0,0,1,1),(0,1,2,0)):
        ps=[MechanismPortfolio(str(i),portfolios[j]) for i,j in enumerate(spec)]
        result=SelfAbstractingFrameConsolidator().consolidate(ps,er_max=0)
        independent=fit_contexts(grammars[2],X[tr],[ys[j][tr] for j in spec])["optimum"]
        assert result.n_frames_required==independent["k"]
        data.append(dict(contexts=spec,frames=result.n_frames_required,
                    frame_assignment=result.frame_assignment,selected=[r.route_id for r in result.chosen_routes.values()],
                    per_context_sum=result.total_mdl_bits,conflicts=len(result.conflict_edges)))
    # Two-part code for the fixed 3-theory partition. Shared grammar vs local tags.
    strategies=[]
    for choices in product(*portfolios):
        degrees=[r.tier for r in choices]
        global_ok=len(set(degrees))==1
        bits_def=sum(r.mdl_bits-1 for r in choices)
        # mode flag + either 1 global or 3 local degree bits + route code + definitions.
        strategies.append(dict(choices=degrees,global_bits=1+1+11+bits_def if global_ok else None,
                               local_bits=1+3+11+bits_def))
    print(data,strategies)
    (ROOT/"bridge.json").write_text(json.dumps(dict(contexts=data,codes=strategies),indent=2)+"\n")


if __name__=="__main__":
    main()
