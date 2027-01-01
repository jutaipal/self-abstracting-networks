"""Only native calls and explicit observation boundaries. No translation rules."""
import itertools as it
import numpy as np

from san.visionary.semantic_composer import SemanticComposer, StructuralConcept
from san.hasa.red_plenty import ContinuousKantorovichMixResult, apply_kantorovich_continuous_mixer
from san.hasa.frame_consolidator import ProofRoute, routes_conflict_key, frame_supports_route

SC = SemanticComposer()
SCOPS = ("fuse2", "fuse3", "inject", "peel")
MIX = {"half": .5, "quarter": .25, "three_eighths": .375, "third": 1/3}
SEEDS = (81231,81232,81233)


def concept(x, label):
    return StructuralConcept(label, "probe", "continuous", "slow_macro", "linear_arc",
                             *map(float, x), macro_invariants=("keep-"+label,),
                             injectable_motifs=("probe-"+label,))


def sc(name, xs, labels=None):
    if labels is None:
        labels = [f"p{i}" for i in range(len(xs))]
    args = [concept(x,lab) for x,lab in zip(xs,labels,strict=True)]
    if name in ("fuse2","fuse3"):
        return SC.compose(inject=args, mode="orthogonal_fuse", target_medium="science")
    return SC.compose(base=args[0], inject=args[1:], target_medium="science",
                      mode={"inject":"nested_inject","peel":"contrast_peel"}[name])


def raw(bp, perm):
    return np.asarray(bp.target_vector_7d[-3:])[perm]


def ha(name, xs):
    a = MIX[name]
    params = ContinuousKantorovichMixResult(a,a,0.,0.,0.,False,False,0.,0,0)
    return apply_kantorovich_continuous_mixer(params, *xs)


def route(k, assignment):
    return ProofRoute(k, "obs", assignment, 1, 0)


def conflict(a,b):
    return routes_conflict_key(route("L",a), route("R",b)) is not None


def key_table():
    return {(x,y):conflict({"k":x},{"k":y}) for x,y in it.product((None,False,True),repeat=2)}


def density_conflict(a,b):
    bp = sc("fuse2", [[a,.5,.5],[b,.5,.5]])
    return any(c.axis=="density" for c in bp.conflicts)
