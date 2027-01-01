"""Fresh, satisfiable mixed trees. No use of the first scorer or its rule parser."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from san.hasa.urhasa import Writer
from san.hasa.urhasa.interventions import observed_language
from san.hasa.frame_consolidator import frame_supports_route
from san.visionary.semantic_composer import SemanticComposer
from apparatus import concept, nonce, route, stream, target, world


def shape(depth, rng):
    if depth==0:
        return "."
    # F is binary fusion. Each action carries a distinct address.
    node=rng.choice("01F")
    other=rng.randrange(min(3,depth))
    left,right=shape(depth-1,rng),shape(other,rng)
    if rng.randrange(2):
        left,right=right,left
    return node+left+right


def witness(tree,modes,rng):
    engine=SemanticComposer()
    events=[]
    expression=iter(tree)
    def visit():
        symbol=next(expression)
        if symbol==".":
            return replace(concept(rng),granularity=rng.choice(("continuous","discrete_atomic")),
                           timescale=rng.choice(("slow_macro","fast_micro")))
        left,right=visit(),visit()
        if symbol=="F":
            bp=engine.compose(inject=[left,right],mode="orthogonal_fuse",target_medium="science")
        else:
            n=rng.randint(1,3)
            right=replace(right,injectable_motifs=tuple(nonce(rng) for _ in range(n)))
            bp=engine.compose(base=left,inject=[right],mode=modes[int(symbol)],target_medium="science",
                              context_gate="local",use_masterpiece_vector=False,use_kintsugi_vector=False)
            # Scoring uses the separate audit section, never the operation instructions.
            excluded=any("verify ZERO peeled motifs" in c and right.name in c
                         for c in bp.gigo_coherence_checks)
            retained=any("every source concept must remain individually recognizable" in c
                         for c in bp.gigo_coherence_checks)
            if retained==excluded:
                raise ValueError("ambiguous native audit")
            events.append((int(symbol),int(retained),n,len(bp.conflicts)))
        vals=[(v+1)/2 for v in bp.target_vector_7d[-3:]]
        return replace(concept(rng),density=vals[0],syncopation=vals[1],tension=vals[2],
                       granularity=left.granularity,timescale=right.timescale)
    visit()
    if next(expression,None) is not None or not events:
        raise ValueError("unexpected syntax")
    return events


def truth(requirements,reference):
    candidate=route({str(j):bool(x) for j,x in enumerate(requirements)})
    answers=[]
    for changed in [-1,*range(len(reference))]:
        state={str(j):bool(x)^(changed==j) for j,x in enumerate(reference)}
        answers.append(str(int(frame_supports_route(state,candidate))))
    return "".join(answers)


def score(f,depth):
    seed,mirror=f["seed"],f["mirror"]
    lang=target()
    supports=tuple(v[0] for v in f["versions"])
    writer=Writer.decode(f["program"],observed_language(supports),lang)
    directions=[lang.evaluate(writer.write((op,0,1)),0,1) for op in ("p0","p1")]
    _,modes=world(seed,mirror)
    rng=stream(seed,f"independent/satisfiable/{depth}")
    trees=[]
    while len(trees)<4:
        t=shape(depth,rng)
        if ("0" in t or "1" in t) and t not in trees:
            trees.append(t)
    for i,t in enumerate(trees):
        events=witness(t,modes,stream(seed,f"independent/audit/{depth}/{i}"))
        reference=[e[1] for e in events]
        pred=[directions[e[0]] for e in events]
        fixed=[int(e[0]==0) for e in events]
        corrupted=pred.copy()
        corrupted[len(pred)//2]^=1
        states=[truth(r,reference) for r in (pred,fixed,[1-x for x in pred],corrupted)]
        yield [seed,mirror,depth,t,"".join(map(str,reference)),"".join(map(str,pred)),
               sum(e[2] for e in events),sum(e[3]>0 for e in events),*states]


if __name__=="__main__":
    frozen=json.loads(Path(sys.argv[1]).read_text())
    with Path(sys.argv[2]).open("w") as h:
        for item in frozen:
            for depth in (3,5,7):
                for row in score(item,depth):
                    print(json.dumps(row,separators=(",",":")),file=h)
