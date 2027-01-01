"""Fresh held-out expressions. The training executor is deliberately absent here."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from san.hasa.urhasa import Writer
from san.hasa.frame_consolidator import frame_supports_route
from apparatus import concept, nonce, route, SemanticComposer, stream, target, world
from effect_fit import bit, source
from satisfiable import shape


def events(expr, modes, rng):
    engine=SemanticComposer()
    keys=[nonce(rng) for _ in range(3)]
    it=iter(expr)
    out=[]
    def visit():
        op=next(it)
        if op==".":
            return concept(rng)
        l,r=visit(),visit()
        if op=="F":
            bp=engine.compose(inject=[l,r],mode="orthogonal_fuse",target_medium="science")
        else:
            k=rng.randrange(3)
            r=replace(r,injectable_motifs=(keys[k],))
            bp=engine.compose(base=l,inject=[r],mode=modes[int(op)],target_medium="science",
                              use_masterpiece_vector=False,use_kintsugi_vector=False)
            positive=any("every source concept must remain individually recognizable" in c
                         for c in bp.gigo_coherence_checks)
            negative=any("verify ZERO peeled motifs" in c and r.name in c
                         for c in bp.gigo_coherence_checks)
            if positive==negative:
                raise ValueError("ambiguous audit")
            out.append([int(op),k,int(positive)])
        a,b,c=[(v+1)/2 for v in bp.target_vector_7d[-3:]]
        return replace(concept(rng),density=a,syncopation=b,tension=c)
    visit()
    if next(it,None) is not None or not out:
        raise ValueError("empty or malformed program")
    return out


def transitions(f):
    lang=target()
    compiled=Writer.decode(f["program"],source(f["table"]),lang)
    # Exhaustive replay of the compiled H-ASA terms. Rename the single
    # changing field to each new operand. Other coordinates are distractors.
    j,=f["changed"]
    tables=[[[lang.evaluate(compiled.write((f"u{i}_{k}",0)),x) for x in (0,1)]
             for k in range(3)] for i in range(2)]
    if any(t[k]!=[0,1] for t in tables for k in range(3) if k!=j):
        raise ValueError("cannot transport the action to one key")
    return [t[j] for t in tables]


def frame(mask):
    return {str(k):bool(bit(mask,k)) for k in range(3)}


def score(sequence,ops):
    # Each string is the entire path through three-bit states for one start.
    histories=[]
    baseline=[[1,1],[0,0]]
    for start in range(8):
        ref=frame(start)
        states=[start]*4
        traces=[""]*5
        for step,(i,k,audit) in enumerate(sequence):
            ref[str(k)]=bool(audit)
            mask=sum((1<<j) for j in range(3) if ref[str(j)])
            traces[0]+=str(mask)
            for h,state in enumerate(states):
                t=baseline if h==1 else ops
                y=t[i][bit(state,k)] ^ int(h==2 or (h==3 and step==0))
                next_state=(state & ~(1<<k)) | (y<<k)
                passed=frame_supports_route(ref,route(frame(next_state)))
                if passed!=(next_state==mask):
                    raise AssertionError("frame and state disagree")
                states[h]=next_state
                traces[h+1]+=str(next_state)
        histories.append(traces)
    return histories


def test(f):
    ops=transitions(f)
    seed,m=f["seed"],f["mirror"]
    _,modes=world(seed,m)
    for depth in (4,8):
        rng=stream(seed,f"execution/shape/{depth}")
        seen=set()
        while len(seen)<4:
            expr=shape(depth,rng)
            if expr in seen or "F" not in expr or not {"0","1"}<=set(expr):
                continue
            seen.add(expr)
            seq=events(expr,modes,stream(seed,f"execution/trees/{depth}/{len(seen)}"))
            yield [seed,m,depth,expr,seq,score(seq,ops)]


if __name__=="__main__":
    fits=json.loads(Path(sys.argv[1]).read_text())
    with Path(sys.argv[2]).open("w") as out:
        for f in fits:
            for row in test(f):
                print(json.dumps(row,separators=(",",":")),file=out)
