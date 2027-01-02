"""Post-pilot test. Ask the same writer for the smallest extension to the
fixed batch when a fair input selector is also a possible mechanism.
"""
import json
from pathlib import Path
import numpy as np
from design import Engine, Probe, ROWS, LABELS, AXES, RADIUS, menu, axis, audit, pack

LABELS2 = LABELS + [a+"select" for a in AXES for _ in range(2)]


def enlarge(p):
    # A fair selector's mean is the average of the two undimmed singles.
    # Neither polarity nor the location of the effect is disclosed.
    def full(a, r, s):
        j = ROWS.index((a,r,s))
        return max((p.low[j],p.high[j]),key=abs)
    extra = [(full(a,"G",s)+full(a,"O",s))/2 for a in AXES for s in (-1,1)]
    return Probe(p.word,p.sensor,np.r_[p.low,extra],np.r_[p.high,extra])


def unpack(p):
    return Probe(tuple(p["word"]),tuple(p["arms"]),np.array(p["low"]),np.array(p["high"]))


def arms(batch):
    return {(p.word,c) for p in batch for c in p.sensor}


def main():
    old = json.loads(Path("design.json").read_text())
    initial = [enlarge(unpack(p)) for p in old["batch"]]
    unresolved = audit(initial,LABELS2)["unresolved"]
    assert unresolved == [f"{a}GO / {a}select" for a in sorted(AXES)]
    probes = [enlarge(p) for p in menu()]
    batch = list(initial)
    cheaper = []
    for a in AXES:
        # All other pairs are already ruled out. Test for a zero-new-arm
        # extension first. Then allow one new setting and search again.
        keep = [j for j,r in enumerate(LABELS2) if r in (a+"GO",a+"select")]
        options = [p for p in probes if axis(p)=={a}]
        # Engine.probes deduplicates by predicted responses. To rule out
        # reusing an arm, check every pair of the available commands too.
        commands = sorted(c for w,c in arms(initial) if w == next(p.word for p in initial if axis(p)=={a}))
        from itertools import combinations
        old_pairs = [enlarge(p) for p in menu(pairs=list(combinations(commands,2))) if axis(p)=={a}]
        remaining = [LABELS2[j] for j in keep]
        def find(pool):
            local = [Probe(p.word,p.sensor,p.low[keep],p.high[keep]) for p in pool]
            return Engine.design(remaining,local,radius=2*RADIUS,max_readings=1)
        assert not find(old_pairs).indices
        assert audit(old_pairs,LABELS2)["row_collisions"] > 0
        assert any(pair in audit(old_pairs,LABELS2)["unresolved"] for pair in unresolved
                   if pair.startswith(a))
        allowed = [p for p in options if len(arms([p])-arms(initial)) == 1]
        plan = find(allowed)
        assert plan.indices
        batch.append(allowed[plan.indices[0]])
        cheaper.append(dict(axis=a, gap=plan.gap, surviving_if_no_new_setting=True))
    assert len(arms(batch)) == 15 and not audit(batch,LABELS2)["unresolved"]
    # Adding a literal duplicate with a different label leaves a permanent collision.
    clone = [Probe(p.word,p.sensor,np.r_[p.low,p.low[2]],np.r_[p.high,p.high[2]]) for p in probes]
    assert "observer_copy / xG" in audit(clone,LABELS2+["observer_copy"])["unresolved"]
    doc = dict(primary_unresolved=unresolved,extension=cheaper,labels=LABELS2,
               batch=list(map(pack,batch)),settings=len(arms(batch)),audit=audit(batch,LABELS2))
    Path("rival.json").write_text(json.dumps(doc,indent=1)+"\n")
    print("Additional comparisons",[(p.word,p.sensor) for p in batch[6:]])


if __name__ == "__main__":
    main()
