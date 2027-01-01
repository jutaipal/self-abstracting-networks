"""Scorer for frozen writers. Only this stage reads independent action witnesses."""
import hashlib
import itertools as it
import json
import sys
from pathlib import Path
from dataclasses import replace

from san.hasa.urhasa import Writer
from san.hasa.urhasa.interventions import identify, observed_language, pulse
from san.hasa.frame_consolidator import frame_supports_route, routes_conflict_key
from san.visionary.semantic_composer import SemanticComposer
from apparatus import PATHS, paired, target, readout, world, stream, concept, nonce, route


def controls(seed, flip, supports):
    slots,modes=world(seed,flip)
    table=[]
    for q in range(1<<PATHS):
        out=[readout(slots,m,q,stream(seed,f"audit/{q}")) for m in modes]
        table.append([out[0][0],out[1][0],int(out[0][1]!=out[1][1])])
    errors=sum(table[q][i]!=pulse(s,q) for q in range(len(table)) for i,s in enumerate(supports))
    clean=lambda q: tuple(table[q][:2])
    singleton=identify(PATHS,clean,budget=PATHS,schedule=[1<<j for j in range(PATHS)])
    off=identify(PATHS,paired(seed,flip,"off",modifiers=False),budget=PATHS)
    reverse=identify(PATHS,paired(seed,flip,"reverse",reverse=True),budget=PATHS)
    blank=identify(PATHS,lambda q:(0,0),budget=PATHS)
    rng=stream(seed,"random")
    orders=[]
    for _ in range(64):
        qs=rng.sample(range(1,1<<PATHS),PATHS)
        run=identify(PATHS,clean,budget=PATHS,schedule=qs)
        orders.append([qs,int(run.supports==supports),int(any(a!=b for _,a,b,*_ in run.transcript))])
    return dict(table=table,errors=errors,off=off.orientation,blank=blank.orientation,
                reversed=reverse.orientation,singleton=singleton.transcript,
                singleton_correct=singleton.supports==supports,orders=orders)


def generate(depth,rng):
    count=0
    def make(d):
        nonlocal count
        if d==0:
            count+=1
            return count-1
        sub=[d-1,rng.randrange(min(3,d))]
        rng.shuffle(sub)
        return (rng.choice(("p0","p1")),make(sub[0]),make(sub[1]))
    return make(depth),count


def carry(t,bits,slots,modes,ports,rng):
    # No predictions supply intermediate values. Each node receives only the
    # two actual observed child bits via the selected physical input channels.
    if isinstance(t,int):
        return bits[t]
    name,a,b=t
    x=carry(a,bits,slots,modes,ports,rng)
    y=carry(b,bits,slots,modes,ports,rng)
    return readout(slots,modes[int(name[1])],x*ports[0]|y*ports[1],rng)[0]


def action_witness(t,modes,rng):
    # Independently execute ordinary, unmarked calls. A repeated feature in the
    # same tree is deliberately assigned a shared key in the external checker.
    engine=SemanticComposer()
    keys=[nonce(rng) for _ in range(3)]
    events=[]
    def visit(node):
        if isinstance(node,int):
            return concept(rng)
        name,a,b=node
        host,donor=visit(a),visit(b)
        j=rng.randrange(len(keys))
        donor=replace(donor,injectable_motifs=(keys[j],))
        bp=engine.compose(base=host,inject=[donor],mode=modes[int(name[1])],
                          target_medium="science",use_masterpiece_vector=False,
                          use_kintsugi_vector=False)
        rule,=bp.nested_injection_rules
        if rule.startswith("Orthogonally nest "):
            required=True
        elif rule.startswith("PEEL / SUBTRACT "):
            required=False
        else:
            raise ValueError(rule)
        if f"'{keys[j]}'" not in rule or f"[{donor.name}]" not in rule:
            raise ValueError("operand mismatch")
        if host.macro_invariants[0] not in bp.locked_crystal_invariants[0]:
            raise ValueError("base mismatch")
        events.append((int(name[1]),j,int(required)))
        # New name and invariant for the parent. Ordinary SC numerical
        # attributes come from the actual output of its children.
        d,s,u=[(v+1)/2 for v in bp.target_vector_7d[-3:]]
        return replace(concept(rng),density=d,syncopation=s,tension=u)
    visit(t)
    return events


def check_actions(events,labels):
    pairs=[(j,y) for _,j,y in events]
    rules=[route({str(j):bool(labels[op])}) for op,j,_ in events]
    local=[all(frame_supports_route({str(j):bool(v)},r)==(v==y) for v in (0,1))
           for r,(j,y) in zip(rules,pairs,strict=True)]
    # Native H-ASA calls compared with direct equality in eight possible worlds.
    src=tr=0
    for k,world_bits in enumerate(it.product((False,True),repeat=3)):
        frame={str(j):v for j,v in enumerate(world_bits)}
        src |= int(all(world_bits[j]==y for j,y in pairs))<<k
        tr |= int(all(frame_supports_route(frame,r) for r in rules))<<k
    conflict=any(routes_conflict_key(a,b) is not None for a,b in it.combinations(rules,2))
    return [sum(local), int(all(local)), src, tr, int(conflict==(src==0))]


def test_episode(f):
    seed,flip=f["seed"],f["mirror"]
    slots,modes=world(seed,flip)
    if not f["program"]:
        raise AssertionError("unresolved fit")
    supports=tuple(group[0] for group in f["versions"] if len(group)==1)
    lang=target()
    writer=Writer.decode(f["program"],observed_language(supports),lang)
    signs=[lang.evaluate(writer.write((op,0,1)),0,1) for op in ("p0","p1")]
    if signs.count(1)!=1 or signs.index(1)!=f["orientation"]:
        raise AssertionError("program is not the measured response")
    ctrl=controls(seed,flip,supports)
    if ctrl["reversed"] is None:
        raise AssertionError("missing reversal")
    inverted=[int(i==ctrl["reversed"]) for i in range(2)]
    trees=[]
    for depth in (2,4,6):
        shapes=stream(seed,f"trees/{depth}")
        seen=set()
        while len(seen)<8:
            t,n=generate(depth,shapes)
            if t in seen:
                continue
            seen.add(t)
            rng=stream(seed,f"unseen/{depth}/{len(seen)}")
            expr=writer.write(t)
            probes=[[0]*n,[1]*n,[rng.randrange(2) for _ in range(n)],[rng.randrange(2) for _ in range(n)]]
            reads=[]
            for bits in probes:
                actual=carry(t,bits,slots,modes,f["ports"],rng)
                predicted=lang.evaluate(expr,*bits)
                reads.append(["".join(map(str,bits)),actual,predicted])
            events=action_witness(t,modes,stream(seed,f"unmarked/{depth}/{len(seen)}"))
            scores=[check_actions(events,term) for term in (signs,[1,0],inverted)]
            trees.append([depth,t,reads,events,scores])
    return dict(seed=seed,mirror=flip,controls=ctrl,signs=signs,trees=trees)


if __name__=="__main__":
    source=Path(sys.argv[1])
    frozen=json.loads(source.read_text())
    out=Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    for f in frozen:
        result=test_episode(f)
        result["frozen_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
        with (out/f"{f['seed']}.jsonl").open("w" if f["mirror"]==0 else "a") as h:
            print(json.dumps(result,separators=(",",":")),file=h)
    print("Audited",len(frozen),"frozen programs")
