"""Exact partition search within a finite family. No phase data or test labels."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from decoder import SIZES
from codecs_physics import translator,block,binary,gamma
from meta_reader import MetaReader,KINDS,TASKS,partitions,slots,width
from vocabulary import invented
from instrument import candidates
from evidence import recover
from simulate import save,OUT


def roots(law):
    s,h = law
    assert abs(s) in (.5,1.) and abs(s)*h==1
    x = "x" if h==1 else ("add","x","x")
    r2 = ("sq","r")
    q = ("inv",r2 if abs(s)==1 else ("add",r2,r2))
    force = q if s>0 else ("sub",("sub","r","r"),q)
    rate = ("sqrt","z")  # previous extra clock assumption
    exposure = ("mul",("mul","m","M"),"t")
    pair = ("sub",("inv","a"),("inv","b"))
    # D parameters: push r0, source impulse duration r1, gain x drift r2,
    # reference r3, initial radius r and interferometer exposure t.
    speed = ("sub","r0",("mul","r1",force))
    moved = ("add","r",("mul","r2",speed))
    path = ("sub",("inv",moved),("inv","r3"))
    return {"Q":("cos",x),"force":force,"G":rate,"C":("cos",("mul",x,rate)),
           "*":("cos",("mul",exposure,("sum",pair))),"D":("cos",("mul","t",path))}


def fixed(record):
    maps = ""
    for n in SIZES.values():
        v = [1,-1] if n==2 else record["cases"][f"ring{n//2}"]["basis"][0]
        assert len(v)==n and set(v)=={-1,1} and sum(v)==0
        maps += "".join(str(int(x>0)) for x in v)
    return translator(record)+maps


@lru_cache(None)
def choices(expressions,price):
    codes = []
    for j,kind in enumerate(KINDS):
        payload = invented(expressions,price) if kind=="learned" else block(expressions,kind,price)
        if payload is not None:
            codes.append((binary(j,2)+payload,kind))
    return sorted(codes,key=lambda a:len(a[0]))


def mask_string(split):
    return "|".join(",".join(k for j,k in enumerate(TASKS) if b&(1<<j)) for b in split)


def score(law,world,price,n,common,transcript):
    tree = roots(law)
    options = {b:choices(tuple(tree[k] for k in slots(b)),price) for b in range(1,1<<n)}
    winners = {}
    def offer(label,split,index,selected,prefix):
        bits = prefix+"".join(w[0] for w in selected)
        if label not in winners or len(bits)<len(winners[label][0]):
            winners[label] = (bits,split,selected,len(prefix))
    for k,pool in partitions(n).items():
        header = str(price)+str(n-8)+gamma(k)
        w = width(len(pool))
        for index,split in enumerate(pool):
            prefix = header+binary(index,w)+common
            best = [options[b][0] for b in split]
            offer("best"+str(k),split,index,best,prefix)
            if k==1:
                for variant in options[split[0]]:
                    offer(variant[1],split,index,[variant],prefix)
            if k==2:
                for a,b in product(options[split[0]],options[split[1]]):
                    if {a[1],b[1]}=={"math","graph"}:
                        offer("math+graph",split,index,[a,b],prefix)
                    if a[1]==b[1]=="learned":
                        offer("two_learned",split,index,[a,b],prefix)
                    if a[1]!=b[1]:
                        offer("two_distinct",split,index,[a,b],prefix)
            if split==((1,2,4,8,240,256) if n==9 else (1,2,4,8,240)):
                offer("separate_roles",split,index,best,prefix)
            if split==((1,2,4,8,496) if n==9 else (1,2,4,8,240)):
                offer("shared_interactions",split,index,best,prefix)
    minimum = min((q for q in winners if q.startswith("best")),key=lambda q:len(winners[q][0]))
    winners["optimal"] = winners[minimum]
    # All winners must decode identically for the same output suite.
    for label,(bits,split,selected,head) in winners.items():
        models,masks,_,defs = MetaReader(bits).read_meta()
        assert models=={k:tree["*" if k in SIZES else k] for k in TASKS[:n]}
        yield dict(world=world,scale=law[0],harmonic=law[1],price=price,n=n,category=label,
                 groups=len(split),assignment=mask_string(split),
                 methods="+".join(q[1] for q in selected),header_and_maps=head,
                 model_bits=len(bits),evidence_bits=len(transcript),
                 with_evidence=len(bits)+len(transcript)),dict(bits=bits,rules=defs,transcript=transcript)


def main():
    common = fixed(json.loads(Path("../out/invariants.json").read_text())["75101"])
    logs,packets = [],{}
    for transcript in json.loads((OUT/"blind.json").read_text()):
        world, = recover(transcript)
        for price,n in product((0,1),(8,9)):
            for row,payload in score(candidates()[world],world,price,n,common,transcript):
                key = str(len(logs))
                logs.append(dict(key=key,**row))
                packets[key] = payload
    save("scores.tsv",logs)
    (OUT/"packets.json").write_text(json.dumps(packets,separators=(",",":"))+"\n")
    print("Lengths",len(logs),"distinct partition counts",[sum(map(len,partitions(n).values())) for n in (8,9)])


if __name__=="__main__":
    main()
