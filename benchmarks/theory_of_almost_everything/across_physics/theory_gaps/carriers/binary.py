"""Exploratory follow-up. Only the result of comparing against a
reserve is readable. The reset control must invalidate all extra copies.
An explicit adversary immediately repopulates the cache.
"""
import json
from itertools import product
from pathlib import Path
from planner import ARCH, GROUP, Engine, choose, generate
from terrain import Board,raw


def plan(peak,can_clear):
    # Approach every cold/warm mode as a separate row with a common label.
    candidates=[]
    modes=((False,False,False),(True,False,False),(True,True,False))
    for clear in ([False,True] if can_clear else [False]):
        branches=(modes[:1]*3) if clear else modes
        for p in generate(3,2,peak,variants=branches):
            for cut in range(1,17):
                lo=(p.low-2>=cut).astype(int)
                hi=(p.high+2>=cut).astype(int)
                candidates.append(type(p)(p.word,(clear,p.sensor,cut),lo,hi))
    return choose(GROUP*3,candidates,0)[0]


def measured(a,mode,p,refill):
    clear,sensor,cut=p.sensor
    def make(n,g):
        if not mode:
            return Board(a,3,5,n,g)
        board=Board(a,3,5,n,g,warm=True,backing=(mode==2))
        if clear and not refill:
            # Invalidate only foreign copies. Expose the cold footprint.
            for particle in board.particles:
                for entry,letter in enumerate("AB"):
                    if a=="H" or a[entry]!="P":
                        del particle[letter]
            board.warm=False
        return board
    base=make(2,3)
    if sensor in ("P","G"):
        large=make(2+p.word.count("P"),3+p.word.count("G"))
        amount=large.occupied(True)-base.occupied(True)
    else:
        base.execute(p.word,7)
        amount=base.log.link if sensor=="T" else base.log.public_alu
    result=set()
    for b,u,v in product((200,201),range(-1,2),range(-1,2)):
        ref,busy=raw(amount,2,b,u,v)
        result.add(int(busy>=ref+cut))
    return sorted(result)


def main():
    assert __debug__
    assert not plan(2,False) and not plan(1,True)
    best=plan(2,True)
    assert len(best)==3
    probes=[dict(reset=p.sensor[0],meter=p.sensor[1],threshold=p.sensor[2],
                 word="".join(p.word)) for p in best]
    results=[]
    for refill in (False,True):
        for mode in range(3):
            for i,a in enumerate(ARCH):
                answers=[measured(a,mode,p,refill) for p in best]
                for obs in product(*answers):
                    identified=Engine.compatible(GROUP*3,best,obs,radius=0)
                    if refill and mode==1:
                        assert identified==("PP",)
                    if not refill or mode==0:
                        assert identified==(GROUP[i],)
                    if refill and mode==2:
                        # A visible backing store plus no traffic can reject the
                        # entire cold catalogue. Preserve that outcome.
                        assert identified==(() if obs[0] else ("PP",))
                    possible=[]
                    for candidate in ARCH:
                        for state in range(3):
                            if all(bit in measured(candidate,state,p,True) for bit,p in zip(obs,best)):
                                possible.append(candidate)
                                break
                    assert a in possible
                    if refill and mode==1:
                        assert possible==list(ARCH)
                    results.append(dict(arch=a,mode=mode,refill=refill,record=obs,
                                        called=identified,allow_refill=possible))
    summary=dict(probes=probes,results=results)
    Path("out/binary.json").write_text(json.dumps(summary,separators=(",",":"))+"\n")
    print("binary",probes,"records",len(results))


if __name__=="__main__":
    main()
