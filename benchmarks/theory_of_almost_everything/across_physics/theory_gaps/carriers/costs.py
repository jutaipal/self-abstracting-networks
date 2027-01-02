"""Code lengths, deployment bills, and the difference between two decisions."""
from itertools import product
from terrain import Board

LABELS = ("EE","PP","GG","PG","GP","H")


def tag(code,arch):
    number=format(LABELS.index(arch),"03b")
    if code=="fixed":
        return number
    return "0" if arch==code else "1"+number


def read(code,packet,w):
    if code!="fixed" and packet.startswith("0"):
        return code,int(packet[1:],2)
    tail = packet if code=="fixed" else packet[1:]
    assert len(tail)==w+3
    return LABELS[int(tail[:3],2)],int(tail[3:],2)


def bill(a,w,k,p,g,word):
    machine=Board(a,w,k,p,g)
    path=machine.execute(word,0)
    log=machine.log
    return (machine.occupied(),log.steps,log.all_bits),path


def audit():
    codes=("fixed","EE","H")
    total=0
    for code,w in product(codes,(2,3,4,5,6)):
        packets=[]
        for a,k in product(LABELS,range(1<<w)):
            packet=tag(code,a)+format(k,f"0{w}b")
            assert read(code,packet,w)==(a,k)
            packets.append(packet)
        assert len(packets)==len(set(packets))
        assert all(not b.startswith(a) for a,b in zip(sorted(packets),sorted(packets)[1:]))
        total+=len(packets)
    budgets={"loose":(7,24,24,56),"storage":(7,7,24,56),"execution":(7,24,23,56),
             "traffic":(7,24,24,55),"six_bits":(6,24,24,56),"local":(7,24,8,0),
             "joint":(7,15,15,14)}
    # Fixed deployment for accounting, distinct from an observer's probe cap.
    # The only ordinary datum is A(0) = 3. Error is circular distance.
    world={}
    for a in LABELS:
        deployment,trace=bill(a,3,3,2,3,"AAAB")
        assert trace==(3,6,1,6)
        world[a]=dict(store=deployment[0],steps=deployment[1],traffic=deployment[2],
                      bits={c:3+len(tag(c,a)) for c in codes})
    assert [tuple(world[a][k] for k in ("store","steps","traffic")) for a in LABELS]==[
        (8,24,56),(16,8,0),(24,16,28),(20,10,7),(20,14,21),(3,16,28)]
    decisions=[]
    for scope,code,limit,e in product(("all","service"),codes,budgets,(0,1)):
        caps=budgets[limit]
        fits=[]
        for a,k in product(LABELS,range(8)):
            if scope=="service" and a not in ("EE","H"):
                continue
            charge,obs=bill(a,3,k,2,3,"AAAB")
            delta=abs(obs[0]-3)
            length=len(tag(code,a))+3
            if min(delta,8-delta)<=e and all(x<=y for x,y in zip((length,*charge),caps)):
                fits.append((length,a,k))
        allowed=sorted(set(a for _,a,k in fits))
        minimum=min((s for s,a,k in fits),default=None)
        preferred=sorted(set(a for s,a,k in fits if s==minimum))
        if scope=="service" and limit=="loose":
            assert allowed==["EE","H"]
            assert preferred==(allowed if code=="fixed" else [code])
        if scope=="service" and limit in ("storage","execution","traffic"):
            assert allowed==preferred==["H"]
        decisions.append(dict(scope=scope,code=code,cap=limit,e=e,models=len(fits),
                              feasible=allowed,shortest=preferred,bits=minimum))
    # Compare every split of held/incoming bits, separately from the packet protocol.
    cuts=[]
    for w in range(1,9):
        for s,t in product(range(w+1),repeat=2):
            received=set()
            for k in range(1<<w):
                held=(k>>t)%(1<<s)
                sent=k%(1<<t)
                received.add((held,sent))
                if s+t>=w:
                    assert (held<<t)+sent==k
            assert len(received)==min(1<<w,1<<(s+t))
            cuts.append([w,s,t,len(received)])
    return dict(roundtrips=total,worlds=world,budgets=budgets,
                decisions=decisions,capacity_w_s_t_views=cuts)
