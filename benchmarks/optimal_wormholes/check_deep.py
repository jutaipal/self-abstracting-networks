"""Independent offline evaluation. Never imported by the native solver."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean
import sys

from check_entry import key, save, wtl
from check_nested import curves, dataset, trees
from check_stopping import load


def offsets(label):
    if label[0] in "fxy" and label[1:].isdigit():
        patterns = ((0,0,0),(0,4,1),(0,1,5),(0,-2,3)) if label[0]=="f" else (
            (0,5,3),(0,6,3),(0,8,1),(0,-2,4))
        n, radix = (4,2) if label[0]=="y" else (3,4)
        return tuple(patterns[int(label[1:])//radix**j % radix] for j in range(n))
    data = dataset(label+"-0-0" if label.isdigit() else label)
    return tuple(tuple(x-r[0] for x in r) for r in data)


@lru_cache(None)
def enumerate_models(rows, e, nested, rent, cap):
    """Enumerate all syntax trees and the integer body boxes. No interval fit."""
    n = len(rows)
    w = len(rows[0]) if n else 4
    plan, pool = trees(n,nested)
    terms = set()
    for built, kept, literals, groups, (tags, refs), (tokens, copies) in pool:
        costs = [curves(tuple(rows[i] for i in g), e) for g in groups]
        if None in costs:
            continue
        store = tags + kept + sum(costs[k] for k in refs)
        if store <= cap:
            bits = (1+8*n+8*(w-1)*literals+store+tokens+
                    sum(costs[k] for k in copies)+rent*kept)
            terms.add((bits,n+built+kept,store,built,kept))
    masks = []
    for flags in product((False,True), repeat=n):
        used = [curves((r,),e) for r,f in zip(rows,flags) if f]
        if None not in used:
            count = len(used)
            masks.append((1+n*(8*w+2)+sum(c-8*(w-1) for c in used),n+count,0,count,0))
    assert set(masks) <= terms
    return plan,terms,masks


def fields(text):
    return tuple(map(int,text.split("/")))


def evaluate(r):
    label,e,B,q,p = key(r)
    cap,nest = r["cap"],r["nest"]
    rows = offsets(label)
    n = len(rows)
    w = len(rows[0]) if n else 4
    rent = 40 if label=="rent" else 0
    if B < 2*n:
        assert all(r[c]=="-" for c in ("previous","result","fee","numerical","buy","forced","path"))
        return None
    plan,terms,masks = enumerate_models(rows,e,nest,rent,cap)
    literal = q*(1+n*(8*w+2))+2*n*p
    optimal = min(q*s+p*d for s,d,*_ in terms)
    full = min((q*s+p*(plan+d) for s,d,*_ in terms if plan+d<=B),default=None)
    pairs = {(s,d) for s,d,*_ in terms}

    def validate(arm):
        item = fields(r[arm])
        b,d,st,built,kept,c,setup,blocks,slots,unused,total = item
        assert item[:5] in terms and st <= cap and c+d <= B
        assert c == n+setup+blocks+2*slots and unused <= slots
        assert q*b+p*(c+d) == total
        return item

    old = validate("previous")
    new = validate("result")
    paid,deploy,prior = old[5],old[1],old[-1]
    # Rebuild paid entry from the two end-point risks.
    cost = p*(2*n+1)
    possible = n*max(0,q*(8*(w-1)-w)-p)
    fund = 5*n+1 <= B
    accept = fund and cost < p+max(0,possible-cost)
    if p:
        if accept:
            assert old[:5] == min(masks,key=lambda t:(q*t[0]+p*t[1],t[3]))
            assert paid == 3*n+1 and old[7]==0
        else:
            assert prior == literal + p*int(fund) and paid == n+int(fund)
    ask = bool(p and n and accept and paid+1+deploy<=B)
    clear = not nest or n<4
    block = 1+2*(n+1)
    fee = 0
    tested = False
    yes = False
    expected = old[:5]
    if ask:
        fee = 1
        gross = prior - p*paid
        def shared_price(body):
            return q*(1+8*n+3+body+3*n+rent)+p*(n+2)
        tested = (clear and paid+n+block+deploy <= B and prior+p*n < literal
                  and shared_price(w)+p*(n+block) < gross)
        if tested:
            fee = n
            body = curves(rows,e)
            yes = (body is not None and 3+body<=cap and paid+n+block+n+2<=B
                   and shared_price(body)+p*(n+block)<gross)
            if yes:
                expected = (1+8*n+3+body+3*n+rent,n+2,3+body,1,1)
    assert (r["fee"],r["numerical"],r["buy"]) == (fee,int(tested),int(yes)), r
    assert new[:5] == expected and new[5] == paid + fee + block*yes
    assert new[6:9] == (old[6]+fee,old[7]+yes,old[8]+yes*(n+1))
    assert (new[-1]<prior) == yes and (not yes or new[-1]<literal)
    assert prior+p >= literal or new[-1] < literal

    # Price every positive cutoff of the original continuation independently.
    path = r["path"].split(",") if r["path"] else []
    k,spent,d,done,current = n+1,paid,deploy,0,prior-p*paid
    bills = []
    for item in path:
        assert ask and not done and spent+1+2*k+d <= B
        spent += 1+2*k
        b,d,unused,done = fields(item)
        assert (b,d) in pairs and spent+d <= B and q*b+p*d<=current
        assert done in (0,1) and unused<=k and (not unused or done)
        current = q*b+p*d
        if done:
            assert current == min(q*s+p*t for s,t in pairs if spent+t <= B)
        bills.append(current+p*spent)
        k *= 2
    assert not ask or done or spent+1+2*k+d>B
    forced = None
    if ask and paid+n+block+deploy<=B:
        z = validate("forced")
        assert z[5:9] == (paid+n+block,old[6]+n,1,n+1)
        forced = z[-1]
        if tested:
            assert (forced<prior) == yes
        if yes:
            assert z == new
    else:
        assert r["forced"] == "-"
    return dict(case=label,e=e,B=B,q=q,p=p,cap=cap,nest=nest,n=n,literal=literal,
                prior=prior,current=new[-1],fee=fee,tested=int(tested),buy=int(yes),
                first=bills[0] if bills else None,forced=forced,
                best_prefix=min(bills,default=None),best_stop=min([prior]+bills),
                optimum=optimal,exhaustive=full,model=new[-1]-p*new[5],
                max_gain=prior-p*paid-optimal,repeated=int(len(set(rows))==1))


def summary(name, rows):
    n = len(rows)
    def average(col):
        return round(mean(x[col]/x["q"] for x in rows),5)
    print(name, n, "prior / new vs literals",wtl(rows,"prior"),wtl(rows,"current"),
          "new vs prior",wtl(rows,"current","prior"))
    print("tests",sum(r["tested"] for r in rows),"buys",sum(r["buy"] for r in rows),
          "mean prior / new",average("prior"),average("current"),
          "rejection overhead",sum(x["fee"]*x["p"]/x["q"] for x in rows if not x["buy"]),
          "net gains on buys",sum((x["prior"]-x["current"])/x["q"] for x in rows if x["buy"]))
    print("profitable prefix",sum(x["best_stop"]<x["prior"] for x in rows),
          "favourable fully charged first block",sum(
              x["forced"] is not None and x["forced"]<x["prior"] for x in rows),
          "entered with nonidentical offsets",sum(x["buy"] and not x["repeated"] for x in rows),
          "optimal deployed",sum(x["model"]==x["optimum"] for x in rows))
    if all(x["fee"] >= 1 for x in rows):
        opportunity = sum((x["prior"]-x["best_stop"])/x["q"] for x in rows)
        charged = sum(x["fee"]*x["p"]/x["q"] for x in rows)
        minimum = sum(x["p"]/x["q"] for x in rows)
        print("Gross prefix opportunity / one unit each / decision charges",opportunity,minimum,charged)
    if all(x["exhaustive"] is not None for x in rows):
        print("mean exhaustive",average("exhaustive"),"new vs exhaustive",wtl(rows,"current","exhaustive"))
    if all(x["first"] is not None for x in rows):
        print("mean always buy first block",average("first"),
              "mean hindsight",average("best_stop"))


def main(root):
    groups = {}
    for source in ("examples","fresh","grid","challenge"):
        data = list(load(root/(source+".tsv")))
        ids = {(key(r),r["cap"],r["nest"]) for r in data}
        assert len(ids)==len(data)
        if source!="challenge":
            original = {key(r):r for r in load(Path("entry_results")/(source+".tsv"))}
            assert len(data)==len(original) and set(map(key,data))==set(original)
            for r in data:
                assert original[key(r)]["choice"]==r["previous"]
                if r["path"]:
                    assert original[key(r)]["path"]==r["path"]
        else:
            expected = {(("x"+str(i),e,B,q,1),cap,1) for i in range(64) for e in range(3)
                        for B,cap,q in [(2048,99,2),(27,99,2),(28,99,2),(2048,0,2),
                                        (2048,12,2),(2048,99,16)]}
            expected |= {(("y"+str(i),e,2048,2,1),99,nest)
                         for i in range(16) for e in range(2) for nest in [0,1]}
            assert expected==ids
        groups[source]=[x for x in map(evaluate,data) if x is not None]
        print(source,len(data),"funded",len(groups[source]))
    focus = [r for r in groups["grid"] if (r["B"],r["q"],r["p"])==(2048,2,1)]
    fresh = groups["fresh"]
    assert len(focus)==162 and len(fresh)==192
    for name,rs in [("original",focus),("additional",fresh)]:
        summary(name,rs)
        # Check the antecedent of later_ceiling against the full grammar.
        ceiling = max(r["max_gain"] for r in rs)
        n = rs[0]["n"]
        second = 2+6*(n+1)
        assert ceiling < second
        assert all(r["best_stop"]==min(r["prior"],r["first"]) for r in rs)
        print("Max gross gain / cost of two blocks",ceiling/2,second/2)
        print("Lost strict wins",sum(r["prior"]<r["literal"]<=r["current"] for r in rs))
    assert wtl(focus,"current")=="161/0/1"
    assert all(r["current"]<r["literal"] for r in focus if r["prior"]<r["literal"])
    missed = [r for r in fresh if r["best_stop"]<r["prior"]]
    assert {(r["case"],r["e"]) for r in missed} == {
        ("f21",0),("f42",0),("f21",1),("f42",1),("f42",2)}
    assert [r for r in fresh if r["buy"]]==missed
    for r in missed:
        print(r["case"],"e",r["e"],"prior / hindsight / paid",r["prior"]/2,
              r["best_stop"]/2,r["current"]/2, "deployed gap",(r["model"]-r["optimum"])/2)
    print("Fixed-block sensitivity. Extra decision units, strict wins, ties")
    for fee in range(0,6):
        gaps = [x["prior"]-x["first"]-fee for x in missed]
        print(fee,sum(g>0 for g in gaps),gaps.count(0))
    # Apply oracle_floor on each additional job. The second-block test
    # above uses the exhaustive optimum, including all legal programs.
    assert all(x["n"]==3 and x["nest"] and x["fee"]>=1 for x in fresh)
    assert all(x["current"] >= x["best_stop"]+x["fee"] for x in fresh)
    room = sum(x["prior"]-x["best_stop"] for x in fresh)
    charge = sum(x["fee"] for x in fresh)
    excess = sum(x["current"]-x["prior"] for x in fresh)
    assert room == 44 and excess == charge-room and len(fresh)>room
    print("Additional jobs. Perfect selector at one unit per job loses",
          (len(fresh)-room)/2, "bits. Actual excess",excess/2)
    save(root/"paired.tsv",focus+fresh)
    save(root/"boundary.tsv",groups["examples"])
    for B in (8,40,200,2048):
        for q,p in [(1,0),(16,1),(2,1),(1,4)]:
            rs=[r for r in groups["grid"] if (r["B"],r["q"],r["p"])==(B,q,p)]
            print("grid",B,p,"/",q,"prior",wtl(rs,"prior"),"new",wtl(rs,"current"),
                  "strict wins lost",sum(r["prior"]<r["literal"]<=r["current"] for r in rs))
    partitions = sorted({(r["n"],r["B"],r["q"],r["cap"],r["nest"]) for r in groups["challenge"]})
    for v in partitions:
        rs = [r for r in groups["challenge"] if (r["n"],r["B"],r["q"],r["cap"],r["nest"])==v]
        summary("challenge (n, B, q, cap, nested) "+str(v),rs)
    print("No invalid paid entries. All comparisons checked.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
