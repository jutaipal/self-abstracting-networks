"""Exploratory syntax transfer. No task is both a training and a test tree within a fold."""
from collections import Counter
import csv
from math import comb,log2
from context_reader import CONTEXTS,SYMBOLS,ContextReader
from decoder import SIZES,width
from meta_reader import partitions
from dialects import stream
from simulate import OUT,save


def fit(train):
    lookup = {p:i for i,p in enumerate(CONTEXTS)}
    groups = {}
    price = {}
    for b in range(1,1<<len(CONTEXTS)):
        counts = Counter(t for p,t in train if b&(1<<lookup[p]))
        groups[b] = counts
        n = len(counts)
        # Among two-group fits all partition ranks have the same price.
        # An empty training group is disallowed. An unseen context within
        # a group takes the first rank among tied training optima.
        price[b] = (5+width(comb(len(SYMBOLS),n))+sum(counts.values())*width(n)
                    if n else float("inf"))
    def loss(split,held):
        # Use a fixed smoothed probability code, never refit to the test tree.
        d = {p:groups[b] for b in split for p,i in lookup.items() if b&(1<<i)}
        return sum(log2((sum(d[p].values())+len(SYMBOLS)/2)/(d[p][a]+.5)) for p,a in held)
    pools = partitions(len(CONTEXTS))
    best = min(pools[2],key=lambda s:sum(price[b] for b in s))
    return best,lambda held:(loss(pools[1][0],held),loss(best,held))


def main():
    with open(OUT/"dialects.tsv") as f:
        rows = [row for row in csv.DictReader(f,delimiter="\t") if row["groups"]=="1"]
    scores = []
    for row in rows:
        world = row["world"]
        models,_,_,_ = ContextReader(row["bits"]).read_context()
        corpus = {k:list(stream("root",tree)) for k,tree in models.items() if k not in SIZES or k=="P2"}
        # Bundle shared constructions. Count the indexed path prediction once.
        for hold in (("Q","C","G"),("force","D"),("P2",)):
            train,test = [],[]
            for task,events in corpus.items():
                (test if task in hold else train).extend(events)
            split,score = fit(train)
            one,two = score(test)
            scores.append(dict(world=world,held="+".join(hold),tokens=len(test),
                split="|".join(",".join(c for i,c in enumerate(CONTEXTS) if b&(1<<i)) for b in split),
                one_nll=one,two_nll=two,gain=one-two))
        print("World",world,"held-out syntax gain",sum(r["gain"] for r in scores[-3:]))
    save("context_transfer.tsv",scores)


if __name__=="__main__":
    main()
