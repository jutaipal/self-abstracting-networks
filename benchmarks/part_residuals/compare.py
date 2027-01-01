"""Check whether the long-stream gain is specific to the learned term."""
from pathlib import Path
import sys
from .panels import panel,observe,store,read
from .audit import joint_prediction
from .archive import source,part_rule,reader,stats,conditional,tails,compiler
from .length import triplets
from .score import codes,score


def run(out):
    put = compiler()
    rows = {}
    previous = read(out/"views.json.gz")
    for group in ("trained","exchanged"):
        nets,d = panel(group)
        x,y,_,_ = triplets(group)
        p,v = observe(nets,x,"centre")
        fee = len(source(reader))+len(source(part_rule))
        a,b = [observe(nets,z,"centre") for z,_ in d[:2]]
        val = {k:part_rule.predict(rule,p) for k,(rule,s) in codes(out,group,"centre").items()}
        cost = {}
        for name in ("product","quadratic"):
            val[name],rule,info = joint_prediction(p,a,b,name)
            stream = conditional(put,p,v,rule,info["scale"],tails(v))
            assert part_rule.restore(stream,p).tobytes()==v.tobytes()
            cost[name] = stats(stream,fee)
        m = score(val,v,y)
        assert m["one"]==previous[group]["metrics"]["one"]
        rows[group] = dict(metrics=m,costs=cost)
        print(group,[(k,t["total"]) for k,t in cost.items()])
    store(out/"comparison.json",rows)


if __name__=="__main__":
    run(Path(sys.argv[1]))
