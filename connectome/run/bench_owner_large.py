"""Closed-form dense-parent overlap check beyond the old table limit."""
import itertools,math,time,json
import numpy as np
import owner_counts as c
import local_extension as le

def run():
    leaves,external=40,956
    n=4+leaves+external
    a=np.zeros((n,n),bool)
    a[:4,:]=True
    a[:4+leaves,:4]=True
    np.fill_diagonal(a,False)
    emb=[(0,1,2,3)+q for q in itertools.combinations(range(4,4+leaves),2)]
    t=time.perf_counter()
    h=c.deep_counts(a,emb,le.parent_orders(emb),2)
    expected=math.comb(leaves,2)*math.comb(external,2)
    total=math.comb(leaves,3)+math.comb(leaves,2)*external+math.comb(leaves,4)+math.comb(leaves,3)*external+expected
    assert h[(15,15)]==expected
    assert sum(h.values())==total
    print(json.dumps(dict(graph='core plus two interchangeable leaves',vertices=n,parents=len(emb),
          exact_single_signature=expected,exact_total=total,types=len(h),seconds=time.perf_counter()-t)),flush=True)
if __name__=='__main__':run()
