"""Dense unrestricted context control from the original replication bank."""
import numpy as np
import data
from fit import OUT,save
from induce import infer,parse,powers,source
from replicate import replication
from search import Catalogue,design


def run():
    s,abc = list(replication())[-1]
    bank = source(data.fit_inputs(s,abc),s)
    cat = Catalogue(bank,3)
    # Four levels cannot identify even a univariate quartic. Use the original
    # replication inputs, preserving the 48 fit and 16 verification rows.
    x = data.past(s,0,abc)[0]
    bad = np.indices((4,)*3).reshape(3,-1).T
    def rank(points):
        return int(np.linalg.matrix_rank(design(points[:48],powers(3))))
    assert rank(bad)==29 and rank(x)==len(powers(3))==35
    result = dict(seed=s,previous_rank=rank(bad),rank=rank(x),inputs=x.tolist(),studies={})
    for n in (1,2):
        keep = (cat.sizes>=1)&(cat.sizes<=n)
        cases = [cat.trees[j] for j in np.flatnonzero(keep)]
        y = data.oracle(abc,cases,x)
        np.testing.assert_array_equal(y,cat.predict(x,cat.codes[keep]).T)
        expr,trace = parse(bank,x,y)
        assert all(t is not None for t in expr)
        np.testing.assert_array_equal(cat.codes[keep],[cat.by_term[t] for t in expr])
        g = infer(expr,cat.lang,3)
        raw,_ = cat.grammar(g)
        deep = cat.sizes==3
        result['studies'][str(n)] = dict(count=len(cases),fits=trace['fits'],inferred=g,
            true_tree_control=infer(cases,cat.lang,3),all_three=int(deep.sum()),
            permitted_three=int((raw[deep]>0).sum()))
    return result


if __name__=='__main__':
    result = run()
    save(OUT/'context_control.json',result)
    print(result['rank'],[(v['count'],v['inferred']['order'],v['permitted_three'],
                            v['true_tree_control']['order']) for v in result['studies'].values()])
