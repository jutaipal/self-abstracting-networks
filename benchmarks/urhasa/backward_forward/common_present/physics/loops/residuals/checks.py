"""Invariant, positive and adversarial checks independent of the answer key."""
import csv
from pathlib import Path
import sys
import numpy as np
from locate import Model, library, score


def tiny():
    # Two otherwise disjoint triangles. Vertex x has been used for two
    # distinct potentials, zero and five. The observations remain positive.
    edges = [('x','a'),('a','b'),('x','b'),('x','c'),('c','d'),('x','d')]
    y = np.array([10.,3.,8.,15.,4.,14.])
    m = Model(edges,np.ones(len(edges))*.01)
    assert m.decide(m.whiten(y),1)[:2]==('located','x')
    assert m.decide(m.whiten(y+[0,0,5,0,0,0]),1)[0]=='line_possible'
    assert m.decide(m.whiten(y+[0,0,5,0,0,5]),1)[0]=='consistent'
    assert m.decide(m.whiten(y+[0,0,1,0,0,0]),1)[0]=='no_fit'
    # One chord on a tree is consistent with a one-line nuisance.
    m = Model(edges[:3],np.ones(3)*.01)
    assert m.decide(m.whiten(y[:3]),1)[0]=='line_possible'
    tree = Model(edges[:2],np.ones(2))
    assert tree.decide(tree.whiten(y[:2]),1)[0]=='consistent'
    # A self edge is just one line. The diagnostic must allow for that.
    loop = Model([('x','x')],np.ones(1))
    assert loop.decide(loop.whiten(np.array([100.])),1)[0]=='line_possible'


def relabel(panels,output):
    rng = np.random.default_rng(20270105)
    fn,_ = library()
    with (output/'decisions.csv').open() as f:
        frozen = {(r['case'],int(r['scale'])):r for r in csv.DictReader(f)}
    for file in sorted(panels.glob('*.csv')):
        with file.open() as f:
            data = list(csv.reader(f))
        names = sorted({v for r in data for v in r[:2]})
        rename = dict(zip(names,rng.permutation(names)))
        rng.shuffle(data)
        altered = [(rename[a],rename[b],y,s) for a,b,y,s in data]
        for sc,df,d,dup,top,status,call,_,lines,nodes,q,best,_ in score(altered,fn,(1,-1)):
            r = frozen.pop((file.stem,sc))
            # Forced ties are deliberately arbitrary. Do not assert their invariance.
            assert (status,call,top)==(r['status'],rename.get(r['call'],''),
                                      rename.get(r['topology'],''))
            assert (df,d,dup,lines,nodes)==tuple(int(r[k]) for k in
                    ('df','directions','repeated_or_self','possible_lines','possible_nodes'))
            np.testing.assert_allclose([float(q),float(best)],
                       [float(r['chi2_null']),float(r['chi2_best'])],rtol=2e-6,atol=1e-4)
    assert not frozen


if __name__ == '__main__':
    tiny()
    relabel(*map(Path,sys.argv[1:]))
    print('Synthetic cases and 140 re-ordered decisions checked.')
