"""Score frozen diagnoses. Compare cycle signatures with graph cuts and direct fits."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from mask import IONS, SEED, catalogue, masks, panel
from locate import key, Model, coordinate, library
from prepare import add, path, dump
from collections import defaultdict


def connected(edges, a,b, skip=None, drop=None):
    g = defaultdict(list)
    for i,(u,v) in enumerate(edges):
        if i != drop and skip not in (u,v):
            add(g,u,v,i+1)
    return path(g,a,b) is not None


def cut_check(rows, a,b):
    edges = [r[:2] for r in rows]
    if not connected(edges,a,b):
        return 'invisible'
    if any(not connected(edges,a,b,drop=j) for j in range(len(edges))):
        return 'line_possible'
    if any(not connected(edges,a,b,skip=v)
           for v in {x for pair in edges for x in pair}-{a,b}):
        return 'several_nodes'
    return 'unique'


def wls(B,y,sig):
    design = B/sig[:,None]
    target = y/sig
    residual = target - design @ np.linalg.lstsq(design,target,rcond=None)[0]
    return float(residual@residual)


def model_for(obs,fn):
    y,sig = coordinate(obs,fn)
    M = Model([r[:2] for r in obs],sig)
    z = M.whiten(y)
    np.testing.assert_allclose(z@z, wls(M.B,y,sig),rtol=1e-6,atol=1e-4)
    return M,y,sig


def assess(src,out,fn):
    with (out/'decisions.csv').open() as f:
        frozen = {(r['case'],int(r['scale'])):r for r in csv.DictReader(f)}
    assert len(frozen) == 140
    scores = [['ion','case','a','b','answer','exact','status1','status3',
               'correct1','correct3','topology_correct','forced_correct','chi2_restored']]
    stats = {}
    for ion in IONS:
        rows = catalogue(src,ion)
        unmerged,y0,s0 = model_for(rows,fn)
        reference = wls(unmerged.B,y0,s0)
        c = Counter()
        for pair in masks(rows):
            tag, obs, true, move = panel(ion,rows,pair)
            M,y,sig = model_for(obs,fn)
            k = key(M.C@move)
            if k is None:
                ceiling = 'invisible'
            else:
                assert true in M.splits[k]
                ceiling = ('line_possible' if k in M.lines else 'unique'
                           if M.splits[k]=={true} else 'several_nodes')
            assert ceiling == cut_check(rows,*pair)
            restored = wls(np.column_stack((M.B,move)),y,sig)
            np.testing.assert_allclose(restored,reference,atol=1e-4)
            c['exact_'+ceiling] += 1
            c['pairs'] += 1
            p,q = [frozen.pop((tag,t)) for t in (1,3)]
            for r in (p,q):
                t = r['scale']+'x_'
                c[t+r['status']] += 1
                c[t+'correct'] += r['call']==true
                c[t+'wrong'] += bool(r['call']) and r['call']!=true
                c[t+'beyond_topology'] += r['call']==true and r['topology']!=true
            c['overlap3'] += q['call']==q['topology']==true
            c['forced_correct'] += p['forced']==true
            c['topology_correct'] += p['topology']==true
            c['topology_calls'] += bool(p['topology'])
            scores.append([ion,tag,*pair,true,ceiling,p['status'],q['status'],
                           int(p['call']==true),int(q['call']==true),int(p['topology']==true),
                           int(p['forced']==true),'%.7f'%restored])
        stats[ion] = dict(c)
    assert not frozen
    dump(out,'answers.csv',scores)
    return stats


def controls(src,out,fn):
    rng = np.random.default_rng(int(SEED))
    lines = [['ion','air_nm','exact','confounded_lines','alternative_upper',
              'shift_cm-1','status1','status3','status1_actual','status3_actual']]
    # Keep every simulated null decision. The seed and catalogue fix the draws.
    null = [['draw']]
    results = {}
    for ion in IONS:
        rows = catalogue(src,ion)
        M,y,sig = model_for(rows,fn)
        potentials = np.linalg.lstsq(M.B,y,rcond=None)[0]
        fitted = M.B@potentials
        assert np.min(fitted)>0
        # A shift to a level changes all of its incident lines consistently.
        coherent = M.C@(M.B*137)
        assert not coherent.any()
        z = M.whiten(y)
        stats = dict(cycles=len(z), unmerged_chi2=float(z@z), limit=M.cut,
                     levels_checked=len(M.nodes),unmerged=[M.decide(z,t)[0] for t in (1,3)])
        counts = Counter()
        for j,(a,b,air,_) in enumerate(rows):
            k = key(M.C[:,j])
            eq = len(M.lines.get(k,()))
            exact = 'invisible' if not eq else 'unique_edge' if eq==1 else 'ambiguous'
            assert (not eq)==(not connected([r[:2] for r in rows],a,b,drop=j))
            counts[exact] += 1
            # Retain declared endpoints. Substitute the gap to a different upper
            # level of the same connected component. This is a stress test, not
            # an assertion that the substituted line is spectroscopically allowed.
            i = M.nodes.index(a)
            gaps = potentials-potentials[i]
            candidates = [k for k,v in enumerate(M.nodes)
                          if v!=b and gaps[k]>0 and connected([r[:2] for r in rows],a,v)]
            if candidates:
                alt = min(candidates,key=lambda k:abs(gaps[k]-fitted[j]))
                delta = gaps[alt]-fitted[j]
                alternative = M.nodes[alt]
            else:
                # For isolated pairs no alternative upper level is defined.
                alternative,delta = 'offset only', 50*sig[j]
                counts['offset_only'] += 1
            shift = np.zeros(len(y))
            shift[j] = delta
            label = [M.decide(M.whiten(base+shift),t)[0]
                     for base in (fitted,y) for t in (1,3)]
            assert 'located' not in label[:2]
            for name,value in zip(('clean1','clean3','actual1','actual3'),label):
                counts[name+'_'+value] += 1
            lines.append([ion,air,exact,eq,alternative,'%.10g'%delta,*label])
        stats['errors'] = dict(counts)
        draws = M.whiten(fitted[:,None]+sig[:,None]*rng.standard_normal((len(y),4096))).T
        noise = {}
        reasons = ('consistent','line_possible','several_nodes','no_fit','located')
        for t in (1,3):
            labels = [M.decide(e,t)[0] for e in draws]
            noise[str(t)] = dict(Counter(labels))
            null.append([ion+'_'+str(t)+'x']+[reasons.index(x) for x in labels])
        stats['noise'] = noise
        results[ion] = stats
    null[0].extend(range(4096))
    dump(out,'lines.csv',lines)
    dump(out,'noise.csv',zip(*null))
    return results


def main(src,out):
    fn,_ = library()
    stats = dict(masks=assess(src,out,fn),controls=controls(src,out,fn))
    with (out/'audit.json').open('w') as f:
        json.dump(stats,f,indent=2,sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
