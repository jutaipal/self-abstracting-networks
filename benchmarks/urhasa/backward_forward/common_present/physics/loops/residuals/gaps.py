"""Predict the separation of two hidden readings, conditional on a supplied split site."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys

import numpy as np
from mask import IONS, SEED, catalogue, masks, panel
from prepare import read, dump, path, add
from discover import vac, index, library
from locate import coordinate


def groups(ion,rows):
    groups = []
    for pair in masks(rows):
        tag,obs,target,_ = panel(ion,rows,pair)
        neighbors = defaultdict(list)
        # Only incidence is used to link a doublet. Keep the original row index
        # for tracking repeated measurements across folds.
        idx = {(a,b):i for i,(a,b,*_) in enumerate(rows)}
        from prepare import code
        ordered = sorted(rows,key=lambda r:code(tag,'order',r[0],r[1]))
        for (x,y,*_), (a,b,*_) in zip(obs,ordered):
            if x==y:
                continue
            if target==x or target==y:
                neighbors[y if target==x else x].append((idx[a,b],1 if target==x else -1))
        pairs = [sorted(t) for _,t in sorted(neighbors.items()) if len(t)==2]
        if len(pairs)>=2:
            ids,orient = np.asarray(pairs).transpose(2,0,1)
            assert len(set(ids.ravel()))==2*len(ids)
            assert np.all(orient[:,0]==orient[:,1])  # for auxiliary wavelength test
            vertices = set(v for i in ids.ravel() for v in rows[i][:2])
            groups.append((tag,ids,orient,vertices))
    return groups


def holdout(d):
    # d has dimensions [draws, neighbours]. Each column is omitted in turn.
    return np.stack([np.median(np.delete(d,k,axis=1), axis=1)
                     for k in range(d.shape[1])],axis=1)


def check_synthetic():
    sample = np.array([[5.,5.,5.,6.]])
    assert holdout(sample)[0,-1]==5.
    p = [3,2,0,1]
    np.testing.assert_array_equal(holdout(sample[:,p]),holdout(sample)[:,p])
    # Reversing the two measured lines does not change an absolute separation.
    a = np.array([[10.,17.],[25.,32.],[40.,47.]])
    np.testing.assert_array_equal(holdout(np.abs(np.diff(a,axis=1)).T),
                                  holdout(np.abs(np.diff(a[::-1,::-1],axis=1)).T))


def permutations(src,ion,rows,y,used):
    # One measurement permutation per reference across the full union, then
    # reuse the permuted assignment wherever an edge occurs. This breaks the
    # physical assignment while preserving the overlap of all folds.
    refs = [r['reference'] for r in read(src) if r['ion']==ion]
    rng = np.random.default_rng(int(SEED)+1)
    matrix = np.tile(y,(1000,1))
    block_sizes = {}
    for ref in sorted(set(refs[j] for j in used)):
        ids = sorted(j for j in used if refs[j]==ref)
        block_sizes[ref] = len(ids)
        order = np.argsort(rng.random((999,len(ids))),axis=1)
        matrix[1:,ids] = y[ids][order]
    return matrix,block_sizes


def gap_experiment(src,out,fn):
    table = [['case','neighbour','air1','air2','gap','prediction','other_gap',
              'n_other_pairs','abs_error','zero_error','other_error','air_error_nm',
              'anchored_error_nm']]
    result = {}
    for ion in IONS:
        rows = catalogue(src,ion)
        g = groups(ion,rows)
        if not g:
            result[ion] = dict(pairs=0)
            continue
        y,_ = coordinate(rows,fn)
        air = np.array([r[2] for r in rows])
        used = {j for _,ids,*_ in g for j in ids.ravel()}
        Y,blocks = permutations(src,ion,rows,y,used)
        D = [np.abs(np.diff(Y[:,ids]*orient,axis=-1)[:,:,0]) for _,ids,orient,_ in g]
        perm_scores = []
        pair_scores = []
        for i,(tag,ids,orient,vertices) in enumerate(g):
            truth,pred = D[i],holdout(D[i])
            err = np.abs(pred-truth)
            perm_scores.append(err.mean(axis=1))
            other = [j for j,(_,test,_,v) in enumerate(g) if v.isdisjoint(vertices)]
            assert other and all(set(ids.ravel()).isdisjoint(g[j][1].ravel()) for j in other)
            base = float(np.median([np.median(D[j][0]) for j in other]))
            wave = air[ids]
            nm = np.abs(np.diff(wave,axis=1)[:,0])
            direct = np.abs(holdout(nm[None,:])[0]-nm)
            # A separate, easier task reveals the shorter wavelength as an anchor.
            # Both methods receive exactly the same anchor and direction.
            low = wave.min(axis=1)
            v = 1e7/(1e7/vac(low)-pred[0])
            assert np.all((v>185)&(v<1700))
            anchored = np.abs(v/index(v)-wave.max(axis=1))
            errors = np.array([err[0],truth[0],np.abs(base-truth[0]),direct,anchored]).T
            pair_scores.append(errors.mean(axis=0))
            for k,s in enumerate(errors):
                table.append([tag,k,*wave[k],truth[0,k],pred[0,k],base,len(other),*s])
        names = ['gap','zero','other','air_nm','anchored_nm']
        macro = np.mean(perm_scores,axis=0)
        summary = np.mean(pair_scores,axis=0)
        np.testing.assert_allclose(macro[0],summary[0])
        result[ion] = dict(pairs=len(g),folds=len(table)-1,unique_lines=len(used),
                           references=blocks,mean_errors=dict(zip(names,summary)),
                           worst_gap_error=max(t[-5] for t in table[1:]),
                           shuffled_as_good=int(np.sum(macro[1:]<=macro[0])))
        dump(out,'permutations.csv',[['draw_zero_is_data','macro_mae_cm-1']]+
             [[j,'%.10g'%x] for j,x in enumerate(macro)])
    dump(out,'gaps.csv',table)
    return result


def witness(src,out,fn):
    # Post hoc example selected after comparing calls with the topology baseline.
    ion = 'HgII'
    rows = catalogue(src,ion)
    with (out/'answers.csv').open() as f:
        match, = [r for r in csv.DictReader(f) if r['correct3']=='1' and
                  r['topology_correct']=='0']
    a,b = match['a'],match['b']
    y,s = coordinate(rows,fn)
    graph = defaultdict(list)
    for j,(u,v,*_) in enumerate(rows,1):
        add(graph,u,v,j)
    first = path(graph,a,b)
    inner = {x for k in first for x in rows[abs(k)-1][:2]}-{a,b}
    alt = defaultdict(list)
    for j,(u,v,*_) in enumerate(rows,1):
        if not {u,v}&inner and j not in map(abs,first):
            add(alt,u,v,j)
    second = path(alt,a,b)
    assert first and second and set(map(abs,first)).isdisjoint(map(abs,second))
    paths = []
    for route in (first,second):
        j = np.abs(route)-1
        paths.append(dict(signed_air_nm=[float(r*np.sign(k)) for k,r in
                    zip(route,[rows[i][2] for i in j])],
                    gap=float(np.sign(route)@y[j]),sigma=float(np.linalg.norm(s[j]))))
    return dict(case=match['case'],routes=paths,absolute_difference=abs(paths[0]['gap']-
                paths[1]['gap']),combined_sigma=float(np.hypot(*(p['sigma'] for p in paths))))


if __name__ == '__main__':
    src,out = map(Path,sys.argv[1:])
    check_synthetic()
    fn,_ = library()
    stats = dict(splittings=gap_experiment(src,out,fn),example=witness(src,out,fn))
    with (out/'gaps.json').open('w') as f:
        json.dump(stats,f,indent=2,sort_keys=True)
        f.write('\n')
