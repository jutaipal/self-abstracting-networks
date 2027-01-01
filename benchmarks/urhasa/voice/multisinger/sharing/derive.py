"""Common grouping of measured response coordinates and out-of-context risks."""
from itertools import combinations, permutations
from pathlib import Path
import json

import numpy as np
from san.hasa.urhasa import UrHASA
from ..data import load, HERE as PREVIOUS, BANKS, VOWELS, ONSETS
from ..model import CENTERS, rows, analyze, spectrum

HERE = Path(__file__).resolve().parent
SEED = 71603


def verified(root):
    data, records = load(root)
    if records != json.loads((PREVIOUS/'units.json').read_text()):
        raise ValueError('panel differs from previous experiment')
    return data


def centered(y):
    return y-y.mean(1,keepdims=True)


def grouping(panels):
    # Arrays have axes context x aligned slot x spectral coordinate.
    # No semantic names, source files, hand-picked boundaries or requested K.
    width = panels[0].shape[-1]
    trace = []
    views = []
    for op in (np.mean,np.median):
        signatures = np.concatenate([op(centered(p),axis=0) for p in panels]).T
        views.append(signatures)
    for step in (1,2,5,10):
        n = width//step
        if width%step or n<4:
            continue
        x,y = [v.reshape(n,step,-1).mean(1) for v in views]
        # Stay within the exact matcher budget of at most seven families.
        model = UrHASA.primitives(x,y,minimum=max(2,(n+6)//7),floor=.12)
        trace.append(dict(resolution=step,curve=model.curve,count=len(model.left)))
        if len(model.left)>1:
            return np.repeat(model.groups,step),trace
    return np.zeros(width,dtype=int),trace


def risks(panels,aligned):
    """Equal bank weighting. Predict a held row, optionally omitting matching rows."""
    ps = list(map(centered,panels))
    means = [p.mean(0) for p in ps]
    out = []
    for i,p in enumerate(ps):
        local = (p.sum(0)-p)/(len(p)-1)
        foreign = [j for j in range(len(ps)) if j!=i]
        # For aligned recordings the matched context is withheld on both sides.
        others = np.mean([(ps[j].sum(0)-ps[j])/(len(ps[j])-1)
                          if aligned[i]==aligned[j] else np.broadcast_to(means[j],p.shape)
                          for j in foreign],axis=0)
        pool = (local+len(foreign)*others)/len(ps)
        out.append(np.array([(p-z)**2 for z in (0,others,pool,local)]).mean(1))
    return np.array(out)


def carry(panels):
    """Cross-predict held voice deviations between different exercise slots."""
    means = [x.mean(0) for x in panels]
    terms = []
    for i,p in enumerate(panels):
        donors = np.mean([u for j,u in enumerate(means) if i!=j],axis=0)
        residual = p-donors
        k = residual.shape[1]
        xx = np.mean(residual**2,axis=(0,1))
        xy = (np.mean(residual.sum(1)**2,axis=0)/k-xx)/(k-1)
        terms.append([xy,xx])
    return np.mean(terms,axis=0)


def weight(stats,ix):
    a,b = stats[:,ix].sum(axis=1)
    return float(np.clip(a/max(b,1e-12),0.,1.))


def study(panels, aligned):
    if len(panels)<2 or len(aligned)!=len(panels):
        raise ValueError('at least two banks with context layout IDs required')
    groups,trace = grouping(panels)
    bank_cost = risks(panels,aligned)
    stats = carry(panels)
    families = []
    w = np.zeros(len(groups))
    for g in np.unique(groups):
        keep = groups==g
        # Average each voice separately before taking the mean over voices.
        costs = bank_cost[:,:,:,keep].mean((2,3))
        zero,foreign,pool,local = costs.mean(0)
        share = bool(foreign<zero)
        private = bool(local<pool)
        label = ('mixed' if private else 'shared') if share else ('specific' if private else 'unresolved')
        w[keep] = weight(stats,keep)
        families.append(dict(bins=np.flatnonzero(keep).tolist(),kind=label,
                             carry=float(w[keep][0]),mse=costs.tolist(),
                             transfer_gain=float(zero-foreign),local_gain=float(pool-local)))
    return dict(groups=groups.tolist(),hierarchy=trace,families=families,
                risk_order=['unchanged_contrast_zero','other','pooled','local'],
                template=np.mean([p.mean(0) for p in panels],axis=0).tolist(),
                carry=w.tolist(),global_weight=weight(stats,np.ones(len(groups),bool)),
                per_bin=np.clip(stats[0]/np.maximum(stats[1],1.e-12),0,1).tolist())


def nulls(panels):
    # Whole labels permuted together across all contexts. Equal spectral weights.
    results = []
    for i,j in combinations(range(len(panels)),2):
        a,b = [centered(panels[k]).mean(0) for k in (i,j)]
        rank = list(permutations(range(len(a))))
        err = ((a-b[np.array(rank)])**2).mean((1,2))
        results.append(dict(pair=[i,j],n=len(rank),as_good=int((err<=err[0]+1e-10).sum()),
                            values=err.tolist()))
    return results


def vowel_fit(donors):
    panels = [rows(bank) for bank in donors.values()]
    result = study(panels,['repeat' if b=='Martin' else 'onset' for b in donors])
    result.update(banks=list(donors),slot_order=list(VOWELS),nulls=nulls(panels))
    return result


def attack_table(bank):
    # Estimate the early change relative to the stationary vowel in that unit.
    def one(x):
        u,_,db = analyze(x)
        return db[(u>=.03)&(u<=.29)].mean(0)-spectrum(x)
    return np.array([[one(bank[c][v]) for c in ONSETS[1:]] for v in VOWELS])


def consonant_fit(donors):
    panels = [attack_table(bank) for bank in donors.values()]
    result = study(panels,['vowel']*len(panels))
    result.update(banks=list(donors),slot_order=list(ONSETS[1:]),nulls=nulls(panels))
    return result
