"""R019 paired CPU pilot. Run in this directory with one BLAS thread."""
import argparse
from pathlib import Path
import numpy as np
from matrix import geometry
from second import nested
from study import CASES, CUT, sample
from predictive import fit
from run import save_tsv

RIDGE = 1e-8


def columns(general,h,beta):
    return np.column_stack([general.ravel(),
                            (h[:,None,:]*beta.T[None,:,:]).reshape(general.size,-1)])


def trial(seed,case):
    parts,labels,_,_ = sample(seed,512,case)
    (g,x,y,_),(gc,xc,yc,_),(gt,xt,_,mt) = parts
    a,b,h,_,d,z = geometry(g,x,y)
    zc = geometry(gc,xc,yc)[-1]
    score = nested(z)[0]
    beta = d[:,None]*score
    p = columns(g@b,h,beta)
    pt = columns(gt@b,xt-gt@a,beta)
    frame = fit(p,ridge=RIDGE)
    q = frame.basis(p)
    defect = q.T@q-np.eye(q.shape[1])
    augmented = defect + RIDGE*frame.inverse.T@frame.inverse
    restored = frame.contributions(pt).sum(1)
    error = np.abs(restored-pt.sum(1)).max()
    if error > 1e-7 or np.abs(augmented).max()>1e-6:
        raise ArithmeticError((seed,case,error,np.abs(augmented).max()))
    residual = fit(p[:,1:],ridge=RIDGE)
    energy = residual.gram.diagonal()
    unit = np.ones(len(energy))
    weights = {'r018':unit,'restore':unit,'diagonal':energy/(energy+1),
               'full':residual.weights(1.)}
    rows = []
    for name,w in weights.items():
        pred = pt[:,0]+pt[:,1:]@w if name!='restore' else restored
        profile = score*w[:,None]
        norm = np.linalg.norm(profile,axis=1)
        order = np.argsort(-norm,kind='stable')[:12]
        v = np.divide(profile,norm[:,None],out=np.zeros_like(score),where=norm[:,None]>0)
        hits = labels[order[(v[order]*zc[order]).sum(1)>CUT]]
        counts = np.bincount(hits,minlength=6)
        rows.append(dict(seed=seed,case=case,method=name,
            weak=counts[2]+counts[3],rare=counts[2],interaction=counts[3],
            total=counts[1:].sum(),fp=counts[0],fwer=int(counts[0]>0),
            risk=np.mean((pred-mt.ravel())**2),negative_weights=int((w<0).sum()),
            max_error=error,max_defect=np.abs(defect).max(),
            max_augmented_error=np.abs(augmented).max()))
    return rows


def summarize(rows,out):
    result = []
    for case in CASES:
        for method in ('r018','restore','diagonal','full'):
            data = [r for r in rows if r['case']==case and r['method']==method]
            record = dict(case=case,method=method)
            for key in list(data[0])[3:]:
                record[key] = (max if key.startswith('max_') else np.mean)([r[key] for r in data])
            for base in ('r018','diagonal'):
                ref = [r for r in rows if r['case']==case and r['method']==base]
                assert [r['seed'] for r in ref]==[r['seed'] for r in data]
                for metric in ('weak','risk'):
                    delta = np.array([a[metric]-b[metric] for a,b in zip(data,ref)])
                    record[metric+'_vs_'+base] = delta.mean()
                    record[metric+'_se_vs_'+base] = delta.std(ddof=1)/np.sqrt(len(data))
            result.append(record)
    save_tsv(out/'summary.tsv',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for seed in range(19000,19016):
        for case in CASES:
            rows.extend(trial(seed,case))
        save_tsv(out/'raw.tsv',rows)
        print(f'{seed-18999}/16 seed {seed}',flush=True)
    summarize(rows,out)
