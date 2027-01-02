"""Create frozen predictions and fold manifests before evaluating targets."""
from pathlib import Path
import sys,json,hashlib
from core import Study
import numpy as np

def freeze(study,where,workers):
    root=where/(study.key+str(study.strict))
    root.mkdir(parents=True,exist_ok=True)
    ends=np.flatnonzero(np.isin(study.days,study.times[[0,-1]]))
    X,ix=study.panels('ends',ends)
    progress={}
    for m in (0,1):
        C=np.array([x[m].mean(0) for x in X])
        s,e=[C[study.days==d].mean(0) for d in study.times[[0,-1]]]
        progress[str(m)]=((C-s)@(e-s)/np.sum((e-s)**2)).tolist()
    manifest=dict(names=study.names.tolist(),times=study.times.tolist(),days=study.days.tolist(),
                  progress=progress,endpoint_indices=ix.tolist(),folds=[])
    for k,d in enumerate(study.times):
        tr,te=study.split(k)
        X,ix=study.panels(str(d),tr)
        H=[study.clock(tr,te,X,m) for m in (0,1,2)]
        R=study.centred(tr,X)
        coefs=[study.maps(tr,R,m) for m in (0,1)]
        manifest['folds'].append(dict(k=k,day=float(d),train=tr.tolist(),test=te.tolist(),indices=ix.tolist()))
        for i in te:
            A=dict(rna=H[0][i],atac=H[1][i],depth=H[2][i],D=study.depth[i],cells=study.cells[i])
            for m in (0,1):
                src=R[i][m]
                a,b=[src@B for B in coefs[m]]
                pred=dict(one=a,full=b)
                if workers is not None:
                    pred.update(workers[m].out(a,b))
                for key,v in pred.items():
                    assert np.isfinite(v).all()
                    A[str(m)+key]=v.astype('f4')
            np.savez(root/(str(i)+'.npz'),**A)
    (root/'manifest.json').write_text(json.dumps(manifest,sort_keys=True)+'\n')
    print('frozen',root,flush=True)

def main(root,where,which):
    where.mkdir(parents=True,exist_ok=True)
    for strict in (0,1):
        workers=None
        if which in ('both','EB'):
            from transfer import train
            eb=Study(root,'EB',strict)
            workers,trace=train(eb)
            (where/f'transfer{strict}.json').write_text(json.dumps(trace,indent=2)+'\n')
            freeze(eb,where,None)
        if which in ('NE','both'):
            freeze(Study(root,'NE',strict),where,workers)
    with (where/'freeze.sha256').open('w') as f:
        for p in sorted(where.rglob('*')):
            if p.is_file() and p.name!='freeze.sha256':
                print(hashlib.sha256(p.read_bytes()).hexdigest(),' '+str(p.relative_to(where)),file=f)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'both')
