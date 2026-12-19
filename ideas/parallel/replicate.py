"""Independent shape check. See BANDS.md for the preselected tests."""
from pathlib import Path
import numpy as np
import bands
import matrix_run as m

GEOMETRY = ('binary','jitter','continuous')
ARMS = ('baseline','expanded','checked')
KEYS = ('mse','rare','common','effect','gain')
PLANNED = {('binary',4,2048),('binary',5,4096)}


def one(seed,k,n,geometry):
    fit,(t,y,r,a,b,delta) = bands.sample(seed,k,geometry,n)
    diag = {}
    out,chosen = bands.predict(*fit,(t,a,b),diag)
    rows = []
    for name in ARMS:
        val,pred,off,on = np.split(out[name],np.cumsum([len(fit[-1]),len(t),len(a)]))
        error = (pred-y)**2
        shift = on-off
        rows.append(dict(seed=seed,geometry=geometry,k=k,n=n,arm=name,pick=chosen[name],
                         mse=error.mean(),rare=error[r].mean(),common=error[~r].mean(),
                         effect=np.mean((shift-delta)**2)/4,gain=(shift@delta)/(delta@delta),
                         valid=np.mean((val-fit[-1])**2),**diag))
    return rows


def run(seed):
    return [r for k in (4,5) for n in (2048,4096) for g in GEOMETRY for r in one(seed,k,n,g)]


def report(rows):
    assert len(rows)==48*2*2*3*3
    means,tests,planned = [],[],[]
    draws = m.rng(99,414).integers(0,48,(20000,48))
    for geometry in GEOMETRY:
        for k in (4,5):
            for n in (2048,4096):
                group = (geometry,k,n)
                data = [r for r in rows if (r['geometry'],r['k'],r['n'])==group]
                scores = {}
                for name in ARMS:
                    obs = sorted([r for r in data if r['arm']==name],key=lambda r:r['seed'])
                    assert [r['seed'] for r in obs]==list(range(26101,26149))
                    a = np.array([[r[key] for key in KEYS] for r in obs])
                    assert np.isfinite(a).all()
                    scores[name] = a
                    means.append(dict(geometry=geometry,k=k,n=n,arm=name,seeds=len(a),
                                      **dict(zip(KEYS,a.mean(0))),
                                      bank_choices=sum(r['pick'] in bands.BANK for r in obs),
                                      correct_width=sum(r['pick']=='bands_'+str(k) for r in obs)))
                for ref in ('baseline','expanded'):
                    diff = scores[ref]-scores['checked']
                    row = dict(geometry=geometry,k=k,n=n,reference=ref,candidate='checked',seeds=len(diff),
                               wins=int((diff[:,0]>0).sum()),losses=int((diff[:,0]<0).sum()),p='',holm='')
                    for j in (0,1,3):
                        key = KEYS[j]
                        avg = diff[:,j]
                        row[key+'_reduction'] = avg.mean()
                        row[key+'_lo'],row[key+'_hi'] = np.quantile(avg[draws].mean(1),[.025,.975])
                    if group in PLANNED and ref=='baseline':
                        row['p'] = m.paired_p(diff[:,0])
                        planned.append(row)
                    tests.append(row)
    assert len(planned)==2
    for row,adj in zip(planned,m.holm([r['p'] for r in planned])):
        row['holm'] = adj
    return {'scores.tsv':m.tsv(rows),'means.tsv':m.tsv(means),'contrasts.tsv':m.tsv(tests)}


def main():
    from multiprocessing import get_context
    root = Path(__file__).resolve().parent/'replication'
    root.mkdir(exist_ok=True)
    rows = []
    with get_context('spawn').Pool(3) as pool:
        for i,result in enumerate(pool.imap(run,range(26101,26149)),1):
            rows.extend(result)
            if i%4==0:
                print(i,'/ 48',flush=True)
    for name,s in report(rows).items():
        (root/name).write_text(s)


if __name__=='__main__':
    main()
