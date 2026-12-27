"""Fresh replication. Choose autoseeds directly by site-specific treatment benefit."""
from jam_eval import *

FIRST,N = 87501,48


def peak_scores():
    scores = {}
    with (OUT/'motifs.tsv').open() as h:
        for r in csv.DictReader(h,delimiter='\t'):
            if int(r['worlds'])<4 or int(r['calibration_count'])<4:
                continue
            a = np.zeros((3,3),int)
            a[~np.eye(3,dtype=bool)] = [int(x)+1 for x in r['motif']]
            k = ag.canonical([0,0,1],a)
            assert name(k)==r['motif']
            scores[k] = float(r['relative_gain'])
    return dict(ag.local_maxima(scores,min_score=1e-10)),scores


def replicate(spec):
    seed,kind = spec
    data,validation,(test,truth) = world(seed,kind,True)
    state,_,counts,residual,_ = checkpoint(data)
    order = np.random.default_rng([seed,87401]).permutation(4)
    def pick(weights):
        s = np.array([sum(weights.get(k,0)*v for k,v in c.items()) for c in counts])
        return int(order[np.argmax(s[order])]) if np.max(s)>0 else -1
    peaks,all_scores = peak_scores()
    choice = {'treatment':pick(peaks),'dense':pick(all_scores)}
    choice['fallback'] = choice['treatment'] if choice['treatment']>=0 else int(residual.argmax())
    history,_,_ = fit(seed,data,validation)
    for a,j in choice.items():
        history[END,a] = history[END,'site'+str(j) if j>=0 else 'gd']
    rows = []
    for (t,a),(pred,val,mode,site) in history.items():
        if t!=END:
            continue
        err = pred-truth
        rows.append([seed,kind,t,a,site,*[f'{x:.9g}' for x in
            (np.sqrt(np.mean(err[test&CROSS]**2)),np.sqrt(np.mean(err[test&~CROSS]**2)),
             np.sqrt(np.mean(err[test]**2)),np.mean(abs(err[test])>1.6))]])
    return rows


if __name__=='__main__':
    print('treatment peaks',{name(k):v for k,v in peak_scores()[0].items()})
    with ProcessPoolExecutor(3) as pool, (OUT/'confirm.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow('seed kind step arm site cross within all catastrophic'.split())
        for kind in ('shared','scramble'):
            for rows in pool.map(replicate,[(s,kind) for s in range(FIRST,FIRST+N)]):
                writer.writerows(rows)
            h.flush()
            print(kind,N,'new worlds, test labels masked',flush=True)
