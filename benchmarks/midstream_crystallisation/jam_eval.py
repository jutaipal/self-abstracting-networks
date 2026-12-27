"""Frozen, paired comparison. No site choice sees test labels."""
from logjam import *
from concurrent.futures import ProcessPoolExecutor

ARMS = ['gd','wave','scalar','local','refit','random_extra','plumber_extra','plumber_wave',
        'site0','site1','site2','site3','motif_wave']
DURATION = END-FORK
SCHEDULE = np.stack([rates(DURATION,'wave' if a.endswith('wave') else
                            'scalar' if a=='scalar' else 'gd') for a in ARMS],axis=2)[:,:,:,None,None]
HEADER = 'seed kind step arm site active progress validation cross within all wrong catastrophic excess mode'.split()


def choose(counts,residual,state,sites,w,y,seed):
    with (OUT/'roles.tsv').open() as h:
        weights = {r['rooted']:float(r['weight']) for r in csv.DictReader(h,delimiter='\t')}
    score = [sum(weights.get(name(k),0)*v for k,v in c.items()) for c in counts]
    # Matched hot degree uses just the same thresholded edges, without triangles.
    degree = []
    for c in counts:
        degree.append(sum(v*sum(int(name(k)[i]) for i in [1,3,4,5]) for k,v in c.items())/2)
    rng = np.random.default_rng([seed,87401])
    order = rng.permutation(4)
    def best(x):
        return int(order[np.argmax(np.array(x)[order])])
    return dict(motif=best(score) if max(score)>0 else -1,degree=best(degree),
                residual=best(residual),train_gain=best(-loss(sites,w,y)))


def fit(seed,data,validation):
    w,y,_ = data
    state,sites,counts,residual,progress = checkpoint(data)
    policy = choose(counts,residual,state,sites,w,y,seed)
    j = policy['motif']
    rng = np.random.default_rng([seed,87402])
    stack,modes = [],[]
    for a in ARMS:
        s,mode = state,'none'
        if a in ('local','refit','random_extra','plumber_extra','plumber_wave'):
            # Append to both existing columns rather than the one in fog_escape.edit.
            if a=='random_extra':
                s = np.concatenate([state,rng.normal(0,.12,(2,32,1))],axis=2)
                mode = 'random'
            else:
                s = np.pad(state,((0,0),(0,0),(0,int(a.startswith('plumber_')))))
                _,_,mode,_ = p.visit('alternate' if a=='refit' else 'plumber',w,
                                      w*(y-predict(state)),s[0],s[1],rng)
        elif a.startswith('site') or (a=='motif_wave' and j>=0):
            s = sites[:,int(a[-1]) if a.startswith('site') else j]
            mode = 'rotate'
        modes.append(mode)
        stack.append(np.pad(s,((0,0),(0,0),(0,3-s.shape[-1]))))
    z = np.stack(stack,axis=1)
    snapshots = {}
    previous = FORK
    for t in (FORK+100,1000,END):
        z = train(z,w,y,SCHEDULE[:,previous-FORK:t-FORK])
        previous = t
        if t==FORK+100:
            for i in (5,6,7):
                u,s,v = np.linalg.svd(predict(z[:,i]),full_matrices=False)
                z[0,i,:,:2] = u[:,:2]*np.sqrt(s[:2])
                z[1,i,:,:2] = v[:2].T*np.sqrt(s[:2])
            assert (z[:,[0,1,2,3,4,8,9,10,11,12],:,2]==0).all()
            z = z[:,:,:,:2].copy()
        pred = predict(z)
        assert z.shape[-1]==2
        vals = score(pred,validation)
        if t==FORK+100:
            accept = vals<vals[0]
        for i,a in enumerate(ARMS):
            snapshots[t,a] = (pred[i],vals[i],modes[i],int(a[-1]) if a.startswith('site')
                              else j if a=='motif_wave' else -1)
        for a,site in policy.items():
            snapshots[t,a] = snapshots[t,'site'+str(site) if site>=0 else 'gd']
        for a,i in (('guard_motif',8+j if j>=0 else 0),('guard_extra',6),('guard_refit',4)):
            snapshots[t,a] = snapshots[t,ARMS[i] if accept[i] else 'gd']
    return snapshots,progress,j


def run(spec,mask=False):
    seed,kind = spec
    data,validation,(test,truth) = world(seed,kind,mask)
    history,progress,j = fit(seed,data,validation)
    rows = []
    for (t,a),(pred,val,mode,site) in history.items():
        err = pred-truth
        values = [progress,val,*[np.sqrt((err[m]**2).mean()) for m in (test&CROSS,test&~CROSS,test)],
                  (pred[test&CROSS]*truth[test&CROSS]<=0).mean(),
                  (abs(err[test])>1.6).mean(),np.maximum(abs(err[test])-1.6,0).mean()]
        rows.append([seed,kind,t,a,site,int(j>=0),*[f'{x:.9g}' for x in values],mode])
    return rows


if __name__=='__main__':
    first,n = PHASES['evaluate']
    with ProcessPoolExecutor(3) as pool:
        for kind in ('shared','scramble'):
            with (OUT/(kind+'.tsv')).open('w') as h:
                writer = csv.writer(h,delimiter='\t',lineterminator='\n')
                writer.writerow(HEADER)
                for idx,rows in enumerate(pool.map(run,[(s,kind) for s in range(first,first+n)])):
                    if idx==0:
                        assert rows==run((first,kind),True)
                    writer.writerows(rows)
                    h.flush()
            print(kind,n,'paired worlds, masked replay passed',flush=True)
