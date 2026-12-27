"""Fresh scheduled-release test. A shared early detector controls all sparse routes."""
from native_flow import (world,predict,score,incidence,triangle_count,p,END,OUT,K,N,
                         ProcessPoolExecutor,np,csv,CROSS)
from jam_scale import train, rates

GROUPS = dict(two=(89501,24),four=(89601,16),scramble=(89501,8))
ARMS = ('separate','up','down','both','random','broadcast','shake')
M = len(ARMS)


def fit(data,seed):
    w,y,start = data
    z = np.repeat(start[:,None],2*M,axis=1)
    weights = np.stack([w,(w>0)/13.]*M)
    rng = np.random.default_rng([seed,89700])
    events = []
    for t in range(1,1001):
        u,v = z
        g = weights*(y-predict(z))
        z = np.stack([u+.09*(g@v-p.L*u),v+.09*(g.transpose(0,2,1)@u-p.L*v)])
        if t%10:
            continue
        # Same trigger and same site for all directional contrasts, independent of treatment.
        e = incidence(predict(z[:,0]),w,y)[0]
        c = triangle_count(e)
        order = rng.permutation(K)
        m = np.zeros((2,M,K))
        m[:,5] = .15
        if c.max()>0:
            j = int(order[c[order].argmax()])
            random = int(rng.integers(K))
            side = int(rng.integers(2))
            m[0,1,j] = .15
            m[1,2,j] = .15
            m[:,3,j] = .15
            m[:,4,random] = .15
            m[side,6,j] = .30
            events.append([seed,t,j,random,side])
        d = z.reshape(2,M,2,N,-1)
        delta = d[:,:,0]-d[:,:,1]
        m = m.repeat(N//K,axis=2)[:,:,:,None]
        d[:,:,1] += m[0]*delta
        d[:,:,0] -= m[1]*delta
    np.testing.assert_array_equal(z[:,0],z[:,2])
    np.testing.assert_array_equal(z[:,1],z[:,5])
    released = train(z,w,y,.5*rates(END-1000,'gd'))
    return ((1000,predict(z)),(END,predict(released))),events


def run(spec,mask=False):
    seed,kind = spec
    data,val,(test,truth) = world(seed,kind,mask)
    snapshots,events = fit(data,seed)
    rows = []
    for t,pred in snapshots:
        losses = score(pred,val).reshape(M,2)
        for i,a in enumerate(ARMS):
            chosen = int(losses[i].argmin())
            for side in range(2):
                err = pred[2*i+side]-truth
                rows.append([seed,kind,t,a,side,int(chosen==side),losses[i,side],
                             *[np.sqrt(np.mean(err[x]**2)) for x in (test&CROSS,test&~CROSS,test)],
                             np.mean(abs(err[test])>1.6)])
    return rows,events


def report():
    with (OUT/'release.tsv').open() as h:
        d = {(r['kind'],int(r['seed']),int(r['step']),r['arm'],int(r['side'])):r
             for r in csv.DictReader(h,delimiter='\t')}
    with (OUT/'release_summary.tsv').open('w') as h:
        out = csv.writer(h,delimiter='\t',lineterminator='\n')
        out.writerow('kind step arm readout ref cross within overall catastrophic delta lo hi wins ties'.split())
        for k,(first,n) in GROUPS.items():
            ix = np.random.default_rng(89701).integers(n,size=(10000,n))
            for t in (1000,END):
                metrics = {}
                for a in ARMS:
                    z = [[d[k,s,t,a,j] for j in range(2)] for s in range(first,first+n)]
                    for j in range(3):
                        b = [pair[j if j<2 else int(pair[1]['chosen'])] for pair in z]
                        metrics[a,j] = np.array([[float(r[q]) for q in ('cross','within','overall','catastrophic')]
                                                 for r in b])
                for (a,j),x in metrics.items():
                    refs = [('separate',j)]
                    if a=='both':
                        refs.extend([(b,j) for b in ('up','down','random','broadcast','shake')])
                    if (a,j)==('separate',1):
                        refs.append(('separate',0))
                    for b,q in refs:
                        delta = x[:,0]-metrics[b,q][:,0]
                        out.writerow([k,t,a,j,b+str(q),*x.mean(0),delta.mean(),
                                      *np.quantile(delta[ix].mean(1),[.025,.975]),
                                      sum(delta< -1e-6),sum(abs(delta)<=1e-6)])


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool,(OUT/'release.tsv').open('w') as h,(OUT/'release_routes.tsv').open('w') as g:
        a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (h,g))
        a.writerow('seed kind step arm side chosen val cross within overall catastrophic'.split())
        b.writerow('seed kind step root random side'.split())
        for k,(first,n) in GROUPS.items():
            for i,(rows,events) in enumerate(pool.map(run,[(s,k) for s in range(first,first+n)])):
                if i==0:
                    assert (rows,events)==run((first,k),True)
                a.writerows(rows)
                for s,t,j,r,side in events:
                    b.writerow([s,k,t,j,r,side])
            h.flush()
            print(k,n,'test masked replay and one-way invariants passed',flush=True)
    report()
