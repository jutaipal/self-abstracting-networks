"""Two coupled factor layers. Can fixed wiring prevent misalignment on fresh worlds?"""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
from jam_scale import world, predict, score, CROSS, N, K, B, p, END

OUT = Path('flow')
ARMS = ('separate','up','down','both','wave','drop','insert','triangle','random','residual')
A = len(ARMS)
READS = (316,562,1000,END)
TRIALS = dict(two=(89101,24),four=(89201,20),scramble=(89101,12))
FIELDS = 'seed step arm readout val_mse cross within overall wrong catastrophic excess hot'.split()
ROUTES = 'seed step triangle_site triangles random_site residual_site'.split()


def incidence(pred,w,y):
    block = ((pred-y)**2*(w>0)).reshape(-1,K,B,K,B).sum((2,4))/B
    block[:,np.arange(K),np.arange(K)] = 0
    return block


def triangle_count(block):
    # Code 010111: reciprocal high errors to both neighbours, low between them.
    bad = block>.8**2
    hot = (bad & bad.T).astype(int)
    clean = ~(bad | bad.T | np.eye(K,dtype=bool))
    return ((hot@clean)*hot).sum(1)//2


def strengths(t,sites,masks):
    # Factors remain in the same coordinates because both start from the exact same draw.
    # These are simultaneous skip messages. Channels: lower->upper, upper->lower.
    m = np.zeros((2,A,K))
    m[0,1] = .15
    m[1,2] = .15
    m[:,3] = .15
    phase = 2*np.pi*(t//10)/20
    m[:,4] = np.array([1+np.sin(phase),1-np.sin(phase)])[:,None]*.15
    m[:,5] = .30*masks
    if t>316:
        m[:,6] = .15
    for a,j in enumerate(sites,7):
        if j>=0:
            m[:,a,j] = .15
    return m.repeat(B,axis=2)[:,:,:,None]


def exchange(z,m):
    # z: two factor matrices x (arm,layer) x identity x feature
    d = z[:,:2*A].reshape(2,A,2,N,-1)
    delta = d[:,:,0]-d[:,:,1]
    d[:,:,1] += m[0]*delta
    d[:,:,0] -= m[1]*delta


def fit(seed,data):
    w,y,start = data
    assert (y[w==0]==0).all()
    # Every row has thirteen training observations. Both target weight sums are one.
    flat = (w>0)/13.
    np.testing.assert_allclose(flat.sum(1),1)
    weights = np.stack([w,flat]*A+[flat])
    z = np.repeat(start[:,None],2*A+1,axis=1)
    # The inserted upper path does not see balanced gradients before 316.
    weights[13] = w
    rng = np.random.default_rng([seed,89300])
    snapshots,events = {},[]
    for t in range(1,END+1):
        u,v = z
        g = weights*(y-u@v.transpose(0,2,1))
        z = np.stack([u+.09*(g@v-p.L*u),v+.09*(g.transpose(0,2,1)@u-p.L*v)])
        if t==316:
            np.testing.assert_array_equal(z[:,12],z[:,0])
            np.testing.assert_array_equal(z[:,13],z[:,0])
            weights[13] = flat
            weights[-1] = w  # single-layer control: balanced warm-up then original weights
        if t%10==0:
            e = incidence(predict(z[:,[14,18]]),w,y)
            counts = triangle_count(e[0])
            order = rng.permutation(K)
            if counts.max()>0:
                j = order[counts[order].argmax()]
                random = rng.integers(K)
                res = (e[1].sum(0)+e[1].sum(1)).argmax()
            else:
                j = random = res = -1
            events.append([seed,t,j,counts.max(),random,res])
            exchange(z,strengths(t,(j,random,res),rng.integers(2,size=(2,K))))
        if t in READS:
            assert np.isfinite(z).all()
            snapshots[t] = predict(z)
    return snapshots,events


def run(spec,poison=False):
    seed,kind = spec
    data,val,(test,truth) = world(seed,kind,poison)
    snapshots,events = fit(seed,data)
    rows = []
    for t,preds in snapshots.items():
        check_losses = score(preds,val)
        # Select exactly one head per pair per read using confirmation data only.
        chosen = np.argmin(check_losses[:-1].reshape(A,2),axis=1)
        hot = (incidence(preds,*data[:2])>.8**2).sum((1,2))
        err = preds-truth
        metrics = [check_losses,*[np.sqrt((err[:,m]**2).mean(1)) for m in (test&CROSS,test&~CROSS,test)],
                   (preds[:,test&CROSS]*truth[test&CROSS]<=0).mean(1),
                   (abs(err[:,test])>1.6).mean(1),np.maximum(abs(err[:,test])-1.6,0.).mean(1),hot]
        for i in range(len(preds)):
            if i==2*A:
                a,label = 'warm','single'
            else:
                a = ARMS[i//2]
                label = ('lower','upper')[i%2]+('*' if i%2==chosen[i//2] else '')
            rows.append([seed,t,a,label,*[f'{x[i]:.9g}' for x in metrics]])
    return rows,events


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for kind,(first,n) in TRIALS.items():
            with (OUT/(kind+'.tsv')).open('w') as f,(OUT/(kind+'_routes.tsv')).open('w') as h:
                a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
                a.writerow(FIELDS)
                b.writerow(ROUTES)
                for i,result in enumerate(pool.map(run,[(s,kind) for s in range(first,first+n)])):
                    if i==0:
                        assert result==run((first,kind),True)
                    a.writerows(result[0])
                    b.writerows(result[1])
                    if (i+1)%4==0:
                        print(kind,i+1,'of',n,flush=True)
