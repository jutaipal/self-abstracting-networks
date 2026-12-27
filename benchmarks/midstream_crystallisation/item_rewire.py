"""Independent check relaxing the equal number of links into each context."""
from item_ladder import *
from hierarchy import K, B, D
import random


def rewire(seed,b,args,check,known):
    x,i,j,_,w,q = args
    pairs = list(zip(i.tolist(),j.tolist()))
    used = set(pairs)
    reserved = {(int(r//8*b+r%8),int(c//8*b+c%8)) for r,c in zip(*np.where(check|known))}
    assert not used & reserved
    rng = random.Random(92000*seed+b)
    swaps = 0
    for _ in range(10*len(pairs)):
        a,c = rng.randrange(len(pairs)),rng.randrange(len(pairs))
        r,s = pairs[a]
        u,v = pairs[c]
        if (r,v) in used or (u,s) in used or (r,v) in reserved or (u,s) in reserved:
            continue
        used.remove(pairs[a])
        used.remove(pairs[c])
        pairs[a],pairs[c] = (r,v),(u,s)
        used.update([pairs[a],pairs[c]])
        swaps += 1
    ii,jj = np.asarray(pairs).T
    assert len(used)==len(pairs)==2048 and not used & reserved
    for ids in (ii,jj):
        assert np.all(np.bincount(ids,minlength=b*8)==256//b)
    gen = np.random.default_rng(np.random.SeedSequence([seed,901]).spawn(5)[0])
    gen.normal(size=(2,K,2*B,D))
    rotation = np.linalg.qr(gen.normal(size=(2,K,D,D)))[0]
    z = np.tanh(1.4*(x@rotation))
    u,v = ((z[...,::2]+z[...,1::2])/np.sqrt(2)).reshape(2,-1,2)
    eps = np.random.default_rng([seed,919]).normal(0,.30,(8,32,8,32))
    y = (u[ii]*[1.,.75]*v[jj]).sum(1)+eps[ii//b,ii%b,jj//b,jj%b]
    return (x,ii,jj,y,w,q),swaps


if __name__=='__main__':
    with (OUT/'rewire.tsv').open('w') as f:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow('seed items degree swaps arm val_known val_new familiar new'.split())
        for seed in range(91401,91409):
            data,(x,vx,check,oy,vy),(_,m,truth,newx,new) = design(seed)
            # Also reserve within-context test cells, even though scoring is cross-only.
            split = np.random.default_rng(np.random.SeedSequence([seed,901]).spawn(5)[1])
            blocks = np.empty((8,8,8,8),int)
            for a,c in itertools.product(range(8),repeat=2):
                blocks[a,:,c,:] = (split.permutation(8)[:,None]+split.permutation(8))%8
            known = blocks.reshape(64,64)==7
            assert np.array_equal(known&~h.LOCAL,m)
            for b in SIZES:
                d = 256//b
                args,swaps = rewire(seed,b,data[b,d],check,known)
                model = fit(*args,steps=(1778,))[1778]
                old = predict(x,model)
                val = [((p[:,check]-y)**2).mean(1) for p,y in [(old,oy),(predict(vx,model),vy)]]
                for a,arm in enumerate(ARMS):
                    out.writerow([seed,b,d,swaps,arm,*[z[a] for z in val],
                                  np.sqrt(np.mean((old[a]-truth)[m]**2)),
                                  np.sqrt(np.mean((predict(newx,model)[a]-new)[~h.LOCAL]**2))])
    with (OUT/'rewire.tsv').open() as f:
        data = list(csv.DictReader(f,delimiter='\t'))
    for b in SIZES:
        for arm in ARMS:
            rows = [r for r in data if int(r['items'])==b and r['arm']==arm]
            print(b,arm,*[np.mean([float(r[k]) for r in rows]) for k in ('familiar','new')])
    errors = np.array([float(r['new']) for r in data]).reshape(8,3,2)
    print('hierarchy wins by design',(errors[:,:,1]<errors[:,:,0]).sum(0))
    print('new transfer gains from 32 vs 8 items by model',(errors[:,2]<errors[:,0]).sum(0))
