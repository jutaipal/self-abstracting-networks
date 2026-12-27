"""Independent two-factor test of a pre-fixed training-only fallback policy."""
from jam_scale import *


def validate(seed):
    (w,y,start),_,(test,truth) = world(seed,'two',True)
    state = train(start,w,y,.5*rates(FORK,'gd'))
    z = np.repeat(state[:,None],3,axis=1)
    _,_,mode,_ = p.visit('alternate',w,w*(y-predict(state)),z[0,1],z[1,1],None)
    choice = 1 if mode=='inject' else 2
    last = FORK
    for t in [*VISITS,END]:
        if t>last:
            z = train(z,w,y,.5*rates(t-last,'gd'))
        if t in VISITS:
            e = edge_mse(z[:,2],w,y)
            z[:,2] = move(z[:,2],w,y,int(np.argmax(e.sum(0)+e.sum(1))))
        last = t
    pred = predict(z)
    out = []
    for label,i in zip(('gd','refit','adaptive','fallback'),(0,1,2,choice)):
        err = pred[i]-truth
        out.append([seed,mode,label,*[np.sqrt(np.mean(err[m]**2)) for m in (test&CROSS,test&~CROSS,test)],
                    np.mean(abs(err[test])>1.6)])
    return out


if __name__=='__main__':
    with (OUT/'two.tsv').open() as h:
        old = {r['arm']:float(r['cross']) for r in csv.DictReader(h,delimiter='\t')
               if r['seed']=='88101' and r['step']==str(END)}
    for row in validate(88101)[:3]:
        np.testing.assert_allclose(old[row[2]],row[3],atol=1e-7)
    print('Unpadded implementation reproduces original first-seed GD, refit and adaptive scores')
    with (OUT/'fresh.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow('seed decision arm cross within overall catastrophic'.split())
        samples = []
        for s in range(88501,88533):
            rows = validate(s)
            writer.writerows(rows)
            samples.append(rows)
    print('accepted',sum(x[0][1]=='inject' for x in samples),'of',len(samples))
    ix = np.random.default_rng(88590).integers(len(samples),size=(10000,len(samples)))
    x = np.array([[r[3:] for r in rows] for rows in samples])
    for i,r in enumerate(samples[0]):
        change = x[:,3,0]-x[:,i,0]
        print(r[2],'cross within overall catastrophic',x[:,i].mean(0),'fallback minus arm',
              change.mean(),np.quantile(change[ix].mean(1),[.025,.975]))
