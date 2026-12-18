"""Future task risk for acquired families. Run from the study directory."""
import collect as m
from collect import np, csv, Ridge, sys

def run(seed):
    r,pwm,p,beta,gate,pairs,gamma=m.construct(seed)
    gamma[:]=0
    lo=np.log2(np.maximum(pwm,1e-5)/.25)
    f=(lo-lo.max(1,keepdims=True)).astype('f')
    x,c=m.gen(r,9500,pwm,p,pairs)
    w=np.arange(m.V)
    digits=(w[:,None]//m.POW)%4
    rev=(3-digits[:,::-1])@m.POW
    scores=np.zeros((m.V,m.M),dtype='f')
    for j in range(m.K):
        scores+=f[:,digits[:,j],j].T
    scores=np.maximum(scores,scores[rev])
    def affinity(x):
        keys=np.lib.stride_tricks.sliding_window_view(x,m.K,axis=1)@m.POW
        peak=np.concatenate([scores[z].max(1) for z in np.array_split(keys,40)])
        return m.expit(3*(peak+1.5))

    a=affinity(x)
    y=m.truth(a,c,beta,gate,pairs,gamma)+r.normal(0,2,len(x))
    D=m.matrix(x[:4500]).tocsc()
    # No target data available when the dictionary is learned.
    banks={'original':m.grow(D,y[:4500],c[:4500],'supported'),
           'top64':m.collective(D,y[:4500],c[:4500],1),
           'collective':m.collective(D,y[:4500],c[:4500],0)}
    xt,_=m.gen(r,9500,pwm,p,pairs)
    X=m.matrix(xt).tocsc()
    A=affinity(xt)
    major=[(int(k),) for k in m.canon(pwm.argmax(axis=1)@m.POW)]
    consensus=m.union_features(X,major)
    # New signed effects, same families. In the second task the consensus
    # of each active family gets an opposing correction of twice its effect.
    b=r.choice([-1.,1.],m.M)*np.abs(beta)
    targets=np.stack([A@b,(A-2*consensus)@b],axis=1)
    noise=r.normal(0,2,len(xt))
    labels=targets+noise[:,None]
    groups=banks['collective']
    words=[(k,) for k in sorted(set().union(*groups))]
    variants=m.union_features(X,words)
    pooled=m.union_features(X,groups)
    features={k:m.union_features(X,v) for k,v in banks.items()}
    features['separate']=variants
    features['oracle']=A
    # Same raw channels under a fixed family transform. Continuous
    # interpolation selected on validation, with exact endpoints.
    candidates={name:[(1.,H)] for name,H in features.items()}
    candidates['adaptive']=[(0.,pooled),(.25,np.column_stack([pooled,.25*variants])),
                            (.5,np.column_stack([pooled,.5*variants])),
                            (1.,np.column_stack([pooled,variants])),(2.,variants)]
    va=slice(6000,7500)
    te=slice(7500,9500)
    with open(f'transfer_{seed}.tsv','w',newline='') as file:
        writer=csv.writer(file,delimiter='\t', lineterminator='\n')
        writer.writerow('seed n scenario model scale penalty excess'.split())
        for n in (500,2000,6000):
            for name,choices in candidates.items():
                best=[(np.inf,), (np.inf,)]
                for s,H in choices:
                    for l in (1,5,20,80):
                        model=Ridge(alpha=l).fit(H[:n],labels[:n])
                        loss=((model.predict(H[va])-labels[va])**2).mean(0)
                        for i,v in enumerate(loss):
                            if v<best[i][0]:
                                best[i]=(v,s,l,model.predict(H[te])[:,i])
                for i,scenario in enumerate(('shared','reversed')):
                    _,s,l,pred=best[i]
                    writer.writerow([seed,n,scenario,name,s,l,np.mean((pred-targets[te,i])**2)])
    print(seed,'complete',flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]))
