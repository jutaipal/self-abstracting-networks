"""Post hoc association of rising co-firing with present and future events."""
import numpy as np
import pandas as pd
from path_summary import ROOT,load


def order(a):
    return a.rank(axis=1,method='average').to_numpy()


def within(a,b):
    def norm(t):
        ranks = order(t)
        ranks -= ranks.mean(axis=1,keepdims=True)
        return ranks/np.maximum(np.linalg.norm(ranks,axis=1,keepdims=True),1.e-12)
    return np.sum(norm(a)*norm(b),axis=1)


def main():
    u = load('sources')
    metrics = ['eligible','cofire','fit','ratio','parent','exception']
    p = u.pivot(index=['task','seed','layer','unit'], columns='step',values=metrics)
    rows = []
    for t0,t1,t2 in [(0,8,32),(8,32,128),(32,128,256)]:
        # Use membership at the middle checkpoint, before the future window.
        q = p.loc[p['eligible',t1]==1]
        def panel(k,t):
            return q[k,t].unstack('unit').apply(
                lambda r:pd.Series(r.dropna().to_numpy()),axis=1)
        frame = {key:panel(*key) for key in q.columns if key[0]!='eligible'}
        def change(k,l,r):
            return frame[k,r]-frame[k,l]
        for name,source in [('cofire',change('cofire',t0,t1)),('fit_improvement',-change('fit',t0,t1))]:
            for metric in ['parent','exception','ratio']:
                for window,a,b in [('same',t0,t1),('next',t1,t2)]:
                    y = change(metric,a,b)
                    if metric=='ratio':
                        y = -y
                    x = source
                    ok = (np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1))
                    s = pd.Series(within(x[ok],y[ok]),index=x.index[ok])
                    for task,t in s.groupby(level='task'):
                        values = t.groupby(level='seed').mean().to_numpy()
                        limits = np.quantile(np.random.default_rng(19901).choice(
                            values,size=(10000,len(values))).mean(1),[.025,.975])
                        rows.append(dict(task=task,t0=t0,t1=t1,t2=t2,score=name,
                                 target=metric,window=window,layer_groups=len(t),
                                 n=len(values),rho=values.mean(),low=limits[0],high=limits[1]))
    pd.DataFrame(rows).to_csv(ROOT/'timing.tsv',sep='\t',index=False,float_format='%.7g')


if __name__=='__main__':
    main()
