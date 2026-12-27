"""Pool equivalent rootings before peak selection, then learn a repair role."""
from logjam import *


def unroot(key):
    return ag.canonical([0]*3,np.array(key[1]).reshape(3,3))


def code(k):
    return ''.join(str(i-1) for i in k[1] if i)


def roles():
    rows = []
    with (OUT/'discovery.tsv').open() as h:
        for r in csv.DictReader(h,delimiter='\t'):
            if r['phase']=='mine' and float(r['progress'])<=.05:
                rows.append(r)
    with (OUT/'motifs.tsv').open() as h:
        rooted = list(csv.DictReader(h,delimiter='\t'))
    def key(s):
        a = np.zeros((3,3),int)
        a[~np.eye(3,dtype=bool)] = [int(x)+1 for x in s]
        return ag.canonical([0,0,1],a)
    family = {r['motif']:unroot(key(r['motif'])) for r in rooted}
    keys = sorted(set(family.values()))
    X = np.array([[sum(int(r[s]) for s in family if family[s]==k) for k in keys]
                  for r in rows]).reshape(-1,4,len(keys)).sum(1)/3
    assert (X.sum(1)==4).all() and (X==np.round(X)).all()
    bad = np.array([float(r['validation'])>.8 for r in rows[::4]])
    def effect(z):
        return z@X/sum(bad)-(1-z)@X/sum(~bad)
    enrich = effect(bad.astype(float))
    rng = np.random.default_rng(87400)
    null = effect(np.stack([rng.permutation(bad) for _ in range(1999)]).astype(float))
    prob = (1+(null.max(1)[:,None]>=enrich).sum(0))/2000
    peaks = dict(ag.local_maxima(dict(zip(keys,enrich)),min_score=1e-9))
    with (OUT/'roles.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow('rooted family support high low delta maxT_p peak relative_gain weight'.split())
        for r in rooted:
            s = r['motif']
            k = family[s]
            i = keys.index(k)
            support = sum(X[:,i]>0)
            gain = float(r['relative_gain'])
            val = max(0.,gain) if k in peaks and support>=4 else 0.
            writer.writerow([s,code(k),support,X[bad,i].mean(),X[~bad,i].mean(),
                             enrich[i],prob[i],int(k in peaks),gain,val])


if __name__=='__main__':
    roles()
