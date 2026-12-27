"""World-paired contrasts. Never use test errors for selection."""
from item_ladder import OUT, FIRST, COUNT, STEPS, ARMS, SIZES, HEADER
from itertools import product, combinations
import csv
import numpy as np


def summarize(control,means,pairs,selection):
    n = COUNT//2 if control else COUNT
    with (OUT/('scramble.tsv' if control else 'raw.tsv')).open() as h:
        rows = list(csv.DictReader(h,delimiter='\t'))
    data = {(int(r['seed']),int(r['items']),int(r['degree']),int(r['step']),r['arm']):r for r in rows}
    designs = [(b,d) for b,d in product(SIZES,repeat=2) if not control or b*d==256]
    assert len(data)==len(rows)==n*len(STEPS)*len(ARMS)*len(designs)
    ix = np.random.default_rng(91300).integers(n,size=(10000,n))
    def values(z):
        return [f'{v:.8g}' for v in z]
    for t in STEPS:
        tab = {}
        def contrast(k,l,r):
            diff = tab[l][k]-tab[r][k]
            bounds = np.quantile(diff[ix].mean(1),[.025,.975])
            pairs.writerow([int(control),t,k,*l,*r,n,*values([diff.mean(),*bounds]),sum(diff<0),sum(diff==0)])
        for b,d in designs:
            for a in ARMS:
                scores = {k:np.array([float(data[s,b,d,t,a][k]) for s in range(FIRST,FIRST+n)])
                          for k in HEADER[7:]}
                tab[b,d,a]=scores
                means.writerow([int(control),t,b,d,8*b*d,a,n,*values(v.mean() for v in scores.values())])
            linear,net = [tab[b,d,a] for a in ARMS]
            for k in ('familiar','new'):
                contrast(k,(b,d,ARMS[1]),(b,d,ARMS[0]))
                better = net[k]<linear[k]
                for val in ('val_known','val_new'):
                    use = net[val]<linear[val]
                    chosen = np.where(use,net[k],linear[k])
                    selection.writerow([int(control),t,b,d,k,val,n,use.sum(),sum(use!=better),
                                        *values([chosen.mean(),(chosen-np.minimum(net[k],linear[k])).mean()])])
        for l,r in combinations(designs,2):
            if l[0]==r[0] or l[1]==r[1] or l[0]*l[1]==r[0]*r[1]:
                for a in ARMS:
                    for k in ('new','familiar'):
                        contrast(k,(*r,a),(*l,a))


if __name__=='__main__':
    with (OUT/'means.tsv').open('w') as a,(OUT/'pairs.tsv').open('w') as b,(OUT/'selection.tsv').open('w') as c:
        w = [csv.writer(f,delimiter='\t',lineterminator='\n') for f in (a,b,c)]
        w[0].writerow(['control','step','items','degree','labels','arm','n',*HEADER[7:]])
        w[1].writerow('control step metric items degree arm ref_items ref_degree ref_arm n delta lo hi wins ties'.split())
        w[2].writerow('control step endpoint_items degree metric validation n choose_net wrong rmse regret'.split())
        for flag in (False,True):
            summarize(flag,*w)
