"""Archive all 36 rooted directed error triangles, their hosts and paired intervention effects."""
from jam_scale import *
from logjam import name
from itertools import product

DEST = Path('flow')
EDGE = [(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)]


def canonical(bits):
    a = np.zeros((3,3),int)
    for x,(i,j) in zip(bits,EDGE):
        a[i,j] = int(x)+1
    return name(ag.canonical([0,0,1],a))


LOOKUP = {b:canonical(b) for b in product(range(2),repeat=6)}
CODES = sorted(set(LOOKUP.values()))
assert len(CODES)==36


def counts(block):
    hot = (block>.8**2).astype(int)
    out = np.zeros((K,len(CODES)),int)
    for j in range(K):
        for a,b in combinations([i for i in range(K) if i!=j],2):
            ix = (a,b,j)
            code = LOOKUP[tuple(hot[ix[i],ix[q]] for i,q in EDGE)]
            out[j,CODES.index(code)]+=1
    assert (out.sum(1)==21).all()
    return out


def archive(kind,hosts,graphs,catalog):
    first,n,_ = STUDIES[kind]
    with (OUT/(kind+'_sites.tsv')).open() as h:
        rows = {(int(r['seed']),int(r['site'])):r for r in csv.DictReader(h,delimiter='\t')}
    with (OUT/(kind+'.tsv')).open() as h:
        scores = {(int(r['seed']),r['arm']):float(r['cross']) for r in csv.DictReader(h,delimiter='\t')
                  if int(r['step'])==END}
    observations = []
    for seed in range(first,first+n):
        (w,y,start),val,_ = world(seed,kind,True)
        early = train(start,w,y,.5*rates(316,'gd'))
        z = train(early,w,y,.5*rates(FORK-316,'gd'))
        prog = 1-loss(z,w,y)/loss(early,w,y)
        mse = score(predict(z),val)
        block = edge_mse(z,w,y)
        c = counts(block)
        features = graph(block)
        for i in range(K):
            graphs.writerow([kind,seed,i,prog,mse,*block[i]])
            r = rows[seed,i]
            np.testing.assert_allclose([float(r[k]) for k in ('residual','degree','motif','peak')],
                                       [x[i] for x in features],atol=1e-12)
            val_gain = float(r['validation_gain'])
            test_gain = scores[seed,'gd']-scores[seed,'site'+str(i)]
            hosts.writerow([kind,seed,i,features[0][i],features[1][i],val_gain,test_gain,*c[i]])
            observations.append([prog,mse,val_gain,test_gain,*c[i]])
    data = np.array(observations).reshape(n,K,-1)
    stable = data[:,0,0]<=.05
    bad = data[:,0,1]>.8
    print(kind,'slow/high, slow/low, other',sum(stable&bad),sum(stable&~bad),sum(~stable))
    for j,code in enumerate(CODES):
        occ = data[:,:,4+j]
        support = occ.sum(1)>0
        def mean(x):
            return float(x.mean()) if x.size else 'NA'
        def relative(k):
            value = data[:,:,k]
            centered = value-value.mean(1,keepdims=True)
            return mean((occ[support]*centered[support]).sum(1)/occ[support].sum(1))
        edges = ','.join(str(i)+'>'+str(q) for bit,(i,q) in zip(code,EDGE) if bit=='1') or 'none'
        catalog.writerow([kind,code,edges,int(occ.sum()),int(support.sum()),
                          mean(occ[stable&bad]),mean(occ[stable&~bad]),relative(2),relative(3)])


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with (DEST/'hosts.tsv').open('w') as h,(DEST/'graphs.tsv').open('w') as g,(DEST/'patterns.tsv').open('w') as c:
        a,b,d = [csv.writer(f,delimiter='\t',lineterminator='\n') for f in (h,g,c)]
        a.writerow(['kind','seed','root','residual','degree','validation_gain','test_gain',*CODES])
        b.writerow(['kind','seed','source','progress','validation_mse',*range(K)])
        d.writerow('kind code hot_edges occurrences worlds slow_high slow_low validation_advantage test_advantage'.split())
        for kind in STUDIES:
            archive(kind,a,b,d)
