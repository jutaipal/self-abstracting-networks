"""Prepare the fixed R016 design and audit cross-panel sequence similarity."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import selective_residuals as sr
m = sr.m
OLD = m.HERE/'sahu_r016'


def near(query, ref):
    """All hits up to eight substitutions in either orientation, without indels."""
    ref = np.vstack([ref, 3-ref[:, ::-1]])
    dist = np.full(len(query), 9, dtype=int)
    # At least one of nine blocks must be identical if there are <=8 differences.
    for pos in np.array_split(np.arange(80), 9):
        digits = 4**np.arange(len(pos))
        r, q = ref[:,pos] @ digits, query[:,pos] @ digits
        order = np.argsort(r)
        lo = np.searchsorted(r[order],q)
        hi = np.searchsorted(r[order],q,side='right')
        sizes = hi-lo
        idx = np.repeat(np.arange(len(q)),sizes)
        start = np.cumsum(sizes)-sizes
        j = order[lo[idx]+np.arange(len(idx))-start[idx]]
        d = np.count_nonzero(query[idx]!=ref[j],axis=1)
        np.minimum.at(dist,idx,d)
    return dist.reshape(-1,2).min(1)


def audit(groups, out):
    rows = []
    def encoded(names):
        return m.encode([s for key in names for row in groups[key] for s in row[1:]])
    for query, refs in [('reserve',['discover','confirm']), ('evaluate',['discover','confirm']),
                        ('reserve',['evaluate'])]:
        dist = near(encoded([query]),encoded(refs))
        rows.append(dict(query=query,reference='+'.join(refs),pairs=len(dist),
                         exact=int(sum(dist==0)),le4=int(sum(dist<=4)),le8=int(sum(dist<=8))))
        if np.any(dist==0):
            raise ValueError('Exact overlap with reference panel')
    m.write(out/'similarity.tsv',rows)


def prepare(cache, out):
    lock = m.json.loads((OLD/'locked.json').read_text())
    if lock['feature_ids'] != sr.IDX:
        raise ValueError('Unexpected feature ordering')
    with (OLD/'prediction.tsv').open() as f:
        losses = {(r['panel'],r['model']):float(r['loss']) for r in m.csv.DictReader(f,delimiter='\t')}
    raw = {}
    for panel in ['discover','reserve','evaluate']:
        x,f = sr.data(cache,panel)
        z = {}
        for name, fit in lock['fitted'].items():
            z[name] = x@fit['nuisance'] + f@fit['spacing']
            if panel!='discover':
                err = np.logaddexp(0,-z[name]).mean()-losses[panel,name]
                if abs(err)>1e-9:
                    raise ValueError((panel,name,err))
        raw[panel] = (np.column_stack([x,f@sr.MEAN]), f, z)
    a,f,z = raw['discover']
    # Residualise first, then whiten the three estimable directions.
    directions = np.column_stack([*sr.PLANE, sr.DIFF['DE']])
    p = m.expit(z['pool'])
    w = p*(1.-p)
    g = f@directions
    sw = np.sqrt(w[:,None])
    coeff, _, rank, sv = np.linalg.lstsq(sw*a,sw*g,rcond=1e-10)
    r = g-a@coeff
    L = np.linalg.cholesky(r.T@(w[:,None]*r))
    h = np.linalg.inv(L.T)
    b = r@h
    np.testing.assert_allclose(b.T@(w[:,None]*b),np.eye(3),atol=1e-9)
    np.testing.assert_allclose(a.T@(w[:,None]*b),0,atol=1e-6)
    print('weighted rank',rank,'of',len(sv),'max cross product',np.abs(a.T@(w[:,None]*b)).max())
    theta = b.T@(w*(z['full']-z['pool']))
    packed = {'theta':theta}
    for label,(a,f,z) in raw.items():
        packed[label+'_B']=(f@directions-a@coeff)@h
        for name in ('pool','selected','full'):
            packed[label+'_'+name]=z[name]
    np.savez(cache/'r017.npz',**packed)
    print('r017.npz prepared, squared Fisher norm', theta@theta)


if __name__ == '__main__':
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=m.pathlib.Path)
    parser.add_argument('--cache',type=m.pathlib.Path,default=m.HERE/'cache_r017')
    parser.add_argument('--out',type=m.pathlib.Path,default=m.HERE/'sahu_r017')
    parser.add_argument('--reuse',action='store_true',help='Use existing R016 cache and cross-check losses')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    groups = m.split(args.input,include_reserve=True)
    audit(groups,args.out)
    if not args.reuse:
        for label in ['discover','reserve','evaluate']:
            m.prepare(groups,label,args.cache)
    prepare(args.cache,args.out)
