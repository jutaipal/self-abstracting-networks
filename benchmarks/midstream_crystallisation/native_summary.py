"""Paired contrasts with fixed lower and upper readouts and independent confirmation choice."""
from native_flow import *
from flow_patterns import counts, CODES
from jam_scale import train, rates

METRICS = FIELDS[4:]


def check():
    rng = np.random.default_rng(89399)
    for _ in range(8):
        block = rng.uniform(size=(K,K))
        np.fill_diagonal(block,0)
        np.testing.assert_array_equal(triangle_count(block),counts(block)[:,CODES.index('010111')])
    print('Reciprocal gate matches autoseed_graph on eight random graphs')
    z = rng.normal(size=(2,2*A+1,N,2))
    old = z.copy()
    exchange(z,strengths(20,(1,2,3),rng.integers(2,size=(2,K))))
    np.testing.assert_array_equal(z[:,[0,1,2,5,12,13,-1]],old[:,[0,1,2,5,12,13,-1]])
    np.testing.assert_allclose(z[:,6]+z[:,7],old[:,6]+old[:,7])
    np.testing.assert_allclose(z[:,6]-z[:,7],.7*(old[:,6]-old[:,7]))
    np.testing.assert_allclose(z[:,3],.85*old[:,3]+.15*old[:,2])
    np.testing.assert_allclose(z[:,4],.85*old[:,4]+.15*old[:,5])
    print('Direction, conservation, contraction and delayed insertion checks passed')


def summary(kind,means,pairs):
    first,n = TRIALS[kind]
    seeds = range(first,first+n)
    with (OUT/(kind+'.tsv')).open() as h:
        rows = list(csv.DictReader(h,delimiter='\t'))
    d = {}
    for r in rows:
        a = int(r['seed']),int(r['step']),r['arm']
        label = r['readout'].rstrip('*')
        d[(*a,label)] = np.array([float(r[k]) for k in METRICS])
        if r['readout'].endswith('*'):
            d[(*a,'chosen')] = d[(*a,label)]
    assert len(rows)==n*len(READS)*(2*A+1) and len(d)==n*len(READS)*(3*A+1)
    with (OUT/(kind+'_routes.tsv')).open() as h:
        routes = list(csv.DictReader(h,delimiter='\t'))
    assert len(routes)==n*177
    for r in routes:
        assert (int(r['triangles'])>0)==(int(r['triangle_site'])>=0)==(int(r['random_site'])>=0)==(int(r['residual_site'])>=0)
    print(kind,'active routes',sum(int(r['triangles'])>0 for r in routes),'of',len(routes))
    ix = np.random.default_rng(89400).integers(n,size=(10000,n))
    for t in READS:
        tab = {}
        for a in (*ARMS,'warm'):
            for lab in (('single',) if a=='warm' else ('lower','upper','chosen')):
                z = np.stack([d[s,t,a,lab] for s in seeds])
                tab[a+'_'+lab] = z[:,1]
                means.writerow([kind,t,a,lab,n,*[f'{x:.8g}' for x in z.mean(0)]])
        for a in ARMS:
            np.testing.assert_array_equal([d[s,t,a,'chosen'][0] for s in seeds],
                 [min(d[s,t,a,'upper'][0],d[s,t,a,'lower'][0]) for s in seeds])
        np.testing.assert_array_equal(tab['up_lower'],tab['separate_lower'])
        np.testing.assert_array_equal(tab['down_upper'],tab['separate_upper'])
        if t<=316:
            np.testing.assert_array_equal(tab['insert_upper'],tab['separate_lower'])
            np.testing.assert_array_equal(tab['warm_single'],tab['separate_upper'])
        for a,v in tab.items():
            refs = ['separate_lower','separate_upper','separate_chosen']
            if a.startswith(('wave_','drop_','insert_','up_','down_','triangle_','residual_')):
                refs.append('both_'+a.split('_')[1])
            if a.startswith('triangle_'):
                refs += ['random_'+a.split('_')[1],'residual_'+a.split('_')[1]]
            if a.startswith('both_'):
                refs += [k+'_'+a.split('_')[1] for k in ('up','down')]
            for b in refs:
                if a==b:
                    continue
                delta = v-tab[b]
                lo,hi = np.quantile(delta[ix].mean(1),[.025,.975])
                pairs.writerow([kind,t,a,b,n,*[f'{x:.8g}' for x in (delta.mean(),lo,hi)],
                                sum(delta< -1e-6),sum(abs(delta)<=1e-6)])
    (w,y,start),_,(test,truth) = world(first,kind,True)
    for key,m in [('lower',w),('upper',(w>0)/13.)]:
        pred = predict(train(start,m,y,.5*rates(END,'gd')))
        value = np.sqrt(np.mean((pred-truth)[test&CROSS]**2))
        np.testing.assert_allclose(value,d[first,END,'separate',key][1],atol=1e-7)
    print(kind,'uncoupled replays, one-way isolation, readout choices and route budgets passed')


if __name__=='__main__':
    check()
    with (OUT/'means.tsv').open('w') as h,(OUT/'contrasts.tsv').open('w') as g:
        a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (h,g))
        a.writerow(['kind','step','arm','readout','worlds',*METRICS])
        b.writerow('kind step arm ref worlds cross_delta lo hi wins ties'.split())
        for kind in TRIALS:
            summary(kind,a,b)
