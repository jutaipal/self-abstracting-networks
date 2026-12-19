from mine import *
for seed in range(15):
    rng=np.random.default_rng(seed)
    n=6+seed
    a=rng.random((n,n))<(.08+.05*seed)
    np.fill_diagonal(a,False)
    r=dict(zip(names,tally(n,*edges(a))))
    G=nx.from_numpy_array(a,create_using=nx.DiGraph)
    z=nx.triadic_census(G)
    assert all(r[key]==z[key] for key in types)
    b=a.astype(int)
    c=(b@b.T)[np.triu_indices(n,1)]
    assert r['mutual']==(a&a.T).sum()/2 and r['bifan']==(c*(c-1)//2).sum()
    assert all(r['share'+str(i)]==(c>=i).sum() for i in [1,2,3,5])
    assert r['shortcut']==((b@b)*b).sum() and r['cycle']==np.trace(b@b@b)/3
for fn in Path('tables').glob('*.tsv'):
    f=pd.read_csv(fn,sep='\t')
    assert f.accepted[1:].min()>0 and (f>=0).all().all()
    assert (f.share5<=f.share3).all() and (f.share3<=f.share2).all() and (f.share2<=f.share1).all()
    assert (f.bifan>=f.share2).all()
    assert (f.cycle==f['030C']+f['120C']+f['210']+2*f['300']).all()
assert len(list(Path('tables').glob('*.tsv')))==160
assert len(pd.read_csv('accuracy.tsv',sep='\t'))==12
assert len(pd.read_csv('projections.tsv',sep='\t'))==160
print('All checks passed')
