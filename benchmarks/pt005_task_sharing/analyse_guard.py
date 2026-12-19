from analyse_soft import csv, Path, defaultdict, np, ns, t

def summarise():
    groups=defaultdict(lambda:defaultdict(dict))
    with Path('pt007.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            sample=groups[r['condition']][int(r['seed'])]
            assert r['method'] not in sample
            sample[r['method']]=r
    assert set(groups)==set(ns.CASES)
    rows=[]
    for case,seeds in sorted(groups.items()):
        assert sorted(seeds)==list(range(74001,74049))
        count=0
        keys=('ap','rho','worst_ap','worst_rho','loss')
        for entry in seeds.values():
            assert set(entry)=={'hard','guard','soft'}
            use=int(entry['guard']['accept'])
            assert use==int(min(float(entry['guard'][x]) for x in ('check_ap','check_rho'))>0)
            count+=use
            for key in keys:
                assert entry['guard'][key]==entry['soft' if use else 'hard'][key]
        for name in ('soft','guard'):
            d=np.array([[float(v[name][key])-float(v['hard'][key]) for key in keys]
                        for v in seeds.values()])
            assert np.isfinite(d).all()
            row=dict(condition=case,method=name,seeds=len(d),uses_soft=count if name=='guard' else len(d),
                     both_up=int(np.all(d[:,:2]>0,axis=1).sum()),
                     both_down=int(np.all(d[:,:2]<0,axis=1).sum()))
            for key,v in zip(keys,d.T):
                span=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
                row[key+'_diff']=v.mean()
                row[key+'_lo']=v.mean()-span
                row[key+'_hi']=v.mean()+span
            rows.append(row)
    return rows

if __name__=='__main__':
    rows=summarise()
    ns.atomic(Path('pt007_summary.tsv'),ns.tsv(rows))
    for r in rows:
        print(r['condition'],r['method'],r['uses_soft'],r['both_up'],r['both_down'],
              *(f"{r[k+'_diff']:+.6f} [{r[k+'_lo']:+.6f},{r[k+'_hi']:+.6f}]" for k in ('ap','rho')))
