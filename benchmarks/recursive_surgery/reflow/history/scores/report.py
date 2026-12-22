import csv,numpy as np
from score import run
rows=list(csv.DictReader(open('raw.tsv'),delimiter='\t'))
assert len(rows)==384
for a,b in zip(run(62001,0),rows):
    assert all(np.isclose(v,float(b[k])) for k,v in a.items() if k!='method')
keys='iid transfer sens0.5 spec0.5 wrong rare_mse null_mse p99 worst1 sens0.25 spec0.25 sens0.75 spec0.75 val p10 p40 p200 p800'.split()
for start in (62001,63001):
    for perm in (0,1):
        print(start,perm,*keys,'kept prior gained final wild n')
        data={}
        for name in dict.fromkeys(r['method'] for r in rows):
            subset=[r for r in rows if start<=int(r['seed'])<start+12 and int(r['perm'])==perm and r['method']==name]
            assert len(subset)==12
            arr=np.array([[float(r[k]) for k in keys] for r in subset])
            data[name]=arr
            totals=[sum(int(r[k]) for r in subset) for k in 'kept prior gained final wild n'.split()]
            print(name,*arr.mean(0).round(5),*totals)
        for name in ('global','feature'):
            diff=data[name]-data['uniform']
            print(name,'minus uniform',*diff.mean(0).round(5))
            print('paired SE',*(diff.std(0,ddof=1)/np.sqrt(12)).round(5))
