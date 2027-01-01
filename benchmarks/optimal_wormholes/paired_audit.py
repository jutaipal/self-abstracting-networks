"""Pure replay of adaptive trajectories, search caps and frozen decisions."""
import csv
import json
import sys
from collections import defaultdict,Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from check_entry import save
from paired_search import probes,plans,pick

def pack(work,out):
    src=sorted(work.glob('*.rows.json'))
    assert len(src)==30
    out.mkdir(exist_ok=False)
    programs={}
    records=[]
    cost=[]
    for path in src:
        data=json.loads(path.read_text())
        tag=path.name.split('.')[0]
        times=json.loads((work/(tag+'.cpu.json')).read_text())
        for method,rows in data['arms'].items():
            t=times[method]
            assert len(t['stops'])==len(rows)
            for i,r in enumerate(rows):
                word=r.pop('program','')
                key=sha256(word.encode()).hexdigest() if word else ''
                if word:
                    assert len(word)==r['model'] and set(word)<={'0','1'}
                    assert programs.setdefault(key,word)==word
                rec=dict(job=tag,method=method,i=i,program=key,
                         selected=','.join(sorted(k for k,j in data['plans'][method].items() if j==i)),
                         **r)
                rec['reasons']='|'.join(rec['reasons'])
                records.append(rec)
            cost.append(dict(job=tag,method=method,cpu=t['cpu'],prefix=','.join(map(str,t['stops']))))
    save(out/'scores.tsv',records)
    save(out/'programs.tsv',[dict(key=k,bits=w) for k,w in sorted(programs.items())])
    save(out/'cpu.tsv',cost)

def table(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def load(out):
    words={r['key']:r['bits'] for r in table(out/'programs.tsv')}
    assert all(sha256(w.encode()).hexdigest()==k for k,w in words.items())
    jobs=defaultdict(dict)
    for r in table(out/'scores.tsv'):
        tag,arm=r.pop('job'),r.pop('method')
        rows=jobs[tag].setdefault(arm,[])
        assert int(r.pop('i'))==len(rows)
        for k in ('big','cr','live','mask','n','rice','slot','trice'):r[k]=int(r[k])
        for k in ('model','loaded','peak','rmse','test','confirm'):r[k]=float(r[k])
        if r['program']:assert len(words[r['program']])==r['model']
        rows.append(r)
    return jobs

def replay(out):
    jobs=load(out)
    assert len(jobs)==30
    clocks={(r['job'],r['method']):r for r in table(out/'cpu.tsv')}
    picks,cutoff=[],[]
    for tag,arms in jobs.items():
        track,gas,seed,roll=tag.split('_')
        daily=track=='daily'
        meta=dict(track=track,gas=gas,seed=int(seed),shift=int(roll))
        raw=arms['portfolio'][0]
        full=arms['portfolio'][7]
        assert all(v[0]['digest']==raw['digest'] for v in arms.values())
        assert arms['sieve'][1]['digest']==full['digest']
        for arm,rows in arms.items():
            # Expose only the current fit, with no future scores to the selector.
            revealed=[]
            def ask(m,slot):
                r=rows[len(revealed)]
                assert (m,slot)==(r['mask'],r['slot'])
                quote={k:r[k] for k in ('mask','slot','model','loaded','rmse','rice')}
                revealed.append(quote)
                return quote
            if arm=='oracle':
                for i in range(64):ask(i,i)
                got={'oracle':pick(revealed),'min_count':pick(revealed,'small')}
            else:
                probes(arm,ask)
                got=plans(arm,revealed,daily)
            assert len(revealed)==len(rows)
            assert got=={k:i for i,r in enumerate(rows) for k in r['selected'].split(',') if k}
            bill=clocks[tag,arm]
            stops=list(map(float,bill['prefix'].split(',')))
            assert sorted(stops)==stops and stops[-1]<=float(bill['cpu'])
            if not daily:
                n=sum(t<=1.5 for t in stops)
                gross=stops[n] if n<len(stops) else float(bill['cpu'])
                ready=plans(arm,revealed[:n],False) if n else {}
                for k in got:
                    if k in ('raw','full'):continue
                    r=rows[ready[k]] if k in ready else None
                    cutoff.append(dict(**meta,policy=k,n=n,gross=gross,
                        mask=r['mask'] if r else '',test=r['test'] if r else '',
                        accepted=r['accepted'] if r else ''))
            for k,i in got.items():
                r=rows[i]
                tariff='loaded' if k.endswith('_loaded') else 'model'
                fitted=r[tariff]
                safe=(r['confirm']<raw['confirm'] and
                        fitted+r['cr']<raw[tariff]+raw['cr']) if daily else r['accepted']=='True'
                rev=r if r['confirm']<=1.01*full['confirm'] else full
                picks.append(dict(**meta,policy=k,mask=r['mask'],size=r['mask'].bit_count(),
                    live=r['live'],screen=r['rmse'],limit=1.05*raw['rmse'],
                    both=int(r['rmse']<=min(1.01*full['rmse'],1.05*raw['rmse'])),
                    model=fitted,screen_bits=fitted+r['rice'],confirm=r['confirm'],
                    test=r['test'],test_bits=fitted+r['trice'],big=r['big'],peak=r['peak'],
                    accepted=int(safe),after=(r['test'] if safe else raw['test']) if daily else '',
                    recover=int(r['test']<=1.01*full['test']),
                    revert=rev['mask'],safe_recover=int(rev['test']<=1.01*full['test']),
                    total_fits=len(rows),searched=sum(x['n'] for x in rows)))
    return picks,cutoff,clocks

def check_toys():
    # Falsify universal dominance. Only the exact pair gives a benefit.
    hits=Counter()
    for i,j in combinations(range(6),2):
        truth=(1<<i)|(1<<j)
        for mode in ('portfolio','sieve'):
            q=[]
            def ask(m,slot):
                r=dict(mask=m,slot=slot,rmse=0.5 if m==truth else 1.,
                       model=m.bit_count(),rice=10 if m==truth else 20)
                q.append(r)
                return r
            probes(mode,ask)
            assert len(q)==len({r['mask'] for r in q})==8
            hits[mode]+=q[pick(q)]['mask']==truth
    print('Isolated pair, exact finds out of 15',dict(hits))

def wtl(a,b,key='test'):
    pairs=[(p[key],q[key]) for p,q in zip(a,b,strict=True)]
    if not pairs:return 'none'
    return '/'.join(map(str,[sum(x<y for x,y in pairs),sum(x==y for x,y in pairs),sum(x>y for x,y in pairs)]))

def summary(picks,cutoff,clocks):
    check_toys()
    for track in ('daily','hourly'):
        def group(key,control=False,src=picks):
            return sorted([r for r in src if r['track']==track and r['policy']==key and
                          bool(r['shift'])==control],key=lambda r:(r['gas'],r['seed'],r['shift']))
        print(track,'ordered by gas, then seed')
        for k in sorted({r['policy'] for r in picks if r['track']==track}):
            g=group(k)
            assert len(g)==9 and len(group(k,True))==6
            values=lambda col:[r[col] for r in g]
            print(k,'masks',*values('mask'),'vs portfolio',wtl(g,group('portfolio')),
                  'vs raw',wtl(g,group('raw')),'vs full',wtl(g,group('full')),
                  'both',sum(values('both')),'recover',sum(values('recover')),sum(values('safe_recover')),
                  'accepted',sum(values('accepted')),sum(r['accepted'] for r in group(k,True)),
                  'gross bits',sum(values('test_bits')),'big',sum(values('big')),
                  'searched',sum(values('searched')),'medians',
                  *(round(median(r['test'] for r in g if r['gas']==gas),4) for gas in ('CO','NOx','NO2')))
            if track=='daily':
                print('  optimum code',wtl(g,group('oracle'),'screen_bits'),
                      'size',wtl(g,group('min_count'),'size'),'after vs raw',wtl(g,group('raw'),'after'))
            if k in ('sieve','portfolio','oracle','restart'):
                cpu=[float(v['cpu']) for (t,arm),v in clocks.items() if
                       t.startswith(track+'_') and t.endswith('_0') and arm==k]
                print('  CPU median',round(median(cpu),4),'sum',round(sum(cpu),4))
        if track=='hourly':
            for k in ('portfolio','sieve','small','restart'):
                a=group(k,src=cutoff)
                b=group('portfolio',src=cutoff)
                paired=[(r,s) for r,s in zip(a,b,strict=True) if r['n'] and s['n']]
                print('1.5s',k,'eligible fits',sum(r['n'] for r in a),'pairs',len(paired),
                  'vs portfolio',wtl([r for r,s in paired],[s for r,s in paired]),
                  'accepted',sum(r['accepted']=='True' for r in a),'max gross',max(r['gross'] for r in a))

if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2:pack(Path(sys.argv[2]),out)
    p,c,t=replay(out)
    if len(sys.argv)>2:
        save(out/'picks.tsv',p)
        save(out/'cutoff.tsv',c)
    else:
        for title,rows in [('picks',p),('cutoff',c)]:
            assert table(out/(title+'.tsv'))==[{k:str(v) for k,v in r.items()} for r in rows]
    summary(p,c,t)
