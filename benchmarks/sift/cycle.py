"""Run preparation, paired training, sealed evaluation, then prior-art screening."""
import collections
import concurrent.futures
import os
import sys
import subprocess
from pathlib import Path
from inputs import HERE,dump,load,save,sha,prepare
from papers import features,query


def worker(root,cache,arm,key,cores):
    out=root/arm/(key+'.json')
    cost=root/arm/(key+'.cost')
    if out.exists() and cost.exists():
        if load(out)['plan_hash']!=sha((root/arm/(key+'.plan')).read_bytes()):
            raise ValueError('stale model')
        return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    cmd=['taskset','-c',','.join(map(str,cores)),sys.executable,
         str(HERE/'task.py'),str(cache),str(root),arm,key]
    subprocess.run(cmd,env=env,check=True,timeout=180)


def plans(root,cache,sources,horizons,offline):
    from learn import local_bank,exercise
    save(root/'control.json',exercise())
    rows={k:load(cache/(k+'.train')) for k in sources}
    # The common dictionary is estimated once from discovery prefixes only.
    # The destination series does not vote for its own transfer candidates.
    pilots={(k,h):local_bank(r,h) for k,r in rows.items() for h in horizons}
    jobs=[]
    for k,meta in sorted(sources.items()):
        papers=query(root/'prior'/(k+'.json'),meta['topic']+' time series forecasting',offline,True)
        for h in horizons:
            origins={j:pilots[j,h][:4] for j in sorted(rows) if j!=k and
                     sources[j].get('family',j)!=meta.get('family',k)}
            votes=collections.Counter(l for prefs in origins.values() for l in prefs)
            memory=[l for l,v in sorted(votes.items(),key=lambda kv:(-kv[1],kv[0])) if v>=2][:3]
            key=f'{k}-{h:03}'
            for arm in ('off','on'):
                hints=features(papers,meta['annual'],h) if arm=='on' else []
                plan=dict(id=k,h=h,seed=int(sha(key.encode())[:7],16),local=pilots[k,h],
                          development=sha(dump(rows[k])),memory=memory,origins=origins,hints=hints)
                if load(root/'config.json').get('three_way'):
                    plan['three_way']=True
                path=root/arm/(key+'.plan')
                if path.exists() and load(path)!=plan:
                    raise ValueError('plan drift')
                save(path,plan)
                jobs.append(dict(id=k,h=h,key=key,annual=meta['annual'],arm=arm,
                                 series_sha256=meta['series_sha256']))
    return jobs


def cycle(root):
    cfg=load(root/'config.json')
    cache=Path(cfg['cache'])
    if cfg.get('survey'):
        from papers import shared_cache
        shared_cache(cache.parent/'titles')
        sources=load(root/'evidence.json')['sources']
        for k,v in sources.items():
            if sha((cache/(k+'.train')).read_bytes())!=v['development']:
                raise ValueError('survey input drift')
    else:
        sources=prepare(cache,root,cfg['offline'],cfg['extra'])
    print('Independent source files',len(sources),'(physical independence unknown)',flush=True)
    tasks=plans(root,cache,sources,cfg['horizons'],cfg['offline'])
    save(root/'jobs.json',tasks)
    if not (root/'seal.json').exists():
        # Separate queues so a fast arm cannot borrow slots from the slow arm.
        def train(arm):
            cores=cfg['cores'][arm]
            jobs=[t for t in tasks if t['arm']==arm]
            with concurrent.futures.ThreadPoolExecutor(len(cores)) as pool:
                futures=[pool.submit(worker,root,cache,arm,t['key'],cores) for t in jobs]
                for count,f in enumerate(concurrent.futures.as_completed(futures),1):
                    f.result()
                    if count%10==0 or count==len(jobs):
                        print(arm,count,'/',len(jobs),'checkpointed',flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(train,('off','on')))
        fits={t['arm']+'/'+t['key']:sha((root/t['arm']/(t['key']+'.json')).read_bytes()) for t in tasks}
        save(root/'seal.json',dict(fits=fits,evidence=sha((root/'evidence.json').read_bytes()),
             priors={p.name:sha(p.read_bytes()) for p in sorted((root/'prior').glob('*.json'))}))
    seal=load(root/'seal.json')
    if seal['priors']!={p.name:sha(p.read_bytes()) for p in sorted((root/'prior').glob('*.json'))}:
        raise ValueError('prior snapshot changed')
    if not (root/'scores.json').exists() or not all(
        (cache/t['arm']/(t['key']+'.residue')).is_file() for t in tasks):
        from evaluate import evaluate
        evaluate(root,cache,tasks,cfg['gpu'])
    from report import finish
    finish(root,cache,sources,cfg['offline'])


if __name__=='__main__':
    cycle(Path(sys.argv[1]))
