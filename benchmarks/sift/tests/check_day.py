"""Read-only checks on a finished local SIFT run. Run while the temporary cache exists."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE.parents[1])]
from audit_field import audit
from inputs import dump,load,sha
from evaluate import unroll


def require(test,why):
    if not test:
        raise ValueError(why)


def validate(root):
    if not __debug__:
        raise RuntimeError('Use ordinary Python without -O for the archive checks')
    status=load(root/'status.json')
    require(status['state']=='complete',status['state'])
    cfg=load(root/'config.json')
    require(cfg['three_way'],'this check expects --three-way')
    cache=Path(cfg['cache'])
    packet=root/'review.zip'
    report=audit(packet,cache)
    cores=cfg['cores']
    require(len(cores['off'])==len(cores['on']) and set(cores['off']).isdisjoint(cores['on']),
            'shared or unequal CPU queues')
    with ZipFile(packet) as z:
        j=lambda n:json.loads(z.read(n))
        sources=j('evidence.json')['sources']
        rows=j('scores.json')['rows']
        bykey={(r['id'],r['h'],r['arm']):r for r in rows}
        require(len(rows)==len(bykey)==len(sources)*len(cfg['horizons'])*2,'incomplete panel')
        seeds=[]
        same_target=0
        by_source={}
        for name,meta in sorted(sources.items()):
            train=load(cache/(name+'.train'))
            full=load(cache/(name+'.full'))
            cut=int(.8*len(full['values']))
            require(sha(dump(full))==meta['series_sha256'],'changed source')
            require(train==dict(full,values=full['values'][:cut],
                    missing=[i for i in full['missing'] if i<cut]),'different discovery prefix')
            by_source[name]=dict(source=meta['series_sha256'],development=sha(dump(train)),seeds={})
            for h in cfg['horizons']:
                key=f'{name}-{h:03}'
                seed=int(sha(key.encode())[:7],16)
                by_source[name]['seeds'][h]=seed
                seeds.append(seed)
                frames=[]
                for arm in ('off','on'):
                    path=arm+'/'+key
                    plan=j(path+'.plan')
                    model=j(path+'.json')
                    row=bykey[name,h,arm]
                    require(plan['seed']==model['fit']['seed']==row['seed']==seed,'seed mismatch')
                    require(plan['development']==sha(dump(train)),'training prefix mismatch')
                    require(arm=='on' or plan['hints']==model['fit']['hints']==row['prior']==[],
                            'external hint in blind lane')
                    graph=model['field']
                    require(graph['train'][1]+h<graph['calibration'][0] and
                            graph['calibration'][1]<cut,'overlapping splits')
                    frames.append((model['fit']['idx'],graph['train'],graph['calibration'],row['n']))
                    raw=(cache/(path+'.residue')).read_bytes()
                    require(sha(raw)==row['residue_sha256'] and unroll(raw)==full,'residue mismatch')
                require(frames[0]==frames[1],'dates differ across conditions')
                same_target+=1
        summary=j('summary.json')
        require(summary['pairs']==same_target,'wrong pair count')
    advice=load(root/'advice-status.json') if (root/'advice-status.json').exists() else None
    if (root/'morning.zip').exists():
        with ZipFile(root/'morning.zip') as m, ZipFile(packet) as z:
            require(m.testzip() is None,'invalid morning packet')
            require(all(m.read(n)==z.read(n) for n in z.namelist()),'review changed original data')
    return dict(packet_sha256=report['packet_sha256'],pairs=same_target,distinct_seeds=len(set(seeds)),
                verified_residues=len(rows),by_source=by_source,summary=summary,
                unchanged_plans_without_titles=report['unchanged_plans_without_titles'],
                resource_snapshot=status,advisory_status=advice)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run_directory',type=Path)
    args=parser.parse_args()
    results=validate(args.run_directory.resolve())
    for key in ('pairs','distinct_seeds','verified_residues','unchanged_plans_without_titles',
                'advisory_status','packet_sha256'):
        print(key,results[key])
    print('Numerical checks passed. Inspect the report and advisory status separately.')
