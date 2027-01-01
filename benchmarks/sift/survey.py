"""A bounded sequence of independent SIFT panels. No outcome steers enrolment."""
import collections
import csv
import io
import json
import math
import os
import shutil
import time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

from advice import advise,findings
from inputs import M,dump,load,save,sha
from survey_data import NOAA,Pool,order,stations
from watch import health,size,supervise

WIDTH=8
MAX_COMBINED=768*M
MAX_ARM=256*M


def schedule(root,pool,streams=None):
    path=root/'queue.json'
    if path.exists():
        return load(path)
    extra=[]
    try:
        payload=pool.acquire(NOAA+'ghcnd-stations.txt',pool.cache/'stations.txt',15*M,22)
        extra=stations(payload)
        if not extra:
            raise ValueError('empty GSN inventory')
        status=dict(stations=len(extra),sha256=sha(payload))
    except (ValueError,OSError) as exc:
        status=dict(stations=0,reason=repr(exc))
        print('NOAA station inventory skipped',status,flush=True)
    save(root/'station_status.json',status)
    queue=order(extra)
    if streams is not None:
        from instruments import bundle
        queue=bundle(queue,streams)
    out=io.StringIO()
    w=csv.writer(out)
    w.writerow(['order','id','domain','source','column_or_series','topic'])
    for i,d in enumerate(queue,1):
        w.writerow([i,d['id'],d['domain'],d['url'],d.get('series',d['column']),d['topic']])
    save(root/'queue.csv',out.getvalue().encode())
    save(path,queue)
    return queue


def fingerprint(row):
    # Remove decimal-scale and additive-offset aliases. Do not claim statistical independence.
    x=row['values']
    dif=[v-x[0] for v in x]
    step=math.gcd(*dif) or 1
    return sha(dump([[v//step for v in dif],row['missing']]))


def family(d):
    if d['kind']=='m4':
        return 'M4-'+d['series'][0]
    if d['kind']=='station':
        return 'NOAA-GHCN'
    if d['kind']=='timestamp':
        return 'NAB-'+d['domain']
    return d['domain']


def stage(pool,queue,cursor,seen,tmp,work):
    sources={}
    rejected=[]
    start=cursor
    while cursor<len(queue) and len(sources)<WIDTH:
        if pool.stop.exists() or time.time()>=pool.deadline:
            break
        item=queue[cursor]
        try:
            if not isinstance(item.get('url'),str) or not item['url'].strip():
                raise ValueError('missing source URL')
            d,r=pool.read(item)
            key=fingerprint(r)
            if key in seen:
                raise ValueError('duplicate normalized series')
        except InterruptedError:
            break
        except (OSError,ValueError,ArithmeticError,KeyError,csv.Error) as e:
            rejected.append(dict(id=item['id'],reason=repr(e)[:220]))
            cursor+=1
            continue
        cursor+=1
        k=d['id']
        seen.add(key)
        n=int(.8*len(r['values']))
        train=dict(r,values=r['values'][:n],missing=[i for i in r['missing'] if i<n])
        save(tmp/(k+'.train'),train)
        save(tmp/(k+'.full'),r)
        d.update(development=sha(dump(train)),family=family(d),fingerprint=key)
        sources[k]=d
        print('Selected',k,d['domain'],d['n'],flush=True)
    ev=dict(start=start,cursor=cursor,sources=sources,audit=rejected)
    save(work/'evidence.json',ev)
    return ev


def summary(work,tmp,ev,num,status):
    r=dict(panel=num,start=ev['start'],cursor=ev['cursor'],rejections=ev['audit'],
           sources={k:{q:d[q] for q in ('topic','domain','series_sha256','fingerprint')}
                    for k,d in ev['sources'].items()},status=status)
    if status!='complete':
        return r
    seal=load(work/'seal.json')
    scores=load(work/'scores.json')
    if sha((work/'seal.json').read_bytes())!=scores['seal'] or sha((work/'evidence.json').read_bytes())!=seal['evidence']:
        raise ValueError('invalid seal')
    expected={(k,h) for k in ev['sources'] for h in load(work/'config.json')['horizons']}
    paired=collections.defaultdict(dict)
    for row in scores['rows']:
        k,h,a=row['id'],row['h'],row['arm']
        key=f'{k}-{h:03}'
        plan=load(work/a/(key+'.plan'))
        if (plan['development']!=ev['sources'][k]['development'] or
                row['seed']!=plan['seed'] or row['seed']!=int(sha(key.encode())[:7],16) or
                a=='off' and (row['prior'] or plan['hints'])):
            raise ValueError('pair mismatch')
        if sha((tmp/a/(key+'.residue')).read_bytes())!=row['residue_sha256']:
            raise ValueError('residue mismatch')
        paired[k,h][a]={j:v for j,v in plan.items() if j!='hints'}
    if (set(paired)!=expected or len(scores['rows'])!=2*len(expected) or
            any(set(q)!={'off','on'} or q['off']!=q['on'] for q in paired.values())):
        raise ValueError('incomplete or unequal paired study')
    with ZipFile(work/'review.zip') as z:
        if z.testzip() is not None or z.read('scores.json')!=(work/'scores.json').read_bytes():
            raise ValueError('bad packet')
        for k,v in seal['fits'].items():
            if sha(z.read(k+'.json'))!=v:
                raise ValueError('corrupt archived fit')
    report=load(work/'summary.json')
    board=load(work/'three_way.json')
    r.update(backend=scores['backend'],pairs=len(expected),off=report['off_wins'],on=report['on_wins'],ties=report['ties'],
             hints=report['with_hints'],screened=sum(t['screen'] for t in report['stats'].values()),
             review_errors=report['review_failures'],review_queries=report['review_queries'],
             red_vs_loop={a:board[a]['paired']['red_vs_loop'] for a in ('off','on')},
             costs=report['costs'],leads=findings(work),archive=sha((work/'review.zip').read_bytes()))
    return r


def totals(rows):
    completed=[r for r in rows if r['status']=='complete']
    s={k:sum(r[k] for r in completed) for k in ('pairs','off','on','ties','hints','screened',
                                                'review_errors','review_queries')}
    s['evaluation_backends']=dict(collections.Counter(r.get('backend','unknown') for r in completed))
    s['domains']=dict(collections.Counter(d['domain'] for r in completed for d in r['sources'].values()))
    s.update(completed=len(completed),sources=sum(s['domains'].values()),
             rejected=sum(len(r['rejections']) for r in rows),failed=sum(r['status']=='failed' for r in rows))
    return s


def finish(root,rows,queue,reason,partial):
    complete=[r for r in rows if r['status']=='complete']
    s=totals(rows)
    s.update(reason=reason,partial=partial,queue=len(queue))
    leads=sorted((x for r in complete for x in r['leads']),
                 key=lambda x:(not x['passed'],x['adjusted']>.05,-x['net_bits'],-x['gain_pct']))
    index=[dict(panel=r['panel'],file='panels/'+r['panel']+'.zip',sha256=r['archive']) for r in complete]
    save(root/'summary.json',s)
    save(root/'scores.json',dict(panels=index))
    save(root/'ranked.json',leads)
    lines=['# SIFT survey','',reason,'',
        f"{s['completed']} complete panels, {s['sources']} series, {s['pairs']} paired forecasts. "
        f"{s['rejected']} rejected entries and {s['failed']} failed panels. Partial panel {partial or 'none'}.",'',
        f"SIFT equations won {s['off']} times without literature hints and {s['on']} with hints. "
        f"{s['ties']} ties and {s['hints']} nonempty hints. {s['screened']} passed the exploratory screen.",
        f"{s['review_errors']} of {s['review_queries']} panel literature lookups were incomplete.",'',
        'Within-panel multiple testing adjustments do not control errors across panels. '
        'Series may be related. Only a fresh, independent replication can confirm a lead. '
        'Panel ZIP files hold fit traces, paired scores, three-way comparisons and evidence. '
        'The combined packet contains summaries and hashes.','',
        '## Completed panels','',
        '| Panel | Series | Pairs | Blind wins | Hinted wins | Ties |','|---|---:|---:|---:|---:|---:|']
    for r in complete:
        lines.append(f"| {r['panel']} | {len(r['sources'])} | {r['pairs']} | {r['off']} | {r['on']} | {r['ties']} |")
    lines+=['','## Follow-up checks','']
    for x in leads[:12]:
        loc=x['local']
        lines.append(f"* {loc['id']} at horizon {loc['h']} with EKI {loc['arm']}. "
            f"RMSE gain {x['gain_pct']}%, net {x['net_bits']} bits, "
            f"{'passed panel screen' if x['passed'] else 'diagnostic only'}. Literature {x['status']}.")
    if (root/'instruments/result.json').exists():
        from instruments import report_lines
        lines+=report_lines(root)
    body=('\n'.join(lines)+'\n').encode()
    buf=io.BytesIO()
    with ZipFile(buf,'w',ZIP_DEFLATED) as z:
        z.writestr('REPORT.md',body)
        for name in ('summary.json','ranked.json','scores.json','queue.csv','station_status.json'):
            z.write(root/name,name)
        for f in sorted((root/'instruments').glob('*.json')):
            z.write(f,'instruments/'+f.name)
        for f in sorted((root/'panels').glob('*.json')):
            z.write(f,'panels/'+f.name)
    save(root/'review.zip',buf.getvalue())
    save(root/'REPORT.md',body)
    return s,leads


def scout(remaining):
    chosen=[]
    domains=collections.Counter()
    for d in remaining:
        if domains[d['domain']]>=3:
            continue
        domains[d['domain']]+=1
        chosen.append(dict(dataset=d['id'],domain=d['domain'],title=d['topic']))
        if len(chosen)==48:
            break
    return chosen


def interval(rows,space,used,remaining,count):
    """Distribute source processing over the available window and measured free quota."""
    if not rows or remaining<=0 or not count:
        return 0.
    n=len(rows)
    avg=max(1,sum(r.get('stored_bytes',0) for r in rows)/n)
    slots=min(math.ceil(count/WIDTH),max(1,(MAX_COMBINED-36*M-space)/(1.2*avg)))
    for arm in used:
        cost=max(1,used[arm]/n)
        slots=min(slots,max(1,(MAX_ARM-14*M-used[arm])/(1.2*cost)))
    return min(180.,remaining/(slots+1))


def run(root,cfg,key):
    cache=Path(cfg['cache'])
    if not cache.is_dir() or cache.is_symlink() or cache.stat().st_uid!=os.getuid():
        raise ValueError('unsafe or absent scratch directory')
    deadline=cfg['deadline']
    closing=deadline-(85 if key else 10)
    until=closing-(min(46,max(0,closing-time.time())*.15) if cfg.get('instruments') else 0)
    stop=root/'STOP'
    pool=Pool(cache,cfg['offline'],stop,until)
    panels=root/'panels'
    panels.mkdir(exist_ok=True)
    rows=[load(p) for p in sorted(panels.glob('*.json'))]
    seen={d['fingerprint'] for r in rows for d in r['sources'].values()}
    cursor=rows[-1]['cursor'] if rows else 0
    def progress(state,**info):
        save(root/'status.json',dict(state=state,time=time.time(),cursor=cursor,panels=len(rows),**info))
    streams=None
    if cfg.get('instruments'):
        from instruments import measure
        progress('instrument scan')
        streams=measure(root,pool)['stream_hashes']
    progress('catalogue')
    queue=schedule(root,pool,streams)
    print('Queue',len(queue),'entries',flush=True)
    reason='inventory exhausted'
    partial=None
    used={a:sum(r['arm_bytes'][a] for r in rows) for a in ('off','on')}
    while cursor<len(queue) and (not cfg['panels'] or len(rows)<cfg['panels']):
        if stop.exists():
            reason='stopped'
            break
        if time.time()>=until:
            reason='time limit'
            break
        info,health_state=health(root,cache)
        if (health_state=='quota' or size(root)+size(cache)>MAX_COMBINED-36*M
                or max(used.values())>MAX_ARM-14*M):
            reason='storage quota'
            break
        if health_state=='pressure':
            progress('waiting for resources',resources=info)
            time.sleep(min(5,max(0,until-time.time())))
            continue
        started=time.time()
        num=f'{len(rows)+1:05}'
        work=root/'inflight'/num
        tmp=cache/num
        work.mkdir(parents=True,exist_ok=True)
        tmp.mkdir(exist_ok=True)
        progress('collecting',panel=num,resources=info)
        if (work/'evidence.json').exists():
            ev=load(work/'evidence.json')
            if ev['start']!=cursor:
                raise ValueError('survey cursor mismatch')
            seen.update(d['fingerprint'] for d in ev['sources'].values())
        else:
            ev=stage(pool,queue,cursor,seen,tmp,work)
        if not ev['sources']:
            if time.time()>=until or stop.exists():
                reason='stopped' if stop.exists() else 'time limit'
                partial=num
                break
            state='empty'
        else:
            sub=dict(cfg,cache=str(tmp),deadline=until)
            save(work/'config.json',sub)
            progress('running',panel=num,resources=info)
            rc=0 if (work/'REPORT.md').exists() else supervise(work,sub)
            if rc in (2,130):
                reason=load(work/'status.json')['state']
                partial=num
                break
            state='complete' if rc==0 else 'failed'
        row=summary(work,tmp,ev,num,state)
        row['arm_bytes']={a:size(tmp/a)+size(work/a) for a in ('off','on')}
        row['stored_bytes']=size(tmp)+size(work)
        if state=='complete':
            # Charge the compressed archive members retained for each lane.
            with ZipFile(work/'review.zip') as z:
                row['arm_bytes']={a:size(tmp/a)+sum(f.compress_size for f in z.infolist()
                                  if f.filename.startswith(a+'/')) for a in ('off','on')}
            row['stored_bytes']=size(tmp)+(work/'review.zip').stat().st_size
            # Persist all models, seeds and costs in the verified archive before
            # removing these run-owned duplicate working copies.
            save(panels/(num+'.zip'),(work/'review.zip').read_bytes())
            if sha((panels/(num+'.zip')).read_bytes())!=row['archive']:
                raise ValueError('archive copy mismatch')
        save(panels/(num+'.json'),row)
        if state=='complete':
            shutil.rmtree(work)
        rows.append(row)
        for a in used:
            used[a]+=row['arm_bytes'][a]
        cursor=ev['cursor']
        print('Panel',num,state,'cursor',cursor,'of',len(queue),flush=True)
        save(root/'progress.json',totals(rows))
        if len(rows)>=2 and all(r['status']=='failed' for r in rows[-2:]):
            reason='repeated panel failures'
            break
        if not cfg['panels'] and not cfg['offline'] and state=='complete':
            # The first pass measures throughput. Slow machines keep working immediately.
            span=interval(rows,size(root)+size(cache),used,until-started,len(queue)-cursor)
            wake=min(started+span,until-1)
            if wake>time.time():
                progress('pacing for storage and remaining sources',next_panel_at=wake)
                while not stop.exists() and time.time()<wake:
                    time.sleep(min(1,max(0,wake-time.time())))
    if cfg['panels'] and len(rows)>=cfg['panels']:
        reason='panel limit'
    if cfg.get('instruments'):
        from instruments import external_m4
        progress('external benchmarks')
        pool.deadline=closing
        external_m4(root,pool,rows)
    s,leads=finish(root,rows,queue,reason,partial)
    progress('sealed',summary=s)
    print('Survey',reason,s,flush=True)
    if key and s['completed'] and not stop.exists() and time.time()+65<deadline and health(root,cache)[1]=='ok':
        # Model sees summaries only after every paired fit has stopped.
        left=cursor
        if partial:
            left=load(root/'inflight'/partial/'evidence.json')['cursor']
        save(root/'advice-status.json',dict(state='reviewing'))
        advise(root,cache,key,survey_rows={'scout':scout(queue[left:]),'review':leads[:14]})
        outcomes={stage:load(root/'advice'/(stage+'.json'))['status'] for stage in ('scout','review')}
        save(root/'advice-status.json',dict(state='finished',stages=outcomes))
        print('Advisory statuses',outcomes,flush=True)
    elif key:
        save(root/'advice-status.json',dict(state='skipped',reason=reason))
    progress('finished',summary=s)
    return 0 if s['completed'] and reason!='repeated panel failures' else 2
