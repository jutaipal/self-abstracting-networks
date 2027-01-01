"""Isolated measurement screens and benchmark checks for the optional instrument survey."""
import csv
import io
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import instrument_scan as scan
from inputs import HERE,M,load,save,sha,dump
from survey_data import Pool,spec

MANIFEST=load(HERE/'instruments.json')
SEED=17491
STREAMS={'kepler_flux':('kepler.fits','astronomy','Kepler aperture brightness'),
         'kepler_sky':('kepler.fits','astronomy','Kepler sky background'),
         'fid_one':('nmr1.fid','NMR','proton NMR time domain signal'),
         'fid_two':('nmr2.fid','NMR','proton NMR time domain signal')}


def bundle(queue,streams):
    primary=[spec(k,STREAMS[k][1],STREAMS[k][2],MANIFEST[STREAMS[k][0]]['url'],
                 kind='native',source_file=STREAMS[k][0],blob=MANIFEST[STREAMS[k][0]]['blob'],derived=h) for k,h in streams.items()]
    # Include explicit forecast benchmarks at the outset and maintain the mixed queue.
    priority=['m4_H1','m4_W1','forecast_taylor','nab_nyc_taxi']
    by_id={q['id']:q for q in queue}
    return primary+[by_id[k] for k in priority]+[d for d in queue if d['id'] not in priority]


def benchmark(results):
    # This function is called only after the complete blind result file is frozen.
    checks={}
    if 'z.csv' in results:
        mode=results['z.csv']['mode_gev']
        checks['Z mass']=dict(target=91.1876,tolerance=2.,unit='GeV',observed=mode,
                              passed=all(abs(x-91.1876)<=2 for x in mode))
    if 'kepler.fits' in results:
        rec=results['kepler.fits']
        p=rec['period_days']
        checks['HAT-P-7 b']=dict(target=2.2047354,relative_tolerance=.02,unit='days',observed=p,
            held_drop=rec.get('held_drop'),passed=p is not None and abs(p/2.2047354-1)<=.02 and
            (rec.get('held_drop') or 0)>0)
    return checks


def controls():
    rng=np.random.default_rng(SEED)
    n=4096
    t=np.arange(2*n+128)
    x=np.exp(2j*np.pi*137*t/n)+.035*np.exp(2j*np.pi*517*t/n)
    noise=.02*(rng.normal(size=len(t))+1j*rng.normal(size=len(t)))
    target=n//2+517
    signal=scan.nmr(x+noise,SEED)
    null=scan.nmr(noise,SEED)
    return dict(seed=SEED,weak_amplitude=.035,weak_bin=target,
                recovered=target in signal['matched'],null_at_target=target in null['matched'],
                all_null_matches=len(null['matched']))


def read(pool,name):
    entry=MANIFEST[name]
    if not entry.get('url'):
        raise ValueError('missing source URL')
    return pool.acquire(entry['url'],pool.cache/name,20*M if name=='muons.csv' else 3*M,
                        24 if name=='muons.csv' else 12,entry['blob'])


def measure(root,pool):
    dest=root/'instruments'
    if (dest/'result.json').exists():
        return load(dest/'result.json')
    results,issues,streams,hashes,events,frags={},{},{},{},{},{}
    def stream(k,seq):
        row=dict(values=[int(v) if np.isfinite(v) else None for v in seq])
        missing=[i for i,v in enumerate(row['values']) if v is None]
        if 0 in missing or len(missing)>.04*len(seq):
            issues[k]='too many missing or missing first reading'
            return
        for i in missing:
            row['values'][i]=row['values'][i-1]
        row.update(scale=1,missing=missing)
        save(pool.cache/(k+'.native'),row)
        streams[k]=sha(dump(row))
    for name in MANIFEST:
        if name.startswith('M4-'):
            continue
        if pool.stop.exists() or time.time()>=pool.deadline:
            issues[name]='no collection time remaining'
            continue
        try:
            raw=read(pool,name)
            hashes[name]=sha(raw)
            if name.startswith('nmr'):
                first=name=='nmr1.fid'
                v=np.frombuffer(raw,dtype='<i4' if first else '>i4',count=28734 if first else 131072)
                x=v[::2]+1j*v[1::2]
                results[name]=scan.nmr(x,SEED)
                stream('fid_one' if first else 'fid_two',x.real[128:8320])
            elif name=='tof.fid':
                y=np.frombuffer(raw,dtype='<i4',count=22431).astype(float)
                results[name]=scan.profile(y,SEED)
            elif name.endswith('.txt'):
                frags[name]=scan.read_fragments(raw)
            elif name.endswith('.csv'):
                runs,mass,ids=scan.events(raw)
                events[name]=ids
                results[name]=scan.collision_scan(runs,mass,.5 if name=='z.csv' else .02)
            elif name=='kepler.fits':
                tab=scan.kepler(raw)
                good=(tab['flag']==0)&np.isfinite(tab['flux'])&np.isfinite(tab['sky'])
                results[name]=scan.transit(tab['time'],tab['flux'],tab['sky'],good)
                for col,k in [('flux','kepler_flux'),('sky','kepler_sky')]:
                    values=np.where(good,tab[col].astype(float),np.nan).reshape(-1,2)
                    stream(k,np.rint(values.mean(axis=1)))
            print('Instrument read',name,len(raw),flush=True)
        except (OSError,ValueError,KeyError,ArithmeticError,IndexError,csv.Error) as e:
            issues[name]=repr(e)[:180]
            print('Instrument skipped',name,issues[name],flush=True)
    if len(events)==2:
        results['overlapping_event_ids']=len(np.intersect1d(*events.values()))
    left=[v for k,v in frags.items() if k.startswith('KW')]
    right=[v for k,v in frags.items() if k.startswith('U')]
    if len(left)==2 and len(right)>=2:
        results['caffeine']=scan.fragments(left,right)
    else:
        issues['caffeine']='insufficient lab coverage'
    save(dest/'frozen.json',results)
    digest=sha((dest/'frozen.json').read_bytes())
    review=dict(sha256=digest,checks=benchmark(load(dest/'frozen.json')),controls=controls(),
                stream_hashes=streams,issues=issues,input_sha256=hashes)
    save(dest/'result.json',review)
    return review


def external_m4(root,pool,panels):
    """Use the existing frozen predictors at the external forecast boundary."""
    from learn import series,predict
    dest=root/'instruments'
    path=dest/'m4.json'
    # STOP can seal a partial report. Rebuild from the current frozen panels
    # at each close, reusing only the verified source tables in Pool.
    records=[]
    missing={}
    tables={}
    for panel in panels:
        name=panel['panel']
        keys=[k for k in panel['sources'] if k.startswith('m4_')]
        if not keys or panel['status']!='complete':
            continue
        if pool.stop.exists() or time.time()>=pool.deadline:
            missing['cutoff']='benchmark time exhausted'
            break
        zfile=root/'panels'/(name+'.zip')
        if sha(zfile.read_bytes())!=panel['archive']:
            raise ValueError('panel changed')
        with ZipFile(zfile) as z:
            import json
            rows=json.loads(z.read('scores.json'))['rows']
        for k in keys:
            sid=k[3:]
            c=sid[0]
            if c not in tables:
                frequency={'H':'Hourly','W':'Weekly','D':'Daily'}[c]
                try:
                    body=read(pool,'M4-'+frequency+'-test.csv')
                    table=csv.reader(io.StringIO(body.decode()))
                    next(table,None)
                    tables[c]={r[0]:[float(x) for x in r[1:] if x] for r in table if r}
                except (OSError,KeyError,ValueError,csv.Error) as exc:
                    missing[c]=repr(exc)[:180]
                    tables[c]={}
            if sid not in tables[c]:
                continue
            truth=tables[c][sid]
            full=load(pool.cache/name/(k+'.full'))
            if sha(dump(full))!=panel['sources'][k]['series_sha256']:
                raise ValueError('different M4 history')
            x,_=series(full)
            scale=full['scale']
            for r in rows:
                h=r['h']
                if r['id']!=k or h>len(truth):
                    continue
                y=truth[h-1]
                yhat=float(predict(r['model'],x,np.array([len(x)-1+h]),h)[0])/scale
                baseline=float(x[-1])/scale
                season=float(x[-24+(h-1)%24])/scale if c=='H' else baseline
                def loss(v):
                    return 200*abs(y-v)/max(1e-12,abs(y)+abs(v))
                records.append(dict(series=sid,h=h,arm=r['arm'],truth=y,pred=yhat,
                    smape=loss(yhat),last=loss(baseline),seasonal=loss(season)))
    # Equal weight to each series even when the official horizons differ.
    ids=sorted({r['series'] for r in records})
    means={}
    for a in ('off','on'):
        grouped={k:[] for k in ids}
        for r in records:
            if r['arm']==a:
                grouped[r['series']].append(r)
        means[a]={v:float(np.mean([np.mean([r[v] for r in items]) for items in grouped.values()]))
                  for v in ('smape','last','seasonal')} if ids else {}
    reading=dict(series=len(ids),forecasts=len(records),mean_by_series=means,errors=missing)
    save(path,dict(summary=reading,records=records))
    return load(path)


def report_lines(root):
    dest=root/'instruments'
    review=load(dest/'result.json')
    if sha((dest/'frozen.json').read_bytes())!=review['sha256']:
        raise ValueError('instrument diagnostics drift')
    lines=['','## Physical signals and benchmarks','',
           f"Read {len(review['input_sha256'])} source files. See instruments/result.json for skipped inputs.",
           'Native measurement checks use no publication hints. Replicate views of the same scan are correlated.']
    for name,r in review['checks'].items():
        lines.append(f"* {name} observed {r['observed']} {r['unit']}, target {r['target']}. "
                     f"Reference check {'passed' if r['passed'] else 'failed'}.")
    native=load(dest/'frozen.json')
    for k in ('nmr1.fid','nmr2.fid','tof.fid'):
        if k in native:
            q=native[k]
            lines.append(f"* {k} repeated {len(q['matched'])} of {len(q['weak'])} weak peaks. "
                         f"Circular shift tail fraction {q['shift_tail']:.3g}.")
    if 'caffeine' in native:
        q=native['caffeine']
        lines.append(f"* Caffeine had {len(q['matched'])} matching weak fragments across the two laboratories.")
    m=load(dest/'m4.json')['summary']
    lines+=['',f"M4 external holdout subset, {m['series']} series. Average sMAPE percentages per series."]
    for a,r in m['mean_by_series'].items():
        if r:
            lines.append(f"* EKI {a} {r['smape']:.2f}, persistence {r['last']:.2f}, seasonal {r['seasonal']:.2f}.")
    return lines
