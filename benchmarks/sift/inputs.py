"""Only bounded numeric CSV ingestion and publication metadata. No remote code."""
import csv
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.request
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAT = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/"
PINS = json.loads((HERE / 'sources.json').read_text())
M = 1024**2


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(o):
    return json.dumps(o, sort_keys=True, allow_nan=False, separators=(',',':')).encode()


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.part')
    with tmp.open('wb') as f:
        f.write(value if isinstance(value,bytes) else dump(value))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)


def load(p):
    return json.loads(Path(p).read_bytes())


def get(url, limit=2*M):
    if not url.startswith(('https://raw.githubusercontent.com/', 'https://api.crossref.org/works?')):
        raise ValueError('unapproved endpoint')
    req = urllib.request.Request(url, headers={'User-Agent':'SIFT-Research/0.1 (https://github.com/jutaipal/self-abstracting-networks)'})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req,timeout=12) as f:
                b = f.read(limit+1)
            if len(b)>limit:
                raise ValueError('response too large')
            return b
        except OSError as exc:
            if attempt or getattr(exc,'code',None) in (400,401,403,404,429):
                raise
            print('Transient request failure. Retrying once.',repr(exc),flush=True)
            time.sleep(3)


def cached(p,url,offline):
    if not p.exists():
        if offline:
            raise FileNotFoundError(p.name)
        save(p,get(url))
    if p.stat().st_size>2*M:
        raise ValueError('oversize file')
    return p.read_bytes()


def data(raw,column):
    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    rows=list(reader)
    if column=='months':
        months='JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split()
        if any(int(y['YEAR']) != int(rows[0]['YEAR'])+j for j,y in enumerate(rows)):
            raise ValueError('year gap')
        source=[y[m] for y in rows for m in months]
    else:
        source=[r[column] for r in rows]
    if not 580<=len(source)<=12000:
        raise ValueError('length')
    numbers=[Decimal(s) if s not in ('','NA') else None for s in source]
    missing=[i for i,x in enumerate(numbers) if x is None]
    if 0 in missing or len(missing)>.04*len(numbers):
        raise ValueError('missing data')
    keep=[d for d in numbers if d is not None]
    if any(not d.is_finite() or abs(d)>10**10 for d in keep):
        raise ValueError('invalid number')
    decimals=max(0,max(-d.as_tuple().exponent for d in keep))
    if decimals>8 or len(set(keep[:len(keep)//2]))<12:
        raise ValueError('precision or training variation')
    scale=10**decimals
    y=[]
    for x in numbers:
        y.append(y[-1] if x is None else int(x*scale))
    return dict(values=y,scale=scale,missing=missing)


def discover(cache,offline,audit):
    cat=cached(cache/'datasets.csv',CAT+'datasets.csv',offline)
    rows=list(csv.DictReader(io.StringIO(cat.decode('utf-8-sig'))))
    audit.append(dict(catalogue=CAT+'datasets.csv',sha256=sha(cat),scanned=len(rows)))
    # Restrict automatic inclusion to aggregate, nonpersonal physical/economic topics.
    for r in rows:
        if not (600<=int(r['Rows'])<=10000 and r['Cols']==r['n_numeric']=='2'):
            continue
        if not re.search(r'\b(river|temperature[s]?|gasoline|electricity|gold prices|rainfall|ocean|precipitation)\b',r['Title'],re.I):
            continue
        pkg,item=r['Package'],r['Item']
        if not all(re.fullmatch('[A-Za-z0-9_.-]+',x) and '..' not in x for x in (pkg,item)):
            continue
        yield pkg+'_'+item,dict(url=CAT+f'csv/{pkg}/{item}.csv',column='value',topic=r['Title'][:110],doc=r['Doc'])


def prepare(cache,root,offline,extra):
    audit=[]
    found={}
    seen=set()
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    def add(k,d):
        raw=cached(cache/(k+'.csv'),d['url'],offline)
        if 'blob' in d:
            actual=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()
            if actual!=d['blob']:
                raise ValueError('input pin mismatch')
        else:
            times=[float(r['time']) for r in csv.DictReader(io.StringIO(raw.decode()))]
            step=(times[-1]-times[0])/(len(times)-1)
            if not step>0 or any(not math.isclose(b-a,step,rel_tol=0.0001)
                                 for a,b in zip(times,times[1:])):
                raise ValueError('irregular clock')
            d['annual']=max(1,round(1/step))
        values=data(raw,d['column'])
        key=sha(dump(values))
        if key in seen:
            raise ValueError('duplicate numeric record')
        seen.add(key)
        found[k]=dict(d,raw_sha256=sha(raw),series_sha256=key,n=len(values['values']),
                      missing=len(values['missing']))
        cut=int(.8*len(values['values']))
        train=dict(values,values=values['values'][:cut],missing=[i for i in values['missing'] if i<cut])
        save(cache/(k+'.train'),train)
        save(cache/(k+'.full'),values)
    for k,d in PINS.items():
        add(k,d.copy())
    if extra:
        try:
            for i,(k,d) in enumerate(discover(cache,offline,audit)):
                if i>=12 or len(found)>=len(PINS)+extra:
                    break
                try:
                    add(k,d)
                except (ValueError,KeyError,OSError,ArithmeticError,csv.Error) as e:
                    audit.append(dict(rejected=k,reason=repr(e)))
        except (OSError,ValueError,KeyError,csv.Error) as e:
            audit.append(dict(catalogue_error=repr(e)))
    result=dict(sources=found,audit=audit)
    if (root/'evidence.json').exists() and load(root/'evidence.json')!=result:
        raise RuntimeError('input drift on restart, use a new directory')
    save(root/'evidence.json',result)
    return found
