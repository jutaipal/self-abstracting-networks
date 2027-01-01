"""Finite public series inventory. No model calls, search terms learned from results, or code imports from data."""
import calendar
import collections
import csv
import datetime as dt
import io
import hashlib
import re
import time
from decimal import Decimal
from pathlib import Path
from inputs import CAT,HERE,M,PINS,data,dump,load,save,sha
from transport import NOAA,fetch

RAW='https://raw.githubusercontent.com/'
M4=RAW+'Mcompetitions/M4-methods/6c1067e5a57161249b17289a565178dc7a3fb3ca/Dataset/Train/'
PANELS={
    'H':('Hourly',24,'8c30294d79ac2b2f4c71b2769b74057d86143fbf',4),
    'W':('Weekly',1,'8760c8b31bba7da2d2e495ccb06909267a4b900a',6),
    'D':('Daily',1,'2393f4c26e7e002b3df8d173d83902ab26596928',105),
}
NAB=RAW+'numenta/NAB/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/'
SINGLE=[
    ('forecast/taylor','power','half-hourly electricity demand','x',48),
    ('fpp3/melb_walkers','transport','Melbourne pedestrian counts','Count',7),
    ('quantreg/MelTemp','climate','Melbourne maximum temperature','value',365),
    ('fpp3/otexts_views','internet','educational page views','Pageviews',7),
    ('AER/USMacroSWM','industry','US monthly industrial production','production',12),
    ('AER/FrozenJuice','agriculture','frozen orange juice price','price',12),
    ('DAAG/SP500close','markets','S and P 500 closing level','dat',1),
    ('fpp2/goog','markets','daily stock closing prices','value',1),
]
OTHER=[
    ('global_temp','climate','GISTEMP global temperature anomaly','Mean',12,
     'global-temp/ab576c62b4a9d981cb310e5c8bf053a6eb17315b/data/monthly.csv'),
    ('gas','energy','natural gas daily trading prices','Price',1,
     'natural-gas/9926e4b373fccaecff9bafb4ab34fdea6498f414/data/daily.csv'),
    ('brent','energy','Brent weekly oil price','Price',52,
     'oil-prices/8587c3e38b668844be3d68ff507f573b7432a51b/data/brent-weekly.csv'),
]
NAB_DOMAINS={'realAWSCloudwatch':'computing','realTraffic':'transport','realAdExchange':'commerce',
             'realKnownCause':'sensors'}


def spec(k,domain,topic,url,column='value',annual=1,kind='csv',**extra):
    return dict(id=k,domain=domain,topic=topic,url=url,column=column,annual=annual,kind=kind,**extra)


def inventory(stations=()):
    for path,domain,topic,col,a in SINGLE:
        yield spec(path.replace('/','_'),domain,topic,CAT+'csv/'+path+'.csv',col,a)
    for k,domain,topic,col,a,path in OTHER:
        yield spec(k,domain,topic,RAW+'datasets/'+path,col,a)
    for k,meta in PINS.items():
        domain=dict(tree='ecology',solar='astronomy',ocean='oceanography',air='atmosphere',
                    weather='weather',market='markets')[k]
        yield dict(id=k,domain=domain,kind='pin',**meta)
    for path in (HERE/'NAB.txt').read_text().splitlines():
        group,name=path.split('/')
        domain=NAB_DOMAINS[group]
        if name=='nyc_taxi.csv':
            domain='transport'
        topic={'computing':'server load','transport':'transport demand and traffic',
               'commerce':'advertising price','sensors':'industrial sensors'}[domain]
        yield spec('nab_'+name[:-4],domain,topic,NAB+path,kind='timestamp')
    with (HERE/'M4.csv').open() as f:
        for row in csv.DictReader(f):
            sid=row['id']
            freq,period,blob,mb=PANELS[sid[0]]
            cat=row['category'].lower()
            domain='m4_'+cat
            topic=f'{freq} {cat} series M4 forecasting'
            yield spec('m4_'+sid,domain,topic,M4+freq+'-train.csv',annual=period,
                       kind='m4',series=sid,blob=blob)
    for site in stations:
        yield spec('ghcn_'+site,'weather','daily maximum air temperature',
                   NOAA+'all/'+site+'.dly','TMAX',365,'station',station=site)


def order(stations=()):
    groups=collections.defaultdict(collections.deque)
    # Spread the introductory series across domains. Mix the three M4 frequencies
    # explicitly so a large daily table cannot postpone all the weekly entries.
    for d in inventory(stations):
        label=d['domain'] if d['kind']!='m4' else d['series'][0]+d['domain']
        groups[label].append(d)
    queue=[]
    while groups:
        for name in list(groups):
            queue.append(groups[name].popleft())
            if not groups[name]:
                del groups[name]
    if len({q['id'] for q in queue})!=len(queue):
        raise ValueError('non-unique source identifier')
    return queue


def stations(raw):
    ids={row[:11] for row in raw.decode('ascii',errors='replace').splitlines()
         if row[72:75]=='GSN' and re.fullmatch('[A-Z0-9]{11}',row[:11])}
    return sorted(ids,key=lambda k:sha(k.encode()))[:1500]


def station_values(raw,site):
    # Fixed interval even if a provider later extends a series.
    start=dt.date(2010,1,1)
    seq=['NA']*((dt.date(2025,1,1)-start).days)
    seen=set()
    for line in raw.decode('ascii').splitlines():
        if line[:11]!=site or len(line)<269:
            raise ValueError('bad NOAA source')
        year,month=int(line[11:15]),int(line[15:17])
        if not 2010<=year<=2024 or line[17:21]!='TMAX':
            continue
        if (year,month) in seen:
            raise ValueError('duplicate month')
        seen.add((year,month))
        for j in range(calendar.monthrange(year,month)[1]):
            part=line[21+8*j:29+8*j]
            value=int(part[:5])
            if part[6]==' ' and value!=-9999:
                seq[(dt.date(year,month,j+1)-start).days]=str(value)
    return seq


def linear_csv(raw,d):
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    if d['id']=='global_temp':
        rows=[q for q in rows if q['Source']=='GISTEMP']
        months=[int(q['Year'][:4])*12+int(q['Year'][5:]) for q in rows]
        if not all(b==a+1 for a,b in zip(months,months[1:])):
            raise ValueError('month gap')
    if rows and 'Date' in rows[0]:
        dates=[dt.date.fromisoformat(q['Date']) for q in rows]
        steps=[(b-a).days for a,b in zip(dates,dates[1:])]
        if not steps or min(steps)<1 or d['id'].startswith('fpp3') and max(steps)>1:
            raise ValueError('date order or gap')
    if d['kind']=='timestamp':
        stamps=[dt.datetime.fromisoformat(q['timestamp']) for q in rows]
        gaps=[int((b-a).total_seconds()) for a,b in zip(stamps,stamps[1:])]
        if not gaps or min(gaps)<1 or len(set(gaps))!=1:
            raise ValueError('irregular sensor clock')
        d['interval_seconds']=gaps[0]
        d['annual']=86400//gaps[0] if 86400%gaps[0]==0 else 1
    if rows and 'time' in rows[0]:
        t=[float(r['time']) for r in rows]
        if len(t)<2 or t[1]<=t[0] or any(abs((b-a)-(t[1]-t[0]))>1e-6 for a,b in zip(t,t[1:])):
            raise ValueError('irregular sampling')
    if rows and 'rownames' in rows[0] and not all(int(q['rownames'])==i+1 for i,q in enumerate(rows)):
        raise ValueError('row order')
    return [q[d['column']] for q in rows]


def numeric(seq,d):
    if not 580<=len(seq)<=12000:
        raise ValueError('length')
    lines=[]
    for cell in seq:
        if cell in ('','NA'):
            lines.append('NA')
            continue
        if not re.fullmatch(r'-?[0-9]{1,12}(?:\.[0-9]{1,24})?(?:[Ee][+-]?[0-9]{1,2})?',cell):
            raise ValueError('invalid decimal')
        v=Decimal(cell)
        if not v.is_finite() or abs(v)>10**10:
            raise ValueError('extreme value')
        if v.as_tuple().exponent < -8:
            # Keep the source intact, label the finite-precision derivative explicitly.
            v=round(v,8)
            d['rounded_to_decimals']=8
        lines.append(format(v,'f'))
    return data(('value\n'+'\n'.join(lines)+'\n').encode(),'value')


def check_blob(raw,expected):
    actual=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()
    if expected!=actual:
        raise ValueError('Git blob mismatch')


class Pool:
    """Read at most one copy of each table. Never execute downloaded text."""
    def __init__(self,cache,offline,stop,deadline):
        self.cache=cache
        self.offline=offline
        self.stop=stop
        self.deadline=deadline
        self.index={}
        self.bad={}
        self.next_request={}
        self.failures=collections.Counter()
        self.hashes={}

    def acquire(self,url,path,limit=2*M,seconds=14,blob=None,retain=True):
        if self.stop.exists() or time.time()>=self.deadline:
            raise InterruptedError('survey stopped')
        if path.exists():
            if path.is_symlink() or path.stat().st_size>limit:
                raise ValueError('file type or size')
            raw=path.read_bytes()
        else:
            if self.offline:
                raise FileNotFoundError(path.name)
            host=url.split('/')[2]
            if self.failures[host]>=3:
                raise ConnectionError('source host suspended for this sweep')
            pause=self.next_request.get(host,0)-time.monotonic()
            if pause>0:
                time.sleep(pause)
            left=self.deadline-time.time()
            if left<=1 or self.stop.exists():
                raise InterruptedError('survey stopped')
            try:
                raw=fetch(url,limit,min(seconds,left))
            except OSError as exc:
                if str(exc)!='HTTP 404':
                    self.failures[host]+=1
                if str(exc)=='HTTP 429':
                    self.failures[host]=3
                raise
            else:
                self.failures[host]=0
            finally:
                self.next_request[host]=time.monotonic()+(2 if host=='www.ncei.noaa.gov' else .5)
        if blob:
            check_blob(raw,blob)
        if retain and not path.exists():
            save(path,raw)
        return raw

    def m4(self,d):
        part=d['series'][0]
        freq,_,blob,mb=PANELS[part]
        p=self.cache/('m4-'+freq+'.csv')
        if part in self.bad:
            raise ValueError(self.bad[part])
        if part not in self.index:
            try:
                raw=self.acquire(d['url'],p,mb*M,55 if part=='D' else 20,blob)
                self.hashes[part]=sha(raw)
                stream=io.BytesIO(raw)
                stream.readline()
                offsets={}
                while True:
                    at=stream.tell()
                    line=stream.readline()
                    if not line:
                        break
                    key=line.split(b',',1)[0].strip(b'"').decode('ascii')
                    if not re.fullmatch(part+'[0-9]+',key) or key in offsets:
                        raise ValueError('panel ID')
                    offsets[key]=at
                self.index[part]=offsets
            except (ValueError,OSError) as e:
                self.bad[part]=f'{freq} unavailable: {e}'
                raise
        with p.open('rb') as f:
            f.seek(self.index[part][d['series']])
            row=f.readline()
        cells=next(csv.reader([row.decode()]))
        if cells[0]!=d['series']:
            raise ValueError('row mismatch')
        while cells and cells[-1]=='':
            cells.pop()
        d['panel_sha256']=self.hashes[part]
        d['raw_sha256']=sha(row)
        return numeric(cells[1:],d)

    def read(self,spec):
        d=dict(spec)
        if d['kind']=='native':
            raw=(self.cache/(d['id']+'.native')).read_bytes()
            if sha(raw)!=d['derived']:
                raise ValueError('changed instrument channel')
            d['raw_sha256']=sha((self.cache/d['source_file']).read_bytes())
            values=load(self.cache/(d['id']+'.native'))
        elif d['kind']=='m4':
            values=self.m4(d)
        else:
            station=d['kind']=='station'
            path=self.cache/(d['id']+('.dly' if station else '.csv'))
            raw=self.acquire(d['url'],path,6*M if station else 2*M,blob=d.get('blob'),retain=not station)
            d['raw_sha256']=sha(raw)
            if d['kind']=='pin':
                values=data(raw,d['column'])
            else:
                seq=station_values(raw,d['station']) if station else linear_csv(raw,d)
                values=numeric(seq,d)
        d.update(series_sha256=sha(dump(values)),n=len(values['values']),missing=len(values['missing']))
        return d,values
