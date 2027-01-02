"""SIFT overnight replication. Run from the repository root on the same Linux host."""
import csv, hashlib, json, os, subprocess, sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SEED = 20270102
BASE = Path.home()/'sift-runs'
PILOT = BASE/'20270101T193805Z'
NIGHT = BASE/'replication-20270102'
HERE = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_bytes())


def design(old):
    # Keep all attempted sources (including partially fitted series) out of replication.
    cursor = max(read(p)['cursor'] for p in (old/'panels').glob('*.json'))
    for p in (old/'inflight').glob('*/evidence.json'):
        cursor = max(cursor, read(p)['cursor'])
    queue = read(old/'queue.json')
    seen = {d['id'] for d in queue[:cursor]}
    groups = {name:[] for name in ('other','station','H','W','D')}
    for d in queue[cursor:]:
        if d['kind']=='native':
            continue
        name = d['series'][0] if d['kind']=='m4' else 'station' if d['kind']=='station' else 'other'
        groups[name].append(d)
    for group in groups.values():
        group.sort(key=lambda d:hashlib.sha256(f"{SEED}/{d['id']}".encode()).digest())
    # Four station slots and four other slots per eight candidates. After
    # exhaustion substitute remaining H/W/D, then other available groups.
    order=[]
    slots=('other','station','H','station','W','station','D','station')
    while any(groups.values()):
        for name in slots:
            if groups[name]:
                order.append(groups[name].pop())
    ids={d['id'] for d in order}
    if not ids or ids & seen or len(ids)!=len(order):
        raise ValueError('invalid replication cohort')
    return cursor,order


def prepare(old,root):
    cursor,order=design(old)
    root.mkdir(mode=0o700)
    (root/'queue.json').write_text(json.dumps(order,sort_keys=True))
    with (root/'queue.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['order','id','domain','source','column_or_series','topic'])
        for n,d in enumerate(order,1):
            w.writerow([n,d['id'],d['domain'],d['url'],d.get('series',d['column']),d['topic']])
    station=read(old/'station_status.json')
    station.update(previous_cursor=cursor,order_seed=SEED,inventory_from=old.name)
    (root/'station_status.json').write_text(json.dumps(station))
    print('Excluded first',cursor,'candidates. New queue',len(order),flush=True)


def pack(old,root):
    out=root/'comparison.zip'
    with ZipFile(out.with_suffix('.part'),'w',ZIP_DEFLATED) as z:
        for label,folder in [('pilot',old),('replication',root)]:
            z.write(folder/'review.zip',label+'/review.zip')
            for p in sorted((folder/'panels').glob('*.json')):
                meta=read(p)
                if meta['status']!='complete':
                    continue
                archive=p.with_suffix('.zip')
                if hashlib.sha256(archive.read_bytes()).hexdigest()!=meta['archive']:
                    raise ValueError('changed panel '+str(p))
                with ZipFile(archive) as panel:
                    rows=json.loads(panel.read('scores.json'))['rows']
                    compact=[{k:r[k] for k in ('id','arm','h','seed','reference','rmse','field','encoded_bits')} for r in rows]
                    z.writestr(label+'/'+p.name,json.dumps(compact,sort_keys=True))
    out.with_suffix('.part').replace(out)
    print(out)


if __name__=='__main__':
    os.umask(0o077)
    os.environ.pop('OPENAI_API_KEY',None)
    if sys.argv[1:]==['pack']:
        if read(NIGHT/'status.json')['state']!='finished':
            raise SystemExit('Survey still open. Check status.json and log.')
        pack(PILOT,NIGHT)
    elif len(sys.argv)==1:
        if NIGHT.exists():
            raise SystemExit('Replication directory already exists. Check its log before starting again.')
        prepare(PILOT,NIGHT)
        os.environ['SIFT_RUN']=str(NIGHT)
        subprocess.run(['bash',str(HERE/'start.sh'),'--instruments','--gpu','--hours','8','--per-arm','6'],check=True)
    else:
        raise SystemExit('Use overnight.py [pack]')
