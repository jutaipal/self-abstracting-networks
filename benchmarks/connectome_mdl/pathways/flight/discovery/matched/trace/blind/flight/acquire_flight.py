"""Download only NWB arrays. No raw video, no third-party code."""
from pathlib import Path
import sys,json,requests,hashlib,concurrent.futures as cf,threading
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
API='https://api.dandiarchive.org/api/dandisets/001851/versions/0.260521.0237/assets/'
LOCAL=threading.local()
def get(url):
    if not hasattr(LOCAL,'r'):
        LOCAL.r=requests.Session()
        LOCAL.r.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.5,status_forcelist=[429,500,502,503,504])))
    r=LOCAL.r.get(url,timeout=45)
    r.raise_for_status()
    return r
def inventory():
    def page(k):return get(API+f'?page_size=100&page={k}').json()['results']
    with cf.ThreadPoolExecutor(4) as pool: rows=sum(pool.map(page,range(1,18)),[])
    assert len(rows)==len(set(v['path'] for v in rows))==1663
    return rows
def fetch(root):
    (root/'nwb').mkdir(exist_ok=True,parents=True)
    if not (root/'files.json').exists():(root/'files.json').write_text(json.dumps(inventory()))
    files=sorted([r for r in json.loads((root/'files.json').read_text()) if r['path'].endswith('.nwb')],key=lambda x:x['path'])
    assert len(files)==866 and sum(x['size'] for x in files)==268161831
    def one(v):
        k=v['blob'];p=root/'nwb'/(v['asset_id']+'.nwb')
        if not p.exists():
            url='https://dandiarchive.s3.amazonaws.com/blobs/'+k[:3]+'/'+k[3:6]+'/'+k
            content=get(url).content
            assert len(content)==v['size'] and content.startswith(b'\x89HDF'),p
            p.write_bytes(content)
        assert p.stat().st_size==v['size']
        return dict(path=v['path'],id=v['asset_id'],blob=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    with cf.ThreadPoolExecutor(10) as pool:
        records=[]
        for i,r in enumerate(pool.map(one,files)):
            records.append(r)
            if i%100==0:print(i,flush=True)
    (root/'manifest.json').write_text(json.dumps(records,sort_keys=True))
if __name__=='__main__':fetch(Path(sys.argv[1]))
