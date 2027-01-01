"""Non-generative metadata search. Never evaluate text from a paper."""
import re
import time
import urllib.parse
from inputs import dump, get, load, save, sha
import json

MOTIFS={
    'periodic':r'season|periodic|cycle|annual|oscillat|cyclic',
    'short memory':r'autoregress|arima|arma|short.term|lagged|persistence',
    'long memory':r'long.memory|long.range|multi.scale|multiscale|long.term',
    'interaction':r'nonlinear|non.linear|interaction|multiplicative|bilinear|quadratic',
}
def motifs(title):
    return [k for k,p in MOTIFS.items() if re.search(p,title.lower())]


_cache=None
_failures=0


def shared_cache(directory):
    global _cache,_failures
    _cache=directory
    _failures=0


def query(path,topic,offline,prior=False):
    global _failures
    if path.exists():
        old=load(path)
        if old['query']!=topic:
            raise ValueError('metadata cache key changed')
        return old
    result=dict(query=topic,items=[],source='Crossref',stage='prior' if prior else 'review')
    cached=_cache/(sha(dump([topic,prior]))+'.json') if _cache else None
    if cached and cached.is_file():
        result=load(cached)
        if result['query']!=topic:
            raise ValueError('literature cache mismatch')
    elif offline:
        result['error']='No offline snapshot'
    elif _failures>=2:
        result['error']='Crossref paused after failures in this panel'
    else:
        params={'query.bibliographic':topic,'rows':15,'select':'DOI,title,published'}
        if prior:
            params['filter']='until-pub-date:2018-12-31'
        url='https://api.crossref.org/works?'+urllib.parse.urlencode(params)
        try:
            time.sleep(1.2)
            for row in json.loads(get(url))['message']['items']:
                title=' '.join(row.get('title',[])).strip()
                if title and row.get('DOI'):
                    result['items'].append(dict(title=title[:300],
                        url='https://doi.org/'+row['DOI'],date=row.get('published',{}).get('date-parts')))
            _failures=0
            if cached:
                save(cached,result)
        except (OSError,ValueError,TypeError,KeyError,AttributeError) as e:
            _failures+=2 if 'HTTP 429' in str(e) else 1
            result['items']=[]
            result['error']=repr(e)
    save(path,result)
    return result


def features(papers,annual,h):
    # Published titles only allocate scarce search slots. No numbers extracted from papers.
    tags=set(x for p in papers['items'] for x in motifs(p['title']))
    cols=[]
    if 'periodic' in tags and annual>1:
        cols.extend([annual-h,annual])
    if 'short memory' in tags:
        cols.extend([1,2,h])
    if 'long memory' in tags:
        cols.extend([4*h,8*h,16*h])
    if 'interaction' in tags:
        cols.extend([2*h,3*h])
    return list(dict.fromkeys(j for j in cols if j>0))[:3]


def family(m,h,annual):
    if m['pairs']:
        return 'interaction'
    if annual>1 and any(abs(l+h-annual)<=1 or l==annual for l in m['lags']):
        return 'periodic'
    if any(l>max(12,4*h) for l in m['lags']):
        return 'long memory'
    return 'short memory'


def tokens(s):
    return set(re.findall(r'[a-z0-9]{3,}',s.lower()))-set('data time series the and for prediction forecasting model analysis using monthly daily numbers'.split())


def screen(root, k,meta,method,offline):
    topic=meta['topic']
    suffix={'periodic':'seasonal cycle forecasting','interaction':'nonlinear lag interaction prediction',
        'long memory':'long memory lag forecasting','short memory':'autoregressive forecasting'}[method]
    hits=query(root/'review'/(k+'-'+method.replace(' ','_')+'.json'),topic+' '+suffix,offline)
    pre=load(root/'prior'/(k+'.json'))
    pre_ids={i['url'].lower() for i in pre['items']}
    ranked=[]
    for p in hits['items']:
        same=tokens(p['title']) & tokens(topic)
        linked=method in motifs(p['title'])
        if same:
            ranked.append(dict(p,overlap=sorted(same),method=linked,
                               used_by_eki=p['url'].lower() in pre_ids))
    ranked.sort(key=lambda x:(-int(x['method']),-len(x['overlap']),x['url']))
    label='possible precedent' if any(r['method'] for r in ranked) else (
        'manual review' if len(ranked)>=2 else 'unresolved')
    return dict(query=hits['query'],status=label,retrieved=len(hits['items']),
        relevant=len(ranked),matches=ranked[:4],error=hits.get('error'),
        prior_overlap=sum(int(x['used_by_eki']) for x in ranked))
