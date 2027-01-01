"""Trace adopted design references separately from source-file evidence."""
from pathlib import Path
import argparse,csv,json,hashlib
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import isclose
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):
    return json.loads((ROOT/p).read_bytes())
def table(p):
    return list(csv.DictReader((ROOT/p).read_text().splitlines(),delimiter='\t'))
def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()

NAMES={
    'lab':'Regulatory measurements and learned models',
    'cognition':'Human learning and dreaming',
    'autoseed':'Autoseed and string algorithms',
    'sequence':'Genint, motifscan and motifteach',
    'helper':'Reasoning helper',
    'mdl':'Minimum description length',
    'deep':'DeepLIFT',
    'command':'Mission command',
    'nesting':'Guitar nesting, Malmsteen and Moore',
    'family':'Family discussions of axioms and search',
    'shannon':'Information and channel theory',
    'holm':'Holm sequential testing',
    'kolmogorov':'Kolmogorov complexity',
    'spufford':'Spufford’s Red Plenty',
    'kantorovich':'Kantorovich planning',
    'sutton':'Sutton’s Bitter Lesson',
    'heaps':'Heaps’ law',
    'kintsugi':'Kintsugi',
    'hasse':'Hasse ordering',
    'leak':'Rafi et al. on homology leakage',
    'perception':'Perceptual testing',
    'projector':'The earlier graph–math writer',
    'examples':'Repertoire contrasts, Mozart, Vivaldi and Dig Dug',
    '?':'No specific upstream source coded'
}
ledger=read('attribution.json')
acts={r['id']:r for r in ledger['records']}
sources=ledger['sources']
extra=read('influence_sources.json')
assert not set(extra)&set(sources)
urls={k:r['url'] for k,r in sources.items()}
urls.update({k:'https://github.com/'+r['repo']+'/blob/'+r['ref']+'/'+r['path'] for k,r in extra.items()})
def loc(key):
    if key.startswith('https:'):return key
    k,span=key.split(':')
    return urls[k]+'#L'+span.replace('-','-L')
def links(keys):
    if keys=='-':return '—'
    return ' · '.join('['+k+']('+loc(k)+')' for k in keys.split())
def validate(cache,ext,refs):
    text={}
    for bank,path in [(sources,cache),(extra,ext)]:
        for k,x in bank.items():
            p=path/k
            if bank is extra and x['path'].startswith('san/'):
                p=ROOT.parents[1]/x['path']
            b=p.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x.get('blob',x.get('sha')),k
            text[k]=b.splitlines()
    for s in refs:
        if s=='-' or s.startswith('https:'):continue
        k,r=s.split(':')
        t=list(map(int,r.split('-')))
        assert 1<=t[0]<=t[-1]<=len(text[k]) and any(x.strip() for x in text[k][t[0]-1:t[-1]]),s
    print(len(text),'source objects verified')
def evidence(acts_for_option):
    # Count a file only once within an option. Collapse byte-identical mirrors.
    return {sources[e['ref']]['blob'] for i in acts_for_option for e in acts[i]['evidence']}

def calculate(d,links_by_id):
    code=d['codecs']['subset']
    total=code['variable_bits']
    allocations=[]
    for chosen in product(*code['optimal_options']):
        assert len(chosen)==len(set(chosen))==d['positive']['minimum']
        bits=Counter()
        direct=Counter()
        count=Counter()
        files=Counter()
        chains=defaultdict(set)
        details=[]
        for num,j in enumerate(chosen,1):
            weight=code['prices'][j]
            records=d['candidates'][j]['records']
            buckets=evidence(records)
            for h in buckets:files[h]+=F(weight,len(buckets))
            labels=set()
            strongest=set()
            for i in records:
                if i in links_by_id:
                    row=links_by_id[i]
                    labels.update(row['origins'].split())
                    if row['grade']=='D':strongest.update(row['origins'].split())
                    chains[row['chain']].update(row['origins'].split())
            for z in (labels,strongest):
                if not z:z.add('?')
            for k in labels:
                bits[k]+=F(weight,len(labels))
                count[k]+=F(1,len(labels))
            for k in strongest:direct[k]+=F(weight,len(strongest))
            details.append([num,records,weight,sorted(labels)])
        episodes=Counter()
        for z in chains.values():
            for k in z:episodes[k]+=F(1,len(z))
        assert sum(files.values())==sum(bits.values())==sum(direct.values())==total
        assert sum(count.values())==len(chosen) and sum(episodes.values())==len(chains)
        allocations.append((bits,direct,count,episodes,files,details))
    n=len(allocations)
    def avg(col,key):return sum(a[col][key] for a in allocations)/F(n)
    def scores(key):
        vals=[a[0][key] for a in allocations]
        return dict(bits=float(avg(0,key)),pct=float(100*avg(0,key)/total),
                    direct=float(avg(1,key)),count=float(avg(2,key)),chains=float(avg(3,key)),
                    min=float(min(vals)),max=float(max(vals)))
    origins={k:scores(k) for k in NAMES}
    assert isclose(sum(v['pct'] for v in origins.values()),100)
    bins=defaultdict(list)
    for k,x in sources.items(): bins[x['blob']].append(k)
    files={b:dict(keys=sorted(names),bits=float(avg(4,b)),pct=float(100*avg(4,b)/total),
             unique_required=sum(evidence(d['candidates'][j]['records'])=={b} for j in d['positive']['forced']))
           for b,names in bins.items()}
    assert isclose(sum(v['bits'] for v in files.values()),total)
    return dict(labels=origins,models=n,evidence=files,representative=allocations[0][-1],
                total=total,n_chains=round(sum(x['chains'] for x in origins.values())))
def analysis():
    rows=table('influence_links.tsv')
    refs=table('reference_catalogue.tsv')
    by={}
    for r in rows:
        assert set(r['origins'].split())<=NAMES.keys() and r['grade'] in ['D','L']
        for i in r['records'].split():
            assert i in acts and i not in by
            by[i]=r
    assert len(refs)==len(set(r['entry'] for r in refs))==68
    assert {int(r['entry'].split(':')[1]) for r in refs if r['entry'].startswith('found:')}==set(range(525,556))
    assert {int(r['entry'].split(':')[1]) for r in refs if r['entry'].startswith('rhrefs:')}==set(range(5,16))|{26,27}|set(range(33,40))|set(range(43,49))
    assert {int(r['entry'].split(':')[1]) for r in refs if r['entry'].startswith('rhtheory:')}==set(range(209,218))-{214}
    assert all(0<=int(r['score'])<=3 for r in refs)
    anchors=[r['lineage'] for r in refs if r['lineage']!='-']
    assert len(set(anchors))==len(anchors)
    assert sha('idea_results.json')=='e117fd6af13d7b988c94c62b2ac85e96d0d138195caaae4af03d6489c7444695'
    d=read('idea_results.json')['detailed']
    used={i for opts in d['codecs']['subset']['optimal_options'] for j in opts for i in d['candidates'][j]['records']}
    assert set(by)<=used
    result=calculate(d,by)
    assert result['models']==4
    for r in refs:
        r['score']=int(r['score'])
        r['bits']=0 if r['lineage']=='-' else result['labels'][r['lineage']]['bits']
        r['url']=loc(r['entry'])
    result['references']=refs
    result['mapped_bits']=sum(r['bits'] for r in refs)
    result['score_counts']=dict(Counter(str(r['score']) for r in refs))
    result['labels_readable']=NAMES
    result['traces']=rows
    result['sha256']={n:sha(n) for n in ['idea_results.json','attribution.json','reference_catalogue.tsv',
              'influence_links.tsv','influence_sources.json','helper_trials.json','helper_recovery.json','helper_prompts.json']}
    trials=read('helper_trials.json')
    recovery=read('helper_recovery.json')
    result['prompt_comparison']=read('helper_prompts.json')
    result['adviser']=trials['summary']
    result['recovery']=recovery['summary']
    result['cost']={}
    for a in trials['summary']['tasks']['linear']:
        result['cost'][a]=dict(cpu_s=float(np.mean([t[3] for t in trials['process_seconds'] if t[2]==a])),
           candidates=float(np.mean([r['candidates'] for r in trials['rows'] if r['arm']==a])))
    result['absdiff']=sum(['dormant_abs_diff',[0,1]] in r['independent']['accepted'] for r in recovery['rows'])
    result['other_indices']=sum(any(set(ix)-{0,1,2} for _,ix in r['independent']['accepted']) for r in recovery['rows'])
    return result

def render(x):
    lines=['# Which references influenced SAN?', '',
      '[Interpretation and methods](INFLUENCES.md) · [Evidence by design choice](#design-choices) · [All ledger files](#documentary-sources) · [Raw data](influences.json)','',
      'The score measures the type of evidence. **3** means a prompt or explicit account invokes the source or its named method to guide work. **2** means a design, calculation or implementation uses it by name. **1** means comparison or context. **0** means a bibliography pointer without a separate use located here. Scores are ordinal. Do not add them.', '',
      'The bits measure how much of the earlier 3,251-bit dictionary links to the method. One work indexes each lineage to avoid duplicate credit. A zero may indicate that the relevant experiment was outside the 15 outputs or that the method already has an anchor. The table cannot establish that someone read a particular edition. See especially Ukkonen and Kantorovich.','',
      '| Reference or method | Score | Linked bits | Use in this project | Evidence |','|---|---:|---:|---|---|']
    for r in sorted(x['references'],key=lambda r:(-r['score'],-r['bits'],r['source'])):
        lines.append(f"| [{r['source']}]({r['url']}) | {r['score']} | {r['bits']:.1f} | {r['use']} | {links(r['evidence'])} |")
    lines+=['','The 31 entries in the H-ASA review, 26 in the helper reference list and nine in its experimental science bibliography overlap at Popper. The last bibliography counts its Ptashne pair as one entry. Three additional prompt-linked methods complete this 68-entry reading. The [helper also cites Popper]('+loc('rhtheory:214')+').','',
            '## Design choices','',
            'Each row gives the actual ledger IDs, the proposed origin of the choice and the evidence. D records a documented link to the method, example or problem. L marks a looser technical match. The final table lists the 88 requirements including all that lack such a link.','',
            '| Records | Upstream source | Reason | Evidence |','|---|---|---|---|']
    for r in x['traces']:
        labels=', '.join(NAMES[k] for k in r['origins'].split())
        lines.append(f"| {r['records']} | {labels} | {r['grade']} · {r['interpretation']} | {links(r['evidence'])} |")
    lines+=['','### All 88 requirements','',
       'One representative of the four tied solutions is shown below. The quantitative scores average over all four. [All options, contributor roles and underlying claims](IDEA_MAP.md).','',
       '| No. | Records | Cost in bits | Sources sharing cost |','|---:|---|---:|---|']
    for j,ids,b,labs in x['representative']:
        lines.append(f"| {j} | {', '.join(ids)} | {b} | {', '.join(NAMES[k] for k in labs)} |")
    lines+=['','## Documentary sources','',
        'Equal division across distinct file contents supporting each option. Byte-identical copies are together. Only is the number of mandatory entries for which this is the sole evidence file listed. A file can document another person’s contribution or repeat an earlier exchange. These weights measure where the evidence survives.','',
        '| File and aliases | Path | Bits | Share | Only |','|---|---|---:|---:|---:|']
    for h,r in sorted(x['evidence'].items(),key=lambda z:(-z[1]['bits'],z[0])):
        ids=', '.join('['+k+']('+urls[k]+')' for k in r['keys'])
        lines.append(f"| {ids} | {sources[r['keys'][0]]['path']} | {r['bits']:.1f} | {r['pct']:.2f}% | {r['unique_required']} |")
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--extra',type=Path)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    result=analysis()
    if args.cache or args.extra:
        assert args.cache and args.extra
        keys=[v for r in result['traces']+result['references'] for v in r['evidence'].split()]
        validate(args.cache,args.extra,keys+[r['entry'] for r in result['references']])
    for name,content in [('influences.json',json.dumps(result,ensure_ascii=False,indent=1,sort_keys=True)+'\n'),
                         ('REFERENCE_MAP.md',render(result))]:
        if args.save:(ROOT/name).write_text(content)
        else:assert (ROOT/name).read_text()==content
    print(result['score_counts'],result['mapped_bits'],result['n_chains'])
    for k,v in sorted(result['labels'].items(),key=lambda z:-z[1]['bits']):
        print(k,*[round(v[s],2) for s in ['bits','pct','direct','count','chains']])
