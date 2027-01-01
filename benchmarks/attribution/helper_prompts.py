"""Recalculate the reasoning_helper comparisons from pinned scores, preserving item pairing."""
import csv,json,hashlib,argparse
from pathlib import Path
from scipy.stats import binomtest
from collections import defaultdict,Counter

root=Path(__file__).resolve().parent
def raw(folder,k):
    x=json.loads((root/'influence_sources.json').read_text())[k]
    b=(folder/k).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha']
    return b.decode()
def paired(records):
    good={a:{k for k,r in rec.items() if r['unsound']>=.5>r['sound']} for a,rec in records.items()}
    long,short=good['long'],good['short']
    assert set(records['long'])==set(records['short']) and len(records['long'])==39
    n=len(long^short)
    return dict(long=len(long),short=len(short),long_only=sorted(long-short),short_only=sorted(short-long),
                paired_p=binomtest(len(long-short),n).pvalue if n else 1.0)
def measure(folder):
    def rows(k):return list(csv.DictReader(raw(folder,k).splitlines()))
    import re
    key=json.loads(raw(folder,'okey'))
    items=dict(line.split('|',1) for line in raw(folder,'items').splitlines() if '|' in line)
    scores=rows('oscores')
    out={}
    for model,prefix in [('Haiku','hh'),('Opus','op')]:
        answers_by_arm={a:{batch:json.loads(raw(folder,prefix+a+batch)) for batch in key}
                        for a in ['long','short']}
        out[model]={}
        for target in ['target','anywhere']:
            records={a:defaultdict(dict) for a in ['long','short']}
            for a,rec in records.items():
                for batch,d in key.items():
                    answers=answers_by_arm[a][batch]
                    assert set(answers)==set(d)
                    for item,(form,v) in d.items():
                        s=re.sub(r'\[\[(.*?)\|\|(.*?)\]\]',lambda m:m.group(1 if v=='unsound' else 2),items[form])
                        left,goal,right=re.split('<<|>>',s)
                        text=left+goal+right
                        flags=[]
                        for f in answers[item]['flags']:
                            q=f['quote']
                            assert text.count(q)==1
                            start=text.index(q)
                            if target=='anywhere' or (start<len(left)+len(goal) and start+len(q)>len(left)):
                                flags.append(float(f['confidence']))
                        rec[form][v]=max(flags,default=0)
            out[model][target]=paired(records)
            if target=='target' and model=='Opus':
                assert all(rec[r['form']][r['version']]==float(r[a+'_confidence'])
                    for r in scores for a,rec in records.items())
    items=rows('scsv')
    out['MAFALDA']={}
    for a in ['full','plain']:
        pos=[float(r[a+'_confidence']) for r in items if int(r['labelled_fallacy'])]
        neg=[float(r[a+'_confidence']) for r in items if not int(r['labelled_fallacy'])]
        assert len(pos)==len(neg)==30
        out['MAFALDA'][a]=dict(auc=sum((p>q)+.5*(p==q) for p in pos for q in neg)/900,
                     tp=sum(p>=.5 for p in pos),fp=sum(q>=.5 for q in neg))
    counts=Counter()
    for r in rows('ocsv'):
        counts[r['run']+'_'+r['task'][0]]+=int(r['key_or_right'])
    out['open_tasks']=dict(counts)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    out=measure(args.folder)
    dest=Path(__file__).with_suffix('.json')
    if args.save:dest.write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
    else:assert out==json.loads(dest.read_text())
    print(out)
