"""Score fixed primary and secondary model transcriptions. Never refit a predictor."""
from collections import Counter,defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import sys

from scipy.io import wavfile
from san.hasa import backtrack_perceptual,f45_check
from .whole import HERE,load,save,RATE,BANKS
from .continuous import basis,make,restore,decode,preservation,RANKS


def read(p):
    return json.loads(p.read_text())


def collect(out,index,truth):
    heard=defaultdict(list)
    cases=defaultdict(dict)
    counts={}
    for keyname,notes,stub in [('key','votes','blind'),('controls','second','check')]:
        key=read(out/(keyname+'.json'))
        votes=' '.join(s for s,_ in read(HERE/(notes+'.json'))['blocks']).split()
        for j,(entry,v) in enumerate(zip(key,votes,strict=True)):
            name,level,digest=entry[0],entry[-2],entry[-1]
            if stub=='blind':
                arm=entry[1]
                if index[name].get(arm,'source')!=level:
                    raise ValueError('selection changed')
            else:
                arm={'source':'retest','3':'deep'}.get(level,'richer'+level)
            rate,pcm=wavfile.read(out/f'{stub}-{j:02d}.wav')
            if rate!=RATE or sha256(pcm.tobytes()).hexdigest()!=digest:
                raise ValueError('changed audition')
            if arm in cases[name]:
                raise ValueError('duplicate take in arm')
            heard[digest].append(v)
            cases[name][arm]=dict(vote=v,level=level,pcm=digest,slot=j)
            s=counts.setdefault(arm,dict(total=0,correct=0,flagged=0,clean_correct=0,
                                         absent=0,uncertain=0,reduced=0))
            s['total']+=1
            s['correct']+=v[0]==truth[name]
            s['flagged']+=v.endswith('~')
            s['clean_correct']+=v==truth[name]
            s['absent']+=v[0]=='-'
            s['uncertain']+=v[0]=='?'
            s['reduced']+=level!='source'
    if len(cases)!=24 or any(not {'whole','source','guard','deep'}<=d.keys() for d in cases.values()):
        raise ValueError('incomplete panel')
    return cases,counts,heard


def review(x,b,d,plays,heard,target):
    # Explicit post-key, target-assisted safety check. Include all reduced
    # alternatives that were actually heard. Veto conflicting duplicate votes.
    seen={r['level']:r['pcm'] for r in plays.values()}
    if seen['source']!=sha256(x.tobytes()).hexdigest():
        raise ValueError('changed source')
    packets,records=[],{}
    for step in d['ladder']:
        k=step['k']
        if str(k) not in seen:
            continue
        packet=make(x,b,k)
        h=sha256(decode(packet.payload,b).tobytes()).hexdigest()
        if h!=step['pcm'] or h!=seen[str(k)]:
            raise ValueError('waveform mismatch')
        audit=preservation(step['errors'],d['initial'],step['prediction'])
        records[packet.payload]=(h,audit)
        packets.append(packet)
    def audible(payload):
        votes=heard[records[payload][0]]
        return bool(votes) and all(v==target for v in votes)
    gate=backtrack_perceptual(x.tobytes(),packets,restore=lambda p,d:restore(p,d,b),
        listen=audible,invariants={'F45':f45_check(lambda p:records[p][1])})
    selected=gate.selected.level if gate.selected else 'source'
    votes=heard[seen[selected]]
    identity=all(v[0]==target for v in votes)
    state=('unresolved_identity' if not identity else
           'unresolved_quality' if any(v.endswith('~') for v in votes) else
           'source_only' if selected=='source' else 'heard_reduction')
    return dict(selected=selected,votes=votes,state=state,trace=[asdict(t) for t in gate.trace])


def run(root,out):
    rows,waves=load(root)
    truth={r['local']:r['c'] for r in rows}
    steps=read(out/'steps.json')
    index=steps['cases']
    rec=read(out/'recognition.json')
    orders=read(out/'orders.json')
    panel,counts,heard=collect(out,index,truth)
    audits,folds={},{}
    for bank in BANKS:
        train=[r['local'] for r in rows if r['bank']!=bank]
        test=[r['local'] for r in rows if r['bank']==bank]
        if (train!=steps['folds'][bank]['train'] or train!=orders[bank]['fit'] or
            test!=rec[bank]['test'] or test!=orders[bank]['test'] or
            not set(rec[bank]['train'])<=set(train) or set(test)&set(train)):
            raise ValueError('split discrepancy')
        b=basis([x for r,x in zip(rows,waves) if r['bank']!=bank])
        if sha256(b.tobytes()).hexdigest()!=steps['folds'][bank]['digest']:
            raise ValueError('basis discrepancy')
        for i,name in enumerate(test):
            d=index[name]
            if d['initial']!=rec[bank]['predictions'][i] or tuple(t['k'] for t in d['ladder'])!=RANKS:
                raise ValueError('recognition or ladder mismatch')
            if name in panel:
                audits[name]=review(waves[list(truth).index(name)],b,d,panel[name],heard,truth[name])
        folds[bank]=dict(n=len(test),learned=len(rec[bank]['names']),
            hits={k:[s['hits'],s['abstain'],s['rank']] for k,s in rec[bank]['scores'].items()},
            kept=sum(index[n]['guard']!='source' for n in test),
            clean={a:sum(panel[n][a]['vote']==truth[n] for n in test if n in panel)
                   for a in ['whole','guard','source','deep']})
    conf={c:dict(Counter(index[n]['initial']['induced'] for n,t in truth.items() if t==c))
          for c in sorted(set(truth.values()))}
    total=sum(d['source_bytes'] for d in index.values())
    statistics={}
    for arm in ['whole','guard']:
        measures=Counter()
        for name,d in index.items():
            k=d[arm]
            if k=='source':
                measures['fallback']+=1
                measures['live']+=d['source_bytes']
                measures['archive']+=d['source_bytes']
                continue
            item=next(t for t in d['ladder'] if str(t['k'])==k)
            measures['reduced']+=1
            measures['live']+=item['live']
            measures['archive']+=item['archive']
            measures['named_correct']+=item['prediction']['induced']==truth[name]
            measures['unnamed']+=item['prediction']['induced']=='?'
            measures['f45_fails_here']+=bool(item['reasons'])
            measures['observed_in_panel']+=name in panel
        statistics[arm]=dict(measures)
    obs=[v for a in orders.values() for v in a['observations']]
    order={kind:{k:sum(f['scores'][kind][k]['hits'] for f in orders.values())
                 for k in ['pooled','induced','labelled']} for kind in ['original','shuffled']}
    order['detected']={k:sum(v[k] for v in obs) for k in ['unigram_moves','pair_moves']}
    summary=dict(folds=folds,confusion=conf,order=order,transcriptions=counts,source_bytes=total,
                 reductions=statistics,adjudication=dict(Counter(a['state'] for a in audits.values())))
    save(out/'grading.json',dict(summary=summary,panel=panel,review=audits))
    print(json.dumps(summary,indent=1))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
