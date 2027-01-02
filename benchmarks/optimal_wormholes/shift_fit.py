"""Generate candidate programs and lock all decisions before future evaluation."""
from itertools import combinations,product
from hashlib import sha256
from pathlib import Path
from time import process_time as cpu
from subprocess import run
from dataclasses import dataclass
import json,sys
import numpy as np
from shift_data import jobs
from check_entry import save
from paired_search import FAMILIES,ROOT
from load_forms import Layer1,WORK,NODES,discover,replay,rice,sse,encode,decode,columns

BUDGETS=(256,128)
EPS=(1000,750,1250)
RULES=('mean','robust','paired','worst')
K=(8,4,4,1)
OWNER={t:1<<i for i,g in enumerate(FAMILIES) for t in g}

def trim(bank,full,drop):
    # Same coefficients, gates and intercept. Remove the entire inactive port bank.
    recipe,bias,terms=json.loads(full.code)
    ports=columns(decode(recipe),bank)
    use=[v for i,v in enumerate(terms) if i not in drop]
    keep=0
    for op,idx,w,t in use:
        for h in idx:keep|=OWNER.get(ports[h][0],0)
    new=columns(ROOT[keep],bank)
    mapped=[]
    for op,idx,w,t in use:
        mapped.append([op,[new.index(ports[i]) for i in idx],w,t])
    word=min(encode(ROOT[keep]),key=len)
    return keep,json.dumps([word,bias,mapped],separators=(',',':'),allow_nan=False)

def candidates(bank,group,limit):
    base=group[0]
    assert base.exact and limit>=1
    seen=set()
    for f in group:
        if len(seen)>=limit:return
        if f.code not in seen:
            seen.add(f.code)
            yield f.keep,f.code,'parent' if f.exact else 'family'
    n=len(json.loads(base.code)[2])
    for count in (1,2):
        for drop in combinations(range(n),count):
            if len(seen)>=limit:return
            keep,code=trim(bank,base,drop)
            if code not in seen:
                seen.add(code)
                yield keep,code,'terms'+'.'.join(map(str,drop))

def quote(j,bank,keep,code,label):
    from types import SimpleNamespace
    word,_,terms=json.loads(code)
    size=len(word)+72+sum(3+8*len(ids)+64+64*int(t is not None) for _,ids,w,t in terms)
    pred=replay(bank,SimpleNamespace(keep=keep,code=code))
    a=j.part==1
    y=j.y[a]
    p=pred[a]
    loss=[sse(ys,ps) for ys,ps in zip(np.split(y,8),np.split(p,8),strict=True)]
    return dict(mask=keep,label=label,program=size,bits=size+rice(y,p),
                work=1+NODES[keep]+len(terms),loss=loss,sha=sha256(code.encode()).hexdigest())

def bound(values,k):
    return sum(sorted(values,reverse=True)[:k])

def make(j,bank,group,b,words):
    # The parent is reserved before offering any lossy alternative.
    capacity=(b-WORK[63]-1-group[0].run)//2
    options=[]
    attempts=0
    for keep,code,label in candidates(bank,group,capacity):
        attempts+=1
        row=quote(j,bank,keep,code,label)
        if options and row['program']>=options[0]['program']:continue
        assert row['work']<=group[0].run
        assert words.setdefault(row['sha'],code)==code
        options.append(row)
    parent=options[0]
    assert parent['bits']==group[0].bits and sum(parent['loss'])==group[0].sse
    paid=WORK[63]+1+2*attempts
    assert paid+parent['work']<=b
    offset=max(parent['loss'])
    for i,q in enumerate(options):
        q['idx']=i
        q['delta']=[offset+x-y for x,y in zip(q['loss'],parent['loss'],strict=True)]
        assert min(q['delta'])>=0
    return options,paid,offset

def limits(opts,paid,b,cap,offset):
    feasible=lambda q,k:paid+q['work']<=b and bound(q['loss'],k)<=k*cap
    choices=[]
    for mode,k in zip(RULES,K,strict=True):
        valid=[q for q in opts if feasible(q,k) and
              (mode!='paired' or bound(q['delta'],k)<=k*offset)]
        choices.append(0 if not valid else 1+min(valid,key=lambda q:(q['bits'],q['work'],q['idx']))['idx'])
    ks=[next((k for k in range(1,9) if feasible(q,k)),0) for q in opts]
    return choices+ks

def encode_line(tag,opts,paid,b,cap,offset):
    arr=[','.join(map(str,[tag,b,paid,cap,offset]))]
    for q in opts:
        arr.append(','.join(map(str,[q['idx'],q['bits'],q['work'],*q['loss'],*q['delta']])))
    return '|'.join(arr)

def fit(folder,out,exe):
    out.mkdir(exist_ok=False)
    manifest,clocks,ledger,expected,lines,locks=[],[],[],[],[],[]
    words={}
    for j in jobs(folder,manifest,True):
        assert j.part.max()==1
        begin=cpu()
        bank=Layer1(j.x,j.part==0)
        group=discover(bank,j,63)
        training=cpu()-begin
        for b in BUDGETS:
            start=cpu()
            opts,paid,offset=make(j,bank,group,b,words)
            ms=int(sum(j.part==1))//8
            for q in opts:
                ledger.append(dict(job=j.tag(),B=b,paid=paid,per_block=ms,offset=offset,
                     **{k:v for k,v in q.items() if k not in ('loss','delta')},
                     loss=','.join(map(str,q['loss'])),delta=','.join(map(str,q['delta']))))
            elapsed=cpu()-start
            clocks.append(dict(job=j.tag(),B=b,train_cpu=training,archive_cpu=elapsed))
            for eps in EPS:
                cap=ms*eps**2
                tag=f'{j.tag()}_{b}_{eps}'
                lines.append(encode_line(tag,opts,paid,b,cap,offset))
                values=limits(opts,paid,b,cap,offset)
                expected.append(','.join(map(str,[tag,*values])))
                for policy,id1 in zip(('parent',*RULES),[1,*values[:4]],strict=True):
                    r=opts[id1-1] if id1 else None
                    locks.append(dict(job=j.tag(),B=b,eps=eps,policy=policy,idx=id1-1,
                        min_k=values[4+id1-1] if id1 else 0,
                        paid=paid,exec=r['work'] if r else 0,word=r['sha'] if r else ''))
        print(j.tag(),len(group),'family alternatives including parent',flush=True)
    (out/'input.txt').write_text('\n'.join(lines)+'\n')
    with (out/'decisions.txt').open('w') as f:
        run(['nohup',str(exe.resolve()),str(out/'input.txt')],stdout=f,check=True)
    assert (out/'decisions.txt').read_text().splitlines()==expected
    save(out/'splits.tsv',manifest)
    save(out/'cpu.tsv',clocks)
    save(out/'archive.tsv',ledger)
    save(out/'words.tsv',[dict(sha=k,code=v) for k,v in sorted(words.items())])
    save(out/'locked.tsv',locks)
    print('Lean decisions agree',len(lines),'settings,',len(ledger),'candidate records')
if __name__=='__main__':fit(*map(Path,sys.argv[1:]))
