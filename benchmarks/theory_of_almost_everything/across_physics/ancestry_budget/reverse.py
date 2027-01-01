"""Price the human sequence directly. Inspect the mammalian rewiring counterexample."""
import csv,gzip,json,hashlib
from measure import encode,decode,REF,NON
from direct import MODES,fit,score,win,totals,write,OUT
from panels import fasta,clean

def run():
    rows=[json.loads(t) for t in open('info.jsonl')]
    for r in rows:
        r['standalone']=win(r,NON)
        r['base']=win(r,[r['standalone'],3]) if r['parent']>=0 else r['standalone']
    d=fit(rows)['mammal']
    diag=[]
    primates=[]
    for locus in ['ENm001','ENm002']:
        by_kind={k:[r for r in rows if r['panel']==locus and r['condition']==k]
                 for k in ('observed','rewire0')}
        for kind,rs in by_kind.items():
            for r in rs:
                score(r,d)
                diag.append(dict(locus=locus,condition=kind,target=r['label'],bp=r['n'],
                    reference=rs[r['parent']]['label'] if r['parent']>=0 else 'ROOT',
                    mode=MODES[r['hasa']],bytes=r['sizes'][r['hasa']]))
        chimp=clean(fasta('chimp.'+locus+'.fa'))
        human=clean(fasta('human.'+locus+'.fa'))
        s=by_kind['observed'][0].copy()
        assert hashlib.sha256(human).hexdigest()==s['digest']
        s['parent']=0
        for mode in REF: 
            msg,st=encode(human,[chimp],0,mode)
            assert decode(msg,[chimp])==human
            if mode==3: s['stats']=st
            s['sizes'][mode]=len(msg)
        s['base']=win(s,[s['standalone'],3])
        score(s,d)
        primates.append(s)
        diag.append(dict(locus=locus,condition='reversed',target='human',bp=s['n'],reference='chimp',
                         mode=MODES[s['hasa']],bytes=s['sizes'][s['hasa']]))
    write(OUT/'mammal_parents.tsv',diag)
    write(OUT/'human.tsv',[totals('human_given_chimp','reversed',primates)])

if __name__=='__main__': run()
