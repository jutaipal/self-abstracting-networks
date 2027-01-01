"""Leave a whole source group out. Use only baseline diagnostics to choose a proposal."""
import csv, gzip, hashlib, io, json, struct
from collections import defaultdict
from pathlib import Path
import numpy as np
from san.hasa.director import SelfAbstractingDirector, MissionExperience, extract_director_features
from measure import decode, SEED, NON, CORE

OUT=Path('out')
MODES=['pack','iid','order2','copy','phase','local','joint','self']
EXTRA={'phase':4,'local':5,'joint':6}
def win(r,modes):
    return min(modes,key=lambda m:r['sizes'][m])

def diag(r):
    n=r['n']
    x,y,z,h=r['stats']
    f=[v/((n+2-k)//3) for k,v in enumerate((x,y,z))]
    sizes=r['sizes']
    return extract_director_features(
        cur_r2=1-4*sizes[3]/n,local_rbb_r2=h/n,decoy_probe_done=False,
        best_decoy_gap=0.,frac_decoy_passing=0.,symmetry_violation=max(f)-min(f),
        group_bias_ratio=(x+y+z)/n,suppression_gap=max(0.,1-4*sizes[r['standalone']]/n),
        n_accepted_specialists=0,remaining_budget_frac=min(1.,np.log2(n)/24),
        local_tried=False,rep_tried=False,form_tried=False)

def fit(rows):
    train=defaultdict(list)
    for r in rows:
        if r['panel'] in CORE and r['condition']=='observed' and r['parent']>=0:
            train[r['group']].append(r)
    directors={}
    audit={}
    for test in sorted(train):
        director=SelfAbstractingDirector(action_space=('stop',*EXTRA),seed=SEED,
            max_terms_per_rule=3,stop_safety_margin=0.)
        used=[]
        for group,items in sorted(train.items()):
            if group==test: continue
            for k in np.linspace(0,len(items)-1,min(len(items),64),dtype=int):
                r=items[k]
                ident=r['panel']+'_'+str(r['i'])
                used.append(ident)
                # Signed savings in bits per base before the protective fallback.
                gains={name:8*(r['sizes'][r['base']]-r['sizes'][m])/r['n'] for name,m in EXTRA.items()}
                director.log_experience(MissionExperience(ident,diag(r),'stop',0.,0.,counterfactual_gains=gains))
        director.fit_and_self_abstract(n_adversarial_rounds=2)
        director.freeze()
        directors[test]=director
        audit[test]=dict(training=used,summary=director.summary_dict())
    (OUT/'rules.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
    return directors

def score(r,director):
    baseline=r['base']
    action=director.choose_action(diag(r))[0] if r['parent']>=0 else 'stop'
    choices=EXTRA if r['parent']>=0 else {}
    r['propose']=action
    r['unguarded']=choices.get(action,baseline)
    r['hasa']=win(r,[baseline,r['unguarded']])
    for a in EXTRA:
        r['fixed_'+a]=win(r,[baseline,choices.get(a,baseline)])
    r['oracle']=win(r,[baseline,*choices.values()])
    r['packed']=0
    assert r['sizes'][r['oracle']]<=r['sizes'][r['hasa']]<=r['sizes'][baseline]<=r['sizes'][r['standalone']]

def write(path,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if path.suffix=='.gz':
        with path.open('wb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as buf:
            buf.write(f.getvalue().encode())
    else:
        path.write_text(f.getvalue())

def totals(name,kind,records):
    n=sum(r['n'] for r in records)
    row=dict(panel=name,condition=kind,records=len(records),bp=n,
        omitted=sum(r['original']-r['n'] for r in records),
        unique=len(set(r['digest'] for r in records)),
        proposed=sum(r['propose']!='stop' for r in records),
        adopted=sum(r['hasa']!=r['base'] for r in records))
    for a in ('packed','standalone','base','fixed_phase','fixed_local','fixed_joint','unguarded','hasa','oracle'):
        size=sum(r['sizes'][r[a]] for r in records)
        row[a+'_bytes']=size
        row[a+'_bpb']=round(8*size/n,8)
    return row

def run():
    OUT.mkdir(exist_ok=True)
    rows=[json.loads(t) for t in open('info.jsonl')]
    groups=defaultdict(list)
    for r in rows:
        r['standalone']=win(r,NON)
        r['base']=win(r,[r['standalone'],3]) if r['parent']>=0 else r['standalone']
        groups[r['panel'],r['condition']].append(r)
    ds=fit(rows)
    raw=[]
    for r in rows:
        score(r,ds[r['group']])
        raw.append({**{k:r[k] for k in ['panel','condition','i','label','parent','original','n']},
            **dict(zip(MODES,r['sizes'])),**dict(zip(['match0','match1','match2','aligned'],r['stats'] or [None]*4)),
            **{k:r[k] for k in ['standalone','base','propose','hasa','oracle']}})
    write(OUT/'records.tsv.gz',raw)
    sums=[]
    hashes=[]
    with open('packets.bin','rb') as f:
        for (name,kind),rs in groups.items():
            stats=totals(name,kind,rs)
            sums.append(stats)
            prior=[]
            arc=hashlib.sha256()
            target=hashlib.sha256()
            size=0
            streamed=bytearray()
            for r in rs:
                m=r['hasa']
                f.seek(r['offset']+sum(v or 0 for v in r['sizes'][:m]))
                pkt=f.read(r['sizes'][m])
                assert r['i']==len(prior)
                s=decode(pkt,prior)
                assert hashlib.sha256(s).hexdigest()==r['digest']
                prior.append(s)
                streamed.extend(pkt)
                arc.update(pkt)
                size+=len(pkt)
                target.update(struct.pack('<I',len(s))+s)
            assert size==stats['hasa_bytes']
            if name in CORE and kind=='observed':
                Path(name+'.arc').write_bytes(streamed)
            hashes.append(dict(panel=name,condition=kind,bytes=size,
                arc_sha256=arc.hexdigest(),target_sha256=target.hexdigest()))
    write(OUT/'checks.tsv',hashes)
    for kind in ('observed','shuffle','rewire0'):
        core=[r for r in rows if r['condition']==kind and r['panel'] in CORE]
        mamm=[r for r in core if r['group']=='mammal']
        sums.extend([totals('core',kind,core),totals('mammals',kind,mamm)])
        if kind=='observed':
            for name,labels in [('close_pairs',['human','chimp','macaque','baboon','mouse','rat']),
                                ('close_children',['chimp','baboon','rat']),
                                ('human_chimp',['human','chimp']),('chimp_given_human',['chimp']),
                                ('distant_children',['dog','cow','armadillo'])]:
                # Standalone roots for each pair. Other subsets condition on previously sent parents.
                part=[r.copy() for r in mamm if r['label'] in labels]
                for r in part:
                    if name=='close_pairs' and r['label'] in ('macaque','mouse'):
                        for a in ('base','fixed_phase','fixed_local','fixed_joint','unguarded','hasa','oracle'):
                            r[a]=r['standalone']
                        r['propose']='stop'
                sums.append(totals(name,kind,part))
            sums.append(totals('block','observed',groups['insect',kind][:512]))
    write(OUT/'summary.tsv',sums)
    print('Verified',len(rows),'directed messages and',sum(sum(t is not None for t in r['sizes']) for r in rows),'menu messages.')

if __name__=='__main__':
    run()
