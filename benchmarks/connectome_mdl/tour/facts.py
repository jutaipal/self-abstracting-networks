"""Audit the guide's examples on independent matrix rows, including omitted contacts."""
from maps import Path, np, csv, json, get, get_terms, Counter
from argparse import ArgumentParser

def check(folder,stats):
    out={}
    for tag in ['worm','gap','fly']:
        ids,w,a,models=get(folder,tag)
        idx={n:k for k,n in enumerate(ids)}
        def pin(u,v,c):
            assert w[idx[str(u)],idx[str(v)]]==c,(u,v,c)
        def inputs(v):
            return {ids[i]:int(w[i,idx[str(v)]]) for i in np.flatnonzero(w[:,idx[str(v)]])}
        def factor(t,vector,total):
            u,v=list(get_terms(models['selected' if tag=='fly' else 'mixed']))[t]
            assert [(ids[i],g) for i,g in v]==vector
            assert sum(g for _,g in u)==total
            return u
        if tag=='worm':
            factor(46,[('AVDL',1),('AIAR',2)],10)
            factor(22,[('AVAL',1),('AVAR',1)],35)
            factor(42,[('AVAL',2),('AVAR',3)],7)
            factor(0,[('AS04',1),('AS05',1)],5)
            assert inputs('VA10')==dict(AVAL=5,AVAR=4,AVBL=1)
            for i in ['ADLR','ASHR']:
                pin(i,'AVDL',5);pin(i,'AIAR',10)
            pin('AVDL','AVAL',13);pin('AVDL','AVAR',19)
            assert inputs('AS04')==dict(AVAL=1,AVAR=1,AVBL=1,AVBR=1,AVDL=1,DB03=1,DA03=1)
            assert inputs('AS05')==dict(AVAL=3,AVAR=1,AVBL=1,AVBR=1,AVDL=1,DB03=1,AVDR=1,AS04=1,HSNR=1)
            cells='ADLR ASHR AVDL AIAR AVAL AVAR VA10 AS04 AS05'.split()
        if tag=='gap':
            assert inputs('VA10')==dict(AVAL=1,AVAR=1)
            assert inputs('VB07')==dict(AVBL=2,AVBR=2,VB02=2)
            assert np.array_equal(w,w.T)
            cells=['VA10','VB07','AVBL','AVBR']
        if tag=='fly':
            for edge in [(3958234,4651929,79),(4651929,29,7),(4651929,3814853,6),
                    (4651929,16181377,3),(3814853,7467027,15),(7467027,6125806,14),
                    (29,4230749,2),(29,7802210,2),(4230749,4411542,12),(7802210,4411542,9),
                    (4411542,16852421,20),(16852421,13727202,15),(16852421,13557064,12),
                    (6611894,7802210,57),(6611894,4230749,1),(7057894,7802210,48),
                    (7057894,4230749,4),(16627838,4230749,5),(16627838,7802210,5)]:
                pin(*edge)
            assert inputs(16627838)=={'7865652':46,'15571194':2}
            assert len(factor(21,[('3814853',2),('16181377',1)],19))==8
            u=factor(7,[('4230749',1),('7802210',1)],69)
            assert Counter(a[i][0] for i,g in u)=={'KC':23,'CN':1}
            v1,v2=inputs(4230749),inputs(7802210)
            assert len(set(v1)&set(v2))==103
            assert {k for k in v1 if v2.get(k)==v1[k]}=={ids[i] for i,_ in u}
            assert len(factor(1,[('8338584',1),('15421363',2)],48))==20
            assert len(factor(47,[('8338584',1),('15421363',1)],37))==11
            assert len(factor(2,[('15897280',1),('2669844',1)],40))==13
            cells='3958234 4651929 29 3814853 16181377 7467027 6125806 16627838 4230749 7802210 4411542 16852421 13727202 13557064 15897280 2669844'.split()
        out[tag]={}
        for cell in cells:
            vals=inputs(cell)
            cc=Counter()
            for key,value in vals.items(): cc[a[idx[key]][0]]+=value
            out[tag][cell]=dict(annotation=a[idx[cell]],inputs=len(vals),contacts=sum(vals.values()),by_class=cc)
    r=json.loads((stats/'conditional.json').read_text())
    q=r['observed']['MBON']/r['observed']['contacts']
    out['fraction']={'actual':q}
    for key in ('sender','receiver'):
        with (stats/f'fly_{key}.csv').open() as f:
            rows=list(csv.DictReader(f))
        vals=np.array([int(v['MBON'])/int(v['contacts']) for v in rows])
        out['fraction'][key]=dict(mean=float(vals.mean()),min=float(vals.min()),max=float(vals.max()),
                                  ge=int((vals>=q).sum()),replicates=len(rows))
    (stats/'examples.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['fraction'])

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('stats',type=Path)
    args=ap.parse_args()
    check(args.folder,args.stats)
