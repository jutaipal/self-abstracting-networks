"""Post hoc map controls for the fly. Keep every edge and each class-pair count histogram."""
from maps import FLY, get, Path, csv, json, np
from search import search, select
import argparse

def mask(w):
    p,k=select(search(w),1.125)
    used=np.zeros_like(w)
    row=used.T if p.transposed else used
    for a,b,_,start,n,_,_ in p.entries[:k].tolist():
        js=p.targets[start:start+n]//256
        row[a,js]=1
        row[b,js]=1
    assert int(used.sum())==int(p.entries[:k,4].sum())*2
    return used,k,int(p.transposed)

def main(folder,dest,draws):
    ids,w,a,models=get(folder,'fly')
    classes=np.array([FLY.index(u[0]) for u in a])
    used,_,_=mask(w)
    sel=models['selected']
    np.testing.assert_array_equal(used,(sel.residual.T==0)&(w>0))
    def score(v):
        used,k,trans=mask(v)
        count=(used*v).sum(0)
        out={t:int(count[classes==i].sum()) for i,t in enumerate(FLY)}
        return dict(terms=k,transpose=trans,edges=int(used.sum()),contacts=int(count.sum()),**out)
    line=score(w)
    report={'observed':line}
    i,j=np.nonzero(w)
    for h,mode in enumerate(['sender','receiver']):
        bins=(i*len(FLY)+classes[j]) if h==0 else (j*len(FLY)+classes[i])
        order=np.argsort(bins,kind='stable')
        orig=np.sort(bins*256+w[i,j])
        def control(b):
            rng=np.random.default_rng([270110,h,b])
            perm=np.lexsort((rng.random(len(i)),bins))
            r=np.empty_like(perm)
            r[order]=perm
            v=np.zeros_like(w)
            v[i,j]=w[i[r],j[r]]
            assert np.array_equal(v>0,w>0)
            assert np.array_equal(orig,np.sort(bins*256+v[i,j]))
            assert np.array_equal(w.sum(h+1 if h==0 else 0),v.sum(h+1 if h==0 else 0))
            return dict(draw=b,changed=int((v!=w).sum()),**score(v))
        with (dest/f'fly_{mode}.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=['draw','changed',*line],lineterminator='\n')
            wr.writeheader()
            rows=[]
            for b in range(draws):
                curr=control(b)
                if b==0:assert curr==control(0)
                wr.writerow(curr);f.flush()
                rows.append(curr)
        report[mode]={}
        for key in line:
            values=[r[key] for r in rows]
            report[mode][key]=dict(mean=float(np.mean(values)),sd=float(np.std(values)),
              min=min(values),max=max(values),upper=(1+sum(x>=line[key] for x in values))/(draws+1),
              lower=(1+sum(x<=line[key] for x in values))/(draws+1))
        print(mode,report[mode]['MBON'],line['MBON'],flush=True)
    (dest/'conditional.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--draws',type=int,default=99)
    args=p.parse_args()
    main(args.folder,args.dest,args.draws)
