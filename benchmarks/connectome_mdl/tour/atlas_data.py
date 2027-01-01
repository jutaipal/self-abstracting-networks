"""Build the offline supplement and audit all displayed terms against the frozen matrices."""
import argparse
from maps import FLY,WORM,Path,csv,np,json,TAGS,get,get_terms

HERE=Path(__file__).resolve().parent
NAMES=dict(zip(FLY+WORM,[
    "Sensory neurons","Ascending neurons","Local neurons","Projection neurons","Somatosensory projection neurons",
    "Lateral horn neurons","Kenyon cells","Mushroom body input neurons","Mushroom body output neurons",
    "Mushroom body feedback neurons","Mushroom body feedforward neurons","Convergence neurons",
    "Inputs to descending neurons · subesophageal zone","Inputs to descending neurons · ventral nerve cord",
    "Descending neurons · subesophageal zone","Descending neurons · ventral nerve cord","Ring gland neurons",
    "No matching S1 class","Sensory neurons","Interneurons","Motor neurons","Mixed source labels"],strict=True))
def main(folder,dest,stats):
    data={'labels':NAMES}
    rows=[]
    for tag in TAGS:
        ids,w,a,models=get(folder,tag)
        cl=np.array([b[0] for b in a])
        assert all(c in NAMES for c in cl)
        incoming=[[[int(i),int(col[i])] for i in np.flatnonzero(col)] for col in w.T]
        obj=dict(ids=ids,classes=a,incoming=incoming)
        for mode,m in models.items():
            terms=list(get_terms(m))
            factor=np.zeros_like(w)
            for u,v in terms:
                for i,g in u:
                    for j,k in v:
                        assert factor[i,j]==0 and int(w[i,j])==g*k
                        factor[i,j]=g*k
            rem=m.residual.T if m.transposed else m.residual
            np.testing.assert_array_equal(w.astype(int),rem.astype(int)+factor)
            obj[mode]=terms
            for c in (FLY if tag in ('fly','all') else WORM):
                js=(cl==c); raw=w[:,js]; f=factor[:,js]
                rows.append(dict(map=tag,model=mode,cell_class=c,nodes=int(js.sum()),
                                 inputs=int(np.count_nonzero(raw)),contacts=int(raw.sum()),
                                 represented_cells=int((f.sum(0)>0).sum()),
                                 shared_edges=int(np.count_nonzero(f)),shared_contacts=int(f.sum())))
        data[tag]=obj
    stats.mkdir(exist_ok=True,parents=True)
    with (stats/'classes.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    js=json.dumps(data,ensure_ascii=True,separators=(',',':')).replace('<',r'\u003c')
    html=(HERE/'atlas.template.html').read_text()
    assert html.count('%%ATLAS%%')==1
    dest.write_text(html.replace('%%ATLAS%%', js))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('dest',type=Path)
    ap.add_argument('stats',type=Path)
    args=ap.parse_args()
    main(args.folder,args.dest,args.stats)
