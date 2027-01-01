"""Read-only review bundle. Numeric observations stay under the temporary root."""
from io import BytesIO
from zipfile import ZIP_DEFLATED,ZipFile
from inputs import save,load,dump,sha
import numpy as np
import zlib


def agenda(root,cache):
    # Prospective questions for a new independent sample. No return path to fit.
    out=[]
    report=load(root/'scores.json')
    for r in report['rows']:
        k,h,a=r['id'],r['h'],r['arm']
        raw=(cache/a/(k+f'-{h:03}.residue')).read_bytes()
        if sha(raw)!=r['residue_sha256']:
            raise ValueError('damaged residue')
        body=raw[4+int.from_bytes(raw[:4],'big'):]
        diff=np.frombuffer(zlib.decompress(body),dtype='<i8').astype(float)
        missing=load(cache/(k+'.full'))['missing']
        diff[missing]=np.nan
        start=int(.80*len(diff))
        lags=range(h,min(3*h+12,(len(diff)-start)//3)+1)
        trials=[]
        for lag in lags:
            x=diff[start:-lag]
            y=diff[start+lag:]
            good=np.isfinite(x)&np.isfinite(y)
            if good.sum()>=30 and x[good].std()>0 and y[good].std()>0:
                trials.append((float(np.corrcoef(x[good],y[good])[0,1]),lag,int(good.sum())))
        if trials:
            rho,lag,n=max(trials,key=lambda t:abs(t[0]))
            out.append(dict(id=k,h=h,arm=a,lag=lag,n=n,correlation=rho,examined=len(trials),
                residue=r['residue_sha256'],status='post-test exploration, needs fresh data'))
    return sorted(out,key=lambda q:-abs(q['correlation']))


def bundle(root,cache,markdown):
    todo=agenda(root,cache)
    save(root/'followup.json',todo)
    markdown+='\n## Next independent check\n\n'
    if todo:
        t=todo[0]
        markdown+=(f"The largest screened residual correlation was {t['correlation']:.3f} "
                   f"at lag {t['lag']} on {t['id']} for EKI {t['arm']}, horizon {t['h']}. "
                   "This was selected after testing. Try that lag on new observations. "
                   "Do not count it as confirmation. See `followup.json`.\n")
    else:
        markdown+='Insufficient paired observations.\n'
    dest=BytesIO()
    with ZipFile(dest,'w',compression=ZIP_DEFLATED) as z:
        z.writestr('REPORT.md',markdown)
        for name in ('summary.json','paired.json','corpus.json','review_queue.json','followup.json',
                     'scores.json','evidence.json','control.json','seal.json','jobs.json'):
            z.write(root/name,name)
        if (root/'three_way.json').exists():
            z.write(root/'three_way.json','three_way.json')
        for folder in ('prior','review','off','on'):
            for p in sorted((root/folder).glob('*')):
                if p.suffix in ('.json','.plan','.cost'):
                    z.write(p,folder+'/'+p.name)
        cfg=load(root/'config.json')
        cfg.pop('cache')
        z.writestr('config.json',dump(cfg))
    save(root/'review.zip',dest.getvalue())
    save(root/'REPORT.md',markdown.encode())
