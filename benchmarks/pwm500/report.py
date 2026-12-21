"""Rebuild summaries without fitting. Paired contrasts are within seed."""
import csv,json,sys,io,os
from pathlib import Path
from collections import defaultdict
import numpy as np

def write(path,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=sorted(set().union(*(r.keys() for r in rows))),delimiter='\t')
    w.writeheader();w.writerows(rows)
    temp=path.with_suffix('.tmp')
    temp.write_text(s.getvalue())
    os.replace(temp,path)

def report(root):
    config=json.loads((root/'config.json').read_text())
    epochs=config['cfg']['epochs']
    grouped=defaultdict(list)
    raw={}; changes=[]; runtime=defaultdict(list)
    for seed,n,case,methods in config['grid']:
        for method in methods:
            job=root/f'{seed}_{n}_{case}'/method
            if not (job/'metrics.json').exists():continue
            row=json.loads((job/'metrics.json').read_text())
            raw[seed,n,case,method]=row
            grouped[n,case,method].append(row)
            runtime[method].append(row['wall_s'])
            if method!='C':
                before,after=[json.loads((job/f'epoch{i}.json').read_text()) for i in (epochs//2,epochs)]
                record=dict(seed=seed,n=n,case=case,method=method)
                for k in ('weak','strong','private','weak95','contribution_overlap','inactive_power','activation_overlap'):
                    record[k+'_mid']=before[k]
                    record[k+'_last']=after[k]
                    record[k+'_change']=after[k]-before[k]
                changes.append(record)
    write(root/'changes.tsv',changes)
    metrics=['r2','clean_r2','mse','clean_mse','weak','strong','weak95','held_false95',
             'inactive_power','inactive_error','contribution_overlap','activation_overlap','private',
             'capped_weak30','capped_power30','family_recovered','family_active','noise_tracking','wall_s','best_epoch','peak_mb']
    summary=[]; pairs=[]
    for (n,case,method),records in sorted(grouped.items()):
        rec=dict(n=n,case=case,method=method,seeds=len(records))
        for metric in metrics:
            if records[0][metric] is not None:
                rec[metric]=float(np.mean([x[metric] for x in records]))
        summary.append(rec)
        for a,b in [('B','A'),('C','A'),('D','A'),('E','A'),('F','A'),('G','A'),('H','G'),('I','H'),('I','A')]:
            if method!=a:continue
            for x in records:
                ref=raw.get((x['seed'],n,case,b))
                if ref is None:continue
                assert x['train_hash']==ref['train_hash'] and x['test_hash']==ref['test_hash']
                r=dict(n=n,seed=x['seed'],case=case,model=a,reference=b)
                r.update({k:x[k]-ref[k] for k in metrics if x[k] is not None})
                pairs.append(r)
    write(root/'means.tsv',summary)
    write(root/'paired.tsv',pairs)
    print('Case, n, method, clean R2, strong /10, weak /490, weak above decoy 95th, held decoy exceedance')
    for r in summary:
        print(r['case'],r['n'],r['method'],*(f'{r[k]:.4g}' for k in
              ['clean_r2','strong','weak','weak95','held_false95']))
    if config['stage']=='pilot' and len(runtime)==9:
        # Coarse projection from measured GPU time by examples processed, not a guarantee.
        work=8*4096+8*2048+8192+2*628*16+4096+2048+2*2*628*8
        factor=sum(24*n+24*2048+200000+2*628*128+n+2048+2*2*628*8 for n in (4096,16384,65536))/work
        estimate=sum(v[0] for v in runtime.values())*factor*5/3600
        msg=f'Approximate main fit/evaluation hours (linear extrapolation only): {estimate:.2f}'
        (root/'forecast.txt').write_text(msg+'\n')
        print(msg,flush=True)
if __name__=='__main__':report(Path(sys.argv[1]))

def compact(root):
    """Small return bundle. Full per-row predictions remain in raw_results.zip."""
    import zipfile
    tmp=root/'results.zip.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix in ('.tsv','.json','.py','.md','.txt','.sh','.npz') and p.name not in ('raw.npz','truth.npz'):
                z.write(p,p.relative_to(root))
        for p in sorted(root.glob('*/*/raw.npz')):
            with np.load(p) as d:
                delta=d['delta']
            with np.load(p.parent.parent/'truth.npz') as truth:
                ids=truth['train_counts']
                effects=truth['delta']
            buf=io.BytesIO()
            np.savez(buf,counts=ids,pred=delta.reshape(len(ids),-1,8).mean(1),
                     truth=effects.reshape(len(ids),-1,8).mean(1))
            z.writestr(str(p.relative_to(root).with_name('effects.npz')),buf.getvalue())
    os.replace(tmp,root/'results.zip')
    print('Compact archive',root/'results.zip',flush=True)
