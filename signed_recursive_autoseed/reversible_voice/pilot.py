"""Run from repository root via python -m signed_recursive_autoseed.reversible_voice.pilot."""
import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from ..hasa_singer import HASASingingEngine, extract_pitch_free_log_env_48
from .data import prepare, read, box_atlas
from .model import Hierarchy, frames, basis, energy
from .controls import Controls, means

SEED = 72013


def centroid(train, y, test, classes):
    centres = np.array([train[y==k].mean(0) for k in classes])
    dist = np.sum((test[:,None,:]-centres[None,:,:])**2,axis=2)
    return np.array(list(classes))[dist.argmin(1)]


def blocked_null(pred,truth,block,classes):
    """Exact tail by convolution, permuting class names jointly within each block."""
    p = np.ones(1)
    perms = np.array(list(permutations(classes)))
    for b in sorted(set(block)):
        ids = np.flatnonzero(block==b)
        y = np.array([list(classes).index(c) for c in truth[ids]])
        hits = (perms[:,y]==pred[ids]).sum(1)
        p = np.convolve(p,np.bincount(hits,minlength=len(ids)+1)/len(hits))
    return float(p[np.sum(pred==truth):].sum())


def v4_features(x,onset):
    # Mean of the actual legacy envelopes over the same analysis region.
    if onset:
        from scipy.ndimage import uniform_filter1d
        p = uniform_filter1d(x*x,160,mode='constant')
        start = np.flatnonzero(p>=.004*p.max())[0]
        x = x[start:start+2560]
    y = resample_poly(x,441,160)
    return np.mean([extract_pitch_free_log_env_48(y[j:j+2048])
                    for j in np.linspace(0,max(0,len(y)-2048),12).astype(int)],axis=0)


def fit_task(root,task,rows,out):
    onset = task=='onset'
    wave = [read(root/r['path']) for r in rows]
    grid = np.stack([frames(x,onset) for x in wave])
    tr,va,te = [np.array([r['split']==s for r in rows]) for s in ('train','dev','test')]
    x,v = grid[tr],grid[va]
    h = Hierarchy().fit(x,v,seed=SEED)
    observed = h.project(grid)
    other = Hierarchy().fit(x,v,seed=SEED)
    np.testing.assert_array_equal(observed,other.project(grid))
    if h.audit!=other.audit:
        raise AssertionError('non-reproducible tree')
    # Training labels enter only after the independent acoustic fit.
    y = np.array([r['label'] for r in rows])
    classes = sorted(set(y[tr]))
    for s in (tr,va,te):
        assert set(y[s])==set(classes) and len(set(np.unique(y[s],return_counts=True)[1]))==1
    def groups(key):
        return np.asarray([r[key] for r in rows])[te]
    packet = h.encode(grid[te],retain=True)
    err = float(abs(h.decode(packet,restore=True)-grid[te]).max())
    assert err < 1e-10
    mean = x.mean(0)
    buf = (grid-mean).reshape(len(grid),-1)
    flat = basis(buf[tr],len(h.temporal))
    projected = (buf@flat.T@flat).reshape(grid.shape)+mean
    candidates = {
        'legacy_envelope': np.stack([v4_features(w,onset) for w in wave]),
        'time_mean': grid.mean(1),
        'raw': grid,
        'flat_same_rank': projected,
        'no_local': h.project(grid,depth=0),
        'hierarchy': observed,
        'root': h.project(grid,rank=0,depth=0),
    }
    summary = dict(audit=h.audit, restored_max_abs=err,seed=SEED,repeat_exact=True,
                   n=[int(m.sum()) for m in (tr,va,te)], metrics={})
    for name,m in candidates.items():
        z = m.reshape(len(grid),-1)
        pred = centroid(z[tr],y[tr],z[te],classes)
        true = y[te]
        for row,label in zip(np.array(rows)[te],pred):
            row[name] = str(label)
        metrics = dict(correct=int(sum(pred==true)),accuracy=float((pred==true).mean()),
                       speaker_p=blocked_null(pred,true,groups('speaker'),classes),
                       group_p=blocked_null(pred,true,groups('group'),classes),
                       by_class={k:float((pred[true==k]==k).mean()) for k in classes})
        if m.shape==grid.shape:
            metrics['relative_sse'] = energy(m[te]-grid[te])/energy(grid[te]-mean)
        if onset:
            for pair in ('lr','mw'):
                sel = np.isin(true,list(pair))
                p = centroid(z[tr],y[tr],z[te][sel],list(pair))
                metrics[pair] = float((p==true[sel]).mean())
                for row,label in zip(np.array(rows)[te][sel],p):
                    row[name+'_pair'] = str(label)
        summary['metrics'][name] = metrics
    # Controls are projected training means. No validation/test audio in the bank.
    # The training archive excludes the held-out set. Refit directly from grids.
    np.savez_compressed(out/(task+'_train.npz'),x=x,dev=v,y=y[tr])
    np.savez_compressed(out/(task+'_test.npz'),x=grid[te],y=y[te])
    return means(h,x,y[tr]),summary,grid[te],np.array(rows)[te]


def render_check(bank,external,rows):
    """Count identical signals and compare acoustic directions with independent speech."""
    y = np.array([r['label'] for r in rows])
    result = []
    for variant,controller in [('v4',None),('learned',bank)]:
        synth = HASASingingEngine(learned_voice=controller,numpy_inference=True)
        for a,b in [('l','r'),('m','w'),('l','m'),('s','sh')]:
            # No melody. Each item is a separate sustained syllable.
            for midi in (48,64,76):
                for seed in (1,2027,12053):
                    sig = [synth.synthesize_note(midi,.50,lyric=c+'a',seed=seed)[0] for c in (a,b)]
                    if not np.isfinite(sig).all():
                        raise ValueError("invalid waveform")
                    rms = float(np.sqrt(np.mean((sig[0]-sig[1])**2)))
                    row = dict(variant=variant,pair=a+'_'+b,pitch=midi,seed=seed,
                               equal=bool(np.array_equal(*sig)),rms_difference=rms)
                    if a in y and b in y:
                        u,w = [frames(resample_poly(s,160,441),True) for s in sig]
                        diff = external[y==a]-external[y==b]
                        assert [r['group'] for r in rows[y==a]]==[r['group'] for r in rows[y==b]]
                        if rms>0:
                            cos = (diff*(u-w)).sum((1,2))/np.maximum(
                                np.linalg.norm(diff,axis=(1,2))*np.linalg.norm(u-w),1e-12)
                            row['external_cosines'] = cos.tolist()
                            row['positive'] = int(sum(cos>0))
                    result.append(row)
    return result


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    report = dict(atlas=box_atlas(root,extract_pitch_free_log_env_48))
    if report['atlas']['equal']!=288:
        raise AssertionError('v4 provenance changed')
    models = {}
    for task in ('vowel','onset'):
        rows = prepare(root,task)
        models[task],report[task],held,meta = fit_task(root,task,rows,out)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out/(task+'.tsv')).open('w') as f:
            w = csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(task,report[task]['n'],flush=True)
        save_json(out/'metrics.json',report)
    Controls.ground(models['onset'],models['vowel']).save(out/'bank.json')
    render = render_check(Controls.load(out/'bank.json'),held,meta)
    save_json(out/'paired.json',render)
    for task in models:
        a = report[task]['audit']
        print(task, a['frame_rank'],a['rank'],a['splits'])
        for n,r in report[task]['metrics'].items():
            print(n, {k:round(v,4) for k,v in r.items() if k!='by_class'})
    for name in ['v4','learned']:
        for pair in ['l_r','m_w','l_m','s_sh']:
            r = [q for q in render if q['pair']==pair and q['variant']==name]
            vals = [c for q in r for c in q.get('external_cosines',[])]
            print(name,pair,'equal',sum(q['equal'] for q in r),'of',len(r),
                  'proxy cosine',np.mean(vals) if vals else 'n/a')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.data,args.out)
