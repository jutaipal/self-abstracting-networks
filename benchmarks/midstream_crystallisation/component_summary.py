"""Summarise complete runs, preserving world-level pairing."""
import csv
from pathlib import Path
import numpy as np
from component import STEPS, FIELDS

STAGES = dict(components=(74101,24),separated=(75101,32),shrinkage=(76101,32))
KINDS = ['weak','signal','null','perm']
COMPARISONS = {
    'components': [('local',a) for a in ('base','strict','pull','matched','global_scale','scrambled','svd_local')],
    'separated': [('local',a) for a in ('base','pull','matched','global_scale')]
                 + [('split_local',a) for a in ('local','split','split_matched','split_scrambled')],
    'shrinkage': [('sparse_local',a) for a in ('base','local','pull','sparse_pull','sparse_svd_local','sparse_global_scale','sparse_wrong_local')]
                 + [('sparse_pull',a) for a in ('pull','sparse_init','sparse_svd')]
}


def emit(writer,*args):
    writer.writerow([f'{v:.7g}' if isinstance(v,float) else v for v in args])


def summarise():
    with open('component_means.tsv','w') as mf, open('component_pairs.tsv','w') as pf:
        mw,pw = [csv.writer(f,delimiter='\t',lineterminator='\n') for f in (mf,pf)]
        mw.writerow(['stage','kind','step','arm',*FIELDS[3:]])
        pw.writerow('stage kind step arm reference metric n delta lo hi wins ties'.split())
        for stage,(first,count) in STAGES.items():
            for kind in KINDS:
                with (Path(stage)/(kind+'.tsv')).open() as f:
                    rows = list(csv.DictReader(f,delimiter='\t'))
                arms = sorted(set(r['arm'] for r in rows))
                data = {(int(r['seed']),int(r['step']),r['arm']):r for r in rows}
                assert len(rows) == len(data) == len(arms)*count*len(STEPS)
                for t in STEPS:
                    def vector(a,k):
                        fields = [data[s,t,a][k] for s in range(first,first+count)]
                        return np.array([float(x) if x!='NA' else np.nan for x in fields])
                    for arm in arms:
                        emit(mw,stage,kind,t,arm,*(np.nanmean(vector(arm,k)) for k in FIELDS[3:]))
                        if t==214 and arm.startswith('sparse_'):
                            for k in FIELDS[3:]:
                                np.testing.assert_array_equal(vector(arm,k),vector(arm[7:],k))
                    if t not in (316,1000):
                        continue
                    for a,b in COMPARISONS[stage]:
                        for k in ('all','rare','novel','spurious'):
                            d = vector(a,k)-vector(b,k)
                            d = d[np.isfinite(d)]
                            ix = np.random.default_rng(81063).integers(len(d),size=(10000,len(d)))
                            lo,hi = np.quantile(d[ix].mean(1),[.025,.975])
                            emit(pw,stage,kind,t,a,b,k,len(d),d.mean(),lo,hi,(d<0).sum(),(d==0).sum())


if __name__ == '__main__':
    summarise()
