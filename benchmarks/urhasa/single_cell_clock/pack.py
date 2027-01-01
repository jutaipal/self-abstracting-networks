"""Compress sufficient statistics for a quick replay. Every panel is chosen with source vehicles only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

p=Path(sys.argv[1])
out=Path(sys.argv[2])
m=pd.read_csv(p/'metadata.tsv',sep='\t')
g=pd.read_csv(p/'human.tsv',sep='\t',keep_default_na=False)
s=np.fromfile(p/'counts.u32',np.uint32).reshape(len(m),len(g))
h=np.fromfile(p/'detect.u32',np.uint32).reshape(s.shape)
raw=np.fromfile(p/'whole.u64',np.uint64)
assert np.all(h.max(axis=1)<=m.n) and np.all(h<=s)
m['human_umi']=s.sum(1)
m['all_umi']=raw
assert (m.human_umi<=raw).all() and (m.human_umi>0).all()
print('max delta to annotation, human/all',abs(m.reported_umi-m.human_umi.astype(float)).max(),
      abs(m.reported_umi-raw.astype(float)).max())
print('human fraction range', (m.human_umi/raw).min(),(m.human_umi/raw).max())
# Write each admissible source panel in advance. The model cannot use the union to rank genes.
allow=~g.gene_short_name.str.startswith(('MT-','RPL','RPS')).to_numpy()
def panel(v):
    rank=s[v].sum(0,dtype=np.int64)
    rank[~allow]=-1
    return np.argsort(-rank,kind='stable')[:256]
panels={f'p{r}_{t}':panel((m.replicate.eq("rep"+str(r)) & (m.dose==0) &
              (m.time_point.isin([24,72]) if not t else m.time_point.eq(t))).to_numpy())
        for r in (1,2) for t in (0,24,72)}
genes=np.unique(np.concatenate(list(panels.values())))
print('panel union',len(genes))
out.mkdir(parents=True,exist_ok=True)
g.iloc[genes].to_csv(out/'genes.tsv',sep='\t',index=False)
m.to_csv(out/'blocks.tsv',sep='\t',index=False)
arrays={k:np.searchsorted(genes,v).astype('<i4') for k,v in panels.items()}
np.savez_compressed(out/'panel.npz',umi=s[:,genes].astype('<u4'),
                    detect=h[:,genes].astype('<u4'),**arrays)
