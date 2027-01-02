"""Rebuild the direct contact export from scratch and verify independent blind checks."""
from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd
from inspect_flight import PAIR
from inputs import save
from acquire import files
root,out=map(Path,sys.argv[1:])
b=pd.read_feather(root/'body-ann.feather',columns=['bodyId','somaSide','superclass','type']).set_index('bodyId')
f=pd.read_parquet(root/'edges.parquet')
group=b.type.str.split('_').str[0]
labels=['DNa10','DNa15','DNb01','DNg02','DNp03','DNp20']
cells=group.index[(b.superclass=='descending_neuron')&group.isin(labels)]
lookup={j:k for k,v in PAIR.items() for j in v}
e=f.loc[f.pre.isin(cells)&f.post.isin(lookup)].copy()
e=e.assign(motor=e.post.map(lookup),sender=e.pre.map(b.type),source_side=e.pre.map(b.somaSide),
           motor_side=e.post.map(b.somaSide),branch=e.pre.map(group))
e.to_csv(out/'direct.csv',index=False)
q=pd.read_csv(out/'survey.csv')
assert len(q)==1314 and q.bodyId.is_unique
assert set(q.nlargest(2,'i2L').bodyId)=={10379,523329}
assert set(q.nlargest(2,'i2R').bodyId)=={10379,523329}
p=json.loads((out/'interventions.json').read_text())
assert np.array_equal(np.array(p['direct_B']).sum(axis=1),[100,117,118,130,335,334])
assert np.array_equal(np.array(p['direct_A']).sum(axis=0),[203,223,125,127])
raw=f[f.pre.isin(p['pre'])&f.post.isin(p['paths'])]
reconstructed=raw.pivot(index='post',columns='pre',values='n').reindex(
    index=p['paths'],columns=p['pre']).fillna(0).values
assert np.array_equal(reconstructed,p['direct_A'])
assert len(raw)==np.count_nonzero(reconstructed)
grouped=raw.groupby('pre').n.sum().reindex(p['pre']).values
assert np.array_equal(grouped,np.array(p['direct_A']).sum(0))
assert grouped[2:].sum()==237+15
assert np.all(np.array(p['direct_B'])[4:,2:]==0)
assert len(pd.read_csv(out/'blind.csv'))==54
assert len(pd.read_csv(out/'motor_sessions.csv'))==23
save(out.parent/'trace_audit.json',dict(source=files,seeds=[270646,270647,270648,270649,270650,270651],
            results={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()}))
