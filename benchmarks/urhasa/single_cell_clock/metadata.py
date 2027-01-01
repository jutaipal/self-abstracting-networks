"""Check every barcode against the matrix column file. No expression loaded."""
from pathlib import Path
import sys,gzip
import numpy as np
import pandas as pd

out=Path(sys.argv[1])
p=out/'sciPlex3_pData.txt.gz'
with gzip.open(p,'rt') as f:
    header=['row']+f.readline().strip().replace('"','').split()
keep=['row','cell','sample','n.umi','treatment','product_name','dose','time_point','replicate','cell_type','culture_plate','Combo']
a=pd.read_csv(p,sep=' ',names=header,skiprows=1,usecols=keep,low_memory=False)
c=pd.read_csv(out/'cell.txt.gz',sep='\t',header=None,names=['id','sample'])
assert len(c)==len(a)==799317
assert (c.id==a.cell).all() and (c['sample']==a['sample']).all() and (a.row==a.cell).all()
assert not a.duplicated(['cell','sample']).any()
z=a.loc[a.cell_type=='A549'].dropna(subset=['dose','time_point','treatment','replicate']).copy()
z['dose']=z.dose.astype(int)
z['time_point']=z.time_point.astype(int)
assert set(z.time_point)=={24,72} and set(z.dose)=={0,10,100,1000,10000}
assert (z.treatment.eq("S0000")==z.dose.eq(0)).all()
drugs=sorted(set(z.loc[z.time_point==72,'treatment'])-{'S0000'})
assert len(drugs)==47 and set(drugs)<=set(z.loc[z.time_point==24,'treatment'])
z=z[z.treatment.isin(['S0000']+drugs)]
cols=['treatment','product_name','time_point','dose','replicate']
g=z.groupby(cols,sort=True)
m=g.agg(n=('cell','size'),wells=('Combo','nunique'),plates=('culture_plate','nunique'),reported_umi=('n.umi','sum')).reset_index()
codes=np.zeros(len(a),np.int32)
codes[z.index]=g.ngroup().to_numpy()+1
assert np.array_equal(np.bincount(codes)[1:],m.n)
genes=pd.read_csv(out/'gene.txt.gz',sep=' ',dtype=str,keep_default_na=False)
assert len(genes)==110983 and genes.id.is_unique
human=genes.id.str.startswith('ENSG')
assert human.sum()==58347
idx=np.zeros(len(genes),np.int32)
idx[human]=np.arange(1,human.sum()+1)
np.savetxt(out/'groups.txt',codes,fmt='%d')
np.savetxt(out/'genes.txt',idx,fmt='%d')
genes[human].to_csv(out/'human.tsv',sep='\t',index=False)
m.to_csv(out/'metadata.tsv',sep='\t',index=False)
for n in [1,5,20]:
    kept=m.query("dose>0 and n>=@n").groupby('treatment').size()
    ok=kept[kept==16].index
    print('minimum',n,'of 47',len(ok),'treated cells',m[m.treatment.isin(ok)].n.sum())
print('blocks',len(m),'controls',m.loc[m.dose==0,'n'].sum(),'duplicate treated wells',sum(m.loc[m.dose>0,'wells']>1))
