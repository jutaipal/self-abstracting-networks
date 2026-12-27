from pathlib import Path
from hashlib import sha256
from scipy.io import loadmat
import numpy as np
import pandas as pd
import io, zipfile, urllib.request
D=Path('../data')
def fetch():
    D.mkdir(exist_ok=True)
    base='https://raw.githubusercontent.com/openworm/VarshneyEtAl2011/3c684013b636d356b133a9bda09fbe27b79b7cbb/'
    for fn,url,digest in [
      ('worm.mat',base+'ConnOrdered_040903.mat','bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38'),
      ('type.mat',base+'NeuronTypeOrdered_040903.mat','5baec9fa9ffad32eec0429c962f5d3e1ebb2da35ce612f91499da1dad5c03c17'),
      ('S1.zip','https://raw.githubusercontent.com/brain-networks/larval-drosophila-connectome/15e065f5c29f08c96ccd64ea8fe0f51510629009/Supplementary-Data-S1.zip','8c1f43809ed5d527ba61b154e377cc21da26383a75eda8aab85ce05607a72a4c')]:
        p=D/fn
        if not p.exists(): p.write_bytes(urllib.request.urlopen(url).read())
        assert sha256(p.read_bytes()).hexdigest()==digest
    with zipfile.ZipFile(D/'S1.zip') as z:
        def csv(f,**kw):return pd.read_csv(z.open('Supplementary-Data-S1/'+f+'.csv'),**kw)
        f=csv('ad_connectivity_matrix',index_col=0)
        f.columns=f.columns.astype(int)
        assert set(f.index)==set(f.columns)
        f=f.loc[:,f.index]
        x=csv('annotations').melt(['celltype'],['left_id','right_id'])
        x=x[x.value!='no pair']
        x.index=x.value.astype(int)
        assert x.index.is_unique
        x=x.reindex(f.index)
        assert x.celltype.isna().sum()==346
        assert f.sum(0).corr(csv('inputs',index_col=0).dendrite_input)>.93
        fly=f.to_numpy(dtype=int)
        lab=np.asarray(x.celltype.fillna('NA').tolist(),dtype=str)
        side=np.asarray(x.variable.fillna('NA').tolist(),dtype=str)
        assert fly[:,lab=='sensory'].sum()==0
    a=loadmat(D/'worm.mat',simplify_cells=True)
    t=loadmat(D/'type.mat',simplify_cells=True)['NeuronType_ordered']
    worm=a['A_init_t_ordered'].toarray().astype(int)
    for name,mat,labels,side in [('fly',fly,lab,side),('worm',worm,np.array([k[2:] for k in t]),np.array([k[1] for k in t]))]:
        np.fill_diagonal(mat,0)
        np.savez(D/(name+'.npz'),mat=mat,labels=labels,side=side)
def circuit(name,level):
    f=np.load(D/(name+'.npz'))
    g=f['labels']
    group={'worm':{'early':['S'],'higher':['I'],'motor':['M'],'inclusiveS':['S','MS','SI'],'inclusiveI':['I','IM','MI']},
    'fly':{'input':['sensory'],'early':['LN','PN','PN-somato'],'higher':['KC','MBIN','MBON','MB-FBN','MB-FFN','CN'],'core':['MBIN','MBON','MB-FBN','MB-FFN','CN'],'relay':['sensory','LN','PN','PN-somato'],'lateral':['LHN']}}
    m=np.isin(g,group[name][level]) if level!='whole' else np.ones(len(g),bool)
    return f['mat'][np.ix_(m,m)],g[m],f['side'][m]
if __name__=='__main__':fetch()
