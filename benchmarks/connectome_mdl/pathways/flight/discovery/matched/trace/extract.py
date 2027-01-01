"""Stream the male CNS synapse table. Retain all DN partners and all inputs to 12 motor neurons."""
import pandas as pd, numpy as np, pyarrow as pa, hashlib, sys
from pathlib import Path
from inspect_flight import PAIR
from inputs import save

def check(file,digest):
    with file.open('rb') as fh:assert hashlib.file_digest(fh,'md5').hexdigest()==digest,file
def prepare(folder):
    check(folder/'body-ann.feather','f48c3143f0e8920fa1b4799c9ae51c8c')
    check(folder/'weights.feather','041906b37b2c3f51267547a7c6d5cca7')
    b=pd.read_feather(folder/'body-ann.feather',columns=['bodyId','type','instance','superclass','somaSide','mancType','synonyms','flywireType'])
    assert b.bodyId.is_unique
    dn=b[b.superclass=='descending_neuron'].bodyId.to_numpy()
    mn=np.array(sum(PAIR.values(),[]))
    assert set(b.loc[b.bodyId.isin(mn),'type'])=={k+' MN' for k in PAIR}
    ind=np.zeros(max(dn.max(),mn.max())+1,np.uint8)
    ind[dn]=1;ind[mn]=2
    parts=[];n=0
    with pa.memory_map(str(folder/'weights.feather'),'r') as f:
        db=pa.ipc.open_file(f)
        for j in range(db.num_record_batches):
            t=db.get_batch(j); n+=t.num_rows
            i,k,w=[c.to_numpy() for c in t.columns]
            assert min(i.min(),k.min())>=0 and w.min()>0
            sel=(ind[np.minimum(i,len(ind)-1)]==1)&(i<len(ind)) | ((ind[np.minimum(k,len(ind)-1)]>0)&(k<len(ind)))
            if sel.any():parts.append(np.column_stack((i[sel],k[sel],w[sel])))
    a=pd.DataFrame(np.vstack(parts),columns=['pre','post','n'])
    assert not a.duplicated(['pre','post']).any()
    a.to_parquet(folder/'edges.parquet',index=False)
    save(folder/'scan.json',dict(rows=n,retained=len(a),descending=len(dn),annotations=len(b)))
    print((folder/'scan.json').read_text())
if __name__=='__main__':prepare(Path(sys.argv[1]))
