"""Build an anonymous graph and keep its private lookup table separate."""
import sys,hashlib,json
from pathlib import Path
import pandas as pd,numpy as np,pyarrow as pa

def prepare(folder,dest):
    dest.mkdir(exist_ok=True)
    for path,md5 in [('body-ann.feather','f48c3143f0e8920fa1b4799c9ae51c8c'),('weights.feather','041906b37b2c3f51267547a7c6d5cca7')]:
        with (folder/path).open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==md5
    index=pd.Index(np.random.default_rng(270702).permutation(pd.read_feather(folder/'body-ann.feather',columns=['bodyId']).bodyId))
    assert index.is_unique
    np.save(dest/'lookup.npy',index.to_numpy())
    parts=[];n=0;strong=0
    with pa.memory_map(str(folder/'weights.feather'),'r') as fh:
        db=pa.ipc.open_file(fh)
        for j in range(db.num_record_batches):
            t=db.get_batch(j);n+=t.num_rows
            i,k,w=[c.to_numpy() for c in t.columns]
            sel=(w>=5)&(i!=k)
            a,b=index.get_indexer(i[sel]),index.get_indexer(k[sel])
            good=(a>=0)&(b>=0);strong+=len(a)
            parts.append(np.stack((a[good],b[good],w[sel][good]),axis=0).astype('int32'))
    e=np.concatenate(parts,axis=1)
    # Sort by randomised node index, stripping original row order.
    e=e[:,np.lexsort((e[1],e[0]))]
    np.savez(dest/'edges.npz',i=e[0],j=e[1],w=e[2],n=len(index))
    print(dict(total=n,nonself_ge5=strong,both_retained=e.shape[1],nodes=len(index)))
    b=pd.read_feather(folder/'body-ann.feather',columns=['bodyId','superclass','class','subclass']).set_index('bodyId').loc[index]
    source=(b.superclass.eq('visual_projection')|b['class'].str.startswith('mechanosensory',na=False))
    target=b.superclass.eq('vnc_motor')&b.subclass.eq('wm')
    np.savez(dest/'ports.npz',source=source.to_numpy(bool),target=target.to_numpy(bool))
if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
