"""Orient the two right singular vectors, then check laterality on annotated inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys,hashlib
from routes import files
from larva import write
SEED=270305
def run(root,dest):
    p=root/'columns.xlsx'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==files[p.name]
    with np.load(dest/'middle10.npz') as a:
        ix={s:i for i,s in enumerate(a['src'])}
        v=a['right']
    rows=[]
    for side in ['L','R']:
        ol=pd.read_excel(p,sheet_name={'L':1,'R':0}[side])
        for item in ol.to_dict('records'):
            x,y=map(int,item['column'].split('_')[-2:])
            assert item['column'].startswith('ME_'+side+'_col_')
            for receptor in ['R7','R8']:
                s=item[receptor]
                if s in ix:rows.append((int(s),receptor,side,x,y,*v[:,ix[s]]))
    d=pd.DataFrame(rows,columns=['id','cell','side','x','y','common','opponent'])
    assert d.id.is_unique and len(d)==2555
    d.common*=np.sign(d.common.mean())
    d.opponent*=np.sign(d.loc[d.side=='R','opponent'].mean())
    d['aligned']=np.sign(d.opponent)*np.where(d.side=='R',1,-1)>0
    assert (d.common>0).all()
    d.to_csv(dest/'eyes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Nearby cells, both receptors and both optic lobes within a 5 x 5 bin
    # share a single swap. Keep all weights and counts. A spatial sensitivity
    # check for these coordinates, not a test with independent animals.
    blocks=d.groupby([(d.x-1)//5,(d.y-1)//5]).aligned.agg(['sum','size'])
    z=2*blocks['sum']-blocks['size']
    swaps=np.random.default_rng(SEED).choice([-1,1],size=(9999,len(z)))
    agreement=(abs(swaps@z.to_numpy())+len(d))/(2*len(d))
    np.savetxt(dest/'eye_null.tsv.gz.tmp',agreement,fmt='%.8f')
    import gzip
    tmp=dest/'eye_null.tsv.gz.tmp'
    (dest/'eye_null.tsv.gz').write_bytes(gzip.compress(tmp.read_bytes(),mtime=0))
    tmp.unlink()
    r=dict(seed=SEED,aligned=int(d.aligned.sum()),n=len(d),score=d.aligned.mean(),
        cells={p+q:dict(count=len(g),aligned=int(g.aligned.sum())) for (p,q),g in d.groupby(['side','cell'])},
        blocks=len(z),p=(1+int((agreement>=d.aligned.mean()).sum()))/10000,
        null95=np.quantile(agreement,.95),maxnull=agreement.max())
    write(dest/'eyes.json',r);print(r)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
