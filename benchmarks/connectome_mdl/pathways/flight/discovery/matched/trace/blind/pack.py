from pathlib import Path
import sys,json,gzip,hashlib
import numpy as np
def pack(scores,out):
    z=np.load(scores/'retrieval.npz');h=np.load(scores/'secondary.npz')
    np.savez_compressed(out/'first.npz',outputs=z['outputs'].astype('int32'),top=z['top'][:,:20],val=z['val'],test=z['test'])
    np.savez_compressed(out/'second.npz',units=h['units'],top=h['top'][:,:20])
    rows=b''.join(p.stem.encode()+b'\t'+line+b'\n' for p in sorted(scores.glob('*.tsv')) for line in p.read_bytes().splitlines())
    (out/'search.tsv.gz').write_bytes(gzip.compress(rows,mtime=0))
    expected=json.loads(Path('audit.json').read_text())['sha256']
    assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in expected.items())
    print(len(expected),'result digests verified')
if __name__=='__main__':pack(*map(Path,sys.argv[1:]))
