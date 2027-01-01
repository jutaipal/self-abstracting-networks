"""Export the actual native calls and port lists, with no need for SAN at read time."""
from pathlib import Path
import gzip,json,sys,shutil
from hierarchy import read,_read_blocks
from maps import get, get_terms

def row(n):
    if n.op=='var':return ['var',n.var_idx]
    if n.op=='const':
        assert n.coeff.q==1
        return ['const',n.coeff.p]
    if n.op=='call':return ['call',n.var_idx,*n.inputs]
    assert n.op in ('mul','add')
    return [n.op,*n.inputs]

def export(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    shutil.copyfile('model.py',dest/'model.py')
    for tag in ('worm','gap','fly','all'):
        ids,w,a,models=get(folder,tag)
        for mode in (['selected','mixed'] if tag=='worm' else ['selected']):
            name=tag if mode=='selected' else tag+'_mixed'
            d=read(Path('stats')/(tag+'_'+mode+'.hier.json.gz'))
            assert d['ids']==list(ids)
            d.update(classes=a, terms=list(get_terms(models[mode])),
                     incoming=[[[i,int(col[i])] for i in col.nonzero()[0].tolist()] for col in w.T])
            d['blocks']=[[[b.root_id,[row(n) for n in b.nodes]] for b in _read_blocks(code)]
                         for code in d.pop('bodies')]
            (dest/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(d,separators=(',',':')).encode(),mtime=0))
if __name__=='__main__':export(Path(sys.argv[1]),Path(sys.argv[2]))
