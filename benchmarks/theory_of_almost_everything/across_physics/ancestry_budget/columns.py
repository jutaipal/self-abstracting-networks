"""Post hoc test of explicitly buying aligned columns. Use the original frozen rules."""
import hashlib, json, struct, sys, zlib
from pathlib import Path
import numpy as np
from panels import panels, clean
from measure import encode, decode, REF, NON, HEADER, IDX, SEED
from direct import OUT, fit, score, win, totals, write, MODES

def mask_bytes(g):
    # Width fixed by panel. Raw DEFLATE on the packed availability mask.
    if g.all(): return b'\0\0'
    stream=zlib.compressobj(level=9,wbits=-15)
    m=stream.compress(np.packbits(g).tobytes())+stream.flush()
    return struct.pack('<H',len(m))+m

def read_mask(msg,width):
    length,=struct.unpack_from('<H',msg)
    if length==0: return np.ones(width,dtype=bool),msg[2:]
    raw=zlib.decompress(msg[2:2+length],wbits=-15)
    return np.unpackbits(np.frombuffer(raw,dtype='u1'),count=width).astype(bool),msg[2+length:]

def refs(prior,g,j):
    if j<0: return []
    return [b'']*j+[prior[j][g].tobytes()]

def read(msg,width,prior):
    g,packet=read_mask(msg,width)
    j=IDX.unpack_from(packet,HEADER.size)[0] if packet[0] in REF else -1
    s=decode(packet,refs(prior,g,j))
    col=np.zeros(width,dtype='u1')
    col[g]=np.frombuffer(s,dtype='u1')
    return s,g,col

def run():
    OUT.mkdir(exist_ok=True)
    # Only the development folds of the original unaligned experiment train the director.
    train=[json.loads(t) for t in open(sys.argv[1])]
    for r in train:
        r['standalone']=win(r,NON)
        r['base']=win(r,[r['standalone'],3]) if r['parent']>=0 else r['standalone']
    directors=fit(train)
    rng=np.random.default_rng(SEED)
    details=[]
    sums=[]
    for name,group,items in panels():
        if group=='mammal': break
        for condition in ('observed','shuffle'):
            prior=[]
            h=hashlib.sha256()
            rs=[]
            mask_cost=0
            streamed=bytearray()
            for i,(label,raw,j) in enumerate(items):
                g=np.isin(np.frombuffer(raw.upper(),dtype='u1'),list(b'ACGT'))
                s=clean(raw)
                if condition=='shuffle':
                    s=rng.permutation(np.frombuffer(s,dtype='u1')).tobytes()
                side=mask_bytes(g)
                mask_cost+=len(side)
                parent=refs(prior,g,j)
                r=dict(i=i,original=len(raw),n=len(s),digest=hashlib.sha256(s).hexdigest(),
                       sizes=[None]*8,stats=None,parent=j)
                packets={}
                for m in range(8):
                    if j<0 and m in REF: continue
                    pkt,st=encode(s,parent,j,m)
                    if m==3: r['stats']=st
                    packets[m]=side+pkt
                    assert read(packets[m],len(g),prior)[0]==s
                    r['sizes'][m]=len(pkt)
                r['standalone']=win(r,NON)
                r['base']=win(r,[r['standalone'],3]) if j>=0 else r['standalone']
                score(r,directors[group])
                packet=packets[r['hasa']]
                actual,mask,aligned=read(packet,len(g),prior)
                assert np.array_equal(mask,g) and actual==s
                prior.append(aligned)
                h.update(packet)
                streamed.extend(packet)
                r['sizes']=[None if n is None else n+len(side) for n in r['sizes']]
                rs.append(r)
                details.append(dict(panel=name,condition=condition,i=i,mask_bytes=len(side),
                    **dict(zip(MODES,r['sizes'])),propose=r['propose'],chosen=r['hasa']))
            if name!='genera' and condition=='observed':
                Path(name+'.arc').write_bytes(streamed)
            sums.append(dict(**totals(name,condition,rs),mask_bytes=mask_cost,arc_sha256=h.hexdigest()))
            print(name,condition,sums[-1]['hasa_bpb'],flush=True)
    write(OUT/'columns.tsv',sums)
    write(OUT/'column_records.tsv.gz',details)

if __name__=='__main__': run()
