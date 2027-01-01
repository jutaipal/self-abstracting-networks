"""Frozen public panels. Return ACGT-only sequences as bytes in 0..3."""
from pathlib import Path
import csv, gzip, hashlib, lzma, re, tarfile
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/'inputs'
DNA = bytes.maketrans(b'ACGT',bytes(range(4)))

def check_inputs():
    for s in csv.DictReader((HERE/'sources.tsv').open(), delimiter='\t'):
        raw = (DATA/s['name']).read_bytes()
        assert len(raw)==int(s['bytes']) and hashlib.sha256(raw).hexdigest()==s['sha256'],s['name']

def clean(s):
    return re.sub(b'[^ACGT]+',b'',s.upper()).translate(DNA)

def tip_tree(text):
    # Specialised for the two pinned, length-annotated Newicks. Node 0 is a sentinel.
    parent, edge, leaves, stack = [-1], [0.], [], [0]
    for t in re.findall(r'[(,);]|[^(),;]+',text.strip()):
        if t==')':
            node=stack.pop()
        elif t.startswith(':'):
            edge[node]=float(t[1:])
        elif t=='(':
            stack.append(len(parent))
            parent.append(stack[-2])
            edge.append(0.)
        elif t not in (',',';'):
            name, length=t.split(':')
            leaves.append((name,len(parent)))
            parent.append(stack[-1])
            edge.append(float(length))
    assert stack==[0] and min(edge)>=0
    return parent,edge,leaves

def ordered(tree,seqs,indices,unique=False):
    parent,edge,leaves=tree
    assert {n for n,_ in leaves}==set(seqs) and len(leaves)==len(seqs)
    best,seen,panel={},set(),[]
    for z in indices:
        name,u=leaves[z]
        label=name.split('_')[0]
        if unique and label in seen:
            continue
        seen.add(label)
        dist=0.
        path=[]
        candidates=[(float('inf'),-1)]
        while u:
            path.append((u,dist))
            if u in best:
                d,j=best[u]
                candidates.append((dist+d,j))
            dist+=edge[u]
            u=parent[u]
        # Every earlier tip has an LCA here. Higher ancestors only overestimate distance.
        for u,d in path:
            best[u]=min(best.get(u,(float('inf'),-1)),(d,len(panel)))
        panel.append((name,seqs[name],min(candidates)[1]))
    return panel

def fasta(name):
    p=DATA/name
    raw=gzip.open(p,'rb').read() if name.endswith('.gz') else p.read_bytes()
    return b''.join(x.strip() for x in raw.splitlines() if not x.startswith(b'>'))

def yeast():
    # Direct XDR reader for this hash only. Verify all 8 pattern arrays,
    # independent frequency vector, site indices and the symbol levels.
    a=lzma.open(DATA/'yeast.RData').read()
    def vec(start,n=8899):
        return np.frombuffer(a,dtype='>i4',count=n,offset=start)
    arr=np.stack([vec(56+i*(8899*4+8)) for i in range(8)])
    idx=vec(320775,127026)
    assert idx.min()==1 and idx.max()==8899
    assert np.array_equal(np.bincount(idx)[1:],vec(285078))
    assert set(np.unique(arr))=={1,2,3,4,8,16}
    names='Scer Spar Smik Skud Sbay Scas Sklu Calb'.split()
    assert re.findall(rb'\x00\x00\x00\x04([A-Z][a-z]{3})',a[284892:285064])==[n.encode() for n in names]
    levels=b'ACGTUMRWSYKVHDBN?-'
    assert b''.join(re.findall(rb'\x00\x00\x00\x01([a-z?-])',a[1338834:])).upper().startswith(levels)
    seqs=np.frombuffer(levels,dtype='u1')[arr[:,idx-1]-1]
    return [(x,s.tobytes(),j) for x,s,j in zip(names,seqs,[-1,0,1,2,3,4,5,6])]

def panels():
    check_inputs()
    with tarfile.open(DATA/'insects.tar.xz') as tf:
        f=tf.extractfile(tf.next()).read().splitlines()
    seqs={x[1:].decode():y for x,y in zip(f[::2],f[1::2])}
    assert len(seqs)==53596 and set(map(len,seqs.values()))=={624}
    tree=tip_tree((DATA/'insects.nwk').read_text())
    # Skip the crustacean outgroup. Avoid sampling only a single clade.
    subset=[int(t+i) for t in np.linspace(1,len(seqs)-64,64,dtype=int) for i in range(64)]
    yield 'insect','insect',ordered(tree,seqs,subset)
    yield 'genera','insect',ordered(tree,seqs,subset,True)
    p=(DATA/'plants.nex').read_text()
    plants={s:d.encode() for s,d in re.findall(r"'([^']+)'\s+(\S+)",p.split("MATRIX")[1].split(";")[0])}
    assert len(plants)==483 and set(map(len,plants.values()))=={1398}
    tree=tip_tree(p.split('TREE tree = ')[1].split(';')[0])
    yield 'plant','plant',ordered(tree,plants,range(483),True)
    yield 'yeast','yeast',yeast()
    mammals='human chimp macaque baboon marmoset mouse rat dog cow armadillo'.split()
    for region in ['ENm001','ENm002']:
        yield region,'mammal',[(x,fasta(f'{x}.{region}.fa'),j) for x,j in
                               zip(mammals,[-1,0,0,2,2,0,5,0,7,0])]
    yield 'strains','yeast',[(x,fasta(x+'.fa.gz'),i-1) for i,x in enumerate(['S288C','SK1'])]

if __name__=='__main__':
    for label,group,panel in panels():
        print(label,len(panel),sum(len(clean(s)) for _,s,_ in panel))
