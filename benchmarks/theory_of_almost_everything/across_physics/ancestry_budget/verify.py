"""Independent stream walk, with no FASTA, alignments, labels, training data or director state."""
import hashlib,struct,sys
from pathlib import Path
from measure import decode,HEADER,IDX,REF
from columns import read

SCHEMA={'insect':(4096,624),'plant':(147,1398),'yeast':(8,127026),
        'ENm001':(10,0),'ENm002':(10,0)}
def walk(name,columns):
    data=Path(name+'.arc').read_bytes()
    count,width=SCHEMA[name]
    prior=[]
    digest=hashlib.sha256()
    pos=n=0
    for i in range(count):
        off=pos
        if columns:
            off+=2+struct.unpack_from('<H',data,pos)[0]
        mode,size,nb=HEADER.unpack_from(data,off)
        end=off+HEADER.size+IDX.size*(mode in REF)+nb
        packet=data[pos:end]
        if columns:
            s,_,p=read(packet,width,prior)
        else:
            s=p=decode(packet,prior)
        assert len(s)==size
        digest.update(struct.pack('<I',size)+s)
        prior.append(p)
        n+=size
        pos=end
    assert pos==len(data)
    print(name,count,n,len(data),hashlib.sha256(data).hexdigest(),digest.hexdigest(),sep='\t')

if __name__=='__main__':
    columns=sys.argv[1]=='columns'
    for name,(_,w) in SCHEMA.items():
        if bool(w)==columns: walk(name,columns)
