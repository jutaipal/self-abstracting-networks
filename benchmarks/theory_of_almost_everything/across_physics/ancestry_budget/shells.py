"""A finite family whose worst-case code can be bounded without fitting a predictor."""
from math import comb, fsum, log2
import numpy as np
from panels import panels
from direct import OUT,write

def run():
    detail=[]
    totals=[]
    for label,_,panel in panels():
        if label.startswith('ENm'): break
        # Keep coordinate masks as side information in the conditional calculation.
        # The separate construction below charges a rank for every mask.
        letters=[np.frombuffer(s.upper(),dtype='u1') for _,s,_ in panel]
        good=[np.isin(x,list(b'ACGT')) for x in letters]
        assert len(set(map(len,letters)))==1
        h=[]
        for i,(_,_,j) in enumerate(panel):
            g=good[i]
            length=len(g)
            n=int(g.sum())
            overlap=g & good[j] if j>=0 else np.zeros_like(g)
            m=int(overlap.sum())
            d=int(((letters[i]!=letters[j]) & overlap).sum()) if j>=0 else 0
            count=(comb(m,d)*3**d) << (2*(n-m))
            h.append(log2(count))
            detail.append(dict(panel=label,i=i,parent=j,n=n,m=m,d=d,
                floor_bits=count.bit_length()-1,rank_bits=(count-1).bit_length(),
                # u32 length, combinatorial mask, u16 parent for nonroots,
                # d in [0,m], then rank within the corresponding shell.
                side_bits=32+(comb(length,n)-1).bit_length()+(16 if j>=0 else 0)+m.bit_length()))
        rs=detail[-len(panel):]
        bp=sum(r['n'] for r in rs)
        lo=sum(r['floor_bits'] for r in rs)
        hi=sum(r['rank_bits'] for r in rs)
        overhead=sum(r['side_bits'] for r in rs)
        assert lo<=fsum(h)<=hi and hi-lo<=len(rs)
        totals.append(dict(panel=label,bp=bp,overlap=sum(r['m'] for r in rs),
            differences=sum(r['d'] for r in rs),floor_bits=lo,rank_bits=hi,side_bits=overhead,
            uniform_entropy_bpb=round(fsum(h)/bp,8),charged_rank_bpb=round((hi+overhead)/bp,8),
            replay_seed_lower_bits_worst_case=max(0,lo-203)))
    write(OUT/'shells.tsv',totals)
    write(OUT/'shell_records.tsv.gz',detail)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    run()
