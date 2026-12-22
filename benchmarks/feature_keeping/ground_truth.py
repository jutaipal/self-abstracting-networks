"""Usage: python ground_truth.py sahu_r011/a_signal.seq demo_train.txt output"""
from collections import Counter
from pathlib import Path
import hashlib,sys,json
import numpy as np
import tss_motif as tm

def rc(s): return s.translate(str.maketrans('ACGT','TGCA'))[::-1]
def canon(s): return min(s,rc(s))
def raw(path,tag):
    digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest!={'sahu':'ebc4853cc4fe55f2d27072678c0bd8183dc88ce13ff0cf85dc75231860fe46b1',
                'dream':'277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede'}[tag]:
        raise ValueError('Expected original discovery/demo file')
    seq=[]
    for row in Path(path).read_text().splitlines():
        s=row.split()[0]
        if tag=='dream':
            if not s.startswith('TGCATTTTTTTCACATC') or not s.endswith('GGTTACGGCTGTT'): continue
            s=s[17:-13]
        if len(s)==80 and set(s)<=set('ACGT'): seq.append(s)
    return seq

def run(tag,path,root):
    seq=raw(path,tag)
    ids=np.array([int(hashlib.sha256(canon(s).encode()).hexdigest(),16)%10 for s in seq])
    train=ids<6
    # Fixed exact words are transparent test features, not inferred causal sites.
    words=[]
    for width in [5,7]:
        hist=Counter(canon(s[i:i+width]) for s,t in zip(seq,train) if t for i in range(81-width))
        pool=sorted(hist,key=lambda w:(hist[w],w))
        words.extend(pool[j] for j in np.linspace(0,len(pool)-1,6 if width==5 else 42,dtype=int))
    mats=[np.eye(4)[['ACGT'.index(c) for c in word]].T*100 for word in words]
    # Count overlaps on both strands as separate positions.
    mapping={k:j for j,w in enumerate(words) for k in (w,rc(w))}
    def sites(strings):
        out=[]
        for i,s in enumerate(strings):
            for width in (5,7):
                for pos in range(81-width):
                    w=s[pos:pos+width]
                    if w in mapping: out.append((i,mapping[w],pos,int(w!=words[mapping[w]])))
        return np.array(out)
    original=sites(seq)
    X=np.zeros((len(seq),len(words)),int)
    np.add.at(X,tuple(original[:,:2].T),1)
    g=np.random.default_rng(68211)
    beta=g.permutation(np.r_[12/np.arange(1,33)**.8,np.zeros(16)])*g.choice([-1,1],48)
    clean=X@beta
    noise=g.normal(size=len(seq))
    # Fit only on discovery reads. Same retained positions and response across redraws.
    table=np.ones((4,4))
    for s,t in zip(seq,train):
        if t:
            v=np.array(['ACGT'.index(c) for c in s])
            np.add.at(table,(v[:-1],v[1:]),1)
    summary=dict(source=tag,reads=len(seq),sites=len(original),unique_features=len(words),
                 min_count=int(X.sum(0).min()),max_count=int(X.sum(0).max()))
    for model,bg in [('uniform',np.ones(4)),('markov',table)]:
        k=tm.keep_features(seq,mats,background=bg,threshold='fixed',pvalue=3.5,
                           rescan=True,max_attempts=500,seed=68212,threads=2)
        kept=k['sequences']
        if np.any(k['limit_reached']): raise ValueError('redraw limit')
        assert np.array_equal(original,sites(kept))
        seen={}
        for i,(s,t) in enumerate(zip(seq,kept)):
            group=0 if ids[i]<6 else 1 if ids[i]<8 else 2
            for w in (s,t):
                if seen.setdefault(canon(w),group)!=group: raise ValueError('cross-split repeat')
        summary[model+'_changed']=sum(a!=b for a,b in zip(seq,kept))
        np.savez_compressed(root/f'{tag}_{model}.npz',sequence=kept,words=words,sites=original,
                            count=X,beta=beta,clean=clean,y=clean+noise,split=ids)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    folder=Path(sys.argv[3])
    folder.mkdir(parents=True,exist_ok=True)
    for tag,path in zip(['sahu','dream'],sys.argv[1:3]): run(tag,path,folder)
