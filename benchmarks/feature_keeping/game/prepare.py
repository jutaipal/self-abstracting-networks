"""Prepare raw classification and feature-kept classification from a frozen motif bank."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def canon(s): return min(s,s.translate(str.maketrans('ACGT','TGCA'))[::-1])
def read(path):
    seq=[line.split()[0].upper() for line in Path(path).read_text().splitlines() if line.strip()]
    if any(len(s)!=80 or set(s)-set('ACGT') for s in seq): raise ValueError('Expected 80bp ACGT reads')
    return seq
def write(path,seq,y):
    with Path(path).open('w') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(['id','sequence','label'])
        for i,(s,v) in enumerate(zip(seq,y)): w.writerow([f's{i}',s,int(v)])
def main():
    a=argparse.ArgumentParser()
    a.add_argument('signal'); a.add_argument('background'); a.add_argument('out')
    a.add_argument('--motifs',help='JSON list of training-discovered 4xW count matrices')
    a.add_argument('--active',help='Comma-separated indices of active motifs for OR ground truth')
    a.add_argument('--threshold',type=float,default=.9)
    args=a.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    seq=read(args.signal)+read(args.background)
    y=np.r_[np.ones(len(read(args.signal)),int),np.zeros(len(read(args.background)),int)]
    # Exact/RC groups. Related shuffled source pairs require an external group audit.
    seen={}
    for s,v in zip(seq,y):
        if seen.setdefault(canon(s),int(v))!=v: raise ValueError('Conflicting duplicate labels')
    write(out/'raw.tsv',seq,y)
    if args.motifs:
        import tss_motif as tm
        mats=[np.asarray(m,float) for m in json.loads(Path(args.motifs).read_text())]
        active=[int(i) for i in args.active.split(',')]
        if not active or min(active)<0 or max(active)>=len(mats): raise ValueError('Invalid active motifs')
        # Exact independent PWM scanner using normalized log odds; explicitly defined ground truth.
        def sites(s):
            result=[]
            x=np.array(['ACGT'.index(c) for c in s])
            for j,m in enumerate(mats):
                p=(m+.01)/(m+.01).sum(0)
                w=np.log2(4*p); width=w.shape[1]
                for strand,v in enumerate((w,w[::-1,::-1])):
                    lo=v.min(0).sum(); hi=v.max(0).sum()
                    if hi<=lo: raise ValueError('Uninformative motif')
                    for pos in range(len(s)-width+1):
                        if v[x[pos:pos+width],np.arange(width)].sum()>=lo+args.threshold*(hi-lo):
                            result.append((j,pos,strand))
            return result
        original=[sites(s) for s in seq]
        labels=[any(j in active for j,_,_ in ss) for ss in original]
        if len(set(labels))!=2: raise ValueError('Ground truth requires both classes')
        for name,bg in [('uniform',np.ones(4)),('markov',None)]:
            if bg is None: continue # Markov model must be supplied from training data in follow-up.
            k=tm.keep_features(seq,mats,background=bg,threshold='frac',frac=args.threshold,
                               rescan=True,max_attempts=500,seed=68212,threads=2)
            kept=k['sequences']
            if np.any(k['limit_reached']) or [sites(s) for s in kept]!=original:
                raise ValueError('Feature preservation failed; check scanner convention')
            write(out/f'feature_kept_{name}.tsv',kept,labels)
        (out/'ground_truth.json').write_text(json.dumps(dict(active=active,sites=original,threshold=args.threshold)))
    (out/'manifest.json').write_text(json.dumps(dict(inputs={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [args.signal,args.background]+([args.motifs] if args.motifs else [])},args=vars(args)),indent=2))
if __name__=='__main__': main()
