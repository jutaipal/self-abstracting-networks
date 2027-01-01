"""Out-of-sample test of a limited family of moving decimal alignments."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import mpmath as mp
import numpy as np
from scipy.signal import correlate
from panels import ordered,EVENTS,COUNTS
from evaluate import shifts

PLACES = 200000
OFFSETS = 512


def tapes():
    if hasattr(sys,"set_int_max_str_digits"):
        sys.set_int_max_str_digits(PLACES+2000)
    with mp.workdps(PLACES+70):
        answer = {}
        for key,v in (("pi",+mp.pi),("sqrt2",mp.sqrt(2))):
            s = mp.nstr(v,PLACES+40,strip_zeros=False).split(".")[1][:PLACES]
            assert len(s)==PLACES and s.isdigit()
            d = np.frombuffer(s.encode("ascii"),dtype=np.uint8)
            answer[key]=np.where(d<ord("5"),1.,-1.)
        return answer


def paths(n,t):
    i = np.arange(n,dtype=float)
    for v in (.5,1.,1.5,2.,3.,1-1/16,1+1/16,1-1/64,1+1/64):
        yield "step_"+str(v),np.floor(i*v).astype(int)
    for acc in (-.25,.25):
        yield "drift_"+str(acc),np.floor(i+acc*i*i/(2*n)).astype(int)
    if t is not None:
        for v in (.1,1.,10.):
            yield "clock_"+str(v),np.floor(v*(t-t[0])).astype(int)


def alignment(bits,paths_by_name,tape,j):
    cut = int(.7*len(bits))
    train = bits[:cut]
    test = bits[cut:]
    best = -1
    searched = 0
    for name,at in paths_by_name.items():
        assert at.max()+OFFSETS <= PLACES
        w = np.bincount(at[:cut],weights=train)
        for key,seq in tape.items():
            for direction in (1,-1):
                data = seq[::direction][:len(w)+OFFSETS-1]
                # Full grid of correlations via convolution. All exact scores are integers.
                scores = np.rint(correlate(data,w,mode="valid",method="fft")).astype(int)
                k = int(np.argmax(abs(scores)))
                searched += len(scores)*2
                if abs(scores[k])>best:
                    best = int(abs(scores[k]))
                    winner = (name,key,direction,k,1 if scores[k]>=0 else -1)
    name,key,di,k,s = winner
    y = tape[key][::di][paths_by_name[name]+k]*s
    assert train@y[:cut] == best
    out = y[cut:]
    blocks = [np.arange(r,min(len(test),r+64)) for r in range(0,len(test),64)]
    p = shifts(test,out,blocks,80000+j)
    informative = test!=0
    return dict(winner=winner,searched=searched,train_n=int(np.count_nonzero(train)),
                train_accuracy=float(.5+.5*best/np.count_nonzero(train)),
                test_n=int(informative.sum()),ties=int(sum(~informative)),
                hits=int(sum(test==out)),accuracy=float(np.mean(test[informative]==out[informative])),
                p_shift=p,p_four=min(1,4*p))


def main():
    tape=tapes()
    results={}
    for j,name in enumerate([*EVENTS,*COUNTS]):
        vals,clock,_ = ordered(name)
        n = len(vals)//2
        bits = np.sign(vals[1:2*n:2]-vals[:2*n:2])
        times = None if clock is None else clock[:2*n:2]
        results[name] = alignment(bits,dict(paths(n,times)),tape,j)
    rng = np.random.default_rng(90004)
    moves = dict(paths(5000,None))
    fake = -tape["sqrt2"][moves["drift_0.25"]+317]
    fake *= np.where(rng.random(len(fake))<.1,-1,1)
    results["planted"] = alignment(fake,moves,tape,7)
    results["hashes"] = {k:sha256(v.astype(np.int8).tobytes()).hexdigest() for k,v in tape.items()}
    print(results)
    Path("motion.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
