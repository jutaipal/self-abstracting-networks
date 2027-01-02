"""Paired replay. All delay estimates are conditional on the public time grid."""
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import welch
from codec import GAIN, programs, clock, save, audit, best, mi, fixed

FS = 4096
TRAIN = (-1152,-384)
TEST = (-128,128)
E = (0,1,3,7)
B = (16,24,32,64)
Q = range(-192,193)
ALL = [(d,g) for d in Q for g in GAIN]


def record(site,filtered_dc=False):
    path, = Path(os.environ["DATA_DIR"]).glob(site[0]+"-"+site+"_*.hdf5")
    with h5py.File(path) as f:
        h = f["strain/Strain"]
        assert h.attrs["Xspacing"]==1/FS and h.attrs["Xstart"]==1126259447
        z = h[:]
    assert z.shape==(32*FS,) and np.isfinite(z).all()
    train = z[:4*FS]
    if filtered_dc:
        train = np.diff(train,n=2)
    freq,power = welch(train,FS,nperseg=FS)
    mask = (freq>=35)&(freq<=350)
    filt = np.zeros_like(power)
    filt[mask] = 1/np.sqrt(power[mask])
    taps = np.roll(np.fft.irfft(filt),64)[:129]*np.hanning(129)
    if filtered_dc:
        # 127 + 3 - 1 = 129 taps total, same support as the primary filter.
        taps = np.roll(np.fft.irfft(filt),63)[:127]*np.hanning(127)
        taps = np.convolve(taps,[1.,-2.,1.])
        assert len(taps)==129 and abs(taps.sum())<1e-12*np.abs(taps).sum()
    filtered = np.convolve(z,taps,"same")
    scale = np.std(filtered[FS:3*FS])
    return np.rint(16*filtered/scale).astype(np.int64)


def window(z,x,center,ends):
    a,b = [center+j for j in ends]
    return x[a-49:b+49],z[a:b]


def fit(x,y,menu):
    def predict(pair):
        return clock(x,*pair,True)
    guesses = {pair:predict(pair) for pair in menu}
    opts = programs(guesses)
    sse = {k:int(np.sum((guesses[k]-y)**2)) for k in opts}
    valid = {}
    for name,allowed in [("sync",lambda d:d==0),("whole",lambda d:d%4==0),
                         ("flex",lambda d:True)]:
        # Prefer a whole lag on exact score ties among distinct outputs.
        eligible = [k for k in opts if allowed(k[0])]
        assert eligible
        valid[name] = min(eligible,key=lambda k:(sse[k],k[0]%4!=0,abs(k[0]),k))
    return valid,len(opts)


def header(d,g):
    gain = fixed(GAIN.index(g),2)
    if d%4==0:
        return "10"+gain+fixed(48+d//4,7)
    return "11"+gain+fixed(192+d,9)


def diagnostic(x,y):
    # Explicitly selected on this block for a matched scan statistic only.
    # Score the sign of the two raw records, with no fitted sign or gain.
    scores = np.array([mi(clock(x,d,2,True)>=0,y>=0) for d in Q])
    j = int(scores.argmax())
    return dict(best_lag_quarters=Q[j],best_bits=float(scores[j]),zero_bits=float(scores[192]))


def trial(h,l,k):
    center = k*FS+round(0.4*FS)
    x0,y0 = window(h,l,center,TRAIN)
    x,y = window(h,l,center,TEST)
    fitted,num = fit(x0,y0,ALL)
    # Every off-grid prediction and every sampled knot has a graph copy.
    for d in Q:
        for g in GAIN:
            assert np.array_equal(clock(x,d,g,True),clock(x,d,g,False))
    tests = {name:(header(*a),clock(x,*a,True)) for name,a in fitted.items()}
    metrics = {}
    for name,(d,g) in fitted.items():
        p = tests[name][1]
        metrics[name] = dict(lag_quarters=d,gain_halves=g,sign_bits=mi(clock(x,d,2,True)>=0,y>=0),
            r2_against_zero=1-float(np.sum((y-p)**2))/int(y@y))
    prices = {}
    for e in E:
        costs = audit(x,y,e,tests,False)
        prices[e] = dict(costs=costs,frontiers={
            "baseline":best(costs,["literal","zero","sync"],len(y),B),
            "whole":best(costs,["literal","zero","sync","whole"],len(y),B),
            "both":best(costs,list(costs),len(y),B)})
    return dict(second=k,programs=num,metrics=metrics,prices=prices,scan=diagnostic(x,y))


def run(filtered_dc):
    assert __debug__
    h,l = record("H1",filtered_dc),record("L1",filtered_dc)
    assert TRAIN[1]+64+49 < TEST[0]-64-49
    assert FS+TRAIN[0]-64-49 > TEST[1]+64+49
    assert 5*FS+round(.4*FS)+TRAIN[0]-64-49>4*FS
    windows = [trial(h,l,k) for k in range(5,31) if k not in (14,16)]
    signal, = [w for w in windows if w["second"]==15]
    others = [w for w in windows if w is not signal]
    rank = 1+sum(w["scan"]["best_bits"]>=signal["scan"]["best_bits"] for w in others)
    diag = dict(budgets=B,rank_including_event=rank,blocks=len(windows),
                median_control_scan=float(np.median([w["scan"]["best_bits"] for w in others])))
    # Positive calibration control in each independent seeded choice of shift.
    for seed in [842021,842057]:
        rng = np.random.default_rng(seed)
        d = int(rng.choice([i for i in Q if i%4]))
        x,_ = window(h,l,6*FS,TRAIN)
        y = clock(x,d,-2,False)
        found,_ = fit(x,y,ALL)
        ties = [p for p in ALL if np.array_equal(clock(x,*p,True),y)]
        assert found["flex"] in ties and (d,-2) in ties
        diag[seed]=dict(injected=(d,-2),zero_error=ties,selected=found)
    tag = "dc" if filtered_dc else "primary"
    import json,hashlib
    digest = hashlib.sha256((json.dumps(windows,indent=1,allow_nan=False)+"\n").encode()).hexdigest()
    if not filtered_dc:
        assert digest==(Path(__file__).parent/"PILOT.sha256").read_text().split()[0]
    diag["sha256"]=digest
    # Separate files so a full replay can be reviewed by block.
    for i in range(0,len(windows),8):
        save(f"{tag}_{i}.json",windows[i:i+8])
    save(tag+"_clock.json",diag)
    print("Clock scan rank",rank,len(windows),"with disjoint raw supports")


if __name__=="__main__":
    run(False)
    run(True)
