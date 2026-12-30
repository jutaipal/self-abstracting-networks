import itertools as it
from fractions import Fraction as F
def phi(x):
    # DeepLIFT with zero reference, one ReLU, unit input weights, score scaled by 6.
    s=sum(x)
    b=6*max(0,s-5)
    return b,tuple(F(v*b,s) if s else F(0) for v in x)
cnt=0; flips=0; outside=0; maxerr=0
for x in it.product((0,1),repeat=6):
    b,p=phi(x)
    assert sum(p)==b and max(map(abs,p))<=1
    for i in range(6):
        if x[i]: continue
        xx=list(x);xx[i]=1
        bb,pp=phi(xx)
        assert sum(pp)==bb and max(map(abs,pp))<=1
        cnt+=1
        err=bb-b-(pp[i]-p[i]);maxerr=max(maxerr,abs(err))
        if err: outside+=1
        if 5-b>4 and bb>5: flips+=1
print("contexts, single additions, nonlocal changes, strict bound-claim failures, max errors:",64,cnt,outside,flips,maxerr)
print("x and new x:",phi([0]+[1]*5),phi([1]*6))
import numpy as np
from sklearn.metrics import roc_auc_score
def probe():
    # use exactly the artificial data generator of the proposal test, no model training
    rng = np.random.default_rng(202)
    N_tr, N_te, L, A = 480, 200, 44, 8
    MOT_A = (1, 2, 3)
    MOT_B = (4, 5, 6)

    def _gen_dataset(N: int, conf_sign: float):
        """Every sequence (BOTH y=0 and y=1!) contains BOTH MOT_A and MOT_B once at equal marginal
        rates (so 1-motif/3-mer Pass-1 Autoseed has EXACTLY ZERO marginal signal!).
        ONLY y=1 has MOT_A followed by MOT_B at gap 3..5; y=0 has them far apart (gap >= 15) or reversed!
        Meanwhile, 2 spurious context channels (ch 8..9) correlate strongly with y on train (`conf_sign=+1`),
        and INVERT on shifted test (`conf_sign=-1`)!"""
        seqs, ys = [], []
        conf = np.zeros((N, 2, L), dtype=np.float32)
        for i in range(N):
            y = i % 2
            s = rng.integers(0, A, size=L)
            # Cleanly scrub accidental occurrences
            for t in range(L - 2):
                if tuple(s[t:t + 3]) in (MOT_A, MOT_B):
                    s[t] = 0
            if y == 1:
                p1 = int(rng.integers(4, L - 14))
                gap = int(rng.integers(3, 6))  # gap 3..5 -> gapped pair!
                p2 = p1 + 3 + gap
                s[p1:p1 + 3] = MOT_A
                s[p2:p2 + 3] = MOT_B
            else:
                # Same exact marginal counts of MOT_A and MOT_B, but reversed or wide apart!
                p1 = int(rng.integers(2, 10))
                p2 = int(rng.integers(L - 10, L - 4))
                if i % 4 == 0:
                    s[p1:p1 + 3] = MOT_B
                    s[p2:p2 + 3] = MOT_A
                else:
                    s[p1:p1 + 3] = MOT_A
                    s[p2:p2 + 3] = MOT_B
            # Plant strong spurious context confounder on ch 8..9 (flips sign on shifted test!)
            c_val = (1.0 if y == 1 else -1.0) * conf_sign + float(rng.normal(0.0, 0.35))
            conf[i, 0, :] = c_val
            conf[i, 1, :] = -0.7 * c_val
            seqs.append(s); ys.append(float(y))
        return seqs, np.array(ys, dtype=np.float64), conf

    seqs_tr, y_tr, conf_tr = _gen_dataset(N_tr, conf_sign=+1.0)
    seqs_te, y_te, conf_te = _gen_dataset(N_te, conf_sign=-1.0)  # Shifted test: confounder INVERTS!
    # compare a position-only classifier based on individual symbol patterns and a masked y
    for data,y in [(seqs_tr,y_tr),(seqs_te,y_te)]:
        def detect(s):
            return [i for i in range(L-2) if tuple(s[i:i+3]) in (MOT_A,MOT_B)]
        first=np.array([min(detect(s)) for s in data])
        mid=np.array([any(10<=t<=33 for t in detect(s)) for s in data],int)
        print("indicator of any central motif:",len(data),roc_auc_score(y,mid),"earliest offset:",roc_auc_score(y,first),"permuted:",roc_auc_score(rng.permutation(y),mid))
probe()


# Balanced synthetic control. Both classes use every single start equally.
# This is a small diagnostic of the test design, not a re-fit of SAN.
pos=[(4,11),(23,30)]; neg=[(4,30),(23,11)]
lab=[1,1,0,0]
for k,rule in [("central",lambda a,b:int(10<=a<=33 or 10<=b<=33)),
               ("specific ordered gap",lambda a,b:int(3<=b-a-3<=5))]:
    print(k, "balanced AUC", roc_auc_score(lab,[rule(*p) for p in pos+neg]))
assert all(sorted(p[i] for p in pos)==sorted(p[i] for p in neg) for i in (0,1))

# A matched intervention objective: one reliable feature and one spurious cue.
# Full factorial labels and nuisance-flip contexts, no inference from songs.
# This deliberately supplies the correct invariance, it does not learn causality.
x,z=np.array(list(it.product([-1.,1.],repeat=2))).T
y=x
base=x*0
g=x+0.6*z
delta_target=np.r_[x-x,-x-x]
deltag=np.r_[(x-0.6*z)-g,(-x+0.6*z)-g]
def check(label,contribution):
    a=contribution.dot(label)/contribution.dot(contribution)
    change=a*contribution
    diff=np.mean(label**2)-np.mean((label-change)**2)
    assert abs(np.mean(2*label*change-change**2) - diff)<1e-12
    return a,diff
print("true and false directions, response coefficients and delta MSE",
      check(delta_target,np.r_[x-x,-x-x]),check(delta_target,np.r_[-z-z,z-z]))
print("mixed feature, response coefficient and delta MSE",check(delta_target,deltag))

