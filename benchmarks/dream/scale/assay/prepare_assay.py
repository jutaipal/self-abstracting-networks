"""Use existing fixed leashed PWM catalogue. No new motif discovery.
Recreate original 300k/20k/20k split and designed set, then make a fresh holdout
from the previously unused portion of HF validation (exclude earlier 50k).
Use only DNA in feature extraction; separate fit and evaluation labels.
"""
import os, json, ctypes, subprocess, time
from pathlib import Path
import numpy as np
from dream_scale_data import sample

def key(z):
    z=bytes(z)
    return min(z,z.translate(bytes.maketrans(b"ACGT",b"TGCA"))[::-1])

def main():
    t=time.monotonic()
    d=np.load("scaled.npz")
    assert (len(d["y"]),len(d["yt"]))==(340000,71103)
    xf,yf,s,_=sample(["data/validation-00000-of-00001.parquet"],0,1729)
    seen={key(z) for z in np.r_[d["seq"],d["seqt"]]}
    previous=[i for i in np.random.default_rng(9067).permutation(len(s)) if key(s[i]) not in seen][:50000]
    seen.update(map(key,s[previous]))
    fresh=[i for i in np.random.default_rng(9068).permutation(len(s)) if key(s[i]) not in seen][:50000]
    assert len(fresh)==len(set(map(key,s[fresh])))==50000
    x=np.ascontiguousarray(np.vstack([d["x"],d["xt"],xf[fresh]]),dtype=np.uint8)
    np.save("fit_y.npy",d["y"][:320000])
    np.save("eval_y.npy",np.r_[d["y"][320000:],d["yt"],yf[fresh]])
    model=json.loads(Path("dream_residual_leashed_model.json").read_text())
    pfms=[np.array(p,np.float32) for p in model["pfm_effective"]]
    pwm=np.ascontiguousarray(np.concatenate([np.log(p*4).ravel() for p in pfms]),dtype=np.float32)
    widths=np.array([len(p) for p in pfms],dtype=np.int32)
    # Verify native output against transparent NumPy direct scan.
    subprocess.run(["g++","-O3","-fopenmp","-march=native","-shared","-fPIC","assay_features.cpp","-o","assay_features.so"],check=True)
    fn=ctypes.CDLL(str(Path("assay_features.so").resolve())).extract
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4
    fn.restype=None
    out=np.lib.format.open_memmap("features.npy",mode="w+",dtype=np.float32,shape=(len(x),len(pfms)+84))
    for i in range(0,len(x),40000):
        a=x[i:i+40000]
        b=out[i:i+len(a)]
        fn(len(a),len(pfms),a.ctypes.data,widths.ctypes.data,pwm.ctypes.data,b.ctypes.data)
        print("features",i+len(a),"/",len(x),round(time.monotonic()-t,1),flush=True)
    for k in range(3):
        for j,p in enumerate(pfms):
            scores=[]
            for a in (x[k],3-x[k,::-1]):
                w=np.lib.stride_tricks.sliding_window_view(a,len(p))
                scores.extend(np.log(p*4)[np.arange(len(p))[None,:],w].sum(1))
            assert np.isclose(out[k,j],np.expm1(np.clip(max(scores),0,5)),rtol=2e-5,atol=2e-5)
        off=len(pfms)
        assert np.allclose(out[k,off:off+4],np.bincount(x[k],minlength=4))
        assert np.isclose(out[k,off+4:off+20].sum(),79)
        assert np.isclose(out[k,off+20:].sum(),78)
    out.flush()
    print("Native feature checks passed. Previous confirmation excluded:",len(previous),"fresh:",len(fresh),flush=True)

if __name__=="__main__": main()
