"""Reversible pitch-synchronous reduction of an isolated monophonic sung vowel."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import struct
import zlib

import numpy as np
from scipy.signal import correlate

SR = 44100
RANKS = (24,8,3,1,0)


def marks(y):
    """Track a shared phase by local correlation, starting at a strong cycle."""
    mid = len(y)//2
    z = y[mid-4410:mid+4410]
    if len(z)!=8820 or np.std(z)<1e-5:
        raise ValueError('need at least 200 ms of sustained singing')
    ac = correlate(z,z,method='fft')[len(z)-1:]
    # A narrow pilot range, deliberately excluding octave errors for this bank.
    period = int(np.argmax(ac[SR//170:SR//95])+SR//170)
    if ac[period]<.50*ac[0]:
        raise ValueError('unreliable periodicity')
    center = mid-period + int(np.argmax(abs(y[mid-period:mid+period])))
    pad = 4*period
    x = np.pad(y,pad,mode='reflect')
    width = period//6
    offsets = np.arange(-width,width+1)
    marks = [center]
    for direction in (-1,1):
        start = center
        step = period
        while True:
            anchor = pad+start
            predicted = anchor+direction*step
            a = x[anchor-period:anchor+period]
            b = x[predicted-period-width:predicted+period+width]
            v = np.r_[0.,np.cumsum(b*b)]
            denominator = np.sqrt(np.maximum(v[len(a):]-v[:-len(a)],1e-18)*np.dot(a,a)+1e-22)
            similarity = np.correlate(b,a,'valid')/denominator
            score = similarity-.12*(offsets/width)**2
            delta = int(offsets[np.argmax(score)]) if similarity.max()>.48 else 0
            target = predicted+delta-pad
            if target<0 or target>=len(y):
                break
            step = int(np.clip(round(.7*step+.3*abs(target-start)),.90*period,1.10*period))
            marks.append(target)
            start = target
    return np.sort(marks),period


def pcm(y):
    return np.clip(np.rint(y*32768.),-32768,32767).astype('<i2')


def analysis(x):
    if x.ndim!=1 or x.dtype!=np.dtype('<i2'):
        raise ValueError('mono PCM16 required')
    y = x.astype(float)/32768
    pos,period = marks(y)
    radius = int(np.ceil(1.45*period))
    grains = np.pad(y,radius,mode='reflect')[pos[:,None]+np.arange(2*radius+1)]
    left,values,right = np.linalg.svd(grains,full_matrices=False)
    return dict(n=len(x),period=period,pos=pos,weights=left*values,basis=right)


def quantize(a):
    scale = np.maximum(abs(a).max(1,keepdims=True),1e-14)/32767
    return np.rint(a/scale).astype('<i2'),scale.astype('<f4')


def encode(model,rank):
    """Rank zero deletes the cycle clock and gain contour from a rank-one model."""
    k=max(rank,1)
    if rank<0 or k>len(model['basis']):
        raise ValueError('unsupported rank')
    weights = model['weights'][:,:k].T
    basis = model['basis'][:k]
    if rank==0:
        weights=np.median(weights,axis=1,keepdims=True)
    pos = model['pos'] if rank else np.array([0])
    qw,sw=quantize(weights)
    qb,sb=quantize(basis)
    buf=BytesIO()
    np.savez_compressed(buf,n=model['n'],period=model['period'],rank=rank,
                        gaps=np.diff(pos,prepend=0).astype('<u2'),
                        weights=qw,basis=qb,ws=sw,bs=sb)
    return buf.getvalue()


@dataclass
class Packet:
    n: int
    rank: int
    pos: np.ndarray
    grains: np.ndarray

    @classmethod
    def load(cls,blob):
        with np.load(BytesIO(blob),allow_pickle=False) as z:
            n,rank=int(z['n']),int(z['rank'])
            pos=np.cumsum(z['gaps'],dtype=np.int64)
            w=z['weights'].astype(float)*z['ws']
            b=z['basis'].astype(float)*z['bs']
            if rank==0:
                pos=np.arange(0,n,int(z['period']))
                w=np.repeat(w,len(pos),axis=1)
            if len(pos)!=w.shape[1] or len(pos)<2 or np.any(np.diff(pos)<=0):
                raise ValueError('invalid cycle sequence')
            return cls(n,rank,pos,w.T@b)

    def render(self,semitones=0.):
        if not np.isfinite(semitones) or not -5<=semitones<=7:
            raise ValueError('pilot shift outside supported range')
        # Phase index at each source mark. Invert the scaled phase clock and
        # copy the nearest original grain without resampling its formants.
        ratio=2.**(semitones/12)
        phase=np.arange(0,len(self.pos)-1+1e-8,1/ratio)
        times=np.interp(phase,np.arange(len(self.pos)),self.pos)
        ix=np.rint(phase).astype(int)
        # Extend the clock by one grain at both boundaries for low shifts.
        times=np.r_[times[0]-(times[1]-times[0]),times,times[-1]+times[-1]-times[-2]]
        ix=np.r_[0,ix,len(self.pos)-1]
        radius=self.grains.shape[1]//2
        delta=np.arange(-radius,radius+1)
        indices=np.rint(times).astype(int)[:,None]+delta
        keep=(indices>=0)&(indices<self.n)
        idx=indices[keep]
        win=np.hanning(2*radius+1)
        norm=np.bincount(idx,np.broadcast_to(win,indices.shape)[keep],minlength=self.n)
        y=np.bincount(idx,(self.grains[ix]*win)[keep],minlength=self.n)
        if norm.min()<1e-6:
            raise ValueError('incomplete overlap')
        y/=norm
        if self.rank==0:
            t=np.arange(len(y))
            y*=np.clip(np.minimum(t,len(y)-1-t)/(.025*SR),0,1)
        return y


def keep_detail(original,blob):
    """Exact PCM residual sidecar, never consumed by the lossy player."""
    pred=pcm(Packet.load(blob).render())
    if pred.shape!=original.shape or original.dtype!=pred.dtype:
        raise ValueError('wrong source format')
    delta=(original.astype(np.int32)-pred).astype('<i4')
    return sha256(blob).digest()+sha256(original.tobytes()).digest()+zlib.compress(delta.tobytes(),9)


def restore(blob,sidecar):
    if sha256(blob).digest()!=sidecar[:32]:
        raise ValueError('sidecar belongs to another packet')
    delta=np.frombuffer(zlib.decompress(sidecar[64:]),dtype='<i4')
    pred=pcm(Packet.load(blob).render())
    if len(pred)!=len(delta):
        raise ValueError('wrong residual length')
    result=(pred+delta).astype('<i2')
    if sha256(result.tobytes()).digest()!=sidecar[32:64]:
        raise ValueError('PCM restoration failed')
    return result
