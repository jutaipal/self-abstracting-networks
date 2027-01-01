"""Label-free frame and trajectory fitting. Input is a batch of waveforms or grids."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.cluster.vq import kmeans2

RATE = 16000
BANDS = np.geomspace(100, 7500, 48)
TIMES = 12
EPS = 1e-12


def frames(audio, onset):
    """Time-aligned log spectra. Keep spectral tilt, remove overall clip gain."""
    x = np.asarray(audio, float)
    if x.ndim != 1 or len(x) < 480 or not np.isfinite(x).all() or abs(x).max() < 1e-7:
        raise ValueError('need a finite, nonsilent 16 kHz mono clip >= 30 ms')
    # 30 ms Hann frames, energy-relative onset alignment, no phoneme labels.
    if onset:
        power = uniform_filter1d(x*x, 160, mode='constant')
        start = np.flatnonzero(power >= .004*power.max())[0]
        end = min(start+round(.16*RATE), len(x)-1)
    else:
        start, end = 240, len(x)-240
    idx = np.linspace(start, end, TIMES).round().astype(int)[:,None] + np.arange(480)
    win = np.pad(x, 240)[idx]*np.hanning(480)
    mag = abs(np.fft.rfft(win, 1024))
    smooth = gaussian_filter1d(mag, 110*1024/RATE, axis=1)
    f = np.fft.rfftfreq(1024, 1/RATE)
    spec = np.array([np.interp(BANDS, f, row) for row in smooth])
    s = np.log(np.maximum(spec, .0003*spec.max()))
    s -= s[:,(BANDS>=200)&(BANDS<=3500)].mean()
    return s


def energy(x):
    return float(np.sum(x*x))


def basis(x, rank):
    """Basis learned on training only. Canonicalize the arbitrary vector signs."""
    _,_,vt = np.linalg.svd(x, full_matrices=False)
    vt = vt[:rank].copy()
    vt *= np.sign(vt[np.arange(len(vt)),np.argmax(abs(vt),axis=1)])[:,None]
    return vt


def choose(x, dev, price):
    # Fixed distortion penalty per scalar, not a bit-count or an MDL bound.
    modes = basis(x, min(len(x)-1, x.shape[1]))
    curve = 1-np.cumsum(np.sum((dev @ modes.T)**2,axis=0))/max(energy(dev),EPS)
    k = 1+int(np.argmin(curve+price*np.arange(1,len(curve)+1)))
    return modes[:k],curve.tolist()


@dataclass
class Fork:
    normal: np.ndarray
    cut: float
    changes: np.ndarray
    children: list

    def route(self, x):
        return (x@self.normal > self.cut).astype(int)

    def unroll(self, x, out, depth):
        if depth == 0:
            return
        ids = self.route(x)
        out += self.changes[ids]
        for i,child in enumerate(self.children):
            rows = ids==i
            if child is not None and rows.any():
                y = out[rows]
                child.unroll(x[rows], y, depth-1)
                out[rows] = y


def grow(x,v,rx,rv,budget,rng,trace,depth=0):
    """Route from compressed codes only. Child corrections model discarded detail."""
    if depth>=3 or len(x)<8 or len(v)<4 or np.max(np.ptp(x,axis=0))<EPS:
        return None
    if np.unique(x,axis=0).shape[0]<2:
        return None
    centers,_ = kmeans2(x, 2, iter=15, minit='++', missing='raise', seed=rng)
    normal = centers[1]-centers[0]
    cut = float(centers.mean(0)@normal)
    node = Fork(normal,cut,None,[])
    a,b = node.route(x),node.route(v)
    if min(np.bincount(a,minlength=2)) < 3 or min(np.bincount(b,minlength=2)) < 1:
        trace.append(dict(depth=depth,n=len(x),decision='insufficient support'))
        return None
    delta = np.stack([rx[a==i].mean(0) for i in (0,1)])
    gain = energy(rv)-energy(rv-delta[b])
    trace.append(dict(depth=depth,n=len(x),n_dev=len(v),gain=gain,charge=budget,
                      decision='split' if gain>budget else 'merge'))
    if gain<=budget:
        return None
    node.changes = delta
    node.children = [grow(x[a==i], v[b==i], rx[a==i]-delta[i],rv[b==i]-delta[i],
                          budget,rng,trace,depth+1) for i in (0,1)]
    return node


@dataclass
class Packet:
    code: np.ndarray
    # Optional acoustic detail outside the full model. Never passed to prediction.
    detail: np.ndarray | None = None


class Hierarchy:
    def fit(self,x,v,seed=72013,price=.01,split_price=.002):
        x,v = np.asarray(x,float),np.asarray(v,float)
        if (x.ndim!=3 or v.ndim!=3 or x.shape[1:]!=v.shape[1:]
                or len(x)<2 or not len(v) or not np.isfinite(x).all()
                or not np.isfinite(v).all()):
            raise ValueError('finite train and validation trajectories required')
        self.shape = x.shape[1:]
        self.base = x.mean((0,1))
        f,g = [(u-self.base).reshape(-1,x.shape[2]) for u in (x,v)]
        self.spectral,fc = choose(f,g,price)
        a,b = [(t@self.spectral.T).reshape(len(u),-1) for t,u in ((f,x),(g,v))]
        self.centre = a.mean(0)
        self.temporal,tc = choose(a-self.centre,b-self.centre,price)
        self.tree = None
        z,w = self.encode(x).code,self.encode(v).code
        rx,rv = [(u-self.decode(Packet(c))).reshape(len(u),-1) for u,c in ((x,z),(v,w))]
        trace = []
        self.tree = grow(z,w,rx,rv,split_price*energy(v-x.mean(0)),np.random.default_rng(seed),trace)
        self.audit = dict(frame_rank=len(self.spectral),rank=len(self.temporal),
                          frame_dev_error=fc,temporal_dev_error=tc,
                          splits=sum(t['decision']=='split' for t in trace),proposals=trace)
        return self

    def encode(self,x,retain=False):
        x = np.asarray(x)
        if x.shape[1:] != self.shape:
            raise ValueError('incompatible grid')
        a = ((x-self.base)@self.spectral.T).reshape(len(x),-1)
        packet = Packet((a-self.centre)@self.temporal.T)
        if retain:
            packet.detail = x-self.decode(packet)
        return packet

    def decode(self,packet,*,depth=3,rank=None,restore=False):
        if restore and (depth!=3 or rank is not None or packet.detail is None):
            raise ValueError('restore requires full model and saved detail')
        z = packet.code.copy()
        if rank is not None:
            if not 0<=rank<=z.shape[1]:
                raise ValueError('invalid rank')
            z[:,rank:] = 0
        a = z@self.temporal+self.centre
        out = a.reshape(len(a),self.shape[0],-1)@self.spectral+self.base
        if self.tree is not None and depth>0:
            out = np.ascontiguousarray(out)
            self.tree.unroll(z,out.reshape(len(out),-1),depth)
        return out+packet.detail if restore else out

    def project(self,x,**settings):
        return self.decode(self.encode(x),**settings)
