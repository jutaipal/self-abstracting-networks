"""Single-take learned transform. No cuts, donor splices or event boundaries."""
from hashlib import sha256
from struct import pack, unpack
import zlib
import numpy as np

from san.hasa import (Contrast, DetailPacket, audit_contrasts, backtrack_perceptual,
                      f45_check)

N,H = 240,120
RANKS = (220,168,120,80,48,24,12,6,3)
WIN = np.sin((np.arange(N)+.5)*np.pi/N)


def frames(x):
    # Adjacent squared windows sum to one. Preserve the original sample count.
    return np.lib.stride_tricks.sliding_window_view(np.pad(x,(H,N)),N)[::H]*WIN


def basis(waves):
    # Each training phrase contributes unit trace, irrespective of its length.
    gram = np.zeros((N,N))
    for x in waves:
        z = frames(x)
        gram += (z.T@z)/np.sum(z*z)
    _,b = np.linalg.eigh(gram)
    b = b[:,::-1].copy()
    b *= np.sign(b[np.argmax(abs(b),axis=0),np.arange(N)])
    return b[:,:max(RANKS)].astype('<f4')


def encode(x,b,k):
    z = frames(x)@b[:,:k]
    # Per-frame floating scale, then signed 8-bit projections.
    scale = np.maximum(abs(z).max(1)/127,1.e-6).astype('<f4')
    coef = np.rint(z/scale[:,None]).clip(-127,127).astype('i1')
    return pack('<III',len(x),len(z),k)+scale.tobytes()+coef.tobytes()


def decode(payload,b):
    n,m,k = unpack('<III',payload[:12])
    if k not in RANKS or m!=n//H+2 or len(payload)!=12+(4+k)*m:
        raise ValueError('invalid packet')
    scale = np.frombuffer(payload,'<f4',m,12)
    coef = np.frombuffer(payload,'i1',offset=12+4*m).reshape(m,k)
    z = ((coef*scale[:,None].astype(float)) @ b[:,:k].T)*WIN
    result = z[:-1,H:]+z[1:,:H]
    return np.rint(result.ravel()[:n]).clip(-32768,32767).astype('<i2')


def make(x,b,k):
    payload = encode(x,b,k)
    pred = decode(payload,b)
    err = x.astype('<i4')-pred
    detail = sha256(payload).digest()+sha256(x.tobytes()).digest()+zlib.compress(err.tobytes(),1)
    return DetailPacket(str(k),payload,detail)


def restore(payload,detail,b):
    if sha256(payload).digest()!=detail[:32]:
        raise ValueError('wrong residual')
    delta = np.frombuffer(zlib.decompress(detail[64:]),'<i4')
    y = decode(payload,b)
    if delta.shape!=y.shape:
        raise ValueError('length mismatch')
    a = (y.astype('<i4')+delta).astype('<i2').tobytes()
    if sha256(a).digest()!=detail[32:64]:
        raise ValueError('not reversible')
    return a


def losses(x,y):
    x,y=x.astype(float),y.astype(float)
    def local(a,b):
        # 30 ms with 10 ms step and one end-aligned window. Stabilise
        # quiet intervals using 1% of the loudest local RMS.
        def powers(z):
            s = np.r_[0.,np.cumsum(z*z)]
            starts = np.unique(np.r_[np.arange(0,len(z)-479,160),len(z)-480])
            return s[starts+480]-s[starts]
        energy = powers(a)
        return float(np.sqrt(np.max(powers(a-b)/(energy+1.e-4*energy.max()+1e-9))))
    return dict(whole=float(np.linalg.norm(x-y)/np.linalg.norm(x)),
                local=local(x,y),relation=local(np.diff(x),np.diff(y)))


def preservation(loss,original,live):
    # Same learned identity and same label-assisted comparator. Neither
    # observer has access to a held target name. Ties do not certify identity.
    if original['leaf'] is None or live['leaf'] is None:
        return None
    probes = [Contrast(k,0.,loss[k]/limit,False)
              for k,limit in [('whole',.22),('local',.52),('relation',.58)]]
    for k in ['leaf','labelled']:
        probes.append(Contrast(k,0.,0. if original[k]==live[k] else 2.,False))
    return audit_contrasts(probes,lambda a:a,lambda a:a,
                           required=['whole','local','relation','leaf','labelled'],tolerance=1.)


def choose(x,b,packets,records,full):
    def row(p):
        return records[sha256(p).hexdigest()]
    guards={'F45':f45_check(lambda p:row(p)['audit'])} if full else {}
    return backtrack_perceptual(x.tobytes(),packets,
        restore=lambda p,d:restore(p,d,b),
        listen=lambda p:row(p)['errors']['whole']<=.22,invariants=guards)
