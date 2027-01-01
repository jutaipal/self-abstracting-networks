"""Overlap-add frame dictionary with an independently checked exact PCM residual."""
from hashlib import sha256
from io import BytesIO
import zlib
import numpy as np
from san.hasa import DetailPacket

RATE = 24000
N, H = 480, 240
WINDOW = np.sqrt(np.hanning(N+1)[:-1])
RANKS = (64,12,2)


def pcm(y):
    return np.rint(np.clip(y,-.9999,.9999)*32768).astype('<i2').tobytes()


def ladder(original):
    x = np.frombuffer(original, '<i2')/32768
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (H,N)),N)[::H]
    left,s,right = np.linalg.svd(frames*WINDOW, full_matrices=False)
    for rank in RANKS:
        basis = right[:rank].copy()
        signs = np.sign(basis[np.arange(rank),abs(basis).argmax(1)])
        basis *= signs[:,None]
        gains = left[:,:rank]*s[:rank]*signs
        q = np.maximum(1e-10,abs(gains).max(0)/32767)
        out = BytesIO()
        np.savez_compressed(out, n=len(x), basis=np.rint(basis*32767).astype('<i2'),
                            gains=np.rint(gains/q).astype('<i2'), scale=q.astype('<f4'))
        packet = out.getvalue()
        pred = np.frombuffer(decode(packet),'<i2')
        delta = (np.frombuffer(original,'<i2').astype('<i4')-pred).astype('<i4')
        detail = sha256(packet).digest()+sha256(original).digest()+zlib.compress(delta.tobytes())
        yield DetailPacket(str(rank),packet,detail)


def decode(blob):
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        n = int(z['n'])
        frames = ((z['gains'].astype(float)*z['scale']) @ (z['basis']/32767.))*WINDOW
    y = np.zeros(len(frames)*H+H)
    y[:-H] += frames[:,:H].ravel()
    y[H:] += frames[:,H:].ravel()
    return pcm(y[H:H+n])


def restore(packet, detail):
    if sha256(packet).digest()!=detail[:32]:
        raise ValueError("packet mix-up")
    pred = np.frombuffer(decode(packet),'<i2')
    residual = np.frombuffer(zlib.decompress(detail[64:]),'<i4')
    if residual.shape!=pred.shape:
        raise ValueError("residual length")
    result = (pred+residual).astype('<i2').tobytes()
    if sha256(result).digest()!=detail[32:64]:
        raise ValueError("failed exact restore")
    return result
