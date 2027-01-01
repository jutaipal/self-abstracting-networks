"""CPU inference for the pinned v4 checkpoint when PyTorch is absent.
Use only known contiguous float storage, never unpickle the checkpoint.
"""
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

PIN = "c8bacecc11ea3940517bacad9d4249a767cdd41d5f0c70cbded36333f52771cc"


def load(path):
    if sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError('NumPy inference requires the original v4 checkpoint. Use torch for custom weights.')
    shapes = [(80,51,5),(80,),(80,80,5),(80,),(48,80,3),(48,)]
    with ZipFile(path) as z:
        weights = [np.frombuffer(z.read(f'hasa_vocal_residual_v4/data/{i}'),'<f4').reshape(shape)
                   for i,shape in enumerate(shapes)]

    def predict(x):
        for i,d in enumerate((1,2,1)):
            w,b = weights[2*i:2*i+2]
            width = 1+(w.shape[-1]-1)*d
            pad = width//2
            cols = np.lib.stride_tricks.sliding_window_view(
                np.pad(x,((0,0),(0,0),(pad,pad))),width,axis=-1)[...,::d]
            x = np.einsum('bctk,ock->bot',cols,w,optimize=True) + b[None,:,None]
            if i<2:
                x = x*expit(x)
        return .45*np.tanh(x)
    return predict
