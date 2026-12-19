import json
from pathlib import Path
import numpy as np
from features import extract
from checkpoint import infer
rng=np.random.default_rng(144)
x=np.load('second.npz')['x']
ix=rng.choice(len(x),size=2000,replace=False)
z=np.vstack([x[ix],3-x[ix,::-1],np.repeat(np.arange(4,dtype=np.uint8),80).reshape(4,80)])
q=extract(z)
ref=infer(z,json.loads(Path('fixed.json').read_text()),np.load('corrections.npz'))
np.testing.assert_allclose(q[:,0],ref,rtol=0,atol=1e-10)
np.testing.assert_allclose(q[:2000],np.load('stage.npy')[ix],rtol=0,atol=1e-10)
print('PASS frozen replay on 4004 rows. Max error',abs(q[:,0]-ref).max())
