"""Freeze every fitted graph and trace without building held-out inputs."""
import json
import hashlib
from pathlib import Path
import resource
import time

import numpy as np
import torch

from terrain import SEEDS,WORLDS,splits,fingerprint
from loop import fit,ARMS,Graph,compile_table

OUT = Path('results')
TEST_ARMS = dict(masked=ARMS,dense=('ordinary','unfiltered','sphere','oval'),
                 shuffle=('ordinary','unfiltered','sphere','oval'))


def name(world,s):
    return OUT/f'{world}_{s}'


def run(world,s,replay=False):
    train = splits(s,world)
    path = name(world,s)
    info = dict(seed=s,world=world,hashes=fingerprint(train),torch=torch.__version__,
                numpy=np.__version__,arms={})
    weights = {}
    for arm in TEST_ARMS[world]:
        compile_table.cache_clear()
        t = time.perf_counter()
        m,h = fit(train,arm,s)
        elapsed = time.perf_counter()-t
        assert all(stage['params']==277 for stage in h)
        part = {arm+'_'+k:v.detach().numpy() for k,v in m.state_dict().items()}
        weights.update(part)
        digest = hashlib.sha256(b''.join(v.tobytes() for v in part.values())).hexdigest()
        info['arms'][arm] = dict(history=h,seconds=elapsed,weight_sha=digest)
    info['rss_kib'] = resource.getrusage(0).ru_maxrss
    data = json.dumps(info,allow_nan=False,separators=(',',':'))
    if replay:
        old = json.loads(path.with_suffix('.json').read_text())
        for arm,rec in json.loads(data)['arms'].items():
            assert all(old['arms'][arm][k]==v for k,v in rec.items() if k!='seconds')
        print('identical weights and training traces',world,s)
        return
    path.with_suffix('.json').write_text(data+'\n')
    np.savez_compressed(path.with_suffix('.npz'),**weights)
    print(world,s,info['arms']['oval']['history'][-1]['memory'],
          round(sum(v['seconds'] for v in info['arms'].values()),2))


def load(world,s,arm):
    path = name(world,s)
    record = json.loads(path.with_suffix('.json').read_text())['arms'][arm]
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
        state = {k[len(arm)+1:]:torch.from_numpy(z[k]) for k in z if k.startswith(arm+'_')}
    m = Graph(state['proj'].shape[-1]-1)
    m.load_state_dict(state)
    assert hashlib.sha256(b''.join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest()==record['weight_sha']
    return m,record


if __name__=='__main__':
    for world in WORLDS:
        for s in SEEDS:
            run(world,s)
    run('masked',SEEDS[0],True)
