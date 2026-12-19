"""Rerun the first seed of every task and panel. Use the recorded software for close agreement."""
import experiment
import check
import gradient
import project
import residual
from experiment import HERE
import numpy as np
import pandas as pd


def verify():
    for name,module in [('trials',experiment),('projection',project),('check',check),
                        ('gradient',gradient),('residual',residual)]:
        data = pd.read_csv(HERE/(name+'.tsv'),sep='\t')
        sample = data[data.seed==data.seed.min()]
        fields = ['mse','rare'] + [k for k in ('accuracy','blend','blend_rare') if k in data]
        count = 0
        for task,group in sample.groupby('task'):
            key = (int(group.seed.min()),task)
            ref = group.set_index('arm').sort_index()
            got = pd.DataFrame(module.run(key)).set_index('arm').sort_index()
            assert got.index.equals(ref.index)
            for k in fields:
                a = pd.to_numeric(got[k],errors='coerce').to_numpy()
                b = ref[k].to_numpy()
                np.testing.assert_allclose(a,b,atol=1.e-7,rtol=1.e-6,equal_nan=True,
                                           err_msg=f'{name} {task} {k}')
            count += len(ref)
        print(name,count,'rows agree',flush=True)


if __name__=='__main__':
    verify()
