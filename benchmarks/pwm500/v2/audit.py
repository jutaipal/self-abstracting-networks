"""Verify both archives, paired assignments, labels, truth and raw effect summaries."""
import sys,json,zipfile,io
from pathlib import Path
import numpy as np

def check(root):
    manifest=json.loads((root/'config.json').read_text())
    pairs={}
    count=0
    for seed,n,perm,method in manifest['grid']:
        path=root/f'{seed}_{n}_{perm}_{method}'
        group=(seed,n)
        with np.load(path/'truth.npz') as f:
            y=f['y']
            truth=f['delta']
            clean=f['clean']
            if group not in pairs:
                assert perm==0
                pairs[group]=(y,truth,clean)
            ref,baseline,expected=pairs[group]
            np.testing.assert_array_equal(truth,baseline)
            np.testing.assert_array_equal(clean,expected)
            for subset in np.split(np.arange(n),[n//2,3*n//4]):
                if perm:
                    assert sorted(map(bytes,y[subset]))==sorted(map(bytes,ref[subset]))
                else:
                    np.testing.assert_array_equal(y[subset],ref[subset])
        rows=json.loads((path/'rows.json').read_text())
        assert len(rows)==(5 if method=='C' else 17)
        for r in rows:
            with np.load(path/('raw_%s_%s.npz'%(r['epoch'],r['arm']))) as f:
                e=f['test'].astype(float)-clean
                assert np.isclose(r['mse'],np.mean(e*e),rtol=1e-5)
                assert np.isfinite(f['diff']).all()
                if r['arm'].endswith('pooled'):
                    np.testing.assert_allclose(np.ptp(f['diff'],axis=-1),0,atol=1e-4)
                if 'true_prior' in r:
                    assert r['true_prior']==r['true_kept']+r['true_lost']
                    assert r['weak_found']+r['strong_found']==r['true_kept']+r['true_gained']
            count+=1
    for name in ('compact','raw'):
        with zipfile.ZipFile(root/(name+'.zip')) as z:
            assert z.testzip() is None
            assert sum(k.endswith('/rows.json') for k in z.namelist())==len(manifest['grid'])
    print('Verified',count,'rows, label blocks, matched truth, predictions, retention and archives')

if __name__=='__main__':check(Path(sys.argv[1]))
