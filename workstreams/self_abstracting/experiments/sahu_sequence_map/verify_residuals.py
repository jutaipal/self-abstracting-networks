"""Check the reference optimiser and the reversible representation against the locked model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import selective_residuals as sr
m = sr.m


def verification(cache, out, reference=None):
    ref = reference or out/'check_lbfgs'
    ref.mkdir(exist_ok=True)
    if reference is None:
        sr.lock_model(cache,ref)
    def load(path):
        with (path/'selection.tsv').open() as stream:
            rows = list(m.csv.DictReader(stream,delimiter='\t'))
        return (m.json.loads((path/'locked.json').read_text()),
                {r['model']: float(r['loss']) for r in rows})
    lock, first = load(out)
    check, second = load(ref)
    assert lock['selected'] == check['selected'] and first.keys() == second.keys()
    error = max(abs(first[k] - second[k]) for k in first)
    assert error < 1e-6
    rows = []
    for label in ['reserve','evaluate']:
        x, f = sr.data(cache,label)
        result, changes = sr.summarize(label,x,f,check)
        with (out/'prediction.tsv').open() as src:
            actual = [r for r in m.csv.DictReader(src,delimiter='\t') if r['panel']==label]
        assert len(actual)==len(result)
        diff = max(abs(float(a['loss'])-b['loss']) for a,b in zip(actual,result))
        assert diff < 1e-6
        active, dormant = sr.encode_features(f, lock['selected'])
        restored = sr.decode_features(active, dormant, lock['selected'])
        coef = np.array(lock['fitted']['selected']['spacing'])
        pred = active @ (sr.spaces()[lock['selected']].T @ coef)
        rec = np.abs(restored-f).max()
        delta = np.abs(pred-f@coef).max()
        assert rec < 1e-10 and delta < 1e-10
        rows.append(dict(panel=label, choice=lock['selected'], max_cv_loss_diff=error,
                         max_model_loss_diff=diff, max_reconstruction_error=rec,
                         max_active_logit_error=delta))
    m.write(out/'checks.tsv',rows)
    print(rows)


if __name__ == '__main__':
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=m.pathlib.Path,default=m.HERE/'cache_r014')
    parser.add_argument('--out',type=m.pathlib.Path,default=m.HERE/'sahu_r016')
    args = parser.parse_args()
    verification(args.cache,args.out)
