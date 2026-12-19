"""Solve the R016 discovery fit with joint_solver, check the null and lock coefficients."""
import joint_solver as js
from joint_solver import sr, np
m = sr.m


def lock(cache, out):
    with (out/'joint.tsv').open() as stream:
        rows = [r for r in m.csv.DictReader(stream,delimiter='\t') if int(r['seed'])==sr.SEED]
    assert len(rows) == 10
    chosen, = [row['model'] for row in rows if int(row['selected'])]
    x,f = sr.data(cache, 'discover')
    q = sr.spaces()[chosen]
    old = sr.MEAN / np.sqrt(((f @ sr.MEAN)**2).mean(0))
    models = dict(unspaced=sr.MEAN[:,:0], pool=sr.MEAN, selected=q, full=sr.E)
    beta = js.fits(np.column_stack([x,f]), models)
    fitted = {name:dict(dim=mat.shape[1], nuisance=b[:-5].tolist(), spacing=b[-5:].tolist())
              for (name,mat), b in zip(models.items(),beta.T)}
    b = m.fit(np.column_stack([x,f@old]))
    fitted['R015_pool'] = dict(dim=2,nuisance=b[:-2].tolist(),spacing=(old@b[-2:]).tolist())
    result = dict(seed=sr.SEED, selected=chosen, feature_ids=sr.IDX, fitted=fitted)
    (out/'locked.json').write_text(m.json.dumps(result,indent=2)+'\n')
    m.write(out/'selection.tsv',rows)
    sr.null_check(x, f, out)


if __name__ == '__main__':
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=m.pathlib.Path, default=m.HERE/'cache_r014')
    parser.add_argument('--out', type=m.pathlib.Path, default=m.HERE/'sahu_r016')
    args = parser.parse_args()
    lock(args.cache, args.out)
