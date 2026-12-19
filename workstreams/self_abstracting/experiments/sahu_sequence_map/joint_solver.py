"""Independent batched optimiser for R016. Same ridge objective and CV folds."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import selective_residuals as sr


def fits(a, bank, penalty=25.):
    """Fit all constrained models to stationarity using a shared preconditioner."""
    d = a.shape[1]
    identity = np.eye(d)
    def grad(beta):
        return penalty*beta - a.T @ sr.m.expit(-(a @ beta))
    def hessian(beta):
        p = sr.m.expit(a @ beta)
        return a.T @ ((p*(1-p))[:,None]*a) + penalty*identity

    # First solve the full problem by Newton iteration.
    full = np.zeros(d)
    for _ in range(25):
        g = grad(full)
        if abs(g).max() < 1e-7:
            break
        full -= np.linalg.solve(hessian(full), g)
    else:
        raise ArithmeticError('Full Newton solve did not converge')
    h = hessian(full)
    inv = np.linalg.inv(h)
    project, precond = [], []
    for q in bank.values():
        # Enforce C.T beta = 0 on the coefficients omitted by this subspace.
        c = np.zeros((d,5-q.shape[1]))
        c[-5:] = np.linalg.qr(q,mode='complete')[0][:,q.shape[1]:]
        t = inv @ c
        u = identity - t @ np.linalg.solve(c.T @ t,c.T) if c.size else identity
        precond.append(u @ inv)
        project.append(identity - c @ c.T)
    project = np.array(project)
    precond = np.array(precond)
    def apply(matrices, values):
        return np.einsum('kij,jk->ik', matrices, values)
    beta = (precond @ (h @ full)).T.copy()
    for _ in range(80):
        g = grad(beta)
        if np.max(np.abs(apply(project,g))) < 1e-6:
            return beta
        beta -= apply(precond, g)
    raise ArithmeticError('Restricted gradient too large')


def run(x, f, seed):
    bank = sr.spaces()
    a = np.column_stack([x,f])
    loss = np.empty((len(f), len(bank)))
    fold_id = np.random.default_rng(seed).permutation(len(f)) % 5
    for fold in range(5):
        test = fold_id == fold
        beta = fits(a[~test],bank)
        loss[test] = np.logaddexp(0, -(a[test] @ beta))
    return sr.choose(loss,bank,seed)


if __name__ == '__main__':
    parser = sr.m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=sr.m.pathlib.Path, default=sr.m.HERE/'cache_r014')
    parser.add_argument('--out', type=sr.m.pathlib.Path, default=sr.m.HERE/'sahu_r016')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    x, f = sr.data(args.cache,'discover')
    results = []
    for seed in range(sr.SEED, sr.SEED+10):
        name, rows = run(x,f,seed)
        print(seed, name, flush=True)
        results.extend(rows)
        sr.m.write(args.out/'joint.tsv',results)
