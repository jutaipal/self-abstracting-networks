"""Paired Gaussian diagnostic for ThreeCreativityVectors. No music data."""
import csv
import sys
import numpy as np

from san.visionary.creativity_vectors import ThreeCreativityVectors
from san.hasa.topology import _standardize


def check(seed, n, d, k, shift):
    x = np.random.default_rng(seed).standard_normal((n, d))
    labels = np.arange(n) % k
    x[:, 0] += shift * (2 * labels - 1)
    for given in (False, True):
        fit = ThreeCreativityVectors().fit(x, labels if given else None)
        rep = fit.report_
        a, o, v = (rep.associative_subspace_dim, rep.ordinary_subspace_dim,
                   rep.visionary_subspace_dim)
        shares = [rep.variance_in_associative, rep.variance_in_ordinary,
                  rep.variance_in_visionary, rep.variance_in_noise_floor]
        assert abs(sum(shares) - 1) < 1e-9
        passed, forced = 0, 0
        if not rep.gigo_is_pure_noise:
            z = _standardize(x)[0]
            A, O = fit.assoc_basis_, fit.ordinary_global_basis_
            r = z - z @ (A.T @ A) - z @ (O.T @ O)
            m = d - a - o
            ev = np.linalg.svd(r, full_matrices=False)[1][:m] ** 2 / n
            if m:
                threshold = .85 * (1 + np.sqrt(m/n))**2 * max(float(np.median(ev)), 1e-6)
                passed = int((ev > threshold).sum())
                forced = int(passed == 0 and ev[0] > .05)
        yield (seed, n, d, k, shift, int(given), int(rep.gigo_is_pure_noise), a, o, v,
               passed, forced, *shares)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("seed n d k shift labels rejected assoc_rank ord_rank vis_rank above_edge fallback assoc_share ord_share vis_share noise_share".split())
    for shape in [(64, 5, 2, 0), (220, 40, 5, 0), (64, 5, 2, 8)]:
        for seed in range(100):
            writer.writerows(check(seed, *shape))
