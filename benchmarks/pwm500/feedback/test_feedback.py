"""Correctness checks for detector-gradient feedback. CPU only, no benchmark data.

These test the mechanism, not the hypothesis: operator shape and bounds, exact
reversibility, memory bounds, two-hit confirmation, preservation of independent
residual predictive power, the withheld-gradient ledger, and loop resumption.
"""
import sys
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))

import numpy as np
import torch
from data import M, C, W
import feedback as fbm
from feedback import (Feedback, evidence, two_hit, redundancy_affinity, normalise,
                      suppression, gate, D, ARMS)

torch.manual_seed(0)
DT = torch.float64


def panel(n=3000, seed=0):
    """Synthetic detectors: a perfectly redundant pair, one nested specialisation
    with independent residual signal, and noise elsewhere.

    Index 0 and 1 carry the same activations and parallel effects, so the second
    is fully explained by the first. Index 2 shares part of its activity with 0
    but also carries a generator that nothing else sees. Index 3 is active but
    predicts nothing. The rest are noise.
    """
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, M, generator=g, dtype=DT)
    shared = (torch.rand(n, generator=g, dtype=DT) < .3).to(DT)
    private = (torch.rand(n, generator=g, dtype=DT) < .1).to(DT)
    z[:, 0] = shared
    z[:, 1] = shared
    z[:, 2] = .5 * shared + private
    z[:, 3] = (torch.rand(n, generator=g, dtype=DT) < .3).to(DT)
    y = torch.zeros(n, C, dtype=DT)
    y[:, 0] = 3. * shared + 2. * private
    y[:, 1] = 3. * shared
    y += .1 * torch.randn(n, C, generator=g, dtype=DT)
    b = torch.zeros(M, C, dtype=DT)
    b[0, :2] = torch.tensor([3., 3.], dtype=DT)
    b[1, :2] = torch.tensor([3., 3.], dtype=DT)
    b[2, 0] = 2.
    b[3] = .01 * torch.randn(C, generator=g, dtype=DT)
    b[4:] = .01 * torch.randn(M - 4, C, generator=g, dtype=DT)
    return z, y, b


def spectrum(a):
    return torch.linalg.eigvalsh((a + a.T) / 2)


def test_shapes_and_identity():
    z, y, b = panel()
    e, r = two_hit(evidence(z, y, 1), evidence(z, y, 2))
    g = torch.randn(M, D, dtype=DT)
    off = Feedback(lam=0., source='none', dtype=DT)
    off.observe(z, b, e, r)
    out = off.apply(g)
    assert out.shape == (M, D)
    assert torch.equal(out, g), 'lambda zero must leave gradients untouched'
    bad = Feedback(lam=.5, source='direct', dtype=DT)
    bad.observe(z, b, e, r)
    try:
        bad.apply(torch.randn(M, D + 1, dtype=DT))
    except ValueError:
        pass
    else:
        raise AssertionError('wrong gradient width accepted')
    for lam in (-.1, 1., 1.5):
        try:
            Feedback(lam=lam)
        except ValueError:
            continue
        raise AssertionError(f'lambda {lam} accepted')
    print('shapes, baseline identity and argument bounds: ok')


def test_operator_bounds():
    z, y, b = panel()
    e, r = two_hit(evidence(z, y, 1), evidence(z, y, 2))
    raw = redundancy_affinity(z, b)
    assert torch.allclose(raw, raw.T, atol=1e-10), 'affinity must be symmetric'
    assert spectrum(raw).min() > -1e-8, 'affinity must be positive semidefinite'
    s = suppression(normalise(raw), e * (1. - r))
    ev = spectrum(s)
    assert ev.min() > -1e-8 and ev.max() <= 1. + 1e-8, f'spectrum {ev.min()} {ev.max()}'
    lam = .5
    op = torch.eye(M, dtype=DT) - lam * s
    oev = spectrum(op)
    assert oev.min() > 1. - lam - 1e-8, f'operator eigenvalue {oev.min()} below 1-lambda'
    assert oev.max() <= 1. + 1e-8
    cond = float(oev.max() / oev.min())
    assert cond <= 1. / (1. - lam) + 1e-6, f'conditioning {cond} exceeds bound'
    print(f'suppression PSD, spectrum in [{float(ev.min()):.3g},{float(ev.max()):.3g}], '
          f'operator conditioning {cond:.4g} <= {1 / (1 - lam):.4g}: ok')


def test_exact_reversibility():
    z, y, b = panel()
    e, r = two_hit(evidence(z, y, 1), evidence(z, y, 2))
    g = torch.randn(M, D, dtype=DT)
    for source in ('direct', 'memory', 'combined'):
        fb = Feedback(lam=.5, rho=.9, source=source, dtype=DT)
        for _ in range(5):
            fb.observe(z, b, e, r)
        out = fb.apply(g)
        back = fb.invert(out)
        err = float((back - g).abs().max())
        assert err < 1e-9, f'{source} inversion error {err}'
        assert float((out - g).abs().max()) > 0, f'{source} applied no suppression'
    print('exact inversion of one application for all three sources: ok')


def test_memory_bounds_and_switch_off():
    z, y, b = panel()
    e, r = two_hit(evidence(z, y, 1), evidence(z, y, 2))
    fb = Feedback(lam=.5, rho=.9, source='memory', dtype=DT)
    for _ in range(40):
        fb.observe(z, b, e, r)
        ev = spectrum(fb.memory)
        assert ev.min() > -1e-8 and ev.max() <= 1. + 1e-8, f'memory spectrum {ev.max()}'
    g = torch.randn(M, D, dtype=DT)
    assert float((fb.apply(g) - g).norm()) > 0
    fb.enabled = False
    assert torch.equal(fb.apply(g), g), 'disabling feedback must restore plain gradients'
    fb.enabled = True
    fb.clear_memory()
    assert torch.equal(fb.apply(g), g), 'cleared memory must suppress nothing'
    print('memory spectrum bounded over 40 updates, reversible by switch and clear: ok')


def test_two_hit_requires_both_partitions():
    z, y, b = panel(n=4000, seed=1)
    a, c = slice(0, 2000), slice(2000, 4000)
    both = two_hit(evidence(z[a], y[a], 1), evidence(z[c], y[c], 2))[0]
    # A detector confirmed in one partition only must not pass.
    yb = y.clone()
    yb[c] = yb[c][torch.randperm(2000, generator=torch.Generator().manual_seed(3))]
    single = two_hit(evidence(z[a], y[a], 1), evidence(z[c], yb[c], 2))[0]
    assert float(both[0]) > .9, f'genuine detector not confirmed: {float(both[0])}'
    # The gate is soft, so a null margin sitting just under its reference keeps a
    # small weight. What must hold is that it stays below the decision point and
    # far below a genuine confirmation; suppression then scales as q_i q_j, so such
    # a residue contributes a few percent at most.
    assert float(single[0]) < .5, f'one-sided evidence confirmed: {float(single[0])}'
    assert float(single[0]) < .5 * float(both[0]), 'one-sided evidence not clearly weaker'
    # Permuted labels in both partitions confirm nothing.
    perm = torch.Generator().manual_seed(4)
    yp = y[torch.randperm(len(y), generator=perm)]
    shuffled = two_hit(evidence(z[a], yp[a], 1), evidence(z[c], yp[c], 2))[0]
    assert float(shuffled.max()) < .5, f'permuted labels confirmed {float(shuffled.max())}'
    assert float(shuffled.median()) < .1, f'permuted bulk gate {float(shuffled.median())}'
    assert float(both[3]) < .5, f'active but unpredictive detector confirmed {float(both[3])}'
    print(f'two-hit: genuine {float(both[0]):.3f}, one-sided {float(single[0]):.3f}, '
          f'permuted max {float(shuffled.max()):.3f} median {float(shuffled.median()):.3f}, '
          f'active decoy {float(both[3]):.3f}: ok')


def test_preserves_independent_residual():
    z, y, b = panel(n=4000, seed=2)
    a, c = slice(0, 2000), slice(2000, 4000)
    e, r = two_hit(evidence(z[a], y[a], 1), evidence(z[c], y[c], 2))
    q = (e * (1. - r)).clamp(0., 1.)
    # The duplicated pair is confirmed and adds nothing unique; index 2 carries a
    # generator nothing else sees and must keep its plasticity.
    assert float(e[1]) > .9 and float(r[1]) < .3, f'duplicate e={float(e[1])} r={float(r[1])}'
    assert float(r[2]) > .9, f'nested specialisation not independent: {float(r[2])}'
    assert float(q[1]) > .5, f'redundant detector not marked: {float(q[1])}'
    assert float(q[2]) < .1, f'independent detector marked redundant: {float(q[2])}'
    fb = Feedback(lam=.5, source='direct', dtype=DT)
    fb.observe(z, b, e, r)
    g = torch.ones(M, D, dtype=DT)
    out = fb.apply(g)
    kept = out.norm(dim=1) / g.norm(dim=1)
    assert float(kept[1]) < .85, f'redundant gradient not suppressed: {float(kept[1])}'
    assert float(kept[2]) > .99, f'independent gradient suppressed: {float(kept[2])}'
    assert float(kept[400]) > .99, f'untouched detector altered: {float(kept[400])}'
    print(f'gradient retained: redundant {float(kept[1]):.3f}, independent '
          f'{float(kept[2]):.3f}, inactive {float(kept[400]):.3f}: ok')


def test_held_ledger():
    z, y, b = panel()
    e, r = two_hit(evidence(z, y, 1), evidence(z, y, 2))
    fb = Feedback(lam=.5, source='direct', dtype=DT)
    fb.observe(z, b, e, r)
    g = torch.randn(M, D, dtype=DT)
    total = torch.zeros(M, D, dtype=DT)
    for _ in range(3):
        total += g - fb.apply(g)
    out = fb.release()
    assert torch.allclose(out, total, atol=1e-10), 'withheld ledger does not match removal'
    assert float(fb.held.norm()) == 0., 'release did not reset the ledger'
    print('withheld gradient ledger accounts for every removal and resets: ok')


def test_arm_table():
    assert set(ARMS) == {'base', 'hit', 'mem', 'dir', 'mmf', 'comb'}
    assert ARMS['base']['lam'] == 0. and ARMS['base']['permission'] == 'all'
    assert ARMS['hit']['lam'] == 0. and ARMS['mem']['lam'] == 0.
    for name in ('dir', 'mmf', 'comb'):
        assert 0. < ARMS[name]['lam'] < 1.
        assert ARMS[name]['permission'] == 'twohit'
    assert ARMS['dir']['source'] == 'direct'
    assert ARMS['mmf']['source'] == 'memory'
    assert ARMS['comb']['source'] == 'combined'
    print('six arms, feedback only where intended: ok')


def test_loop_and_resume():
    """Two short fits of the same job, one interrupted, must agree with one run."""
    from trainloop import train_feedback
    work = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(5)
        n, nv = 64, 16
        x = rng.integers(0, 4, (n, 256), dtype=np.int64)
        v = rng.integers(0, 4, (nv, 256), dtype=np.int64)
        y = rng.standard_normal((n, C)).astype(np.float32)
        cx = rng.integers(0, 4, (32, 256), dtype=np.int64)
        cy = rng.standard_normal((32, C)).astype(np.float32)
        vy = rng.standard_normal((nv, C)).astype(np.float32)
        f = torch.zeros(2 * M, 4, W)
        cfg = dict(batch=8, epochs=2)
        seen = []

        def observe(model, b, epoch, permission):
            seen.append(epoch)

        def fit(folder, epochs):
            folder.mkdir(parents=True, exist_ok=True)
            return train_feedback(folder, 'A', dict(cfg, epochs=epochs), ARMS['comb'],
                                  x, y, v, vy, f, 11, observe, warm=1,
                                  confirm_x=cx, confirm_y=cy)

        whole = fit(work / 'whole', 2)
        part = fit(work / 'split', 1)
        resumed = fit(work / 'split', 2)
        a = whole[1].detach().numpy()
        c = resumed[1].detach().numpy()
        assert np.allclose(a, c, atol=1e-5), f'resume diverged by {np.abs(a - c).max()}'
        assert (work / 'split' / 'checkpoint.pt').exists()
        info = resumed[4]
        assert info['feedback']['steps'] > 0 and info['feedback']['removed_fraction'] > 0
        assert part[4]['feedback']['updates'] == 1 and info['feedback']['updates'] == 2
        # Two epochs whole, then one before the interruption and only the second
        # after it: a resumed run must not repeat an observation already recorded.
        assert seen == [1, 2, 1, 2], f'observation epochs {seen}'
        print(f"loop resumes exactly, {info['feedback']['removed_fraction']:.3g} of "
              f'gradient mass withheld after warm-up: ok')
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    torch.use_deterministic_algorithms(True)
    test_shapes_and_identity()
    test_operator_bounds()
    test_exact_reversibility()
    test_memory_bounds_and_switch_off()
    test_two_hit_requires_both_partitions()
    test_preserves_independent_residual()
    test_held_ledger()
    test_arm_table()
    test_loop_and_resume()
    print('All feedback correctness checks passed')


if __name__ == '__main__':
    main()
