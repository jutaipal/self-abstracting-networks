import unittest

import numpy as np

from pilot import evaluate
from revision import (coordinates, features, fit, head, jacobian, limits,
                      project, screen, unit)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(91)
        self.x = self.rng.normal(size=(150, 6))
        self.y = self.rng.normal(size=(150, 3))
        self.a = np.eye(6)[:, :3]

    def test_metric_including_duplicate_column(self):
        raw = np.column_stack((self.x, self.x[:, 1]))
        m, p, t = coordinates(raw)
        z = (raw-m) @ p
        np.testing.assert_allclose(z @ t, raw-m, atol=1e-12)
        np.testing.assert_allclose(z.T @ z / len(z), np.eye(6), atol=1e-12)

    def test_caps_and_rejection(self):
        a = self.a.copy()
        a[:, 1] = unit((a[:, 0:1]+.08*a[:, 1:2]))[:, 0]
        caps = limits(a, "adaptive")
        for _ in range(30):
            w = project(self.rng.normal(size=a.shape), a, caps)
            self.assertTrue((np.diag(a.T @ w) >= np.cos(caps)-1e-12).all())
            np.testing.assert_array_equal((a.T @ w).argmax(0), np.arange(3))
        with self.assertRaises(ValueError):
            limits(a[:, [0, 0]], "adaptive")
        with self.assertRaises(ValueError):
            fit(self.x, self.y, self.a, candidates=self.a)
        with self.assertRaises(ValueError):
            fit(self.x, self.y*np.nan, self.a)

    def test_derivative_after_head_projection(self):
        x, y, w = self.x, self.y, self.a
        h, b, _ = head(x, y, w)
        d = self.rng.normal(size=w.shape)
        eps = 1.e-6
        df = (features(x, unit(w+eps*d))-features(x, unit(w-eps*d))) @ b[1:]/(2*eps)
        df -= h @ np.linalg.lstsq(h, df, rcond=None)[0]
        np.testing.assert_allclose(jacobian(x,w,h,b) @ d.T.ravel(),
                                   df.ravel(), atol=1e-8)

    def test_screen_against_direct_refit(self):
        x, y, w = self.x, self.y, self.a
        h, b, r = head(x, y, w)
        bank = np.eye(6)
        for conditional in [False, True]:
            j = jacobian(x,w,h,b) if conditional else np.empty((y.size, 0))
            base = np.column_stack((j, np.kron(h, np.eye(3))))
            def error(d):
                return np.sum((r.ravel()-d @ np.linalg.lstsq(d,r.ravel(),rcond=1e-10)[0])**2)
            gains = []
            for f in features(x,bank).T:
                alt = np.column_stack((base, np.kron(f[:, None],np.eye(3))))
                gains.append(error(base)-error(alt))
            np.testing.assert_allclose(screen(x,y,w,bank,conditional),gains,atol=1e-9)

    def test_invariance(self):
        x, y, a = self.x, self.y, self.a
        q = np.linalg.qr(self.rng.normal(size=(3, 3)))[0]
        expected = fit(x,y,a,steps=2).predict(x)
        actual = fit(x,y @ q,a[:,[2,0,1]],steps=2).predict(x) @ q.T
        np.testing.assert_allclose(actual,expected,atol=1e-9)

    def test_projection_identity(self):
        for cosine in (0., .7, 1.):
            for align in (0., .99, 1.):
                a = np.array([1., 0.])
                b = np.array([cosine, np.sqrt(1-cosine**2)])
                z = np.array([align, np.sqrt(1-align**2)])
                s = np.outer(z,b)
                d = np.outer([1., 0.],a)
                self.assertAlmostEqual(np.sum((s-d*np.sum(d*s))**2),
                                       1-(align*cosine)**2)

    def test_learned_expansion(self):
        from discovery import discover
        from pilot import problem
        x,y,_,a,_,_,_ = problem(493, "missing", 128)
        args = (x[:128],y[:128],a,(x[128:256],y[128:256]))
        for seed in [None, 912]:
            m = discover(*args, random_seed=seed, mode="fixed")
            self.assertTrue(np.isfinite(m.predict(x[256:])).all())
            self.assertEqual(m.w.shape[1], 3+int(m.added))
            self.assertTrue(0 <= m.proposal < 16)
            np.testing.assert_array_equal(m.predict(x), discover(
                *args, random_seed=seed, mode="fixed").predict(x))

    def test_repeat(self):
        self.assertEqual(list(evaluate(492,"missing",128)),
                         list(evaluate(492,"missing",128)))


if __name__ == "__main__":
    unittest.main()
