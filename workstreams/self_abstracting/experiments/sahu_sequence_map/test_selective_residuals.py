import unittest
import selective_residuals as sr
import numpy as np


class ResidualTests(unittest.TestCase):
    def test_orthogonal_and_reversible(self):
        rng = np.random.default_rng(1011)
        x = rng.normal(size=(400, 5))
        bank = sr.spaces()
        self.assertEqual(len(bank), 10)
        for key, q in bank.items():
            np.testing.assert_allclose(q.T@q, np.eye(q.shape[1]), atol=1e-14)
            np.testing.assert_allclose(q@q.T@sr.MEAN, sr.MEAN, atol=1e-14)
            stored, dormant = sr.encode_features(x,key)
            self.assertEqual(stored.shape[1]+dormant.shape[1],5)
            np.testing.assert_allclose(sr.decode_features(stored,dormant,key),x,atol=1e-14)
            active = x@q
            memory = x - active@q.T
            np.testing.assert_allclose(memory@q, 0, atol=1e-14)
            np.testing.assert_allclose(active@q.T + memory, x, atol=1e-14)
            self.assertAlmostEqual(np.linalg.norm(active)**2 + np.linalg.norm(memory)**2,
                                   np.linalg.norm(x)**2)
        np.testing.assert_allclose(bank['ABC+DE']@bank['ABC+DE'].T,np.eye(5),atol=1e-14)

    def test_full_fit_is_basis_invariant(self):
        x = np.random.default_rng(16).normal(.1,1,(900,5))
        q = sr.spaces()['ABC+DE']
        np.testing.assert_allclose(x @ sr.m.fit(x), (x@q) @ sr.m.fit(x@q), atol=1e-7)

    def test_se_rule(self):
        bank = sr.spaces()
        loss = np.zeros((100,10))
        self.assertEqual(sr.choose(loss,bank,7)[0],'pool')
        col = list(bank).index('AC')
        loss[:,col] = -.05 + (-1.)**np.arange(100)
        self.assertEqual(sr.choose(loss,bank,7)[0],'pool')
        loss[:,col] -= .3
        self.assertEqual(sr.choose(loss,bank,7)[0],'AC')

    def test_loss_direction(self):
        models = {k:dict(dim=1, nuisance=[0.], spacing=[v])
                  for k,v in zip(['unspaced','pool','full','selected','R015_pool'],[0,1,2,2,1])}
        a = np.ones((10,1))
        _, changes = sr.summarize('test',a,a,dict(fitted=models))
        self.assertGreater(changes[0]['gain'],0)
        self.assertEqual(changes[2]['gain'],0)


if __name__ == '__main__':
    unittest.main()
