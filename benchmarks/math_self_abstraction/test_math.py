import unittest
import numpy as np
from algebra import F, P, D, construct, evaluate
from tasks import dataset, check
from abstract import learn, ZERO, score, word, encode, decode, optimal, bits, header
from recognise import fit, infer, inputs, shortlist


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.batches = dataset(72001)
        cls.train = construct(cls.batches[0][0])

    def test_basis(self):
        np.testing.assert_array_equal(P @ F, np.eye(D))
        for y, truth, _, _ in self.batches:
            a = construct(y)
            np.testing.assert_array_equal(a[:, 0], truth)
            np.testing.assert_array_equal(a[:, 1] @ F, truth)

    def test_identity_disjoint(self):
        for null in (False, True):
            _, batches = dataset(72001, null)
            seen = set()
            for y, a, _, _ in batches:
                ids = set(map(tuple, a))
                self.assertEqual(len(ids), len(y))
                self.assertFalse(seen & ids)
                seen.update(ids)
                self.assertEqual(len(set(map(tuple, y))), len(y))

    def test_negative_control(self):
        # x(x-1)...(x-9) vanishes on every observation.
        y = np.zeros((1, D), dtype=np.int64)
        self.assertEqual(evaluate(construct(y)[:, 0], [10])[0, 0], 0)
        self.assertEqual(int(np.prod(10-np.arange(D))), 3628800)
        with self.assertRaises(ValueError):
            construct(np.eye(D, dtype=np.int64))

    def test_price_and_rollback(self):
        rng = np.random.default_rng(72001)
        v = np.array([0, 1, -1, 3, -4, 127, -128, 2**20-1, -(2**20), 10**7])
        for c in v:
            a = np.full((1, 2, D), c, dtype=np.int64)
            self.assertEqual(score(a, ZERO, 0).item(), len(word(a[0, 0])))
        for mode in (0, 1, 2):
            for k in (0, 1, 7, 16, 31):
                lib = np.concatenate([ZERO, self.train[:k]])
                x = self.train[-42:]
                idx = rng.integers(k+1, size=(len(x), 3))
                np.testing.assert_array_equal(score(x, lib, mode, idx),
                                              np.take_along_axis(score(x, lib, mode), idx, 1))
                # Include deliberate non-minimal calls, including exceptions and negatives.
                ids = idx[:, 0]
                stream = encode(x, lib, mode, ids)
                self.assertEqual(len(stream), header(lib[1:], mode)+bits(x, lib, mode, ids).sum())
                check(decode(stream, len(x)), x[:, 0])
                for bad in [stream[:-1], stream+"0"]:
                    with self.assertRaises(ValueError):
                        decode(bad, len(x))

    def test_dictionary(self):
        for mode in (0, 1, 2):
            lib, trace = learn(self.train, mode)
            ids = optimal(self.train, lib, mode)
            total = len(encode(self.train, lib, mode, ids))
            flat = len(encode(self.train, ZERO, mode, np.zeros(len(ids), dtype=int)))
            self.assertEqual(total, min([flat]+[r[0] for r in trace]))
            check(decode(encode(self.train, lib, mode, ids), len(ids)), self.train[:, 0])
            self.assertEqual(len(learn(ZERO, mode)[0]), 1)

    def test_teacher_and_replay(self):
        lib, _ = learn(self.train, 2)
        f = inputs(self.batches[0][0], self.train, "both")
        y = optimal(self.train, lib, 2)
        def predict():
            return shortlist(infer(fit(f, y, len(lib), 77, steps=5), f))
        x = predict()
        np.testing.assert_array_equal(x, predict())
        self.assertTrue((x[:, 0]==0).all())
        self.assertTrue((score(self.train, lib, 2, x).min(1) >=
                         score(self.train, lib, 2).min(1)).all())


if __name__ == "__main__":
    unittest.main()
