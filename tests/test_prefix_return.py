import unittest
import numpy as np
from san.hasa.neural_archive import DenseReLU
from san.hasa.prefix_return import fit, graph_record, direct_record, encode_collection
from san.hasa.prefix_reader import decode_collection
from san.hasa.weighted_translation import translate


def network(a):
    return DenseReLU((a,), (np.zeros(a.shape[1],"f"),), 3)


class ReturnTests(unittest.TestCase):
    def test_exact_paths(self):
        rng = np.random.default_rng(82427)
        words = rng.integers(0,2**32,(13,17),dtype=np.uint32)
        a = words.view(np.float32)
        a[~np.isfinite(a)] = 0
        a[0,:6] = [2.**-149,-2.**-126,-3*2.**-149,0,np.finfo("f").max,0.25]
        a[2:7] = 0
        net = network(a)
        g = graph_record(translate(net,graph_weight=0).blob)
        direct = direct_record(net)
        np.testing.assert_array_equal(g.words,direct.words)
        for b in range(5):
            book = fit([g],b)
            stream = encode_collection([g],book)
            self.assertEqual(stream, encode_collection([direct],fit([direct],b)))
            decoded, = decode_collection(stream)
            np.testing.assert_array_equal(direct_record(decoded).words,g.words)

    def test_held_out_escape_and_shapes(self):
        train = direct_record(network(np.zeros((3,4),"f")))
        test = direct_record(network(np.arange(-12,12,dtype="f").reshape(6,4)))
        for b in range(5):
            blob = encode_collection([train,test],fit([train],b))
            for model,record in zip(decode_collection(blob),[train,test]):
                self.assertEqual(model.divisor,3)
                np.testing.assert_array_equal(direct_record(model).words,record.words)
            for malformed in (blob[:-1],blob+b"a",b"",b"XX"+blob[2:],blob[:11]+b"\x00"+blob[12:]):
                with self.assertRaises(ValueError):
                    decode_collection(malformed)

    def test_reject_literals(self):
        net = network(np.full((4,4),0.25,"f"))
        with self.assertRaises(ValueError):
            graph_record(translate(net,math_weight=0).blob)
        with self.assertRaises(ValueError):
            fit([],1)
