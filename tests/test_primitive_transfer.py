"""Persistent direction learning, exact body controls and program replay."""
import unittest

import numpy as np

from san.hasa import (DenseReLU,FrozenExpressions,TransferSession,fixed_grid,
                      learn_vocabulary,read_tree,select_tree,transfer_sweep)
from san.hasa.float_primitives import relative_error


def model(w):
    return DenseReLU((w.astype(np.float32),),(np.zeros(w.shape[1],np.float32),))


class TransferTests(unittest.TestCase):
    def test_planted_transfer_of_entire_expression(self):
        # Same ordered 16-input body in two networks, with different readouts.
        v = np.tile(np.array([1.,-1.,-1.,1.]),4)[:,None]
        donor = model(v*np.array([1.,2.,-4.,-2.]))
        target = model(v*np.array([3.,-1.,5.,2.,4.]))
        vocab = learn_vocabulary([donor])
        grammar = FrozenExpressions([donor],vocab)
        session = TransferSession(target,vocab,grammar=grammar)
        for depth in range(1,5):
            g = session.advance()
            self.assertEqual(grammar.matches(g)[-1],(16>>depth)*5)
        self.assertEqual(relative_error(target,g),0.)
        x = np.arange(16*19).reshape(19,16)%13
        expected = (x@v)*np.array([3.,-1.,5.,2.,4.])
        run,bill = g.prepare()
        self.assertLess(bill["multiplies"],80)
        self.assertEqual(bill["unique"],[8,4,2,1])
        np.testing.assert_array_equal(expected,run(x))
        np.testing.assert_array_equal(expected,read_tree(g.code()).logits(x))

    def test_direct_whole_body_retrieval(self):
        from benchmarks.primitive_transfer.retrieve import Bank
        v = np.tile([1.,-1.,-1.,1.],4)[:,None]
        donor = model(v*np.array([2.,1.,4.]))
        target = model(v*np.array([3.,-2.,1.,6.]))
        vocab = learn_vocabulary([donor])
        grammar = FrozenExpressions([donor],vocab)
        x = np.arange(16*10).reshape(10,16)%11
        for level in (2,3,4):
            bank = Bank(grammar,level)
            prog,row = bank.select(target,(x,target.logits(x).argmax(1)),grammar)
            self.assertEqual(row["retained"],target.weights[0].size//(1<<level))
            self.assertEqual(relative_error(target,prog),0.)
            np.testing.assert_array_equal(prog.logits(x),target.logits(x))

    def test_prefix_freeze_and_undo(self):
        net = model(np.random.default_rng(1).normal(size=(32,24)))
        v = learn_vocabulary([net])
        s = TransferSession(net,v)
        history = []
        for price in (1.,.5,2.,1.):
            g = s.advance(price,1.e6)
            for previous in history:
                for a,b in zip(previous.layers[0].tokens,g.layers[0].tokens):
                    np.testing.assert_array_equal(a,b)
            history.append(g)
            self.assertEqual(g.code(),read_tree(g.code()).code())
        self.assertEqual(s.undo().code(),history[-2].code())
        self.assertEqual(s.advance(1.,1.e6).code(),history[-1].code())
        for _ in range(4):
            s.undo()
        self.assertIs(s.current(),net)
        with self.assertRaises(ValueError):
            s.undo()

    def test_rejected_child_blocks_parent(self):
        net = model(np.random.default_rng(49).normal(size=(16,7)))
        s = TransferSession(net,fixed_grid())
        s.advance(price=.1)
        rejected = s.advance(price=2.)
        self.assertEqual(rejected.prepare()[1]["calls"],[0,0])
        self.assertEqual(relative_error(net,rejected),0.)
        s.undo()
        s.undo()
        s.advance()
        accepted = s.advance(price=2.)
        self.assertEqual(accepted.prepare()[1]["calls"],[56,28])

    def test_hidden_layer_and_dense_fallback(self):
        rng = np.random.default_rng(89)
        net = DenseReLU(tuple(rng.normal(size=shape).astype(np.float32) for shape in
                              [(32,16),(16,3)]),(np.ones(16,np.float32),np.ones(3,np.float32)),16)
        x = rng.integers(0,17,(170,32))
        gs = next(transfer_sweep(net,fixed_grid(),penalties=[0]))
        for g in gs:
            r = read_tree(g.code())
            np.testing.assert_allclose(r.logits(x),g.expand().logits(x),rtol=1.e-5,atol=2.e-5)
            self.assertEqual(r.code(),g.code())
            for bad in (g.code()[:-1],g.code()+b"1"):
                with self.assertRaises(ValueError):
                    read_tree(bad)
        choice,_ = select_tree(net,gs,x,net.logits(x).argmax(1),e=0)
        np.testing.assert_array_equal(choice.logits(x),net.logits(x))

    def test_unwitnessed_parent(self):
        rng = np.random.default_rng(124)
        a,b = [model(rng.normal(size=(16,8))) for _ in range(2)]
        v = fixed_grid()
        frozen = FrozenExpressions([a],v)
        g = next(transfer_sweep(b,v,grammar=frozen,penalties=[0]))[-1]
        self.assertEqual(g.prepare()[1]["calls"][1:],[0,0,0])


if __name__=="__main__":
    unittest.main()
