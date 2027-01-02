"""Regression checks for the conditional graph pilot."""
import json
import struct
import unittest
from unittest.mock import patch
import numpy as np
from benchmarks.boundary_replay import codec, protected, deploy, data, gate, reader, induce
from benchmarks.boundary_replay.score import references
from benchmarks.boundary_replay.freeze import all_logits

ROOT = data.HERE/'results'


class Boundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info,_,cls.nets = references(ROOT,'trained')
        cls.x = np.random.default_rng(2728).integers(0,17,(29,64))

    def test_precision(self):
        for b in range(5):
            graph,n = codec.nested(self.nets[:2],7,23,b)
            pairs,p,f = reader.unpack_graph(graph)
            self.assertEqual(sum(len(t) for _,t in pairs),n)
            for i,(net,tail) in enumerate(pairs):
                self.assertTrue(codec.same(reader.finer(net,tail,p,f),self.nets[i]))
            for bad in (graph[:-1],graph+b'!',b'bad!'+graph[4:]):
                with self.assertRaises(ValueError):
                    reader.unpack_graph(bad)

    def test_no_touch_when_safe(self):
        graph,n = codec.nested(self.nets[:1],7,15,2)
        with patch.object(protected,'finer',side_effect=AssertionError('unexpected refinement')):
            # This fixture has a positive lead on every row.
            x = self.x
            z = all_logits([codec.trim(self.nets[0],7)],x)
            x = x[np.sort(z[0],axis=1)[:,-1]>np.sort(z[0],axis=1)[:,-2]]
            self.assertGreater(len(x),0)
            out,mask,used = protected.run(struct.pack('<dB',0.,0)+graph,x)
            self.assertFalse(mask.any())
            self.assertEqual(used,0)
        out,mask,used = protected.run(struct.pack('<dB',1.e7,0)+graph,x)
        self.assertTrue(mask.all())
        self.assertEqual(used,n)
        np.testing.assert_array_equal(out,all_logits([codec.trim(self.nets[0],15)],x))

    def test_independent_of_batch(self):
        a = (data.HERE/'packets/trained.bin').read_bytes()
        out,mask,_ = protected.run(a,self.x)
        for i in [0,1,5,8]:
            z,h,_ = protected.run(a,self.x[i:i+1])
            np.testing.assert_array_equal(out[:,i:i+1],z)
            np.testing.assert_array_equal(mask[:,i:i+1],h)

    def test_envelope(self):
        for p in (7,15):
            for net in self.nets:
                z,err = reader.forward(codec.trim(net,p),self.x,p)
                truth,_ = reader.forward(net,self.x)
                self.assertTrue((abs(truth.astype(float)-z)<=err).all())
                stable = ~gate.uncertain(z,err)
                np.testing.assert_array_equal(z.argmax(1)[stable],truth.argmax(1)[stable])

    def test_discovery(self):
        r = np.random.default_rng(7932)
        x = r.normal(size=(3,300,10))
        t = x+.12*r.normal(size=x.shape)
        fit = induce.learn((x[:,:200],t[:,:200]),(x[:,200:],t[:,200:]),'parts')
        active = gate.select(bytes.fromhex(fit['learned']['code']),x)
        self.assertFalse(((x.argmax(2)!=t.argmax(2)) & ~active).any())
        self.assertTrue((~active).any())

    def test_replay_and_strict_bill(self):
        checks = json.loads((data.HERE/'packets/checks.json').read_text())
        for g in data.GROUPS:
            reports = data.fetch(ROOT/(g+'_stress.json.gz'))
            cost = reports['prices']['combined15']
            saved = (data.HERE/'packets'/(g+'.bin')).read_bytes()
            self.assertEqual(codec.sha(saved),cost['sha'])
            self.assertEqual(len(saved)+codec.fee(codec.prefix_reader,reader,gate,protected),cost['total'])
            self.assertGreater(cost['total'],reports['prices']['direct15']['total'])
            for k,row in reports['views'].items():
                self.assertEqual(checks[g][k]['native_reference_changes'],0)
                self.assertEqual(checks[g][k]['native_changes'],row['rows']['combined15']['changed'])
