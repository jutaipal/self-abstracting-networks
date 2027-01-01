import json
import unittest
from hashlib import sha256

import numpy as np

from benchmarks.urhasa.voice.multisinger import adapt, data, model, train


class TransferTest(unittest.TestCase):
    def test_approved_source_gate(self):
        with self.assertRaises(ValueError):
            data.release('.', 'Milk')
        with self.assertRaises(ValueError):
            data.checked(b'changed',sha256(b'original').hexdigest())
        sources = json.loads((data.HERE/'sources.json').read_text())
        self.assertEqual(set(sources),set(data.BANKS))
        for b,src in sources.items():
            self.assertEqual(src['license'],'MIT')
            notice = (data.HERE/'notices'/(b+'.txt')).read_bytes()
            self.assertEqual(sha256(notice).hexdigest(),src['files']['LICENSE'])
        units = json.loads((data.HERE/'units.json').read_text())
        self.assertEqual(len(set(r['pcm_sha256'] for r in units)),90)
        self.assertEqual([sum(r['bank']==b for r in units) for b in data.BANKS],[35,35,20])

    def test_folds_and_permutations(self):
        report = json.loads((data.HERE/'validation.json').read_text())
        for b,v in report['transfer'].items():
            self.assertEqual(set(v['training']),set(data.BANKS)-{b})
            self.assertEqual(len(v['permuted_predictions']),120)
            self.assertAlmostEqual(v['permuted_predictions'][0],v['scores']['pool']['predicted_db'])
            self.assertEqual(sum(t[0]=='pool' and t[3]==t[-1] for t in v['trials']),
                             v['scores']['pool']['nearest'])
        self.assertEqual(sum(v['scores']['pool']['n'] for v in report['transfer'].values()),360)
        for b,v in report['onset'].items():
            self.assertNotEqual(b,v['training'])
            self.assertEqual(sum(v['scores']['ordered']['null_hist']),720)

    def test_cross_bank_row_isolation(self):
        rng = np.random.default_rng(21403)
        panels = {b:{c:rng.normal(size=(5,len(model.CENTERS))) for c in ('m','r')} for b in data.BANKS}
        before = adapt.train(panels,('Yin','m'))
        for b in ('Yin','Matteo'):
            panels[b]['m'] += 1e5
        self.assertEqual(before,adapt.train(panels,('Yin','m')))
        self.assertFalse(adapt.remaining('Martin','2','Martin','2'))
        self.assertTrue(adapt.remaining('Martin','2','Martin','1'))
        for b in data.BANKS:
            self.assertNotIn(b,train.split(panels,b))

    def test_saved_profile_and_edit(self):
        config = json.loads((data.HERE/'voices.json').read_text())
        self.assertEqual(config['units'],sha256((data.HERE/'units.json').read_bytes()).hexdigest())
        np.testing.assert_allclose(model.load_profile(),config['common'],atol=1e-12)
        x = .07*np.sin(np.arange(6001)*220*2*np.pi/24000)
        y = adapt.edit(x,'Yin','a','e')
        self.assertEqual(len(y),len(x))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(x[:840],y[:840])
        np.testing.assert_array_equal(x,adapt.edit(x,'Martin','u','u'))
        np.testing.assert_array_equal(y,adapt.edit(x,'Yin','a','e'))
        with self.assertRaises(ValueError):
            adapt.edit(x,'Milk','a','i')
        with self.assertRaises(ValueError):
            adapt.edit(x,'Martin','a','ei')
