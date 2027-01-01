import unittest
import json
import numpy as np
from benchmarks.urhasa.voice.syllables.nuclei import checked_training, HERE
from benchmarks.urhasa.voice.syllables.discover import grams


class SyllableTest(unittest.TestCase):
    def test_training_indices(self):
        read = lambda n: json.loads((HERE/(n+'.json')).read_text())
        d, f, m = map(read, ['hierarchy','first','manifest'])
        ids = checked_training(d,f,m)
        self.assertEqual(len(ids), 48)
        for key,wrong in [('split','both'),('path','other'),('sha256','changed')]:
            row = d['panel'][ids[1]]
            old = row[key]
            row[key] = wrong
            with self.assertRaises(ValueError):
                checked_training(d,f,m)
            row[key] = old
        f['train'].reverse()
        with self.assertRaises(ValueError):
            checked_training(d,f,m)

    def test_direction_and_no_cross_line_kmers(self):
        a = np.array([0,1,1,0,1])
        b = a[::-1]
        np.testing.assert_array_equal(*grams([a,b],1,2))
        np.testing.assert_array_equal(grams([a,b],2,2),
                                      [[0,.5,.25,.25],[0,.25,.5,.25]])
        self.assertEqual(grams([a],4,2).sum(),1)

    def test_untrimmed_join(self):
        from benchmarks.urhasa.voice.syllables.synth import context
        # An outgoing window at 347 is valid in the full recording.
        z = tuple(range(358))
        self.assertEqual(context(z,200,347,False), ((200,201,202),(344,345,346)))
        for short in (z[:344],z[:345],z[:346]):
            with self.assertRaises(ValueError):
                context(short,200,347,False)
        with self.assertRaises(ValueError):
            context(z,357,347,False)
