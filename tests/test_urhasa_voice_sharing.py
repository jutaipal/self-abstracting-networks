import json
import unittest
import numpy as np
from benchmarks.urhasa.voice.multisinger.sharing import derive, vowels, attacks, contrasts
from benchmarks.urhasa.voice.multisinger.data import BANKS, VOWELS


def read(n):
    return json.loads((derive.HERE/(n+'.json')).read_text())


class VoiceSharingTest(unittest.TestCase):
    def test_true_shared_and_specific_contrasts(self):
        # Common colour shifts cancel. Reversal should destroy transfer while
        # leaving within-bank predictability intact.
        rng = np.random.default_rng(7)
        signal = rng.normal(size=(5,10))
        p = np.tile(signal,(5,1,1))
        q = p + rng.normal(size=10)
        r = -p + rng.normal(size=10)
        common = derive.risks([p,q],[1,1]).mean((0,2,3))
        local = derive.risks([p,r],[1,1]).mean((0,2,3))
        self.assertGreater(common[0],0)
        self.assertLess(common[1],1.e-25)
        self.assertGreater(local[1],local[0])
        self.assertGreater(local[2],local[3])
        self.assertGreater(derive.weight(derive.carry([p,q]),np.ones(10,bool)),.999)
        self.assertEqual(derive.nulls([p,q])[0]['as_good'],1)

    def test_context_blocked(self):
        x = np.zeros((5,3,2))
        x[0,0] = 4
        # Same context in the other voice must be withheld for scoring.
        cost = derive.risks([x,x],[0,0])
        # If the nonzero centred row is d, the held-row error is d^2
        # there, and (d/4)^2 for each of the four other held rows.
        # An unrelated context layout instead uses the entire donor mean.
        d2 = np.array([8/3, -4/3, -4/3])[:,None]**2*np.ones((3,2))
        for voice in range(2):
            np.testing.assert_allclose(cost[voice,0],d2/5)
            np.testing.assert_allclose(cost[voice,1],d2/4)
            np.testing.assert_allclose(derive.risks([x,x],[0,1])[voice,1],4*d2/25)

    def test_matched_renderer(self):
        rng = np.random.default_rng(180)
        x = rng.normal(0,.03,6400)
        d = read('folds')['vowel']
        for b in BANKS:
            self.assertEqual(set(d[b]['banks']),set(BANKS)-{b})
            a = vowels.edit(x,d[b],'a','e','fixed')
            np.testing.assert_array_equal(a,vowels.convert(x,np.array(d[b]['template']),'a','e'))
            w = vowels.weights(d[b])
            np.testing.assert_array_equal(np.sort(w['misplaced']),np.sort(w['family']))
            self.assertTrue(np.all((w['family']>=0)&(w['family']<=1)))
            self.assertEqual(sorted(i for f in d[b]['families'] for i in f['bins']),list(range(70)))
        self.assertNotIn('Martin',read('folds')['consonant']['banks'])
        np.testing.assert_array_equal(contrasts.gated(x,None,None,np.ones(70,bool),'a','e'),x)

    def test_no_target_panel_normalization(self):
        rng = np.random.default_rng(14)
        train,query = rng.normal(size=(2,6,5,20))
        before,cv = attacks.distances(train,query)
        query[1:] *= 1000
        after,cv2 = attacks.distances(train,query)
        np.testing.assert_allclose(before[:5],after[:5])
        self.assertEqual(cv,cv2)

    def test_results(self):
        d = read('vowels')
        for method in vowels.MODES:
            trials = [r for b in BANKS for r in d['folds'][b][method]['trials']]
            self.assertEqual(len(trials),360)
            self.assertEqual(sum(t[2]==t[3] for t in trials),d['summary'][method]['hits'])
        for b,r in read('attacks').items():
            self.assertNotEqual(r['training'],b)
            self.assertEqual(sum(r['scores']['induced']['learned']['null']),720)
        for k in ['v','c']:
            rows = read('audition')[k]['rows']
            self.assertEqual(len(rows),24)
            self.assertTrue(all(r[5]==(r[2]==r[3]) for r in rows))

    def test_contrast_audit(self):
        cases = read('contrasts')
        self.assertEqual(len(cases['vowel']),10)
        self.assertEqual(len(cases['consonant']),15)
        for values in cases.values():
            for pair in values.values():
                for entry in pair:
                    self.assertEqual(np.mean(entry['transfer'])>0,entry['kind'] in ('mixed','shared'))
                    self.assertEqual(np.mean(entry['local'])>0,entry['kind'] in ('mixed','specific'))

    def test_missing_onset_cannot_pass_joint_grade(self):
        from benchmarks.urhasa.voice.multisinger.sharing.joint import grade
        for response in ('-i','?i','mi','bo'):
            self.assertFalse(grade('b','i',response)['both'])
        self.assertTrue(grade('b','i','bi')['both'])
        self.assertTrue(grade('-','i','-i')['both'])
        self.assertFalse(grade('-','i','?i')['both'])
        with self.assertRaises(ValueError):
            grade('b','i','i')

    def test_falsification_controls(self):
        checks = read('audit')
        trials = [v for a in checks.values() for v in a['trials']]
        self.assertEqual(len(trials),240)
        for case in ['intact','muted30','muted50','bare','wrong']:
            hits = sum(r[2]==r[3][case][0] for r in trials)
            self.assertEqual(hits,sum(d['vowel_hits'][case] for d in checks.values()))
        key = read('audit-key')
        grades = read('joint')
        self.assertEqual(len(key),70)
        self.assertEqual(len(grades['cases']),70)
        for (group,b,c,v,*_),entry in zip(key,grades['cases'],strict=True):
            self.assertEqual(entry['intended'],c+v)
            self.assertEqual(entry['both'],entry['heard']==entry['intended'])
