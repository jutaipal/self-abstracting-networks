"""Re-evaluate the frozen conclusions without requiring licensed audio."""
from hashlib import sha256
from pathlib import Path
import json
import unittest
from benchmarks.urhasa.voice.multisinger.f45.grade import LOCK
from san.hasa.urhasa.f45 import LocalContrast

BASE = Path(__file__).resolve().parents[1]/'benchmarks/urhasa/voice/multisinger/f45'


def get(p):
    return json.loads((BASE/(p+'.json')).read_text())


class Regression(unittest.TestCase):
    def test_frozen_models_and_transfer(self):
        self.assertEqual(sha256((BASE/'predictions.json').read_bytes()).hexdigest(),LOCK)
        grades = get('grading')
        for b in ('Matteo','Yin'):
            predicted = get('predictions')[b]
            self.assertNotEqual(b,predicted['test'])
            model = LocalContrast.from_dict(predicted['models']['fit'])
            self.assertTrue(model.supported)
            self.assertEqual((model.bins,model.index),(8,0))
            self.assertEqual(predicted['models']['reversed']['index'],7)
            self.assertFalse(predicted['models']['phase_null']['supported'])
            for value,flag in predicted['opposite']+predicted['audition']:
                self.assertEqual(value < model.threshold,flag)
            self.assertEqual(grades[b]['by_group']['mute']['flags'],6)
            self.assertEqual(grades[b]['by_group']['bare']['flags'],5)
            self.assertEqual(grades[b]['by_group']['synth']['bad_attack_flagged'],
                             10 if b=='Matteo' else 11)

    def test_no_silent_acceptance(self):
        r = get('grading')['rollback']
        self.assertEqual(len(r),12)
        self.assertEqual(sum(x['old']=='accepted' for x in r),9)
        self.assertEqual(sum(x['guard']=='failed F45' for x in r),11)
        self.assertEqual(sum(x['guard']=='missing F45' for x in r),1)
        self.assertFalse(any(x['both']=='accepted' for x in r))
        obs = get('observer')
        self.assertEqual(obs['sensitive_failures'],0)
        self.assertEqual(obs['muted30'],{'readout':145,'representation':95})
        self.assertEqual(obs['muted50'],{'readout':240})
