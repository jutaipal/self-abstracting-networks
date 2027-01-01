import unittest
import numpy as np

from san.hasa import (Contrast, DetailPacket, audit_contrasts, backtrack_perceptual,
                      f45_check, sequence_probes)
from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.advisers.protocol import AdviserBudget


def identity(x):
    return x


def single(encode=identity, judge=identity, x=(0,1), y=(1,0), **opts):
    return audit_contrasts([Contrast('order',x,y)], encode, judge, required=['order'], **opts)


class TestF45(unittest.TestCase):
    def test_first_collision_and_tolerance(self):
        self.assertTrue(single().passed)
        for a, stage in [(single(y=(0,1)), 'input'), (single(np.sum), 'representation'),
                         (single(identity, np.sum), 'readout'),
                         (single(tolerance=1), 'tolerance')]:
            self.assertFalse(a.passed)
            self.assertEqual(a.failed[0].outcome, stage)
        self.assertTrue(single(tolerance=.999).passed)
        self.assertTrue(single(x=[2**60], y=[2**60+1]).passed)

    def test_whole_piece_parts_and_order(self):
        x = np.arange(16)
        probes = list(sequence_probes(x))
        names = [p.name for p in probes]
        for p in probes:
            if p.name.startswith(('relation/','order/')):
                np.testing.assert_array_equal(np.sort(p.after), x)
        self.assertTrue(audit_contrasts(probes, identity, identity, required=names).passed)
        lost = audit_contrasts(probes, identity, np.sum, required=names)
        self.assertIn("relation/4/1", [r.name for r in lost.failed])
        self.assertEqual(lost.findings[1].outcome, "readout")
        # Two singleton interventions pass, a two-coordinate edit escapes.
        xor = lambda a: int(a[0]) ^ int(a[1])
        for y in [(0,1),(1,0)]:
            self.assertTrue(single(identity,xor,x=(0,0),y=y).passed)
        self.assertFalse(single(identity,xor,x=(0,0),y=(1,1)).passed)

    def test_nuisance_missing_and_bad_inputs(self):
        p = Contrast('nuisance', [1], [2], False)
        a = audit_contrasts([p],identity,identity,required=['nuisance','part'])
        self.assertEqual(a.failed[0].outcome,'nuisance')
        self.assertEqual(a.missing,('part',))
        for fn in (lambda:single(x=[np.nan]),lambda:single(tolerance=-1),
                   lambda:audit_contrasts([p,p],identity,identity,required=['nuisance']),
                   lambda:audit_contrasts([],identity,identity,required=[])):
            with self.assertRaises(ValueError):
                fn()

    def test_adviser_does_not_require_r2(self):
        a = ReasoningHelperAdviser()
        for data, fire in [({},False),({'val_r2':.9,'rare_stratum_r2':.1},True),
                           ({'f45':single()},False),({'f45':None},True),
                           ({'f45':single(np.sum)},True)]:
            self.assertEqual('F45' in a.audit_context(data).triggered_failure_modes, fire)
        advice = a.advise({'f45':single(np.sum)}, [], AdviserBudget())
        self.assertIn('f45_input_representation_readout_and_coverage',
                      advice.actions[0].params['checks'])

    def test_veto_after_restoration(self):
        packets = [DetailPacket('keep',b'AB',b'C'),DetailPacket('lose',b'A',b'BC')]
        def run(evidence):
            return backtrack_perceptual(b'ABC',packets,restore=lambda p,d:p+d,
                listen=lambda p:True,invariants={'F45':f45_check(evidence)})
        r = run(lambda p:single() if len(p)==2 else single(np.sum))
        self.assertEqual(r.selected,packets[0])
        self.assertEqual(r.trace[-1].outcome,'failed F45')
        self.assertEqual(run(lambda p:None).trace[0].outcome,'missing F45')
        with self.assertRaises(TypeError):
            run(lambda p:True)
