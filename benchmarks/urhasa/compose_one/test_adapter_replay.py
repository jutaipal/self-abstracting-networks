"""Independent probability and replay checks on the archived adapter runs."""
import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from run import choices, lookup
from symbolic import stages
from terrain import coefficients, trials, weights

ROOT = Path('results')


class Replay(unittest.TestCase):
    def test_conditional_and_full_scores(self):
        # Compute class probability scores from the numerical catalogue,
        # independently of the adapter's Gram factors and formal signatures.
        for kind,banks,source,_,_ in stages():
            records = json.loads((ROOT/source).read_text())
            fits = json.loads((ROOT/'adapter'/f'{kind}_calibration.json').read_text())
            scores = {k:[] for k in fits}
            for i,(s,abc,p) in enumerate(banks[:4]):
                bank = records.get('banks',records)[str(s)]
                truth = coefficients(abc,trials())
                w = weights(p,trials())['stable']
                for name,space,rep,_,_,part in choices(s,bank,p):
                    ids = lookup(space,truth)
                    self.assertTrue(np.all(ids>=0))
                    joint = np.bincount(ids,weights=w,minlength=len(space.coeff))
                    group = np.bincount(part.groups,weights=joint)[part.groups]
                    # Quadratic loss for each of the two endpoints and cross term.
                    pred = np.stack((part.flat,part.pop))
                    hit = pred@joint
                    full = (pred*group)@pred.T - hit[:,None] - hit[None,:] + 1.
                    var = 1.-np.sum(joint**2/np.maximum(group,1.e-30))
                    if rep==0:
                        scores[name].append([])
                    scores[name][i].append((full,full-var))
            grid = np.arange(41)/40
            coef = np.stack([1-grid,grid],axis=1)
            for k,rows in scores.items():
                grams = np.mean(rows,axis=1)
                np.testing.assert_allclose(grams[:,0],fits[k]['gram'],atol=1.e-11)
                risk = np.einsum('ai,bsij,aj->bsa',coef,grams,coef)
                obj = .65*risk.mean(0)+.35*risk.max(0)
                self.assertEqual(grid[np.argmin(obj[0])],fits[k]['one_hot']['alpha_star'])
                self.assertEqual(grid[np.argmin(obj[1])],fits[k]['frozen'])

    def test_trial_and_program_counts(self):
        for kind,banks,_,_,_ in stages():
            for s,_,_ in banks[4:]:
                with gzip.open(ROOT/'adapter'/f'{s}.json.gz','rt') as stream:
                    result = json.load(stream)
                reference = json.loads((ROOT/f'{kind}_{s}.json').read_text())
                self.assertEqual(len(result['task_ids']),360)
                self.assertEqual(set(map(str,result['task_ids'])),set(result['macro_bits']))
                self.assertEqual(len(result['macro_bits']),reference['validated'])
                self.assertEqual(set(result['rows']),set(reference['rows']))
                self.assertTrue(all(len(rows)==8 for rows in result['rows'].values()))

    def test_boundary_matches_numeric_accumulator(self):
        from infer import posteriors
        from tables import design
        from run import MODES
        with np.load(ROOT/'bank_84312.npz',allow_pickle=False) as rows:
            x = rows['pool'][6,0]
            pred = rows['wide_coeff']@design(x[None])[0]
            mass = rows['wide_mass']
            labels = rows['answers'][MODES.index('wide'),6]
        _,posterior = posteriors(pred,mass,labels)
        self.assertEqual(np.count_nonzero(labels==-64),2)
        self.assertTrue(np.all(posterior[labels==-64].max(1)==np.nextafter(0.9,0.)))
