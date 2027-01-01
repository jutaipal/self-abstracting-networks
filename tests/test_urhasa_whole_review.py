"""Regression checks on the locked evidence. No audio or external downloads needed."""
import json
import unittest
from collections import Counter

from benchmarks.urhasa.voice.multisinger.identity.whole import HERE, BANKS
from benchmarks.urhasa.voice.multisinger.identity.continuous import preservation, RANKS
from san.hasa import f45_check


def get(stem):
    return json.loads((HERE/(stem+'.json')).read_text())


class WholeReview(unittest.TestCase):
    def test_anonymous_is_not_identified(self):
        err=dict(whole=0.,local=0.,relation=0.)
        x=dict(leaf=None,labelled='s')
        self.assertIsNone(f45_check(lambda _:preservation(err,x,x))(b''))
        x.update(leaf=1)
        self.assertTrue(preservation(err,x,x).passed)
        for key in err:
            self.assertFalse(preservation({**err,key:1.},x,x).passed)
        for key,val in [('labelled','g'),('leaf',2)]:
            self.assertFalse(preservation(err,x,{**x,key:val}).passed)

    def test_held_out(self):
        rec=get('recognition')
        rows=get('recordings')
        self.assertEqual(len({r['sha'] for r in rows}),80)
        for b in BANKS:
            names={r['local'] for r in rows if r['bank']==b}
            self.assertEqual(names,set(rec[b]['test']))
            self.assertFalse(names.intersection(rec[b]['train']))
            self.assertEqual(set(get('steps')['folds'][b]['train']),{r['local'] for r in rows}-names)
            self.assertEqual(rec[b]['scores']['induced']['permutations'],40320)
            self.assertEqual(sum(rec[b]['scores']['induced']['null']),40320)

    def test_rejections(self):
        d=get('steps')['cases']
        self.assertEqual(len(d),80)
        for r in d.values():
            self.assertEqual(tuple(z['k'] for z in r['ladder']),RANKS)
            before='source'
            for z in r['ladder']:
                if z['reasons']:
                    break
                before=str(z['k'])
            self.assertEqual(before,r['guard'])
            whole=next(z for z in r['ladder'] if str(z['k'])==r['whole'])
            self.assertTrue(whole['reasons'])
            self.assertLessEqual(whole['errors']['whole'],.22)
        self.assertEqual(d['Doro-nu.wav']['guard'],'source')

    def test_review(self):
        g=get('grading')
        self.assertEqual(len(g['panel']),24)
        self.assertEqual(g['summary']['transcriptions']['deep']['correct'],0)
        self.assertEqual(g['review']['Kumi-ra.wav']['selected'],'168')
        self.assertEqual(g['summary']['adjudication'],{'heard_reduction':15,
            'source_only':5,'unresolved_identity':2,'unresolved_quality':2})
        for n in ('Kumi-ba.wav','Kumi-pa.wav'):
            self.assertEqual(g['review'][n]['state'],'unresolved_identity')
            self.assertEqual(g['panel'][n]['source']['pcm'],g['panel'][n]['guard']['pcm'])
            self.assertNotEqual(g['panel'][n]['source']['vote'],g['panel'][n]['guard']['vote'])
        for bank in BANKS:
            self.assertEqual(Counter(k.split('-')[1][0] for k in g['panel'] if k.startswith(bank)),
                             Counter('bgkmnprs'))
