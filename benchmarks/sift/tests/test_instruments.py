"""No remote data, model credentials or CUDA device required."""
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[3])]
import instruments
import survey
from survey_data import Pool,order
import evaluate
from inputs import load,save
import watch


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)

    def test_missing_key_with_gpu(self):
        argv=['watch.py','--root',str(self.root),'--openai','--gpu','--instruments',
              '--cache',str(self.root/'tmp')]
        with patch.dict(os.environ,OPENAI_API_KEY=''),patch.object(sys,'argv',argv), \
             patch.object(watch,'layout',return_value={'off':[0],'on':[1]}), \
             patch.object(survey,'run',return_value=0) as execute:
            self.assertEqual(watch.main(),0)
        self.assertEqual(execute.call_args.args[2],'')
        self.assertTrue(execute.call_args.args[1]['gpu'])
        self.assertEqual(load(self.root/'advice-status.json')['reason'],'missing API key')

    def test_missing_and_dead_links_then_success(self):
        pool=Pool(self.root,False,self.root/'STOP',time.time()+30)
        items=order()[:4]
        del items[0]['url']
        payload=b'Pageviews\n'+b''.join(str(i).encode()+b'\n' for i in range(900))
        with patch('survey_data.fetch',side_effect=[OSError('HTTP 404'),TimeoutError('stuck'),payload]):
            ev=survey.stage(pool,items,0,set(),self.root/'scratch',self.root/'work')
        self.assertEqual(ev['cursor'],4)
        self.assertEqual(len(ev['audit']),3)
        self.assertEqual(list(ev['sources']),['fpp3_otexts_views'])

    def test_incomplete_instrument_bundle(self):
        pool=Pool(self.root,True,self.root/'STOP',time.time()+30)
        with patch.dict(instruments.MANIFEST,{'nmr1.fid':{}},clear=True):
            result=instruments.measure(self.root,pool)
        self.assertIn('missing source URL',result['issues']['nmr1.fid'])
        self.assertEqual(result['checks'],{})
        self.assertGreater(len(instruments.bundle(order(),result['stream_hashes'])),5000)

    def test_gpu_failure_is_paired(self):
        def rows():
            return [dict(block_sums=[6,3,-2,1,4,0,1,-1],seed=4301)]
        expected=rows()
        evaluate.randomization(expected,False,1024)
        def fail(*a,**kw):
            raise RuntimeError('test-only CUDA failure')
        cuda=SimpleNamespace(is_available=lambda:True,mem_get_info=lambda:(6*1024**3,8*1024**3),
                             set_per_process_memory_fraction=lambda x:None)
        fake=SimpleNamespace(cuda=cuda,as_tensor=fail,float64=float)
        actual=rows()
        with patch.dict(sys.modules,torch=fake):
            self.assertEqual(evaluate.randomization(actual,True,1024),'cpu')
        self.assertEqual(expected,actual)

    def test_synthetic_positive_and_null(self):
        result=instruments.controls()
        self.assertTrue(result['recovered'])
        self.assertFalse(result['null_at_target'])
        self.assertEqual(result,instruments.controls())

    def test_unavailable_adviser_keeps_packet(self):
        import advice
        from zipfile import ZipFile
        for f in ('REPORT.md','scores.json'):
            save(self.root/f,b'original')
        with ZipFile(self.root/'review.zip','w') as z:
            z.writestr('REPORT.md',b'original')
        data=(self.root/'review.zip').read_bytes()
        def missing(*args):
            raise OSError('HTTP 404')
        advice.advise(self.root,self.root,'fake',state=self.root/'meter',transport=missing,
                      survey_rows={'scout':[{'dataset':'a'}],'review':[{'topic':'b'}]})
        self.assertEqual((self.root/'review.zip').read_bytes(),data)
        self.assertTrue((self.root/'morning.zip').exists())
        self.assertIn('unavailable HTTP 404',(self.root/'ADVICE.md').read_text())


if __name__=='__main__':
    unittest.main(verbosity=2)
