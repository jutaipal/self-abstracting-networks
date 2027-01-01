"""Run without credentials. Fail if any test tries to reach an API."""
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE.parents[1])]
import numpy as np
from inputs import dump,load,save,sha
import advice
import watch
from field import compile_sign,forward,train
from learn import proposal


def race(folder,index):
    path=folder/str(index)
    path.mkdir()
    return advice.reserve(folder/'shared',path,'review',b'payload',100000.)


def response():
    return dict(status='completed',usage=dict(input_tokens=350,output_tokens=22),
        output=[dict(type='message',content=[dict(type='output_text',
            text=json.dumps(dict(ranked=[dict(index=0,reason='Check confirmation on independent data.')])) )])])


class TestPost(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=p=Path(self.tmp.name)
        self.cache=p/'cache'
        self.cache.mkdir()
        body=b'Package,Item,Title,Rows,n_numeric\nweather,hour,Storm events,800,2\n'
        save(self.cache/'datasets.csv',body)
        save(p/'evidence.json',dict(sources={'one':dict(topic='rainfall',url='https://example.org/csv/sample/rain.csv')},audit=[dict(sha256=sha(body))]))
        save(p/'seal.json',{})
        seal=sha(dump({}))
        row=dict(id='one',arm='off',family='periodic',h=1,n=79,screen=False,adjusted=1,
                 model=dict(lags=[1],coef=[1.1],pairs=[]),gain=3.,saved_bits=-5,
                 literature=dict(status='unresolved',matches=[]))
        save(p/'scores.json',dict(seal=seal,rows=[row]))
        save(p/'corpus.json',dict(seal=seal,entries=[row]))
        save(p/'REPORT.md',b'original')
        with zipfile.ZipFile(p/'review.zip','w') as z:
            z.writestr('REPORT.md',b'original')
        self.key='FAKECREDENTIAL-FOR-TEST'
        self.state=p/'state'
        self.calls=[]
        self.net=patch('http.client.HTTPSConnection',side_effect=AssertionError('network forbidden'))
        self.net.start()
        self.addCleanup(self.net.stop)

    def invoke(self):
        def fake(key,body):
            self.assertEqual(key,self.key)
            self.assertNotIn(self.key.encode(),body)
            self.assertNotIn(b'"local"',body)
            raw=json.loads(body)
            self.assertEqual(raw['model'],'gpt-6-luna')
            self.assertEqual(raw['service_tier'],'default')
            self.assertEqual(raw['tools'],[])
            self.assertEqual(raw['max_output_tokens'],2048)
            self.assertFalse(raw['store'])
            self.assertTrue(raw['text']['format']['strict'])
            self.calls.append(body)
            return response()
        advice.advise(self.root,self.cache,self.key,state=self.state,transport=fake)

    def test_advisory_limits_and_replay(self):
        p=self.root
        before=[sha((p/k).read_bytes()) for k in ('REPORT.md','scores.json','review.zip')]
        self.invoke()
        self.invoke()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(sum(x['reserved_micro_usd'] for x in load(self.state/'attempts.json')),1_000_000)
        self.assertEqual(before,[sha((p/k).read_bytes()) for k in ('REPORT.md','scores.json','review.zip')])
        with zipfile.ZipFile(p/'morning.zip') as z:
            self.assertIsNone(z.testzip())
            self.assertIn('ADVICE.md',z.namelist())
            self.assertNotIn(self.key.encode(),b''.join(z.read(n) for n in z.namelist()))
        shutil.rmtree(p/'advice')
        self.invoke()
        self.assertEqual(len(self.calls),2)

    def test_lost_reply_never_retried(self):
        def lose(key,body):
            self.calls.append(body)
            raise TimeoutError('simulated')
        for _ in range(2):
            advice.advise(self.root,self.cache,self.key,state=self.state,transport=lose)
        self.assertEqual(len(self.calls),2)
        self.assertIn('TimeoutError',(self.root/'ADVICE.md').read_text())

    def test_race_and_expiry(self):
        with mp.get_context('fork').Pool(2) as pool:
            self.assertEqual(sum(pool.starmap(race,[(self.root,k) for k in range(6)])),2)
        self.assertTrue(advice.reserve(self.root/'shared',self.root,'scout',b'x',186401.))
        self.assertFalse(advice.reserve(self.root/'shared',self.root,'scout',b'x',296401.))

    def test_invalid_entries_and_no_freeze(self):
        (self.root/'REPORT.md').unlink()
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertFalse(self.calls)
        with self.assertRaises(ValueError):
            advice.parse(response(),[])
        with self.assertRaises(ValueError):
            advice.request('review',[dict(topic='x'*40000)])

    def test_worker_never_gets_key(self):
        with patch.dict(os.environ,OPENAI_API_KEY=self.key),patch.object(sys,'argv',
                ['watch.py','--root',str(self.root),'--openai','--cache',str(self.cache)]):
            (self.root/'REPORT.md').unlink()
            def stub(root,cfg):
                self.assertNotIn('OPENAI_API_KEY',os.environ)
                self.assertNotIn(self.key,json.dumps(cfg))
                return 2
            with patch.object(watch,'layout',return_value={'off':[0],'on':[1]}),patch.object(watch,'supervise',stub):
                self.assertEqual(watch.main(),2)

    def test_compiler_and_positive_control(self):
        self.assertEqual(compile_sign((1,-1,-1,1))['sign'],1)
        self.assertEqual(compile_sign((-1,1,1,-1))['sign'],-1)
        self.assertIsNone(compile_sign((1,1,-1,-1)))
        rng=np.random.default_rng(10291)
        x=rng.standard_normal((1024,12))
        y=x[:,0]*x[:,3]+.2*x[:,1]
        z=np.column_stack((x,np.ones(len(x))))
        plain,_=train(z,y,10291,'plain')
        loop,events=train(z,y,10291,'writer')
        self.assertTrue(any(e['action']=='installed' for e in events))
        mse=lambda p:np.mean((y-forward(z,[np.array(v) for v in p]))**2)
        self.assertLess(mse(loop),mse(plain))


if __name__=='__main__':
    unittest.main(verbosity=2)
