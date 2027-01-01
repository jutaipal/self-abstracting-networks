"""No API calls or live user directories. Use actual Linux advisory locks."""
import fcntl
import hashlib
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE/'tools'),str(HERE)]
import resume_key
from inputs import save,load


class Resume(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.root=self.home/'active'
        self.root.mkdir()
        self.lock=(self.root/'lock').open('a')
        self.addCleanup(self.lock.close)
        fcntl.flock(self.lock,fcntl.LOCK_EX)
        code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
              list(HERE.glob('*.py'))+[HERE/n for n in ('M4.csv','NAB.txt','instruments.json','sources.json')]}
        save(self.root/'config.json',dict(code=code,cache=str(self.home),instruments=True,
            offline=False,deadline=time.time()+3600,panels=0,gpu=True))
        save(self.root/'status.json',dict(state='running'))
        save(self.root/'advice-status.json',dict(reason='missing API key'))

    def test_ambiguity_and_blank_cancel(self):
        self.assertEqual(resume_key.choose(self.home),self.root)
        (self.home/'other').mkdir()
        with (self.home/'other'/'lock').open('w') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            with self.assertRaisesRegex(SystemExit,'2 active'):
                resume_key.choose(self.home)
        with patch.object(resume_key.getpass,'getpass',return_value=''), \
             patch.object(resume_key.subprocess,'run') as launch:
            resume_key.resume(self.root,HERE)
            launch.assert_not_called()
        self.assertFalse((self.root/'STOP').exists())

    def test_refuse_changed_code(self):
        cfg=load(self.root/'config.json')
        cfg['code']['learn.py']='other'
        save(self.root/'config.json',cfg)
        with self.assertRaisesRegex(SystemExit,'original checkout'):
            resume_key.resume(self.root,HERE)
        self.assertFalse((self.root/'STOP').exists())

    def test_stop_then_resume(self):
        config=(self.root/'config.json').read_bytes()
        m4=self.root/'instruments'/'m4.json'
        def close(delay):
            self.assertTrue((self.root/'STOP').exists())
            save(m4,dict(forecasts=0))
            fcntl.flock(self.lock,fcntl.LOCK_UN)
        def start(args,env,stdin,check):
            self.assertFalse(resume_key.busy(self.root))
            self.assertFalse(m4.exists())
            self.assertFalse((self.root/'STOP').exists())
            self.assertEqual(env['SIFT_RUN'],str(self.root))
            self.assertEqual(env['OPENAI_API_KEY'],'test-placeholder')
            self.assertNotIn('test-placeholder',' '.join(args))
            self.assertIn('--openai',args)
            self.assertIn('--gpu',args)
            fcntl.flock(self.lock,fcntl.LOCK_EX)
        with patch.object(resume_key.getpass,'getpass',return_value='test-placeholder'), \
             patch.object(resume_key.time,'sleep',side_effect=close), \
             patch.object(resume_key.subprocess,'run',side_effect=start) as launch:
            resume_key.resume(self.root,HERE)
            launch.assert_called_once()
        self.assertEqual(config,(self.root/'config.json').read_bytes())
        self.assertEqual(load(next(self.root.glob('pause-*/m4.json'))),dict(forecasts=0))
