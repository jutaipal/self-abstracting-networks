"""Run with no real worker or process signal."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import watch


class Deadline(unittest.TestCase):
    def test_cutoff_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            marker=root/'checkpoint'
            marker.write_bytes(b'completed')
            now=[14395]
            cfg=dict(deadline=14400,cache=folder,cores={'off':[0],'on':[1]})
            proc=SimpleNamespace(pid=123,returncode=None)
            proc.poll=lambda:proc.returncode
            def stop(p):
                p.returncode=-15
            def sleep(n):
                now[0]+=n
            with patch.object(watch.signal,'signal'), patch.object(watch,'health',return_value=({},'ok')), \
                 patch.object(watch.subprocess,'Popen',return_value=proc) as launch, \
                 patch.object(watch,'stop',side_effect=stop) as halt, \
                 patch.object(watch.time,'time',side_effect=lambda:now[0]), \
                 patch.object(watch.time,'sleep',side_effect=sleep):
                self.assertEqual(watch.supervise(root,cfg),2)
            halt.assert_called_once_with(proc)
            launch.assert_called_once()
            status=watch.load(root/'status.json')
            self.assertEqual(status['failures'],0)
            self.assertEqual(status['state'],'time limit, checkpoints retained')
            self.assertEqual(marker.read_bytes(),b'completed')


if __name__=='__main__':
    unittest.main()
