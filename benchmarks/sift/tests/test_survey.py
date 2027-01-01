"""No external traffic. Exercise the network watchdog against genuine local sockets."""
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE),str(BASE.parents[1])]
from inputs import load,save
import papers
from survey import fingerprint,stage,interval
from survey_data import Pool,order,station_values,stations
from transport import isolated,fetch,allowed

# An isolated helper starts a loopback peer. No outbound network or external DNS.
LOCAL="""
import http.client
import os
import socket
import sys
import threading
import time
assert 'OPENAI_API_KEY' not in os.environ
mode=sys.stdin.buffer.read().decode()
with socket.socket() as server:
    server.bind(('127.0.0.1',0))
    server.listen(1)
    def serve():
        with server.accept()[0] as c:
            c.recv(4096)
            if mode=='silent':
                time.sleep(20)
            elif mode=='drip':
                c.sendall(b'HTTP/1.0 200 OK\\r\\nContent-Length: 1000\\r\\n\\r\\n')
                for j in range(1000):
                    c.sendall(b'x')
                    time.sleep(.03)
            else:
                c.sendall(b'HTTP/1.0 200 OK\\r\\nContent-Length: 2\\r\\n\\r\\nok')
    threading.Thread(target=serve,daemon=True).start()
    client=http.client.HTTPConnection(*server.getsockname(),timeout=10)
    client.request('GET','/')
    sys.stdout.buffer.write(client.getresponse().read())
    client.close()
"""


class Survey(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)

    def test_hung_transports(self):
        helper=self.p/'peer.py'
        helper.write_text(LOCAL)
        with patch.dict(os.environ,OPENAI_API_KEY='test-placeholder'):
            for mode in ('silent','drip'):
                t=time.monotonic()
                with self.assertRaises(TimeoutError):
                    isolated(helper,.85,mode.encode())
                elapsed=time.monotonic()-t
                print(mode,'timeout in',round(elapsed,3),'seconds')
                self.assertLess(elapsed,3)
                self.assertEqual(isolated(helper,3,b'normal'),b'ok')

    def test_block_unknown(self):
        for name in ('https://example.org/file.csv','http://127.0.0.1:80/',
                     'https://api.crossref.org.evil.invalid/works?',
                     'https://raw.githubusercontent.com/foo/bar/main/x.csv'):
            self.assertFalse(allowed(name))
            with self.assertRaises(ValueError):
                fetch(name,100,1)
        self.assertTrue(all(allowed(x['url']) for x in order(['USW00094728'])))

    def test_failure_advances(self):
        pool=Pool(self.p,False,self.p/'STOP',time.time()+60)
        items=order()[:2]
        def body(col):
            return (col+'\n'+'\n'.join(str(i) for i in range(900))+'\n').encode()
        with patch('survey_data.fetch',side_effect=[TimeoutError('no response'),body('Count')]):
            out=stage(pool,items,0,set(),self.p/'cache',self.p/'work')
        self.assertEqual(list(out['sources']),['fpp3_melb_walkers'])
        self.assertEqual(out['cursor'],2)
        self.assertIn('TimeoutError',out['audit'][0]['reason'])
        self.assertFalse((self.p/'forecast_taylor.csv').exists())

    def test_throttle_and_skip(self):
        pool=Pool(self.p,False,self.p/'STOP',time.time()+30)
        with patch('survey_data.fetch',side_effect=OSError('HTTP 429')) as get:
            for d in order()[:4]:
                with self.assertRaises(OSError):
                    pool.read(d)
            get.assert_called_once()
        with patch.object(papers,'_failures',0),patch.object(papers,'get',side_effect=TimeoutError('silent')) as get, \
             patch.object(papers.time,'sleep'):
            for j in range(5):
                info=papers.query(self.p/f'{j}.json',f'q{j}',False,True)
                self.assertFalse(papers.features(info,12,1))
                self.assertTrue(info['error'])
            self.assertEqual(get.call_count,2)

    def test_malformed_and_partial_panels(self):
        pool=Pool(self.p,True,self.p/'STOP',time.time()+30)
        save(self.p/'m4-Hourly.csv',b'H1,12,13,14')
        d=next(x for x in order() if x['id']=='m4_H1')
        with self.assertRaisesRegex(ValueError,'blob mismatch'):
            pool.read(d)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            pool.read(d)
        self.assertEqual(fingerprint(dict(values=[1,3,9],missing=[])),
                         fingerprint(dict(values=[150,350,950],missing=[])))

    def test_noaa_flags(self):
        site='USW00094728'
        self.assertEqual(stations((site+' '*61+'GSN\n').encode()),[site])
        row=site+'201001TMAX'+'  120   '+'   37 X '+'-9999   '+'   11   '*28
        vals=station_values(row.encode(),site)
        self.assertEqual(vals[:4],['120','NA','NA','11'])
        self.assertEqual(len(vals),5479)

    def test_time_and_storage_pacing(self):
        rows=[{'stored_bytes':4000000}]
        used={'off':1000000,'on':1000000}
        regular=interval(rows,10000000,used,14400,5000)
        tight=interval(rows,480000000,used,14400,5000)
        self.assertTrue(0<regular<tight<=180)
        self.assertEqual(interval(rows,1000000,used,14000,0),0)
        self.assertEqual(interval(rows,1000000,used,0,400),0)

    def test_catalogue(self):
        seq=order()
        self.assertEqual(seq,order())
        self.assertEqual(len(seq),5052)
        self.assertEqual(len({v['url'] for v in seq}),55)
        self.assertEqual(len({v['domain'] for v in seq[:8]}),8)


if __name__=='__main__':
    unittest.main(verbosity=2)
