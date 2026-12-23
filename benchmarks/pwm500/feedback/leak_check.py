"""Confirmation on fitting rows versus held-out rows, permuted labels, CPU, n=2048.
Found by the first long run (log in README); kept as the record of the flaw."""
import sys, tempfile, json
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H)); sys.path += [str(H.parent/'v2'), str(H.parent)]
import numpy as np, torch, data
from test_runner import motif_file
from power import PowerPanel
from fit import tensor
from feedback import ARMS
from trainloop import train_feedback
w = Path(tempfile.mkdtemp()); src = w/'m.txt'; data.DIGEST = motif_file(src)
p = PowerPanel(src, 67001, 'independent'); f = tensor(p.filters, torch.device('cpu'))
n = 2048; cut = n//2
x,_,y = p.sample(n,1,'base',np.zeros(data.M,dtype=int)); v,_,vy = p.sample(256,2,'base')
for i,part in enumerate([y[:cut], y[cut:cut+n//4], y[cut+n//4:], vy]): p.rng(700+i).shuffle(part, axis=0)
mu, sd = y[:cut].mean(0), y[:cut].std(0).clip(1e-4)
cfg = dict(batch=32, epochs=12, val=256, test=0, reps=1, target=.99)
for name,(cx,cy) in {'fitting rows (old)': (x[:cut],(y[:cut]-mu)/sd), 'held-out rows (new)': (x[cut:],(y[cut:]-mu)/sd)}.items():
    d = w/name.split()[0]; d.mkdir()
    out = train_feedback(d,'A',cfg,ARMS['dir'],x[:cut],(y[:cut]-mu)/sd,v,(vy-mu)/sd,f,67001,lambda *a:None,confirm_x=cx,confirm_y=cy)
    h = out[4]['history']
    print(f"{name}: permuted labels, confirmed per epoch {[int(r['confirmed']) for r in h]}", flush=True)
