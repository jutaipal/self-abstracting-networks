"""Rebuild the stellar split from Raddi et al. Tables B.1, G.1 and sibling archive."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from score import table


def extract(pdf,sample,dest):
    assert sha256(pdf.read_bytes()).hexdigest()=='308539b7386ef9125ac7fdbba665241d87505b66f012fa49ebd7eb745301e8e8'
    assert sha256(sample.read_bytes()).hexdigest()=='f602e8d5c4403617e292d2a93a5b7f5f260866d48cdeced561b4e03bb73453be'
    text = subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode()
    b = text.split('Table B.1: Relevant Gaia parameters of the studied white dwarfs.')[1].split('Notes.')[0]
    gaia = {}
    for line in b.splitlines():
        if '±' not in line:
            continue
        fields = line.split()
        i = fields.index('±')
        name = ''.join(fields[:i-3])
        assert name not in gaia
        gaia[name] = dict(gaia=fields[i-3],parallax_mas=fields[i-1],
                          G=fields[-3],BP=fields[-2],RP=fields[-1])
    sample = json.loads(gzip.decompress(sample.read_bytes()))[-1]
    assert sample['name']=='ProperMotion'
    rows,train,hidden = [],[],[]
    for name,(r,t),v,sd in zip(sample['ids'],sample['x'],sample['y'],sample['sd'],strict=True):
        # This SPY object also has a recent measurement. Hold out both versions from fitting.
        role = ('overlap' if name=='WD 1544−377b' else
                'spy' if name.startswith(('WD','HE','HS')) else 'new')
        key = name.replace(' ','').removesuffix('b')
        rows.append(dict(id=name,group=role,**gaia[key]))
        obs = dict(id=name,v_kms=v,sd_kms=sd,lines='Ha' if key=='1426−5716' else 'Ha+Hb')
        if role=='new':
            train.append(dict(**obs,R=r,T=t))
        else:
            hidden.append(obs)
    assert len(rows)==len(set(r['gaia'] for r in rows))==50 and len(train)==33
    # Test parallax scale against example distance. B.1 header says arcseconds
    # but 9.33 corresponds to about 107 pc, as listed in G.1.
    assert np.isclose(1000/float(rows[0]['parallax_mas']),107,atol=1)
    dest.mkdir(exist_ok=True,parents=True)
    for fn,records in [('gaia',rows),('training',train),('targets',hidden)]:
        table(dest/(fn+'.csv'),records)


if __name__=='__main__':
    extract(*map(Path,sys.argv[1:]))
