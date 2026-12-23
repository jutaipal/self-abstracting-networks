import numpy as np
from pathlib import Path
import pandas as pd
mats={k:d.iloc[:,1:].to_numpy() for k,d in pd.read_csv('matrices.tsv',sep='\t').groupby('matrix')}
parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 765" width="1030" height="765"><rect width="1030" height="765" fill="white"/><g font-family="Arial, Helvetica, sans-serif" fill="#222222">']
def label(x,y,s,bold=False,anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{20 if bold else 17}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>')
def panel(i,j,key,title,scale,detail):
    x,y=60+330*i,60+348*j
    label(x,y-26,chr(97+i+3*j)+'   '+title,True)
    m=mats[key]
    for r in range(12):
        for c in range(12):
            v=m[r,c]
            color='#137974' if v>=0 else '#ac7117'
            opacity=min(1,abs(v)/scale)
            parts.append(f'<rect x="{x+c*22+c//4*3}" y="{y+r*22+r//4*3}" width="21" height="21" fill="{color}" fill-opacity="{opacity:.4f}"/>')
    for k in range(3):
        label(x+44+k*91,y+291,'F'+str(k+1),anchor='middle')
        if i==0:label(x-10,y+50+k*91,'F'+str(k+1),anchor='end')
    label(x,y+315,detail)
for j,(case,tag) in enumerate([('aligned','Signal'),('perm','Null')]):
    for i,(key,name,scale) in enumerate([('general_corr','correlation',1),('general_gain','general gain',1.1),('private_after_general','private gain',.11)]):
        m=mats[case+'_'+key]
        peer=(np.arange(12)//4)[:,None]==(np.arange(12)//4)
        other=m[peer&~np.eye(12,dtype=bool)].mean()
        panel(i,j,case+'_'+key,tag+' · '+name,scale,f'Self {np.diag(m).mean():.3f}    Peer {other:.3f}')
label(60,747,'Rows give source, columns give target. Teal positive, ochre negative. Full colour at 1, 1.1 and 0.11 respectively.')
parts.append('</g></svg>')
Path('transfer.svg').write_text('\n'.join(parts))
