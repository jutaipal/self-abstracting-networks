"""Render the three-page brief with ReportLab 4.4.10. Run after replay.sh."""
from pathlib import Path
import hashlib
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

here = Path(__file__).resolve().parent
out = here/'out'
import csv
s = json.loads((out/'summary.json').read_text())
stars = json.loads((out/'stellar_scores.json').read_text())
with (out/'positions.csv').open() as f:
    rows = list(csv.DictReader(f))
phase = s['phase']
digest = hashlib.sha256(b''.join(f.read_bytes() for f in sorted(out.glob('*.json')))).hexdigest()
commit = '191f4210f4f556fcc8af845b63a297153b64fa82'
link = 'https://github.com/jutaipal/self-abstracting-networks/tree/'+commit+'/benchmarks/urhasa/backward_forward/common_present/physics/design/extension'
c = Canvas(str(here/'Gravity_data_extension.pdf'),pagesize=(612,792),invariant=1)
c.setTitle('Gravity tests across source positions, clock links and white dwarfs')
c.setAuthor('OpenAI Codex | Research question by Jussi Taipale')
ink,teal,blue,ochre = '#222222','#006B67','#496486','#986019'
regular,bold = 'Helvetica','Helvetica-Bold'


def text(x,y,t,size=10,b=False,col=ink,align='left',href=''):
    f = bold if b else regular
    w = c.stringWidth(t,f,size)
    x -= {'left':0,'right':w,'centre':w/2}[align]
    assert x>=43 and x+w<=569,(t,x,x+w)
    c.setFont(f,size)
    c.setFillColor(HexColor(col))
    c.drawString(x,y,t)
    if href:
        c.linkURL(href,(x,y-2,x+w,y+size))


def para(y,t,x=54,w=504,size=10,step=14):
    for s in simpleSplit(t,regular,size,w):
        text(x,y,s,size)
        y -= step
    return y


def line(x,y,a,b,col=ink,lw=.8):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.line(x,y,a,b)


def dot(x,y,col,r=4):
    c.setFillColor(HexColor(col))
    c.circle(x,y,r,stroke=0,fill=1)


def header(page,title,deck):
    text(54,745,'SELF-ABSTRACTING NETWORKS    /    QUANTUM MECHANICS AND GRAVITY',10,True,teal)
    text(558,745,'1 January 2027     /     '+str(page),10,False,ink,'right')
    line(54,735,558,735,teal,1.2)
    text(54,701,title,20,True)
    assert para(676,deck,size=11,step=15)>=624


def note(y,t):
    c.setFillColor(HexColor('#EFF4F8'))
    c.rect(54,y-67,504,67,fill=1,stroke=0)
    text(66,y-16,'FOR SPECIALISTS',10,True,blue)
    assert para(y-32,t,66,480,9.6,13)>=y-73


def footer():
    line(54,74,558,74,teal)
    text(54,56,'Research question   Jussi Taipale',9,True)
    text(54,42,'Analysis and code   OpenAI Codex',9)
    text(558,56,'Results SHA-256    /    '+digest[:32],8.5,False,ink,'right')
    text(558,42,digest[32:]+'     /    Code '+commit[:8],8.5,False,teal,'right',link)
    c.showPage()


def bar(y,label,value,scale,col,fmt):
    text(54,y-3,label)
    line(201,y,201+value*scale,y,col,6)
    text(213+value*scale,y-3,fmt.format(value),10,False,col)


header(1,'A phase correction fails to generalise',
    'Two measurements suggested adding 95 milliradians to a simple model of an atom interferometer. At four other positions this correction nearly tripled the average error.')
for i,(v,t) in enumerate([('9 runs','Three phase readings per run'),('2 positions','Used to estimate the offset'),
                          ('4 positions','Held out together')]):
    x = 54+i*170
    c.setFillColor(HexColor('#F2F5F5'))
    c.rect(x,572,164,53,fill=1,stroke=0)
    text(x+9,605,v,13,True,teal)
    text(x+9,585,t)

text(54,545,'a   Offset needed at each position',12,True)
text(54,524,'Observed minus calculated phase in milliradians. Whiskers show ±1 combined standard error.')
def xpos(v):
    return 336+v*1.16
for i,row in enumerate(rows[::-1]):
    y = 486-i*24
    r,e = float(row['offset_mrad']),float(row['rss_mrad'])
    col = ochre if i<2 else teal
    role = 'Calibration' if i<2 else 'Test'
    text(54,y-3,role,10,False,col)
    text(160,y-3,f"{100*float(row['m']):+.2f} cm",10,False,ink,'right')
    line(xpos(r-e),y,xpos(r+e),y,col,1.5)
    dot(xpos(r),y,col)
    text(558,y-3,f"{r:+.1f}",10,False,col,'right')
line(xpos(-130),345,xpos(150),345)
line(xpos(-130),345,xpos(-130),501)
for v in [-100,0,100]:
    line(xpos(v),345,xpos(v),340)
    text(xpos(v),328,str(v),10,False,ink,'centre')
text(54,292,'b   Mean absolute error on the four withheld positions',12,True)
for i,(label,k,col) in enumerate([('Unadjusted model','nominal',teal),('Zero excess phase','midpoint',blue),
                                  ('Original offset added','original_offset',ochre)]):
    bar(264-29*i,label,phase['scores'][k]['mae'],2.18,col,'{:.1f} mrad')
note(166,'The test covers a different range of source positions in the same apparatus. The calculation simplifies the pulse sequence and atom trajectories. Overstreet et al. (Science, 2022) report agreement with their full calculation. The failure here concerns a proposed correction to our simplified one.')
footer()

header(2,'Which measurement carries the discrepancy?',
    'The wide interferometer follows the movement of the source closely. Subtracting the average of two narrow probes leaves a small, noisy difference that is difficult to predict.')
text(54,613,'a   Errors by phase channel',12,True)
text(54,592,'Mean absolute errors in milliradians at the four test positions. Narrow probes use the published scaling.')
for i,(label,key,col) in enumerate([('Wide interferometer','wide',teal),('Upper probe','top',ochre),
                                   ('Lower probe','bottom',blue)]):
    bar(558-30*i,label,phase['channels'][key]['mae'],4.27,col,'{:.1f} mrad')
para(464,'Only the actual assignment of the four measurements to their positions gave the smallest error for the wide channel. For the phase difference, 10 of 24 assignments did as well or better than the actual one. This small comparison gives little reason to favour the simplified phase model.')
text(54,394,'b   What if we average the repeated runs differently?',12,True)
text(54,371,'The two calibration positions have three and two runs respectively. All four test positions have one run.')
for j,(name,x) in enumerate([('Weighting of calibration data',54),('Offset, mrad',379),('Test error, mrad',553)]):
    text(x,337,name,10,True,ink,'right' if j else 'left')
line(54,328,558,328)
for j,(name,key) in enumerate([('Equal weight per run within each position','equal'),
       ('Inverse variance by channel','channel_iv'),('Inverse variance by phase difference','run_iv')]):
    z = phase['aggregation'][key]
    y = 306-23*j
    text(54,y,name)
    text(379,y,f"{z['offset']:+.1f}",10,False,ink,'right')
    text(553,y,f"{z['test_mae']:.1f}",10,False,ink,'right')
para(226,'All six choices of one run per calibration position also made prediction worse. A useful repeat would interleave both sides of the source and save the full covariance of the three measured phases.')
note(166,'Whiskers assume independent reported errors. Even allowing the largest standard deviation consistent with those marginal errors, the fixed 95 mrad correction misses three of four test points by over two such units. Smaller common offsets can fit all six positions under this conservative check.')
footer()

header(3,'A stronger test across observing programmes',
    'Gaia brightness, colour and parallax let us try to predict gravitational redshift without using stellar radii fitted with the answer. The simplest mass assumption did best.')
text(54,613,'a   White dwarf redshift error on 16 stars',12,True)
text(54,592,'Mean absolute error expressed as a velocity. The conversion from Gaia data was trained on 33 other stars.')
for i,(label,k,col) in enumerate([('Fixed at 0.6 solar masses','constant_mass',teal),('Training median','median',blue),
            ('Direct regression','direct',blue),('Cold star relation','cold',blue),('Inverted stellar relation','inverse',ochre)]):
    bar(558-27*i,label,stars['all'][k]['mae'],22,col,'{:.2f} km/s')
para(418,'The inverted relation beat direct regression on only 2 of 16 stars. It also failed to beat shuffled assignments. Excluding WD 1147+255, whose companion velocity the authors questioned, preserved the ordering. The same paper supplied both groups (Raddi et al., 2025, Tables B.1 and G.1).')
text(54,348,'b   What the extra laboratory data can resolve',12,True)
para(324,'Three clock comparisons agreed with the usual gravitational redshift within one combined error. Only the German link distinguished both 1% changes from the standard coefficient at twice the quoted errors. The Galileo satellite analysis also agreed, and was kept separate.')
para(259,'Combining the six neutron fits reproduced the published mean of 9.8078 m/s². Their unusually small scatter warrants checking shared errors. Resolving the relative calibration of two different starting levels still requires separate transition frequencies.')
text(54,199,'Question from Jussi Taipale',10,True,teal)
text(54,182,'“OK can you load more data, check the other threads also”')
note(166,'The same apparatus or catalogue can carry shared errors. All tests are retrospective and the analyst could read the papers. Predictions were committed before scoring. The linked results include source tables, complete scores, control tests and replay commands.')
footer()
c.save()
