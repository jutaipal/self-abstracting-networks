"""Vector plates and text for the collaborator brief. Run in the flight directory."""
import json,sys,hashlib,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
from reportlab.lib.utils import simpleSplit
for f,n in [('R','Regular'),('B','Bold')]:
    fm.registerFont(TTFont(f,'/usr/share/fonts/truetype/liberation/LiberationSans-'+n+'.ttf'))
for ch in 'Σ−Δ²×→≤τ':
    assert ord(ch) in fm.getFont('R').face.charWidths
c=Canvas(sys.argv[1],pagesize=(612,792),invariant=1)
c.setTitle("What visual motion adds to fly steering")
c.setAuthor("Self-abstracting networks • OpenAI Codex")
c.setSubject("OK, fix both and rerun. Can you find recordings where visual or haltere input is perturbed independently of body motion, and use urH-ASA to derive the distributed flight controller and test it on held-out manoeuvres in all 6 DOF?")
import numpy as np,pandas as pd
root=Path("results")
L,R=54,558
K,T,B,O,G,Q,WHT='#222222','#006E67','#405F90','#966313','#42545A','#CFD9D9','#FFFFFF'
def box(x,y,w,h,col=WHT,stroke=None,th=.9):
    c.setFillColor(color(col));c.setLineWidth(th);c.setStrokeColor(color(stroke or col))
    c.rect(x,792-y-h,w,h,fill=1,stroke=int(stroke!=None))
def text(x,y,s,b=False,col=K,n=10,a=0):
    s=str(s);font='B' if b else 'R'
    w=fm.stringWidth(s,font,n)
    x-=a*w
    assert x>36 and x+w<577,(x,y,s)
    c.setFont(font,n);c.setFillColor(color(col));c.drawString(x,792-y,s)
def line(x,y,u,v,col=Q,th=.8,dash=False):
    c.setStrokeColor(color(col));c.setLineWidth(th)
    if dash:c.setDash(3,3)
    c.line(x,792-y,u,792-v)
    if dash:c.setDash()
def arr(path,col=K,th=1.2,dash=False):
    for (x,y),(u,v) in zip(path,path[1:]):line(x,y,u,v,col,th,dash)
    d=math.atan2(v-y,u-x);p=c.beginPath();p.moveTo(u,792-v)
    for t in (d+.49,d-.49):p.lineTo(u-6*math.cos(t),792-v+6*math.sin(t))
    p.close();c.setFillColor(color(col));c.drawPath(p,fill=1,stroke=0)
def circ(x,y,r,col=T,fill=WHT,th=1.25):
    c.setFillColor(color(fill));c.setStrokeColor(color(col));c.setLineWidth(th);c.circle(x,792-y,r,stroke=1,fill=1)
def op(x,y,s,col=T,r=14):
    circ(x,y,r,col);text(x,y+4,s,True,col,12,.5)
def para(y,s,to=None,x=L,w=504,step=13.7,n=10,col=K):
    for a in simpleSplit(s,'R',n,w):
        text(x,y,a,col=col,n=n);y+=step
    if to and y-step>to:print('check flow',page,s[:23],y-step,to)
    return y
def panel(y,s):text(L,y,s,True,T,13)
def start(p,tag,title,deck):
    global page
    page=p
    c.bookmarkPage(str(p));c.addOutlineEntry(title,str(p))
    text(L,42,'SELF-ABSTRACTING NETWORKS    /    '+tag.upper(),True,T)
    text(R,42,'1 January 2027',col=G,a=1);line(L,54,R,54,T,1.2)
    text(L,88,title,True,K,20)
    para(112,deck,145,n=11,step=15)
def end():
    line(L,741,R,741);text(L,760,'Drosophila melanogaster    /    Visual replay and free flight',col=G)
    text(R,760,f'{page}   /   3',True,T,a=1);c.showPage()
def cell(x,y,w,h,title,sub,col=T):
    box(x,y,w,h,WHT,col,1.2);text(x+w/2,y+h/2-3,title,True,col,10,.5)
    text(x+w/2,y+h/2+11,sub,col=K,a=.5)
def table(y,cols,labels,rows,step=21):
    for i,row in enumerate([labels]+rows):
        for j,(x,s) in enumerate(zip(cols,row)):
            text(x,y+i*step,s,not i,B if not i else K,10,int(j>0))
        if i==0:line(L,y+6,R,y+6)
    line(L,y+len(rows)*step+7,R,y+len(rows)*step+7)
def link(x,y,s,url):
    text(x,y,s,col=B,n=9.6);c.linkURL(url,(x,792-y-3,x+fm.stringWidth(s,'R',9.6),792-y+10))
def ref(y,s,doi):link(L,y,s+'   •   '+doi,'https://doi.org/'+doi)
def signed(v):
    return f'{100*v:+.1f}%'.replace('-','−')
load=lambda k:json.loads((root/(k+'.json')).read_text())
first=load('replay');branch=load('branch');late=load('late');six=load('six')['18']['all'];data=load('ambiguity')
def num(a):return ('%.1f'%(100*a)).replace('-','−')
def sign(x):return ('%+.1f'%(100*x)).replace('-','−')+'%'
def ci(row):return ' to '.join(num(v) for v in row['ci'])
start(1,'Sensory evidence','What visual motion adds to fly steering',
      'When a tethered fly watched another fly’s turns, the display helped predict its next turning effort. The effect was small overall. A second experiment tested how well body motion predicts the next 18 milliseconds of free flight.')
panel(174,'a    Separate what the fly sees from what it does')
cell(55,195,144,50,'Donor fly','Controls the arena',B)
cell(234,195,144,50,'Recorded scene','Pattern and heat',B)
cell(413,195,144,50,'Recipient fly','Yaw torque at 20 Hz',T)
arr([(199,220),(234,220)]);arr([(378,220),(413,220)])
para(268,'In eight replay periods the recipient could turn against the tether, but its efforts could not move the display [1]. We held out complete donor–recipient pairs, linking all pairs that shared a recording date. This left five groups covering 30 recipients. The other seven periods were excluded.',310)
panel(340,'b    A learned visual correction')
cell(55,362,124,46,'Recent torque','And inferred heat',B)
cell(55,427,124,46,'Scene rotation','Four 50 ms steps',T)
cell(215,362,119,46,'Base forecast','History model',B)
cell(215,427,119,46,'Correction','Visual residual',T)
arr([(179,385),(215,385)],B);arr([(179,450),(215,450)],T)
arr([(334,385),(382,385),(382,403)],B);arr([(334,450),(382,450),(382,431)],T)
op(382,417,'+',K,14);arr([(396,417),(438,417)])
cell(438,394,119,46,'Yaw torque','Next 150 ms',K)
para(497,'A single fit to all signals raised mean squared error by 6.5% compared with torque and heat alone. We then froze the base and asked urH-ASA to predict its errors from scene rotation. This second approach was exploratory. Four of five fits used a saturating function (tanh). One selected linear terms alone.',542)
panel(574,'c    Does the correction work on unused samples?')
rows=[]
for tag,n in [('all','All windows'),('cold','Heat off'),('cold_turn','Heat off, fast turn'),('clean_cold_turn','Also passes trace check')]:
    z=late[tag];rows.append([n,f"{z['n']:,}",sign(z['base']['skill']),ci(z['base'])])
table(600,[54,310,405,558],['Display condition','Windows','MSE saved','95% interval (%)'],rows,19)
para(705,'Fast turns reach 10° in 50 ms. The trace check requires a donor match and steps below 90°. We resampled five date groups. These were new windows in the same flies. Heat was inferred from the display.',733)
end()

start(2,'Free flight','Where the six-axis forecast fails',
      'In a separate study, light activated or silenced motor neurons in freely flying flies [2]. We trained on one intervention and tested on the other, then reversed them. These flights had no independent visual replay.')
panel(175,'a    From 12 ms of body motion to three future endpoints')
line(74,225,535,225,K,1.1);line(74,225,258,225,T,4)
for j,ms in enumerate([0,4,8,12,18,24,30]):
    x=74+ms*15.36
    circ(x,225,3.5,T if ms<=12 else B,T if ms<=12 else WHT)
    text(x,246,str(ms)+' ms',col=K,a=.5)
text(164,208,'Observed',True,T,a=.5);text(431,208,'Predicted',True,B,a=.5)
para(275,'Each of the 1,152 movies contributed three four-millisecond changes in position and orientation. The model received all six channels together. It had no later wing signals, no genotype label and no prescribed control law. Both training directions selected linear histories.',324)
panel(349,'b    Error reduction against constant rates, 18 ms ahead')
low,high=-.85,.60
def X(a):return 150+(a-low)*320/(high-low)
line(X(0),380,X(0),562,G,.8)
for j,(ax,b) in enumerate(six.items()):
    y=396+j*29
    z=b['rate'];lo,hi=z['ci'];v=z['skill']
    text(54,y+4,{'X':'World X','Y':'World Y','Z':'World Z'}.get(ax,ax.capitalize()))
    col=T if v>0 else O
    line(X(lo),y,X(hi),y,col,1.6)
    circ(X(v),y,4,col,col)
    text(558,y+4,sign(v),True,col,10,1)
line(150,562,470,562,K,.8)
for v in [-.75,0,.5]:
    line(X(v),562,X(v),567,K,.8);text(X(v),583,('%.0f%%'%(v*100)).replace('-','−'),a=.5)
text(150,604,'More error',True,O);text(470,604,'Less error',True,T,a=1)
para(632,'Whiskers show 95% intervals from resampling 23 recording sessions. The first four estimates overlap zero. Pitch and yaw errors increased in both transfer directions. The positive pooled results for X, Y and Z reversed sign when testing silencing.',675)
para(696,'Fitting each axis separately also beat the joint model on X, Y, Z and roll. Position changes integrate velocity in m/s. Angular errors wrap at 180°. These are forecasts from processed kinematics, with possible smoothing across the prediction boundary.',733)
end()

start(3,'Distributed computation','Why one torque trace leaves many answers',
      'A steering computation can involve distant cells. Even if every connection in a model is fixed, measuring one turning effort leaves many possible activity patterns. We checked this directly on a fly wiring model.')
panel(175,'a    Two different motor patterns give the same yaw forecast')
for j,tag in enumerate(['A','B']):
    y=198+73*j;col=T if j==0 else B
    cell(55,y,140,49,'Activity '+tag,'3,185 source values',col)
    cell(232,y,140,49,'Motor pattern '+tag,'12 output values',col)
    arr([(195,y+24.5),(232,y+24.5)],col)
    arr([(372,y+24.5),(404,y+24.5),(404,259),(434,259)],col)
cell(434,235,123,49,'Same yaw','One readout',K)
para(346,'We used a 12 × 3,185 transfer matrix from the male fly connectome [3]. Its rank is 12. At least 3,173 independent changes in the input leave all 12 outputs unchanged. Observing only one combination of the outputs leaves even more freedom.',391)
para(412,'For illustration we chose a fixed readout and constructed two distributed solutions. They used all 3,185 sources and changed the motor pattern, yet agreed on all 28,800 predicted torques to within 0.000000001 recorder units. The readout is hypothetical. No neuron was assigned a flight-control role by this calculation.',459)
panel(493,'b    Which measurement would distinguish the models?')
para(517,'Record visual or haltere perturbations together with bilateral wing motion, motor activity and all six body coordinates in the same manoeuvre. At matched initial motion, vary the sensory signal. A candidate controller must predict the resulting change in motor output on new animals.',560)
para(583,'Then vary motor drive independently. A separate mechanics model should predict motion from the resulting wings and initial state across both interventions. A tethered haltere study [4] provides a useful sensory comparison, but lacks a free body trajectory.',628)
link(54,653,'[1] Brembs & Heisenberg (2000)   •   Replay','https://pubmed.ncbi.nlm.nih.gov/10753977/')
link(310,653,'[2] Whitehead et al. (2022)   •   Free flight','https://doi.org/10.1126/sciadv.abo7461')
link(54,675,'[3] Berg et al. (2026)   •   Male CNS','https://doi.org/10.1016/j.cell.2026.08.015')
link(310,675,'[4] Rauscher & Fox (2024)   •   Halteres','https://doi.org/10.5061/dryad.g1jwstqwj')
link(54,697,'Raw replay records and acquisition code','https://github.com/brembs/DFS_reproduction/tree/ea5ce88c2bdc3c38c726edc171b44fcc573ec8ba')
link(310,697,'Cornell free-flight archive','https://doi.org/10.7298/6jdx-1j29')
link(54,719,'OpenAI Codex   /   SAN methods and results','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways/flight/discovery/matched')
digest=hashlib.sha256(b''.join((root/(k+'.json')).read_bytes() for k in ('replay','branch','late','six','ambiguity'))).hexdigest()
text(310,719,'SHA-256   '+digest[:28],col=G)
end()
c.save()
