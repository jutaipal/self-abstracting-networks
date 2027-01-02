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
c.setTitle("Which flight pathways can recordings distinguish?")
c.setAuthor("Self-abstracting networks • OpenAI Codex")
c.setSubject("OK, can you now use urH-ASA and actual flight recordings to narrow down the 2,400 candidate paths and identify which distributed circuits control each of the 6 DOF? Test on held-out perturbations and manoeuvres.")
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
    text(R,42,'2 January 2027',col=G,a=1);line(L,54,R,54,T,1.2)
    text(L,88,title,True,K,20)
    para(112,deck,145,n=11,step=15)
def end():
    line(L,741,R,741);text(L,760,'Drosophila melanogaster    /    Flight circuit mapping',col=G)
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
get=lambda k:json.loads((root/(k+'.json')).read_text())
a=Path('audit.json').read_bytes();checksum=hashlib.sha256(a).hexdigest()
for k,v in json.loads(a).items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
six=get('six');chk=get('verification');z=get('census');dec=get('decoder');robot=get('robot_native')
def note(y,h,title,s):
    box(54,y,504,h,'#EFF5F8')
    text(66,y+19,title,True,B)
    para(y+37,s,y+h-5,66,480)
def route(y,items):
    for j,(name,desc) in enumerate(items):
        x=54+182*j
        cell(x,y,140,44,name,desc,[B,T,O][j])
        if j:arr([(x-42,y+22),(x,y+22)])
start(1,'Flight circuits','Which paths can flight recordings distinguish?',
      'Wiring narrows the list to two strong candidate branches. Flight recordings support a role for DNa10 in descent. They cannot yet tell us which individual paths implement each of the six movements.')
box(54,159,504,62,'#F1F5F5')
for x,n,t in [(67,'2,400','paths proposed'),(222,'390','both links observed'),(386,'8','both links ≥5 contacts')]:
    text(x,185,n,True,T,16);text(x,204,t)
panel(252,'a    Two branches survived the five-contact threshold')
route(269,[('LPT49','Visual input'),('DNa10','Descending pair'),('i2','Both wings')])
para(335,'Four paths. Each visual cell connects to the opposite DNa10, which contacts both i2 motor cells. The researchers replayed the measured wingbeats on a robot [1]. The mean upward force fell from 0.899 to 0.768 body weights during activation. This result cannot isolate the contribution of i2.',377)
route(395,[('DNp03','Turn-related input'),('DNa15','Descending pair'),('b3 and i1','One side per relay')])
para(461,'Four paths. Each DNp03 connects to the opposite DNa15, which contacts b3 and i1 on its own side. These cells belong to a network implicated in rapid turns [2]. A turn can involve several body axes.',497)
panel(530,'b    How the selection worked')
para(554,'The previous search deliberately removed reference edges and proposed missing connections [3]. We restored the original counts. Of 2,400 paths, 390 had at least one contact on each link, 63 had at least three and eight had at least five. All eight were previously hidden positives. This selection came from anatomy alone.',607)
note(632,89,'What the recordings add',
     'In a held-out visual test, the linear LPT49 model predicted the mean DNa10 response better than the nonlinear search. The wing prediction had the wrong sign for both yaw directions on average. The visual cells and DNa10 were recorded in separate flies.')
end()
start(2,'Held-out manoeuvres','Motion prediction across interventions',
      'We trained on activation and tested silencing, then reversed the split. In 1,152 free-flight movies [4], the model used the first 12 ms to predict the next 18 ms.')
panel(168,'a    Reduction in mean squared error relative to constant rate')
text(54,196,'Motion',True,B);text(176,196,'Higher is better',True,B);text(475,196,'All',True,B,a=1);text(558,196,'Fast',True,B,a=1)
names=['Forward','Lateral','Vertical','Roll','Pitch','Yaw']
scores=chk['mse_gain']
for i,name in enumerate(names):
    yy=222+31*i
    text(54,yy,name)
    v=scores['all']['rate'][i]
    box(246+min(0,v)*1.68,yy-10,abs(v)*1.68,10,T if v>0 else O)
    text(475,yy,signed(v/100),a=1);text(558,yy,signed(scores['fast']['rate'][i]/100),a=1)
line(246,205,246,388,K);line(162,388,414,388,K)
for v in [-50,0,100]:
    x=246+1.68*v;line(x,388,x,392,K);text(x,406,str(v).replace('-','−')+'%',a=.5)
para(431,'Horizontal axes follow the heading at 12 ms. Fast means the 118 movies above the training set’s 90th percentile of initial angular change. The roll gain was uncertain. A 95% session bootstrap ranged from a 2% loss to a 34% gain. Pitch and yaw were worse in both transfer directions.',479)
panel(508,'b    Stronger baselines change the conclusion')
table(531,[54,210,331,449,558],['Axis','urH-ASA','Own history','Joint linear','Rate'],[
    [name]+[format(six['all']['rmse'][key][i],'.4f' if i<3 else '.3f') for key in ['joint','own','linear','rate']] for i,name in enumerate(names)],19)
para(678,'Root mean squared error is in millimetres for translations and degrees for rotations. The joint model beat all three comparators only for forward displacement, narrowly against the linear fit. These movies perturb b1 and b2. They cannot validate any of the eight b3, i1 or i2 paths.',725)
end()
start(3,'Circuit resolution','The missing measurement is side specific',
      'The two branches share outputs across sides. Even perfect totals for each motor type would give three independent equations for eight possible path contributions. Five degrees of ambiguity remain.')
panel(161,'a    Can wing and body motion reveal the perturbed motor?')
para(186,'We audited 866 free-flight files [5]. We excluded both copies of 69 pairs with identical body and wing traces under conflicting driver labels, including every i2 activation file. Further exclusions left 447 complete movies with usable labels. Only one i1 inhibition date remained.',228)
table(254,[54,267,417,558],['Inhibition comparison','Correct date pairs','Chance','Permutation tail'],[
['Before light','12 / 40','20 / 40','0.809'],['After light','18 / 40','20 / 40','0.580'],['After light, raw features','25 / 40','20 / 40','0.333']],21)
para(343,'Each test withheld one b3 and one i2 date. The search chose a feature on the other 11 dates. Its performance fell within the range obtained by all 1,287 allocations of the date labels. Date pairs share recordings. These results give no reliable basis for choosing a path from motion alone.',389)
panel(417,'b    A test of the bilateral descent branch')
para(441,'Stimulate each LPT49 side separately. Measure both DNa10 cells, left and right i2, wing strokes and body pose together. Compare each side with and without DNa10 suppression. If i2 still responds when DNa10 is suppressed, another route could carry the signal.',487)
note(501,86,'Why pair the measurements?',
     'In an ideal additive model, measuring all separate side totals raises the rank to seven. One joint measurement, such as the left i2 response to isolated left LPT49 input, can raise it to eight. This is a mathematical design result under calibrated selective readout.')
text(54,612,'Sources and scope',True,T,12)
link(54,631,'[1] Erickson et al.  Altitude control and robotic replay','https://doi.org/10.22002/j5ncb-76c22')
link(54,647,'[2] Croke et al.  Flight saccade network','https://doi.org/10.1016/j.cub.2025.11.035')
link(54,663,'[3] Berg et al.  Male CNS connectome','https://doi.org/10.1016/j.cell.2026.08.015')
link(325,631,'[4] Whitehead et al.  Flight perturbations','https://doi.org/10.7298/6jdx-1j29')
link(325,647,'[5] Ludlow et al.  Roll stability archive','https://dandiarchive.org/dandiset/001851/0.260521.0237')
text(325,663,'Open tests include motor transfer,',col=G,n=9.6)
text(325,675,'altitude transfer and load prediction.',col=G,n=9.6)
line(54,680,558,680)
text(54,701,'Analysis and figures',True,G);text(54,717,'OpenAI Codex  /  SAN',col=G)
text(264,697,'SHA-256 of the result manifest',True,G)
text(264,712,checksum[:32],col=G,n=9.2);text(264,725,checksum[32:],col=G,n=9.2)
end()
c.save()
