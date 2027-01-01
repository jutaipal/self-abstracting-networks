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
c.setTitle('Where is the flight computer? | Sensory feedback and six degrees of freedom')
c.setAuthor('Self-abstracting networks research • generated with OpenAI Codex')
c.setSubject('Research question in the original request — “OK, but where is the flight computer, and the input output system to control each of the degrees of freedom”')
root=Path('results')
import csv
A=json.loads((root/'checks.json').read_text())
C=json.loads((root/'control.json').read_text())
with (root/'signals.csv').open() as f:
    raw={r['readout']:r for r in csv.DictReader(f) if r['domain']=='visual'}
win=C['grid'][C['chosen']]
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
    line(L,741,R,741);text(L,760,'Flight control in Drosophila    /    Evidence and model',col=G)
    text(R,760,f'{page}   /   4',True,T,a=1);c.showPage()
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
start(1,'Flight control','Where is the fly’s flight computer?',
 'The fly distributes control between its brain and the thoracic nerve cord. It can move in six ways by changing the force from its wings and turning that force in space.')
panel(158,'a    Two routes for feedback')
cell(54,181,139,43,'Eyes and antennae','Image motion, airflow')
cell(235,181,140,43,'Brain','Motion and heading')
cell(416,181,142,43,'Descending neurons','Commands to thorax')
arr([(193,202),(235,202)]);arr([(375,202),(416,202)])
cell(54,265,139,43,'Halteres','Rotation, wingbeat timing',B)
cell(235,265,140,43,'Thoracic nerve cord','Steering and timing',B)
cell(416,265,142,43,'Wings and body','Forces and moments',O)
arr([(487,224),(487,244),(305,244),(305,265)],T)
arr([(193,286),(235,286)],B);arr([(375,286),(416,286)],B)
arr([(487,308),(487,330),(123,330),(123,308)],O)
arr([(487,330),(43,330),(43,202),(54,202)],O)
text(305,345,'Body motion changes the sensory input',col=O,a=.5)
para(369,'Motion-sensitive cells in the optic lobes analyse the moving scene. The central complex helps maintain a heading relative to landmarks. The halteres are vibrating organs behind the wings. They can feed rotation signals directly to steering circuits in the thorax [1–4].',407)
panel(433,'b    The six degrees of freedom')
text(54,456,'Motion',True,B);text(146,456,'Relevant input',True,B);text(322,456,'How the fly changes motion',True,B)
line(L,463,R,463)
for j,(name,stim,motion) in enumerate([
 ('Forward','Ground motion and wind','Pitch tilts the net force fore or aft.'),
 ('Sideways','Lateral image motion','Banking tilts the force sideways.'),
 ('Vertical','Vertical image motion','Both wings change upward force.'),
 ('Roll','Rotation and visual slip','Left and right stroke amplitudes differ.'),
 ('Pitch','Rotation and visual slip','Both wings shift their forward reach.'),
 ('Yaw','Rotation and heading error','Wing rotation changes left–right drag.')]):
    y=483+j*25;text(L,y,name,True);text(146,y,stim);text(322,y,motion)
line(L,618,R,618)
para(642,'When the fly banks, part of its lift points sideways. Maintaining altitude then requires extra force. DNg02 cells help regulate stroke amplitude. DNa15 and DNb01 help initiate rapid turns that combine banking and changes in heading [1, 4, 10].',680)
para(699,'The table gives dominant routes near hover. A moving visual scene can mimic self-motion, and wind can separate airspeed from ground speed. The sensory system has to resolve these ambiguities [8].',727)
end()
start(2,'Identified circuits','From visual motion to a change in lift',
 'Altitude control gives the clearest link from a sensory signal to an action. Published experiments measured descent, and the male wiring graph lets us inspect the individual cells along the way.')
panel(163,'a    A descending command reaches both wings')
cell(54,183,145,46,'Left optic lobe','LPT27  •  557838')
cell(54,265,145,46,'Right optic lobe','LPT27  •  11117')
cell(245,183,129,46,'Left DNa10','523329',B)
cell(245,265,129,46,'Right DNa10','10379',B)
for y in [206,288]:
    arr([(199,y),(245,y)],T)
    arr([(199,y),(245,494-y)],T,.9)
    line(374,y,396,y,B,1.3)
line(396,206,396,288,B,1.3)
arr([(396,247),(424,247)],B)
box(424,177,134,140,WHT,O,1.2)
text(491,196,'Wing motor cells',True,O,a=.5)
text(470,215,'Left',True,a=.5);text(527,215,'Right',True,a=.5)
for j,(k,pair) in enumerate([(k,A['pairs'][k]) for k in ['b3','i1','i2']]):
    y=239+j*29;text(434,y,k,True,O)
    text(471,y,pair[0],a=.5);text(528,y,pair[1],a=.5)
para(341,'Downward image motion excites LPT27 and LPT49, which feed DNa10. Activating DNa10 reduces wingstroke amplitude and upward force. Flies descend in free flight [5]. Both LPT27 cells route to both DNa10 cells in our graph. LPT49 is omitted here because we did not verify its male cell IDs.',380)
para(399,'The six strongest direct motor outputs of the DNa10 pair in the visual flow graph [9] match the six b3, i1 and i2 cells named by the experiment [5]. Together they carry 84% of the pair’s direct flow to wing motor cells. This proportion describes the routing model. It does not measure muscle recruitment.',439)
panel(465,'b    Pitch control combines the present with the recent past')
para(487,'A perturbation that tips the body elicits a change in how far forward the wings sweep. A simple feedback law predicts that correction from delayed pitch rate and its integral, the accumulated angle error [6].',520)
cell(54,551,112,44,'Pitch rate q','After a delay')
cell(222,526,142,40,'Rate term  ×  Kp','b2 contributes',B)
cell(222,604,142,40,'Integral  ×  Ki','b1 contributes',B)
arr([(166,573),(192,573),(192,546),(222,546)])
arr([(192,573),(192,624),(222,624)])
arr([(364,546),(410,546),(410,569)])
arr([(364,624),(410,624),(410,601)])
op(410,585,'Σ',T,15);arr([(425,585),(450,585)])
cell(450,563,108,44,'Wing sweep','Correction',O)
para(675,'Kp and Ki set the strength and sign of each correction. Perturbing b1 preferentially altered the angle term, and perturbing b2 altered the rate term. The experiment links muscles to functions. It leaves the location of the integrator open. In roll, stroke asymmetry can begin in about 5 ms [7].',720)
end()
start(3,'Computational test','A small error can hide a steering signal',
 'A model can reproduce the combined drive to the two wings and miss the difference between them. We tested both quantities in the adult male visual-to-wing map.')
panel(159,'a    How much of each wing signal survives?')
para(181,'We followed all 258,841 edges with positive visual flow to 67 wing motor cells [9]. The model divides each signal in proportion to outgoing flow and sums inputs at each junction. Five patterns give 9.87% overall error but 95.0% error for the b3 difference. Below, we compare two fits with ten patterns each.',220)
text(L,248,'Pair',True,B);text(111,248,'Ten modes, overall fit',True,B);text(375,248,'Ten modes, steering included',True,T)
for j,k in enumerate(A['pairs']):
    y=274+27*j;v=float(raw[k+'_diff']['e10']);w=win['readout_error'][2*j+1]
    text(L,y,k,True)
    for x,val,col in [(111,v,B),(375,w,T)]:
        box(x,y-8,189*val,9,col);text(x+189*val+6,y,f'{100*val:.1f}%',col=col)
for x in (111,375):line(x,258,x,416,K)
para(440,'Each bar measures the error in a left–right difference across all 3,185 visual inputs, divided by the size of that difference in the full model. The axes use the same scale. A large percentage can occur when the difference is small compared with the common signal.',479)
panel(505,'b    Protecting the differences during compression')
para(527,'We included six bilateral sums, six differences and the pooled b3, i1 and i2 signal. We scaled each by its own magnitude. How many modes keep both the overall error and every selected error below 10%?',566)
table(595,[54,333,443,558],['Search objective','Modes','Overall error','Worst of 13'],
    [['Overall fit alone',52,f"{C['grid'][0]['global_error']*100:.2f}%",f"{C['grid'][0]['worst']*100:.2f}%"],
    ['Overall fit plus 13 signals',win['width'],f"{win['global_error']*100:.2f}%",f"{win['worst']*100:.2f}%"]],21)
para(669,'The second model takes 64,963 scalar additions and multiplications per input vector. Its worst selected error on 1,024 random mixtures was 8.79%. The other 55 output cells had 10.34% aggregate error. A specially chosen input can still be lost entirely. These are tests against an unsigned graph, with no measured torque targets.',727)
end()
start(4,'Mechanics and evidence','How four commands can move six axes',
 'Near hover, a useful mechanical approximation has four commands. They control total upward force and torques about the roll, pitch and yaw axes [1].')
panel(155,'a    What changes immediately and what changes later?')
for i,(label,left,right) in enumerate([('Force change','Vertical acceleration','Vertical speed and position'),
        ('Roll torque','Bank angle changes','Sideways acceleration'),
        ('Pitch torque','Body pitch changes','Fore–aft acceleration'),
        ('Yaw torque','Yaw rate changes','Heading changes')]):
    y=183+27*i;text(54,y,label,True,B);arr([(145,y-3),(167,y-3)])
    text(175,y,left);arr([(300,y-3),(329,y-3)]);text(338,y,right)
para(296,'For small angles with upward z, the horizontal accelerations are approximately g times pitch and −g times roll in the chosen axes. Vertical acceleration is the force change divided by mass. Each angular acceleration is torque divided by the corresponding moment of inertia, near rest.',336)
para(355,'The 18 quantities in the aircraft example include six accelerations. In this model, forces, torques and the current state determine those accelerations. Twelve quantities describe the rigid body locally, comprising position, orientation and their rates. The controllability matrix has rank 12. All six motions are reachable over time in this idealisation.',405)
panel(431,'b    What would demonstrate a neural flight controller?')
para(453,'Simultaneous records of imposed motion, neural activity, left and right wing kinematics, and body motion would connect the two models. A decisive test is whether a model fitted on one set of flies predicts the direction, magnitude and latency of corrections to new disturbances in other flies.',493)
para(510,'The wiring analysis cannot recover motion direction from a single image, or dynamics from unsigned counts. The six muscle pairs were selected using prior work. Their sums and differences are candidate signals. They do not establish a one-to-one map to forces and torques.',550)
panel(569,'c    Selected references')
for j,(title,doi) in enumerate([
    ('[1] Flight aerodynamics and control   •   Dickinson & Muijres','10.1098/rstb.2015.0388'),
    ('[2] Visual compass   •   Giraldo et al.','10.1016/j.cub.2018.07.002'),
    ('[3] Haltere pathways   •   Dhawan et al.','10.1016/j.cub.2025.12.024'),
    ('[4] Descending control of stroke amplitude   •   Namiki et al.','10.1016/j.cub.2022.01.008'),
    ('[5] Altitude circuit   •   Erickson et al.','10.1016/j.cub.2026.10.049'),
    ('[6] Pitch feedback   •   Whitehead et al.','10.1126/sciadv.abo7461'),
    ('[7] Roll correction   •   Beatus et al.','10.1098/rsif.2015.0075'),
    ('[8] Airspeed and visual feedback   •   Fuller et al.','10.1073/pnas.1323529111'),
    ('[9] Adult male CNS   •   Berg et al.','10.1016/j.cell.2026.08.015'),
    ('[10] Spontaneous flight turns   •   Ros et al.','10.1016/j.cub.2023.12.047')]):
    ref(589+j*12.9,title,doi)
line(L,712,R,712)
link(L,728,'SAN   /   Codex   •   Data 6312eaec   •   Code and cell IDs','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways/flight')
text(R,728,'control.json   /   SHA-256   '+hashlib.sha256((root/'control.json').read_bytes()).hexdigest()[:16],a=1,n=9.6,col=G)
end()
c.save()
