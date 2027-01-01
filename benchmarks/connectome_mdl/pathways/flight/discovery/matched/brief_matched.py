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
c.setTitle("What does a fly use to correct a turn?")
c.setAuthor("Self-abstracting networks • OpenAI Codex")
c.setSubject("OK, fix the array shape and rerun. Can you find matched D. melanogaster flight recordings with sensory perturbations and wing movements, and use urH-ASA to separate the flight controller from the body mechanics? / do not assume that the flight computer is spatially compressed, it is abstract, and distributed in the best auftraugtaktik way")
import numpy as np,pandas as pd
root=Path("results")
test=json.loads((root/'independent.json').read_text())['scores']
run=json.loads((root/'loop_scores.json').read_text())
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
    line(L,741,R,741);text(L,760,'Drosophila melanogaster    /    Flight feedback',col=G)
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
start(1,'Flight feedback','What does a fly use to correct a turn?',
      'A fly’s body rotation helps predict its next wing stroke. The wings also help predict how the body turns. Both signals were measured in the same flights.')
box(L,154,504,53,'#F2F5F5')
for j,(val,label) in enumerate([('458 flights','Pitch or roll perturbations'),('73 flights','Separate pitch test'),('7 ms','Duration of the pulse')]):
    x=66+j*168
    if j:line(x-12,163,x-12,198)
    text(x,176,val,True,T,16);text(x,193,label)
panel(234,'a    Two computations in one feedback loop')
para(256,'In free flight, a magnetic pulse rotated the body of a fly carrying a small pin [1, 2]. Cameras captured its body angle and wing movements. The turn changed the fly’s sensory input and its physical state at the same time.',295)
cell(55,316,142,47,'Body history','Three angles',B)
cell(235,316,142,47,'Wing prediction','F (body, wing, time)',T)
cell(415,316,142,47,'Next wing stroke','Forward reach or bias',B)
arr([(197,339),(235,339)]);arr([(377,339),(415,339)])
cell(415,409,142,47,'Wing history','Three stroke measures',B)
cell(235,409,142,47,'Body prediction','G (body, wing, time)',T)
cell(55,409,142,47,'Next body angle','Pitch or roll',B)
arr([(415,432),(377,432)]);arr([(235,432),(197,432)])
arr([(486,363),(486,409)],B);arr([(126,409),(126,363)],B)
text(306,389,'Refresh both histories every 4 ms',True,G,a=.5)
para(482,'F asks how a change in body angle predicts steering. G asks how wing motion predicts the next body angle. The two rules update together. Each uses its own history and the history of the other signal. Any number of cells could contribute to either rule.',524)
panel(562,'b    What the model knew')
para(585,'The urH-ASA search used stored angle samples and observed strokes. It could combine delays, differences, averages, products, absolute values and saturation. We supplied a clock and a choice of mathematical operations, with no controller or aerodynamic equations.',628)
para(650,'Pitch trials measured how far forward the wings swept. Roll trials measured the difference in stroke amplitude between the wings. We trained on one set of motor manipulations and tested on another, then reversed the comparison. A separate genetic panel provided a further test of pitch.',705)
end()
start(2,'Testing the loop','Can it continue the turn on its own?',
      'We observed 8 ms from pulse onset, then predicted four steps without further measurements. Both frozen models were applied to 73 additional flights across 13 recording dates.')
panel(165,'a    How prediction errors accumulated')
para(187,'Each point is the root mean square error across flights. The coupled forecast averages two predictions trained on separate genetic panels. The comparison uses the history of each signal alone with the same clock.',219)
df=pd.read_csv(root/'independent.csv.gz')
for i,(key,name) in enumerate([('angle','Body pitch'),('wing','Forward stroke')]):
    left=80+259*i;bottom=405;length=144
    text(left-22,247,name+' error (degrees)',True,K)
    d=df[(df.model=='mean')&(df['mode']=='recursive')&(df.signal==key)]
    assert len(d)==73
    line(left,265,left,bottom,K);line(left,bottom,left+length,bottom,K)
    for j in [0,5,10]:
        y=bottom-14*j;line(left-4,y,left,y,K);text(left-9,y+3,str(j),a=1)
    for j in (0,1,3):
        x=left+j*48;line(x,bottom,x,bottom+4,K);text(x,425,str(4*j+4),a=.5)
    text(left+72,446,'Time ahead (ms)',a=.5)
    for model,col,label,dy in [('own',O,'Separate',-4),('full',T,'Coupled',9)]:
        ys=[]
        for j,t in enumerate(('12','16','20','24')):
            q=np.sqrt(np.mean((d[model+t]-d['actual'+t])**2))
            x=left+j*48;y=bottom-q*14
            if j:line(x-48,ys[-1],x,y,col,1.7)
            circ(x,y,2.8,col,col);ys.append(y)
        line(x+3,y,x+11,y+dy,col);text(x+14,y+dy+3,label,True,col)
panel(485,'b    What the other signal added')
table(512,[54,210,296,392,464,558],['Error across steps','Separate','Coupled','Linear pair','Gain','95% interval'],
      [['Pitch','5.59°','4.94°','5.37°','22.0%','15.5–27.5%'],
       ['Wing stroke','5.75°','4.74°','4.49°','32.0%','17.8–42.0%']],23)
para(589,'Gain is the reduction in mean squared error of the coupled model relative to separate histories. Intervals resample recording dates 4,000 times with the fitted models fixed. The linear pair predicted wing motion more accurately. This test gives no evidence that the wings require the selected nonlinear terms.',636)
para(670,'When given fresh measurements every 4 ms, the coupled model improved wing prediction by 30.2%. The gain for body pitch was only 3.4% with an interval from −3.9% to +10.7%. The apparent contribution of each signal depends on how often we observe the fly.',715)
end()
start(3,'Evidence and limits','Where does the correction happen?',
      'The model allows each function to span many circuits. Different combinations of neural feedback and body mechanics could produce the same recordings.')
panel(162,'a    What transferred between motor interventions')
para(184,'The first two groups used chronic or light-triggered suppression of motor activity and their controls. For each axis, we tested a whole group after training and selecting the equations on the other. Each prediction used the preceding 8 ms and was compared with the same signal’s history alone.',223)
table(250,[54,240,321,434,558],['Movement','Flights','Target','4 ms gain','95% interval'],
      [['Pitch','224','Wing','31.2%','23.2 to 36.1%'],['Pitch','224','Body','24.9%','4.7 to 38.7%'],
       ['Roll','234','Wing','24.8%','15.4 to 33.9%'],['Roll','234','Body','10.3%','1.5 to 17.4%']],19)
para(359,'Without fresh measurements, gains on body angle fell to 4.2% for pitch and 9.2% for roll. Both intervals included zero. The separate 73-flight result on page 2 therefore needs replication in more conditions.',389)
panel(421,'b    The connectome and the limits of localisation')
para(443,'In a separate tethered test, 55 flies controlled a visual display with their wings. We used 11 muscle calcium traces, the display position and wing measurements. We changed the coordinates of four muscle signals using visual pathways from the male connectome [3], keeping all four dimensions.',490)
para(505,'A random rotation performed at least as well as the anatomical coordinates. Wing history and beat frequency alone predicted left–right steering better than the graph model. This experiment gives no unique location for a flight computer.',544)
panel(570,'c    The experiment that could separate the two')
para(593,'A magnetic pulse moves the body and changes the sensory signal together. Presenting different visual or haltere signals during matched body rotations would vary the feedback independently. Record descending activity, left and right wing motion and six-axis body pose together. Then test whether changing sensory input alters F while G still predicts the motion produced by those wings.',644)
link(54,670,'[1] Whitehead et al. (2022)   •   Science Advances','https://doi.org/10.1126/sciadv.abo7461')
link(311,670,'[2] Cornell data   •   10.7298/6jdx-1j29','https://doi.org/10.7298/6jdx-1j29')
link(54,692,'[3] Berg et al. (2026)   •   Male CNS, Cell','https://doi.org/10.1016/j.cell.2026.08.015')
link(311,692,'Methods, equations and held-out predictions','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways/flight/discovery/matched')
text(L,724,'SAN   /   Codex   •   urH-ASA research analysis',col=G)
text(R,724,'independent.json   /   SHA-256   '+hashlib.sha256((root/'independent.json').read_bytes()).hexdigest()[:16],a=1,n=9.6,col=G)
end();c.save()
