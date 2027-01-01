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
c.setTitle("Can the fly’s controller be recovered from flight?")
c.setAuthor("Self-abstracting networks research • generated with OpenAI Codex")
c.setSubject("OK, can you now use urH-ASA to derive the closed-loop flight controller from the connectome and actual flight recordings, without supplying the control equations? Test whether it predicts held-out manoeuvres in all 6 degrees of freedom.")
root=Path('results')
from inputs import parts
import numpy as np,pandas as pd
results=json.loads((root/'autonomous.json').read_text())['metrics']
transfer=json.loads((root/'transfer.json').read_text())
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
    line(L,741,R,741);text(L,760,'Free flight in Drosophila    /    Held-out manoeuvres',col=G)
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
start(1,'Flight recordings','Can we recover the fly’s flight controller?',
      'After observing 20 ms of flight, the model beat constant motion on five of six axes at 30 ms. Removing the wiring and wing data gave slightly smaller errors.')
box(L,154,504,53,'#F2F5F5')
for j,(val,name) in enumerate([('135','held-out manoeuvres'),('0.79 mm','3D position error at 30 ms'),('16.6°','attitude error at 30 ms')]):
    x=L+12+168*j
    if j:line(x-12,163,x-12,198)
    text(x,176,val,True,T,16);text(x,193,name)
panel(236,'a    Predicting a turn from its opening movement')
para(259,'We used recorded positions and orientations from free flight [1–3]. The model received four consecutive 5 ms movements. From then on, it fed its own predictions back into the next step. The two examples sit near the median of each class for 3D position error over the whole forecast.',298)
tracks={k:p[:,:2] for k,t,p,r in parts(Path(sys.argv[2]))[0]}
df=pd.read_csv(root/'autonomous.csv.gz');a=df[(df.method=='full')&(df.horizon=='all')].copy()
a['distance']=np.sqrt(a[['X','Y','Z']].sum(axis=1))
with np.load(root/'autonomous.npz') as z:
    for j,(k,g) in enumerate(a.groupby('kind')):
        m=g.sort_values('distance').iloc[len(g)//2];i=int(m.id)
        p=tracks[i];v=np.vstack([p[4],z[str(i)+'_full'][:,:2]])
        x=L+j*264
        text(x,321,('Evasion' if j==0 else 'Spontaneous turn')+f'   •   {int(m.duration)} ms forecast',True,B)
        origin=np.array([[223,425],[375,411]][j])
        size=[7.2,14][j]
        def place(u):return origin+10*(u-p[4])*np.array([size,-size])
        for u,col in [(p[:5],K),(p[4:],T),(v,O)]:
            path=place(u)
            for b,e in zip(path,path[1:]):line(*b,*e,col,2)
            circ(*path[-1],2.4,col,col)
        lab1=place(p[-1]);lab2=place(v[-1])
        text(lab1[0]+(8 if not j else -5),lab1[1]-4,'Recorded',True,T,a=j)
        text(lab2[0]+(6 if not j else 8),lab2[1]+(15 if not j else 4),'Predicted',True,O)
        line(x,484,x+size*5,484,K,1.5)
        text(x+size*5+6,487,'5 mm')
line(303,310,303,494)
para(512,'Overhead views show the horizontal path. The black segment is the observed start. The model missed much of the evasion. Its spontaneous turn ended on the opposite side of the starting path.',541)
panel(566,'b    How quickly does the forecast drift?')
rows=[]
for h,label in [('5','5 ms'),('15','15 ms'),('30','30 ms'),('end','Flight end')]:
    b=results[h]
    rows.append([label]+[f"{b[m]['pos_rmse']:.2f} mm" for m in ('full','constant')]+[f"{b[m]['attitude_rmse']:.1f}°" for m in ('full','constant')])
table(592,[54,211,325,446,558],['Horizon','Position','Constant','Attitude','Constant'],rows,20)
para(702,'Root mean square error across manoeuvres. Constant means continuing the last observed velocity and rotation rate. Endpoints range from 30 to 555 ms after the prefix, with a median of 155 ms.',728)
end()

start(2,'Six-axis test','Which movements could the model predict?',
 'The strongest short-term gain was along the second horizontal coordinate. Yaw was the least reliable, especially when the training set contained only spontaneous turns.')
panel(161,'a    Change in mean squared error at 30 ms')
para(183,'Each dot gives the percentage reduction in error relative to constant motion. Bars span paired 95% bootstrap intervals over 135 whole manoeuvres. Positive values favour the learned model.',215)
b=results['30'];m=b['constant'];axis=['Horizontal X','Horizontal Y','Vertical Z','Roll','Pitch','Yaw']
xpos=lambda v:319+169*v
for j,label in enumerate(axis):
    y=241+j*29;v=m['gain'][j];lo,hi=np.array(m['interval'])[:,j];col=T if v>0 else O
    text(L,y+3,label);line(xpos(lo),y,xpos(hi),y,col,1.6);circ(xpos(v),y,3,col,col)
    text(R,y+3,signed(v),True,col,a=1)
line(150,224,150,402,K);line(150,402,488,402,K);line(319,225,319,402,G,.7,True)
for v in (-1,0,1):
    x=xpos(v);line(x,402,x,407,K);text(x,420,['−100%','0','+100%'][v+1],a=.5)
para(445,'X and Y use the horizontal axes stored in the archive. Z is vertical. The rotation errors are components of the shortest rotation from recorded to predicted attitude, expressed in body coordinates. Intervals for Z and yaw cross zero. Animal identifiers were unavailable, so different manoeuvres may share a fly.',483)
panel(509,'b    Transfer to an unseen type of manoeuvre')
para(531,'We next withheld one entire class, including during model selection. Both directions lost accuracy on Z and yaw relative to constant motion.',557)
rows=[]
for label,k in [('Turns to evasions','test_evasion'),('Evasions to turns','test_saccade')]:
    h=transfer[k]['skill']['full']
    rows.append([label]+[signed(h[a]) for a in ('X','Y','Z','roll','pitch','yaw')])
table(581,[54,224,290,355,420,488,558],['Train to test','X','Y','Z','Roll','Pitch','Yaw'],rows,23)
para(657,'The model had no looming stimulus, target heading or disturbance signal. From an identical opening, the fly could keep flying straight or initiate a turn. A better estimate of its recent movement cannot resolve that ambiguity.',690)
para(711,'For unseen evasions, yaw mean squared error was five times that of constant motion. In the mixed-class test, 10 of 135 forecasts exceeded 2 mm or 30° at 30 ms. These thresholds are illustrative.',730)
end()

start(3,'Circuit evidence','What did the wiring contribute?',
 'The search learned a rule for continuing body motion. Several incompatible patterns of neural activity can produce exactly the same output in this model.')
panel(159,'a    How the model was constructed')
for x,s,t in [(54,'Four movements','Body pose history'),(235,'urH-ASA search','540 nonlinear terms'),(416,'Motion update','Six predicted changes')]:
    cell(x,181,142,44,s,t,T if x<416 else B)
arr([(196,203),(235,203)]);arr([(377,203),(416,203)])
arr([(487,225),(487,246),(125,246),(125,225)],B)
text(306,263,'Predictions become the next input',col=B,a=.5)
para(287,'We supplied coordinate changes and a linear history model, with no control equations. The search added 6 or 16 terms per fold using delays, differences, averages, products, absolute values and saturation. Four folds selected a product of earlier yaw and current forward movement.',326)
para(346,'Body motion came from D. hydei. D. melanogaster studies supplied wiring [4] and wing responses to stimulation [5]. We linked these through a fitted input map and output rotation. Only the relative gains of the pathways constrained the fit. The data cannot localise the product to a neuron.',384)
panel(411,'b    The biological assignment failed a specificity test')
table(437,[54,397,558],['Model at 30 ms','Position error','Attitude error'],
      [[label,f"{b[k]['pos_rmse']:.3f} mm",f"{b[k]['attitude_rmse']:.2f}°"] for k,label in [
          ('full','Graph and wing recordings'),('unguided','Same search without the graph or wing data'),
          ('shuffled','Shuffled routing within each input class'),('linear','Linear motion history')]],20)
para(546,'We also reassigned all four bilateral motor pairs to the wing response profiles in all 24 possible ways. The anatomical pairing ranked 22nd of 24 by average six-axis skill. The recordings do not identify the controller. A decisive test needs the same fly’s sensory input, neural activity, wing motion and body pose under known disturbances.',599)
panel(621,'c    Sources and data integrity')
para(642,'We removed 136 mirror copies and one overlapping clip. The five test folds share no retained manoeuvres. The source archive contains interpolated measurements [1–3].',664,n=9.6,step=12)
link(54,678,'[1] Flight archive   •   FlySuite and Vaxenburg et al. (2025)','https://doi.org/10.1038/s41586-025-09029-4')
link(54,693,'[2] Muijres et al. (2014)   •   Evasions','https://doi.org/10.1126/science.1248955')
link(301,693,'[3] Muijres et al. (2015)   •   Body saccades','https://doi.org/10.1242/jeb.114280')
link(54,708,'[4] Berg et al. (2026)   •   Male CNS','https://doi.org/10.1016/j.cell.2026.08.015')
link(301,708,'[5] Ehrhardt et al.   •   Wing stimulation data','https://github.com/samcwhitehead/dorsal_vnc_analysis/tree/f42736bfb2857f2f42fa170b8fe74574ba367bcb/flight')
link(54,728,'SAN   /   Codex   •   Results b4943fdc   •   Methods','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways/flight/discovery')
text(R,728,'autonomous.json   /   SHA-256   '+hashlib.sha256((root/'autonomous.json').read_bytes()).hexdigest()[:16],a=1,n=9.6,col=G)
end();c.save()
