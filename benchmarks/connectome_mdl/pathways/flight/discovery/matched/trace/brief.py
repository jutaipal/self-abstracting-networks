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
c.setTitle("Tracing the fly flight circuit")
c.setAuthor("Self-abstracting networks • OpenAI Codex")
c.setSubject("OK, can you use urH-ASA to derive the minimum set of perturbations and recordings needed to distinguish the alternative distributed flight controllers and identify all 6 DOF? Test first by hiding known observations. / but have you now detached from connectome? where is the circuit is the mission")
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
x=get('interventions');test=get('hidden');fly=get('flight')
start(1,'Circuit anatomy','Two routes from visual motion to the wings',
      'A search of the adult male fly connectome found a bilateral route through DNa10 and a strongly lateralised route through DNp26. The first has experimental support for descent. The second gives us a specific alternative to test.')
panel(163,'a    Which cells connect visual inputs to wing steering?')
text(54,187,'Optic lobe',True,B);text(240,187,'Descending cells',True,T);text(429,187,'Thoracic wing motors',True,O)
cell(55,208,109,53,'LPT49','Left and right',B);cell(55,314,109,53,'LPT27','Left and right',B)
cell(236,208,129,53,'DNa10','Left and right',T);cell(236,314,129,53,'DNp26','Left and right',T)
cell(430,208,127,53,'Both sides','i2, b3 and i1',O);cell(430,314,127,53,'Opposite side','i1 and b3',O)
arr([(164,234),(236,234)],B);arr([(164,340),(236,340)],B)
arr([(164,248),(236,326)],G,1.0);arr([(164,326),(236,248)],G,1.0)
for y in (234,340):arr([(365,y),(430,y)],T)
text(199,226,'237',True,B,a=.5);text(199,356,'208',True,B,a=.5)
text(169,276,'15',col=G);text(165,302,'218',col=G)
para(391,'Numbers count direct synaptic contacts across both sides [1]. The two diagonal lines cross without a junction. The diagram shows selected connections. A contact does not tell us the sign or strength of the response.',423)
panel(448,'b    Where the two branches differ')
s=pd.read_csv(root/'survey.csv').groupby('branch').sum(numeric_only=True)
rows=[]
for k in ['DNa10','DNp26','DNa15','DNb01','DNp03']:
    u=s.loc[k];rows.append([k,*[str(int(u[p+'L']+u[p+'R'])) for p in ('b3','i1','i2')],
                          {'DNa10':'Bilateral','DNa15':'Same side','DNp03':'Opposite side'}.get(k,'Opposite side')])
table(475,[54,210,279,349,558],['Descending type','b3','i1','i2','Side of b3 and i1 output'],rows,21)
para(615,'We withheld motor contacts from the ranking. Ranking 1,314 descending neurons by the smaller of their two visual input counts recovered both DNa10 cells. When we revealed the outputs, those cells were the top two descending inputs to i2.',660)
para(682,'The labels on the right refer to the side of the descending cell body. In a separate nerve-cord reconstruction, DNa10 made 795 contacts onto i2 [2]. DNp26 had no direct i2 contact in the male CNS table. Indirect routes remain possible.',728)
end()
start(2,'Hidden observations','Does the wiring predict activity?',
      'We used recorded responses in LPT27 and LPT49 to predict DNa10 activity. The three cell types were measured in different flies. These comparisons concern mean responses to a common stimulus.')
panel(159,'a    Three visual motions calibrate a simple model')
cell(55,180,143,47,'Downward flow','Strong shared drive',B)
cell(234,180,143,47,'Upward flow','Opposite direction',B)
cell(413,180,143,47,'Leftward yaw','Separates inputs',B)
para(251,'Two input gains and one offset need at least three independent conditions. Among 20 triples, these three gave the largest determinant using only the two visual input profiles. We hid the other DNa10 and wing responses and separated DNa10 recording dates across folds.',297)
panel(323,'b    The prediction fails for rightward yaw at the wings')
t=pd.read_csv(root/'blind.csv')
b=t[t.model.eq('counts')].groupby('stim').mean(numeric_only=True)
fmt=lambda u:f'{u:+.2f}'.replace('-','−')
rows=[[name,*[fmt(b.loc[k,j]) for j in ['pred_dff','dff','pred_wing','wing']]] for k,name in [('pitchDown','Pitch down'),('pitchUp','Pitch up'),('yawR','Yaw right')]]
text(272,352,'DNa10 activity',True,B,a=.5);text(474,352,'Wing amplitude sum',True,B,a=.5)
table(376,[54,234,323,441,546],['Hidden motion','Predicted','Observed','Predicted','Observed'],rows,22)
para(471,'Values are changes from the pre-stimulus baseline. DNa10 activity is fractional fluorescence change. Wing values use the archive’s amplitude scale. The count-weighted model used 218 LPT27 and 237 LPT49 contacts. It missed the sign of the mean response to rightward yaw in both columns.',518)
para(539,'DNa10 prediction error was 0.166 with synaptic weighting, 0.180 with LPT49 alone and 0.200 with urH-ASA fitted to the same two inputs. All are root mean squared errors. LPT27 alone performed best for the wings. The two-input account remains incomplete.',582)
panel(609,'c    An independent link to descent')
text(54,651,f"{abs(fly['equal_day_effect_cm']):.1f} cm lower",True,T,17)
text(558,650,'At one second    /    988 trajectories',True,K,a=1)
para(677,'In free flight, activating the DNa10 driver lowered altitude relative to sham after subtracting the empty-vector response [2, 3]. We weighted each recording day equally. Both activation days showed descent. The experiment had only two days per group and did not resolve all six body coordinates.',724)
end()
start(3,'Experimental design','The smallest useful circuit test',
      'Four unknown gains represent left and right DNa10 and DNp26. Holding the measured wiring fixed, four independent scalar responses are enough to estimate those gains. Extra recordings make the result less sensitive to noise.')
panel(159,'a    Drive LPT27 on each side separately')
cell(55,179,133,46,'Left LPT27','Then right LPT27',B)
cell(229,179,143,46,'Four route gains','Two cells per type',T)
cell(413,179,144,46,'Record both sides','i1 and i2 motor cells',O)
arr([(188,202),(229,202)]);arr([(372,202),(413,202)])
para(248,'A minimal test uses b3 on the two sides for each drive. For the first biological test we favour i1 and i2 on both sides. DNa10 reaches both i2 cells, while DNp26 reaches the opposite i1 cell. Record the descending cells too if possible, and test whether selective suppression changes the predicted response.',295)
st=get('robustness')['mismatch']
def pct(k,s):
    return f"{100*next(r['ratio'] for r in st if r['design']==k and r['sigma']==s):.1f}%"
table(322,[54,299,420,558],['Model design','Readings','Fixed wiring','Uncertain wiring'],[[nm,n,pct(k,0),pct(k,.1)] for nm,n,k in [('Bilateral drive, i1 and i2','4','1x4'),('Separate drives, b3','4','2x2'),('Separate drives, i1 and i2','8','2x4')]],22)
para(417,'Simulated relative error on unmeasured responses. All cases include 1% measurement noise. The last column adds independent log-scale variation of 0.10 to connection weights. No live stimulation of LPT27 was performed here.',457)
panel(488,'b    What would identify all six degrees of freedom?')
para(514,'In one local linear model, test six independent sensory directions and a baseline. Use forward, lateral and vertical motion plus roll, pitch and yaw. Measure all six body coordinates, bilateral wings and motor responses together. Reverse each direction to check whether responses change sign.',555)
para(576,'The graph suggests six independent motor patterns from DNa10, DNa15, DNb01, DNg02, DNp03 and DNp26. Their mechanical effects may overlap. Independently drive motor patterns, measure the resulting motion and test the rank of the response. A rank below six rules out six independent instantaneous commands in that panel.',631)
link(54,659,'[1] Berg et al.   •   Male CNS wiring','https://doi.org/10.1016/j.cell.2026.08.015')
link(307,659,'[2] Erickson et al.   •   Flight circuit data','https://doi.org/10.22002/j5ncb-76c22')
link(54,681,'[3] Erickson et al.   •   Altitude control','https://doi.org/10.1016/j.cub.2026.10.049')
link(307,681,'[4] Whitehead et al.   •   Flight mechanics','https://doi.org/10.1126/sciadv.abo7461')
link(54,715,'OpenAI Codex   /   SAN methods and results','https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways/flight/discovery/matched/trace')
digest=hashlib.sha256(b''.join((root/(k+'.json')).read_bytes() for k in ['survey','hidden','flight','interventions','robustness'])).hexdigest()
text(307,715,'SHA-256   '+digest[:28],col=G)
end()
c.save()
