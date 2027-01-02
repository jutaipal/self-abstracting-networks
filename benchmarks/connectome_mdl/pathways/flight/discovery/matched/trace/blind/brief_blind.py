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
c.setTitle("Finding hidden flight circuits in the fly connectome")
c.setAuthor("Self-abstracting networks • OpenAI Codex")
c.setSubject("OK, fix both and rerun. Can urH-ASA identify the distributed flight circuits for all 6 DOF from the connectome itself, without supplying the candidate neurons? Hide known circuits and test whether it recovers them.")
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
walk=get('walk'); report=get('report');checks=get('checks')
a=Path('audit.json').read_bytes();checksum=hashlib.sha256(a).hexdigest()
for k,v in json.loads(a)['sha256'].items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
refs=pd.read_csv(root/'reference.csv')
def ranks(run,fam):
    s=refs.loc[(refs.run==run)&(refs.family==fam),'global_rank']
    return ' / '.join(map(str,sorted(s))) if len(s)==2 else f'{s.min():,} best'
def route(y,u,v,w,first,second):
    cell(54,y,112,41,u[0],u[1],B);cell(241,y,120,41,v[0],v[1],T);cell(437,y,121,41,w[0],w[1],O)
    for x,z,t in [(166,241,first),(361,437,second)]:
        arr([(x,y+23),(z,y+23)],K);text((x+z)/2,y+16,t,col=K,a=.5)
def bar(y,name,z,col):
    text(54,y,name);box(196,y-10,z*11,11,col)
    text(205+z*11,y,'%.1f%%'%z,True,col)
def ybox(y,h,title,message):
    box(54,y,504,h,'#EFF5F8')
    text(67,y+19,title,True,B)
    para(y+37,message,y+h-6,x=67,w=476)
def header(y,name):text(54,y,name,True,T,12)
recovered=sum(z['blind_chains'] for z in walk['summary'].values())
paths=sum(z['chains'] for z in walk['summary'].values())
assert (recovered,paths)==(8,60)
start(1,'Circuit discovery','Which flight circuits can wiring alone reveal?',
      'We removed connections from two known fly flight pathways and searched the remaining wiring without neuron names. The search recovered parts of both pathways. It could not assign the six axes of motion.')
box(54,161,504,60,'#F1F5F5')
for x,val,lab in [(68,'6.30 million','directed edges before hiding'),(246,f'{recovered} of {paths}','hidden paths recovered'),(420,'0 of 6','physical axes identified')]:
    text(x,187,val,True,T,16);text(x,205,lab)
header(252,'a    Descent pathway   /   4 of 48 hidden paths recovered')
route(268,('LPT49 left','Optic lobe'),('DNa10 right','Descending neuron'),('i2 left and right','Wing motor cells'),'13','6 and 6')
route(320,('LPT49 right','Optic lobe'),('DNa10 left','Descending neuron'),('i2 left and right','Wing motor cells'),'8','5 and 5')
para(384,'Both DNa10 cells lead to both i2 motor neurons. The search missed the LPT27 input and the b3 and i1 branches at this cutoff. Independent experiments link DNa10 activity to descent [2].',414)
header(441,'b    Flight turn pathway   /   4 of 12 hidden paths recovered')
route(456,('DNp03 left','Turn-related input'),('DNa15 right','Descending neuron'),('b3 and i1 right','Wing motor cells'),'3','8 and 8')
route(508,('DNp03 right','Turn-related input'),('DNa15 left','Descending neuron'),('b3 and i1 left','Wing motor cells'),'4','2 and 7')
para(573,'These routes cross sides before reaching the wing motor neurons. The search missed the alternative DNb01 branch. Flight experiments support a role for DNp03 in rapid turns [3].',602)
ybox(615,101,'How to read the arrows',
     'Arrows follow anatomical direction. Numbers give the rank of the missing upstream partner when searching backwards from the next cell. Rank 1 is best. We kept 20 proposals per step. Two motor endpoints per row give eight paths. The labels and soma sides were added after ranking. The paths share cells and connections.')
end()
start(2,'Blind tests','The signal depends on the question',
      'A single ranking across the nervous system missed all five reference families. Grouping output cells by shared inputs exposed a group of six steering motor cells, even after the reference edges were deleted.')
header(165,'a    Global rank of each hidden family')
table(189,[54,258,394,558],['Family','Graph only','Broad labels','Labels, edges hidden'],
    [[name,ranks('graph',name),ranks('ports',name),ranks('ports_masked',name)] for name in report['primary']],22)
para(333,'Each pair shows the two cell ranks among 211,743 indexed bodies. DNg02 has 29 cells [4]. The broad search marked 14,959 visual or mechanosensory cells and 67 wing motor neurons. Three of five families placed at least half their members in the top 100. A fixed multistep score reached four. No named relay was supplied.',377)
header(400,'b    Recovery of hidden inputs on 80 other terminal cells')
bar(428,'Selected three-step rule',100*walk['test'][0]/walk['ntest'],T)
bar(453,'Two forward steps',100*walk['forward'][0]/walk['ntest'],B)
line(196,411,196,466,K);line(196,466,526,466,K)
for k in [0,15,30]:
    x=196+11*k;line(x,466,x,470,K);text(x,485,str(k)+'%',a=.5)
para(509,'Of 578 held-out connections, the selected rule recovered 136 within 20 guesses per target, compared with 49 for the forward baseline. The paired gain was 15.1 percentage points. Resampling targets gave a descriptive 95% interval of 10.5 to 20.2 points. All cells come from the same specimen.',553)
header(579,'What did urH-ASA learn?')
para(601,'Of 12 short walks, the best rule used shared partners. From an output, go back to an input, forward to its other targets, then back to their inputs. Normalise each step by contact totals. This is a rule for predicting missing wiring. It does not describe how a fly computes torque.',644)
ybox(657,70,'How large was the search?',
     'Across 242 unnamed groups, the search proposed 923,200 two-link paths. The six steering cells alone had 2,400 proposals. Eight matched hidden paths. The forward baseline recovered zero complete paths.')
end()
start(3,'Interpretation','How to connect a pathway to a movement',
      'A wire can constrain which cells interact. Assigning direction, gain and timing to that interaction requires measurements that put neural activity and body motion in the same reference frame.')
header(164,'a    Why all six axes remain open')
table(188,[54,232,558],['Motion','Assigned','Evidence that is still missing'],[
 ['Forward or lateral','Neither','Separate force changes from changes in tilt'],
 ['Vertical','No','Recover signed lift from the identified branch'],
 ['Roll and pitch','Neither','Resolve bilateral timing and torque separately'],
 ['Yaw','No','Separate yaw from the bank in a turn']],22)
para(314,'Let a be the motor activity and B the unknown map from a to six forces and moments. The wiring is unchanged if the rows of B are permuted. All 720 axis label permutations fit the same anonymous graph. This symmetry concerns missing physical labels. It does not require six independent neural channels.',362)
header(387,'b    An experiment that could distinguish the branches')
para(411,'Present vertical optic flow and lateral looming independently. Vary left and right stimulation separately. Measure activity in DNa10, DNp03 and DNa15 alongside both wings and the b3, i1 and i2 motors. Perturb each branch in turn. Use free-flight trials with synchronised pose and wing tracking to estimate the body response.',465)
para(484,'We predict that suppressing DNa10 should reduce the bilateral i2 response more than the side difference. Suppressing DNa15 should preferentially reduce the side difference in b3 and i1. Hold out whole animals and stimulus combinations. A common loss in both responses would challenge this division of labour.',533)
header(558,'Sources and reproducibility')
ref(580,'[1] Berg et al.  Male central nervous system connectome','10.1016/j.cell.2026.08.015')
ref(600,'[2] Erickson et al.  Altitude control in Drosophila','10.1016/j.cub.2026.10.049')
ref(620,'[3] Croke et al.  DNp03 and flight saccades','10.1016/j.cub.2025.11.035')
ref(640,'[4] Namiki et al.  DNg02 population and the flight motor','10.1016/j.cub.2022.01.008')
para(666,'Male CNS v0.9. We retained connections with at least five contacts and removed 38 reference edges plus three reverse edges. This exploratory study reuses known circuits. The reverse search followed the initial analysis.',684)
line(54,697,558,697)
text(54,714,'Analysis and figures',True,G);text(54,728,'OpenAI Codex  /  SAN',col=G)
text(280,710,'SHA-256 of the result manifest',True,G)
text(280,722,checksum[:32],col=G,n=9.2);text(280,733,checksum[32:],col=G,n=9.2)
end()
c.save()
