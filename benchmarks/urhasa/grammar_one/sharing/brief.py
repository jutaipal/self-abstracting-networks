from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
def load(name):
 return json.loads(Path('results/'+name+'.json').read_text())
def percent(x):
 return ('%.1f%%'%(100*x)).replace('100.0%','100%')
def mean(x):
 return sum(x)/len(x)
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
import math
for face,suffix in [('R','Regular'),('B','Bold')]:
 fm.registerFont(TTFont(face,'/usr/share/fonts/truetype/liberation/LiberationSans-'+suffix+'.ttf'))
W,H=A4; L=54;R=W-L; width=R-L;M=W/2; half=(width-23)/2; X=R-half
ink='#222222';slate='#45566A';navy='#203346'; teal='#076F70';blue='#46658C';ochre='#96600E'
linec='#D7E0E6';grey='#F4F7FA';ice='#EDF6FA';green='#E1F2F0';white='#FFFFFF';lblue='#E5EBF4'; gold='#FAF0DB'
out='output/pdf/Which_operations_share_a_rule.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Which operations share a rule?")
canvas.setSubject("Grammar induction and one-shot identification")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/1748d619b9ac258b407c59fd985796670cbe3111/benchmarks/urhasa/grammar_one/sharing'
color=HexColor
def rect(x,y,w,h,fill):
 canvas.setFillColor(color(fill));canvas.rect(x,H-y-h,w,h,fill=1,stroke=0)
def rule(x,y,u,v,ink=linec,lw=.7):
 canvas.setLineWidth(lw);canvas.setStrokeColor(color(ink)); canvas.line(x,H-y,u,H-v)
def circle(x,y,r,fill):
 canvas.setFillColor(color(fill));canvas.circle(x,H-y,r,stroke=0,fill=1)
def txt(x,y,s,size=9.8,b=False,col=ink,align='l',track=0,limit=None,url=None):
 s=str(s); f='B' if b else 'R'; w=fm.stringWidth(s,f,size)+(len(s)-1)*track
 x-= w*(.5 if align=='c' else 1 if align=='r' else 0)
 if x<L-1 or x+w>R+1 or (limit and w>limit+.1):print('CHECK width',page,round(x,1),round(w,1),limit,s)
 ob=canvas.beginText(x,H-y);ob.setFont(f,size); ob.setFillColor(color(col));ob.setCharSpace(track);ob.textOut(s);ob.setCharSpace(0);canvas.drawText(ob)
 if url: canvas.linkURL(url,(x,H-y-2,x+w,H-y+size*.85),relative=0,thickness=0)
 return w
def par(x,y,s,w=width,sz=9.9,lead=13.9,col=ink,b=False,maxlines=None):
 lines=simpleSplit(s,'B' if b else 'R',sz,w)
 if maxlines and len(lines)>maxlines:print('CHECK lines',page,len(lines),maxlines,s[:70])
 for j,t in enumerate(lines):txt(x,y+j*lead,t,sz,b,col,limit=w)
 return y+(len(lines)-1)*lead
def mini(x,y,t):txt(x,y,t.upper(),8.2,True,teal,track=1.22)
def head(y,t):txt(L,y,t,13,True)
def panel(x,y,k,t):txt(x,y,k,11.3,True,teal);txt(x+16,y,t,11.3,True,ink,limit=half-14)
def key(x,y,t):txt(x,y,t,9.3,False,ink)
def openpage(n,section,title,sub):
 global page;page=n
 canvas.bookmarkPage('p'+str(n));canvas.addOutlineEntry(title,'p'+str(n))
 rect(0,0,W,H,white)
 mini(L,51,'Research brief   /   '+section)
 txt(R,51,'1 January 2027',9,False,slate,'r')
 rule(L,63,R,63,teal,1.2)
 txt(L,94,title,19.5,True,ink,limit=width)
 par(L,114,sub,sz=10.4,lead=14.3,col=slate,maxlines=2)
def done():
 rule(L,778,R,778)
 txt(L,794,'SAN    /    urH-ASA',8.8,True,slate)
 txt(M,794,'Data and analysis',8.8,True,teal,'c',url=DATA)
 txt(R,794,'Research brief     '+str(page)+' / 3',8.8,False,slate,'r')
 canvas.showPage()
def callout(y,h,title,body):
 rect(L,y,width,h,ice);rect(L,y,3,h,teal)
 txt(L+14,y+17,title.upper(),8.45,True,teal,track=.85)
 end=par(L+14,y+34,body,width-28,9.35,12.8,navy)
 if end+9>y+h:print('CHECK callout',page,end,y+h)
def table(y,heads,rows,ww,highlight=-1,rh=22,fs=9.5,aligns=None):
 assert abs(sum(ww)-width)<.1
 if aligns is None:aligns='l'+'r'*(len(ww)-1)
 for idx,row in enumerate([heads]+rows):
  ypos=y+idx*rh; hi=idx==highlight+1 and idx!=0
  if idx==0:rect(L,ypos,width,rh,navy)
  elif hi:rect(L,ypos,width,rh,green)
  if idx:rule(L,ypos+rh,R,ypos+rh,linec,.65)
  x=L
  for j,(s,w) in enumerate(zip(row,ww)):
   size=fs if idx else fs-.25; a=aligns[j]
   txt(x+(7 if a=='l' else w-7 if a=='r' else w/2),ypos+rh/2+3.15,s,size,not idx or hi,white if not idx else teal if hi else ink,a,limit=w-12)
   x+=w
pol=load('policies')
summary=load('summary')
a=pol['4']['label']
ac=load('archive')
case=load('discovery')['records']['85601']['trials'][26]
paneldata=case['profiles']
openpage(1,'Experiment design','Which operations share a rule?',
 'Four operations can give the same answer today and behave differently tomorrow. In a simulation, the learner found which operations changed together by choosing what to switch and what to measure.')
rect(L,148,width,69,grey)
for j,(v,t,b) in enumerate([(a['exact']['worst'],'Adaptive experiments','Worst case'),(a['exact']['mean'],'Adaptive experiments','Average across settings'),(a['fixed'],'Experiments fixed in advance','Worst case')]):
 x=L+width*j/3
 if j:rule(x,159,x,206)
 txt(x+12,173,'%g'%v,17,True,teal)
 txt(x+12,191,t,8.8,True,navy)
 txt(x+12,205,b,8.65,False,slate)
head(248,'The question behind each measurement')
par(L,269,'Can an operation use two nested calculations at once? The learner requested a calculation whose numerical output would reveal the answer. A temporary switch at one operation changed permission for every member of its hidden group. The learner saw only one number per request.',maxlines=3)
panel(L,333,'a','Experiments needed')
panel(X,333,'b','Cost of a fresh setting')
for x,rows,top,ticks in [(L,[('Fixed',a['fixed'],blue),('Greedy',a['greedy']['worst'],ochre),
       ('Adaptive',a['exact']['worst'],teal)],10,[0,5,10]),(X,[('Read all',4,blue),
       ('Read groups',summary['primary']['reset']['reads'],teal)],4,[0,2,4])]:
 x0=x+76; x1=x+half-25
 rule(x0,350,x0,446,ink,.8);rule(x0,446,x1,446,ink,.8)
 for r,(label,val,c) in enumerate(rows):
  y=350+96*(r+.5)/len(rows)
  txt(x,y+3,label,9.5)
  end=x0+val/top*(x1-x0)
  rect(x0+.45,y-5.2,end-x0-.45,10.4,c)
  txt(end+5,y+3,'%g'%round(val,2),9.5,False,c)
 for v in ticks:
  xx=x0+(x1-x0)*v/top
  rule(xx,446,xx,450,ink,.8)
  txt(xx,465,v,9.5,False,ink,'c')
par(L,493,'Panel a shows the worst case for finding all groups. Greedy selection splits the remaining possibilities as evenly as it can. Panel b shows the average cost of reading new permissions after the groups are known.',sz=9.5,col=slate,maxlines=3)
head(552,'When learning the groups saves work')
par(L,574,'After the permissions changed, the learner needed to check only one member of each group. That cost 2.47 measurements on average. Choosing the same number of operations at random covered every group only 60% of the time.',maxlines=3)
par(L,636,'If measurements cost the same and groups stay fixed, the initial six experiments pay for themselves after four changes on average. With four unrelated operations there is no saving.',maxlines=2)
callout(685,78,'For specialists   /   exact minimum',
 'A separate exhaustive solver checked 33,261 sets of possible worlds and 338,320 ways to split them. Six experiments cannot guarantee recovery. Seven suffice under the specified control model. The calculation includes baseline measurements and excludes prior training.')
done()
openpage(2,'A worked example','Four identical answers, two hidden pairs',
 'At baseline, none of the four operations could combine both branches. Their different responses to temporary switches revealed which permissions were linked.')
head(164,'The full response pattern')
labels=['A','B','C','D']
coords=[L+126+j*78 for j in range(5)]
for x,z in zip(coords,['Baseline']+['Switch '+k for k in labels]):
 txt(x,193,z,9.45,True,slate,'c')
for i,row in enumerate(paneldata):
 y=216+25*i
 txt(L+2,y+3,'Read '+labels[i],9.45,True,ink)
 for j,bit in enumerate(row):
  if bit:rect(coords[j]-35,y-9,70,18,green)
  txt(coords[j],y+3,'Allowed' if bit else 'Blocked',9.45,bool(bit),teal if bit else slate,'c')
par(L,328,'A and C change together, as do B and D. The table shows all 20 possible readings for inspection. The adaptive learner needed only the six below in this case.',sz=9.5,col=slate,maxlines=2)
rows=[]
for num,(ix,z,bit) in enumerate(case['label'],1):
 j,i=pol['4']['actions'][ix]
 rows.append([str(num),'Baseline' if i is None else 'Switch '+labels[i],labels[j],f'{z:,}'.replace('-','−'),'Allowed' if bit else 'Blocked'])
table(371,['Step','Condition','Read','Observed number','Inference'],rows,[48,111,68,134,width-361],-1,21,9.6,'llcrl')
head(556,'Can the learner infer how switches work?')
par(L,578,'In a second analysis the learner saw only three operations and their controls from one earlier dataset. It retained four-operation patterns whose smaller parts had all been observed. It received no switch rule and no group labels.',maxlines=3)
par(L,632,'That reduced 1,048,576 possible tables to 94 and recovered the same experimental plan. All 1,504 held-out cases were identified correctly. Leaving out a family of earlier patterns lost valid solutions.',maxlines=3)
callout(683,80,'For specialists   /   scope',
 'The 22 distinct training patterns were projections of a four-operation simulation. This retrospective analysis assumed complete coverage of smaller patterns. Without any restrictions, all 20 entries might be needed. Matching behaviour does not establish a shared physical mechanism.')
done()
openpage(3,'One-shot learning','What changed on unseen calculations?',
 'After finding the groups and reading their current permissions, the learner saw one numerical example of each new calculation. Red Plenty gave extra weight to familiar combinations.')
head(163,'Recovery of the correct function')
rows=[]
for c,title in [('primary','First test'),('replica','Replication')]:
 for m,kind in [('random','random'),('active','chosen')]:
  r=summary[c]['scores'][m]
  rows.append([title+', '+kind]+[f"{100*v['exact']:.2f}%" for v in (r['single']['off'],r['setup']['off'],r['setup']['on'])])
table(182,['Example','No setup','Setup','Setup + Red Plenty'],rows,[154,99,80,width-333],-1,23,9.8,'lrrr')
par(L,320,'Each score includes fractional credit for ties. On chosen inputs in the first test, 80.52% were uniquely identified after setup. With the same inputs, learning the groups and current settings raised accuracy by only 0.51 percentage points.',maxlines=3)
head(395,'Why familiar solutions got in the way')
par(L,417,'An old calculation could fit the example by coincidence. On random inputs Red Plenty lowered accuracy in all eight primary datasets. When told that the calculation had to be new, both methods reached 64.58% at random and 91.59% with a chosen example.',maxlines=3)
par(L,476,'The clearest benefit of finding the groups was the reduction in repeated measurements. A well-chosen numerical input already distinguished most of the possible functions.',maxlines=3)
callout(545,89,'For specialists   /   paired tests',
 'Semantic Composer learned four anonymous operations per bank. The urH-ASA writer recovered short programs. The two cohorts contained 5,028 distinct held-out functions. The primary random-input difference with Red Plenty was −4.87 percentage points (paired P = 0.0078). Permuting complete target trajectories reduced recovery to 0.30%.')
mini(L,660,'Research question')
rect(L,675,width,52,grey)
par(L+10,692,Path('PROTOCOL.md').read_text().split('> ')[1].splitlines()[0],width-20,9.2,12.4,maxlines=3)
rule(L,739,R,739)
txt(L,753,'Question by Jussi Taipale',8.5,True)
txt(L,766,'Analysis and code by OpenAI Codex',8.5,False,slate)
txt(X-60,753,'Summary   /   SHA-256',8.5,True)
txt(X-60,766,hashlib.sha256(Path('results/summary.json').read_bytes()).hexdigest(),8.1,False,slate,limit=half+60)
done()
canvas.save()
