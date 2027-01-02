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
out='output/pdf/Finding_the_right_experiment.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798848000'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Finding the right experiment")
canvas.setSubject("Discovering interventions with anonymous controls")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/bf93cb75bc9d0805a8b21d8dd740b56c31690cb1/benchmarks/urhasa/grammar_one/intervene'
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
 txt(R,51,'2 January 2027',9,False,slate,'r')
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
checks=load('evaluation')
transfer=load('recheck')
cost=load('controls')['search']
programs=load('programs')
plans=load('plans')
for seed in programs:
 for mode in ('0','1'):
  for arm in ('off','on','search_off','search_on','search_short'):
   s=checks[seed+'_'+mode][arm]['stats']
   assert (s['detected'],s['false_alarms'],s['worst'])==(144,0,6)
 for arm in ('off','on'):
  assert [transfer[seed][k][arm]['worst'] for k in ('both','both_ref','three_ref')]==[12,7,8]
  assert transfer[seed]['selective'][arm]['misses']==144

openpage(1,'Discovering interventions','Finding the right experiment',
 'Given three unnamed buttons, the learner found two ways to expose a hidden change. One worked by taking operations offline. The other required all four to stay active.')
rect(L,148,width,66,grey)
for i,(v,t,b) in enumerate([('144 of 144','Hidden changes detected','in each solvable device'),('0 of 94','False alarms','among unchanged cases'),('6','Most extra readings needed','once the device was calibrated')]):
 x=L+i*width/3
 if i:rule(x,156,x,206)
 txt(x+12,170,v,17,True,teal)
 txt(x+12,188,t,9.1,True,navy)
 txt(x+12,201,b,9.1,False,slate)
head(244,'How a change can look ordinary')
par(L,264,'Four operations can share permission to combine calculations. If two responses change together, one valid grouping can look exactly like another. Repeating the same 20 measurements then gives no clue that something changed.',maxlines=3)
head(330,'Two programs the learner found')
par(L,350,'Each button changes the state of an instrument. The learner saw anonymous state labels and measured responses. These two sequences both tested whether A and B shared a permission.',maxlines=3)
for n,(x,tag,title,detail) in enumerate([(L,'a','Fewer operations active','C goes offline. A and B can be tested.'),(X,'b','All four operations active','An auxiliary switch exposes the change.')]):
 panel(x,405,tag,title)
 s=next(i for i,q in plans['87201_'+str(n)]['515965']['order']['on'] if q==2)
 word=programs['87201']['words'][s]
 for j,v in enumerate(word):
  xx=x+15+35*j
  if j:rule(xx-22,438,xx-12,438,slate)
  circle(xx,438,12,lblue)
  txt(xx,441.4,str(v),10,True,navy,'c')
 for j,v in enumerate('ABCD'):
  xx=x+15+48*j
  if j==1:rule(xx-34,486,xx-14,486,teal,1.3)
  muted=n==0 and j==2
  circle(xx,486,14,grey if muted else green)
  txt(xx,489.4,v,10,True,slate if muted else teal,'c')
  if muted:rule(xx-10,496,xx+10,476,ochre,1.3)
 par(x,522,detail,w=half,sz=9.55,maxlines=2)
par(L,554,'Numbers give the order of button presses on one instrument. Letters show the operations. We designed the simulator and withheld its physical interpretation from the search.',sz=9.35,lead=13,col=slate,maxlines=2)
head(606,'What made discovery possible')
par(L,627,'A single wrong response sometimes has just one possible correction. The learner used these visible errors to find a program that restored the expected result while preserving intact responses. We reserved all hidden two-response changes for testing.',maxlines=3)
callout(685,74,'For specialists   /   Supplied information',
 'Semantic Composer and urH-ASA fitted numerical readers. The urH-ASA writer compiled the button sequences. The search used a previously learned catalogue of 94 ordinary patterns, the instrument’s transition table and an assumption that each reading depends on local responses.')
done()

openpage(2,'Experimental design','How many readings are necessary?',
 'On a clean target each reading rules out at most one of six possible hidden links. An adaptive experiment is most useful when the mechanism is also uncertain.')
head(164,'Count the cost of identifying the instrument')
par(L,185,'A reference sample has a visible two-response error with only one plausible correction. Testing it can identify which intervention works before spending further measurements on the unknown target.',maxlines=3)
table(234,['Possible mechanisms','Adaptive','Fixed batch'],[
 ['One calibrated and solvable','6','6'],
 ['Two solvable, target alone','12','12'],
 ['Two solvable, reference available','7','12'],
 ['Either solvable or persistent, with reference','8','14']],
 [width-172,82,90],2,rh=24)
par(L,376,'Exact worst cases over the available commands and sensors. Counts begin after the first 20 target readings and any initial 20 reference readings. The last row allows an explicit unresolved verdict.',sz=9.45,lead=13.2,col=slate,maxlines=2)
head(439,'Why the reference helps')
par(L,460,'The two solvable devices require different interventions. Without a reference, each of six links might need to be checked both ways. One reference reading chooses the mechanism. The target then needs at most six readings.',maxlines=3)
for j,(name,n,tone) in enumerate([('Target alone',12,ochre),('Reference available',7,teal)]):
 y=534+34*j
 txt(L,y+3,name,9.8)
 rect(L+140,y-6,n*25,12,tone)
 txt(L+147+n*25,y+3,n,9.8,True,tone)
rule(L+140,516,L+140,590,ink,.8)
rule(L+140,590,L+440,590,ink,.8)
for i in (0,6,12):
 x=L+140+i*25
 rule(x,590,x,594,ink,.8)
 txt(x,607,i,9.6,False,ink,'c')
txt(L+290,625,'Maximum additional readings',9.6,False,ink,'c')
callout(676,83,'For specialists   /   What counts as an experiment',
 'One reading tests one operation under one control. If multiple sensors can be read at the same setting, at most three distinct settings suffice on the first device and one on the second. Both bounds are sharp. Button presses, numerical fitting and initial calibration are separate costs.')
done()

openpage(3,'Costs and limits','When the evidence stops transferring',
 'Red Plenty sometimes found useful settings sooner. The extra calibration it relied on was more expensive than searching the commands directly.')
head(161,'Readings spent finding the interventions')
rows=[]
for label,k in [('Random order','random'),('Shortest program first','short'),('Pilot, Red Plenty off','off'),('Pilot, Red Plenty on','on'),('Pilot, use related sensors','related')]:
 rows.append([label]+['%.2f'%cost[reg][k] for reg in ('0','1')])
table(184,['Search policy','Fewer active','All active'],rows,[width-192,96,96],0,rh=21.5)
par(L,335,'Means over four scrambled interfaces. Each pilot used 496 readings, included above. All policies used the same archive of 42 initial cases per fold. The direct search and Red Plenty both detected every hidden change on the two solvable devices.',sz=9.45,lead=13.2,col=slate,maxlines=3)
head(404,'A reference can protect against some errors')
par(L,426,'When changes persisted across all settings, the learner could identify 18 unambiguous clean cases. It withheld judgement on the other 220. A visible two-response error also warned it when only single errors responded to the intervention.',maxlines=3)
head(493,'The decisive counterexample')
par(L,515,'We then let the reference recover while only the hidden changes persisted. All 144 escaped detection. Every possible test of the target agreed with an ordinary device. An independent measurement of the original state would be needed to resolve that ambiguity.',maxlines=3)
callout(578,78,'For specialists   /   Scope',
 'This synthetic test used four arithmetic systems with disjoint coefficients. Three were held out for evaluation. The same 238 structural cases recur across systems. The reference experiment followed the first failure. These results establish no general capability in brains or large language models.')
mini(L,683,'Research question')
par(L,702,'“OK, can urH-ASA and SC discover the revealing intervention themselves, without being told to remove an operation, and design the minimum experiments to detect the hidden exceptions? Test with and without Red Plenty and commit to SAN.”',sz=9.35,lead=12,col=slate,maxlines=3)
rule(L,735,R,735)
txt(L,749,'Jussi Taipale and OpenAI Codex',9.15,True,navy)
txt(L,762,'Previous paired experiment',9.1,False,teal,url=DATA.rsplit('/',1)[0]+'/paired')
txt(X,749,'SHA-256 prefix of the results manifest',9.15,True,navy)
txt(X,762,hashlib.sha256(Path('REPLAY.sha256').read_bytes()).hexdigest()[:32],9.1,False,slate)
done()
canvas.save()
