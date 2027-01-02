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
out='output/pdf/When_experiments_are_insufficient.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798848000'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("When experiments are insufficient")
canvas.setSubject("The cost of detecting hidden responses")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/14391092e41746aa58d4f07f23d007926e0e4c8a/benchmarks/urhasa/grammar_one/boundary'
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
score=load('robust_check')['score']
live=load('live')
arms=load('budget_check')
old=load('old_check')
assert all(v['separable']==[144,144,0] for v in old.values())
assert len(load('panels')['records'])==165
assert len(live['2']['main']['count'])==144
assert len(load('history')['solutions'])==64

openpage(1,'Hidden exceptions','When experiments are insufficient',
 'A new combination of familiar controls revealed changes that every earlier test missed. Whether it works depends on how far the change extends into the system.')
rect(L,148,width,66,grey)
for i,(v,t,b) in enumerate([('640','Old measurements checked','per possible history'),('144 of 144','Hidden changes found','when a triple pulse works'),('0 of 144','Hidden changes found','when all pulses are affected')]):
 x=L+i*width/3
 if i:rule(x,156,x,206)
 txt(x+12,170,v,17,True,teal)
 txt(x+12,188,t,9.1,True,navy)
 txt(x+12,201,b,9.1,False,slate)
head(243,'How to tell when another measurement cannot help')
par(L,264,'Four operations can share permission to combine calculations. A change in two responses can make the system look like a different ordinary one. In 144 cases the two histories produced identical results at every reachable setting. Any sequence of those tests would give the same answers.',maxlines=3)
head(335,'One new experiment')
par(L,356,'The learner proposed switching on three controls together and reading three responses. Count how many of the three operations are allowed. A count different from the ordinary prediction exposes the change.',maxlines=3)
panel(L,414,'a','Activate A, B and C together')
panel(X,414,'b','Read A, B and D together')
for x,states,col in [(L,[1,1,1,0],teal),(X,[1,1,0,1],blue)]:
 for j,name in enumerate('ABCD'):
  px=x+24+j*54
  on=states[j]
  circle(px,455,17,col if on else grey)
  txt(px,459,name,11,True,white if on else slate,'c')
par(L,496,'Coloured circles show the requested controls and readouts. The letters denote the four operations. A single pulse requires three sensor readings, in addition to the original 20 measurements.',sz=9.4,lead=13,col=slate,maxlines=2)
head(563,'Why three of each are necessary')
par(L,584,'With only two controls, a link between the other two operations can escape the pulse. With only two sensors, a change involving the other two can escape observation. Twelve three-control, three-sensor designs covered every hidden link in this synthetic system.',maxlines=4)
callout(677,82,'For specialists   /   What was learned',
 'Semantic Composer and urH-ASA fitted arithmetic readers. From 66 three-operation examples the writer learned that two switches acting on the same permission cancel. The search applied this rule to four operations. We supplied the possibility of overlap and the earlier catalogue of ordinary patterns.')
done()

openpage(2,'Intervention costs','How much new access is enough?',
 'Testing the same system more often cannot distinguish identical histories. A simultaneous pulse can do so if it reaches a response that the earlier fault leaves intact.')
head(162,'A single fixed pulse')
par(L,183,'These counts come from an exhaustive search over 165 panels. Here the fault affects individual commands and leaves wider pulses intact. The best fixed panel used the same controls and sensors for every target.',maxlines=3)
for j,(name,k,accent) in enumerate([('Two controls, two sensors','1_2_2',blue),('Two controls, three sensors','1_2_3',blue),('Three controls, two sensors','1_3_2',blue),('Three controls, three sensors','1_3_3',teal)]):
 n=score[k]['fixed']['detected']
 y=250+31*j
 txt(L,y+3,name,9.7)
 rect(L+163,y-6,n*1.94,12,accent)
 txt(L+171+n*1.94,y+3,n,9.6,True,accent)
rule(L+163,232,L+163,363,ink,.8)
rule(L+163,363,L+163+144*1.94,363,ink,.8)
for i in (0,72,144):
 x=L+163+i*1.94
 rule(x,363,x,367,ink,.8)
 txt(x,381,i,9.7,False,ink,'c')
txt(L+303,401,'Hidden changes detected',9.7,False,ink,'c')
head(450,'The same old measurements support three different futures')
table(469,['Fault also affects','Minimum controls','Minimum sensors','Guaranteed hits'],[
 ['At most pairs','3','3','144 / 144'],
 ['At most triples','4','3','144 / 144'],
 ['All pulses','No solution','No solution','0 / 144']],
 [width-299,105,102,92],0,rh=23,fs=9.3)
par(L,588,'When the extent of the fault is unknown, agreement with the expected count cannot certify a clean history. With full persistence, 18 cases were unambiguously clean and the learner withheld judgement on the other 220.',maxlines=3)
callout(677,82,'For specialists   /   Negative control',
 'Four fresh arithmetic systems tested the same 238 structural cases. Reassigning intact sensor records within baseline patterns produced about 99 true and 64 false alarms on average. None of 999 reassignments matched the correctly paired result of 144 true and zero false alarms.')
done()

openpage(3,'Evidence and limits','What Red Plenty changed',
 'Red Plenty can change which cases receive priority. It could not reduce the access needed to distinguish every possible change.')
head(160,'Choosing the pulse after seeing the target')
par(L,181,'The table shows detections out of 144 when the fault affects single commands only. Both methods received the same evidence. Neither flagged any of the 94 unchanged cases.',maxlines=3)
rows=[]
for label,key in [('Two controls, one sensor','2_1'),('Two controls, two sensors','2_2'),('Three controls, two sensors','3_2'),('Three controls, three sensors','3_3')]:
 rows.append([label]+[str(arms['1'][key+'_'+arm+'_adaptive']['hits']) for arm in ['off','on']])
table(227,['Available hardware','Without Red Plenty','With Red Plenty'],rows,[width-219,117,102],3,rh=22)
head(379,'The cost of assuming an experiment will work')
par(L,400,'When pair pulses also inherited the fault, a policy designed for individual errors detected just 12 changes. Allowing for both possibilities in advance restored all 144. The revised policy spent 406 readings across the 238 targets, compared with 714 for a fixed panel.',maxlines=4)
head(489,'If the original evidence disappears')
par(L,510,'The design search found a prospective alternative. Record one response for each of the six possible links before a change. Keep one bit that says whether the number of positive responses was odd. Every hidden two-response change toggles exactly one of the six selected responses.',maxlines=4)
callout(589,70,'For specialists   /   Verification status',
 'The one-bit result follows from the six disjoint link pairs. Numerical replay of its stored program and a separate sequential-search audit are pending. The live one-pulse tests and their minima were verified independently.')
mini(L,685,'Research question')
par(L,703,'“OK, can urH-ASA and SC derive when the available experiments are insufficient and design the minimum new intervention needed to detect the 144 hidden exceptions? Test with and without Red Plenty and commit to SAN.”',sz=9.35,lead=12,col=slate,maxlines=3)
rule(L,735,R,735)
txt(L,749,'Jussi Taipale and OpenAI Codex',9.15,True,navy)
txt(L,762,'Previous intervention experiment',9.1,False,teal,url=DATA.rsplit('/',1)[0]+'/intervene')
txt(X,749,'SHA-256 prefix of the results manifest',9.15,True,navy)
txt(X,762,hashlib.sha256(Path('REPLAY.sha256').read_bytes()).hexdigest()[:32],9.1,False,slate)
done()
canvas.save()
