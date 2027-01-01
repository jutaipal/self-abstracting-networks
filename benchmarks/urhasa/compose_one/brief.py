from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
def load(name):
 return json.loads(Path('results/'+name+'.json').read_text())
blind=load('strict')['mean']
historic=load('results')['mean']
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
out='output/pdf/One_example_new_operation.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Can one example define a new operation?")
canvas.setSubject("Exact one-shot composition and historical frequency")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/745b89341b5bd1fbb0ebf2abcda5545e0b014f55/benchmarks/urhasa/compose_one'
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
openpage(1,'One-shot composition','Can one example define a new operation?',
 'A learner combined two of six stored rules without being told which two to use. Choosing the input made one exact answer much more informative. A yes/no answer never settled the question.')
def bval(mode,k='unique'):
 return blind[mode]['on'][k]
rect(L,148,width,69,grey)
for j,(k,t,b) in enumerate([('random','Random example','One exact integer'),
                           ('active','Chosen example','One answer from 64 options'),
                           ('bit','Binary example','One yes/no answer')]):
 x=L+width*j/3
 if j:rule(x,159,x,206)
 txt(x+12,173,percent(bval(k)),17,True,teal)
 txt(x+12,191,t,8.8,True,navy)
 txt(x+12,205,b,8.65,False,slate)
head(246,'When only one rule fits')
par(L,266,'Each percentage above counts cases with a single compatible function. A learner can also guess when several functions agree with the example. We kept those two outcomes separate and tested whether the chosen rule worked inside a larger calculation.',maxlines=3)
panel(L,330,'a','Unique identification')
panel(X,330,'b','Correct including guesses')
for x,metric in [(L,'unique'),(X,'exact')]:
 x0=x+89
 x1=x+half-15
 for j,(mode,label,c) in enumerate([('active','Chosen',teal),('random','Random',blue),('clipped','Clipped',ochre),('bit','Yes or no',ochre)]):
  value=bval(mode,metric); y=359+j*24
  key(x+1,y+3,label)
  tx=x0+(x1-x0)*value
  circle(tx,y,3.4,c)
  right=value<.35
  txt(tx+(7 if right else -7),y+3,percent(value),9.3,False,c,'l' if right else 'r')
 rule(x0,345,x0,451,ink,.8)
 rule(x0,451,x1,451,ink,.8)
 for v in [0,.5,1]:
  xx=x0+v*(x1-x0)
  rule(xx,451,xx,455,ink,.8)
  txt(xx,468,str(int(v*100))+'%',9.3,False,ink,'c')
par(L,495,'The learner predicted the answers of all candidates at 64 inputs, then asked about the input with the most distinct answers. It saw just one answer. Clipping limits the answer to the range −128 to 127.',sz=9.5,col=slate,maxlines=2)
head(552,'What the learner already knew')
par(L,574,'First, it learned six two-input operations from separate sets of examples. It could use up to two calls, in either order, and permute the three inputs. It had to discover which operations to combine and how to connect them.',maxlines=3)
par(L,632,'No operation was favoured. The Red Plenty mixer gave the prior zero weight, so the results were identical with and without it. The gains came from choosing an informative input.',maxlines=3)
callout(685,78,'For specialists   /   experimental unit',
 'Eight test banks each supplied 360 assignments and eight single-example trials per assignment. Of the 23,040 trials, 14,548 were uniquely identified at random and 21,454 by active choice. Cases within a bank share operations and inputs. The increase held in all eight banks.')
done()

openpage(2,'Executable example','A new rule inside a larger calculation',
 'A new operation must do more than reproduce the answer it saw. We saved each recovered function, reloaded it and used its output as an input to another calculation.')
head(165,'One observed answer')
rect(L,185,width,65,grey)
txt(L+15,211,'Input   (0, −16, 16)',14,True,navy)
txt(M+19,211,'Output   −2,432',14,True,teal)
txt(L+15,234,'The learner had six operations, 471 possible programs and no instruction about the wiring.',9.5,False,slate)
head(288,'Only one of the 471 functions returned this value')
par(L,310,'The learner evaluated each possible composition on the input. The only survivor used the third and first inputs together, then combined the result with the second input.',maxlines=2)
table(356,['Step','Learned calculation','Value'],[
 ['First operation','B(z, x) = −9z + 7x + zx','−144'],
 ['Second operation','A(u, y) = 2u − 10y − uy','−2,432'],
 ['New operation','H(x, y, z) = A(B(z, x), y)','−2,432']],[120,263,width-383],2,26,10,'llr')
head(505,'Testing reuse')
par(L,528,'The writer turned the surviving numerical prediction into a callable expression. The evaluator then checked H on larger inputs, used H inside a stored operation and evaluated H(H(x, y, z), u, v). No further answers were available to the learner.',maxlines=3)
par(L,590,'All 2,880 target functions in this test could be compiled and replayed. A single observation did not always identify which function was needed. Direct numerical composition achieved the same identification rates.',maxlines=3)
callout(674,89,'For specialists   /   what counts as new',
 'Each hidden target has a nonzero three-way product term. No operation in the source library can express it alone. The writer checks exact polynomial equality and the scorer independently tests 32 fresh input tuples. The two-call search grammar and the arithmetic feature types were supplied.')
done()

openpage(3,'Red Plenty','When history helps and when it misleads',
 'In a separate experiment, the learner knew which operations had been popular in the past. That information helped resolve ties when it remained reliable.')
head(165,'Exact recovery from one random integer answer')
h=historic['random']
rows=[]
for name,text in [('stable','Stable frequencies'),('uniform','Equally likely'),('reversed','Reversed frequencies')]:
 rows.append([text]+[percent(h[name][m]['exact']) for m in ['off','historical','on']])
table(184,['New tasks','Flat weights','Frequency alone','Red Plenty'],rows,[162,98,128,width-388],0,25,9.9)
par(L,307,'Plain frequency ranking matched Red Plenty on the choice of rule. Red Plenty improved the probability estimates when frequencies stayed stable. The Brier score fell from 0.231 with frequency alone to 0.210 with mixing. Lower is better.',maxlines=3)
head(386,'How easily the conclusion can break')
par(L,407,'When we allowed repeated use of the same input, unique recovery in the no-history experiment fell from 63.1% to 40.3%. More possible programs made a single example less informative.',maxlines=3)
par(L,467,'Adding one to the true answer put the target outside the allowed rules. The learner still found a single, wrong rule in 5.8% of random trials. The next test should ask for a second independent answer whenever the rule family itself is uncertain.',maxlines=3)
callout(532,76,'For specialists   /   the role of the prior',
 'In the history experiment, mixing gained 4.93 percentage points over flat weights across eight banks. The paired two-sided randomisation test gave P = 0.0078. The separate no-history test changed the source coefficients as well as the prior. Compare methods within each test.')
mini(L,637,'Methods and question')
par(L,655,'Synthetic arithmetic with SAN’s Semantic Composer, urH-ASA writer and Red Plenty mixer. The linked analysis includes the Lean proofs, negative controls, seeds and numerical results.',sz=9.4,lead=12.7,col=slate,maxlines=2)
rect(L,685,width,49,grey)
par(L+10,701,Path('PROTOCOL.md').read_text().split('> ')[1].splitlines()[0],width-20,9.2,12.4,maxlines=3)
rule(L,740,R,740)
txt(L,753,'Question by Jussi Taipale',8.5,True)
txt(L,766,'Analysis and code by OpenAI Codex',8.5,False,slate)
txt(X-60,753,'No-history results   /   SHA-256',8.5,True)
txt(X-60,766,hashlib.sha256(Path('results/strict.json').read_bytes()).hexdigest(),8.1,False,slate,limit=half+60)
done()
canvas.save()
