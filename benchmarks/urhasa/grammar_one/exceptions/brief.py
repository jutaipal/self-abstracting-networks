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
out='output/pdf/Sharing_and_exceptions.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Sharing and four-operation exceptions")
canvas.setSubject("Open pair evidence and direct exception tests")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/f638706cf306f64e6dd56611f056b077060e7dd5/benchmarks/urhasa/grammar_one/exceptions'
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
e=load('evaluation')['experiments']
trials=load('screen')
model=load('model')
deletions=load('deletions')['cases']
anomaly=load('anomalies')
assert len(model['tables'])==94 and len(deletions)==20
def score(arm,j):
 return str(sum(row[arm]['stages'][j]['exact'] for row in e.values()))+'/16'
def tally(arm):
 return str(sum(r[arm]['error']==[0,0] for r in trials))+'/300'

openpage(1,'Learning rules','What changes together?',
 'Can three operations reveal how a fourth will behave when no pair has been measured completely? In a synthetic system, four learned rules predicted all 94 permitted response patterns.')
rect(L,146,width,66,grey)
for i,(num,h,t) in enumerate([('0','Fully measured pairs','in each training sample'),('16 of 16','Correct sets of 94 patterns','at 220 of 264 readings'),('4–7','Readings to recognise','a specified type of setting')]):
 x=L+i*width/3
 if i:rule(x,155,x,203)
 txt(x+12,169,num,17,True,teal)
 txt(x+12,186,h,9,True,navy)
 txt(x+12,199,t,9,False,slate)
head(244,'A shared permission leaves a pattern')
par(L,264,'Each operation can allow or block a calculation that combines two nested expressions. We temporarily activated one control and measured a numerical result. When an operation changed its permission, we drew a link from the control to that operation.',maxlines=3)
panel(L,335,'a','What the learner saw')
panel(X,335,'b','What the learner inferred')
mid=L+136
for j,h in enumerate(['Base','A','B','C']):
 txt(mid-48+32*j,360,h,9.4,False,ink,'c')
for i,row in enumerate([[1,0,0,1],[1,None,None,1],[0,None,0,None]]):
 yy=384+26*i
 txt(L,yy,'Operation '+ 'ABC'[i],9.4)
 for j,val in enumerate(row):
  xx=mid-48+32*j
  txt(xx,yy,'?' if val is None else str(val),9.4,False,ochre if val is None else teal,'c')
for i,ch in enumerate('ABC'):
 xx=X+36+i*75
 circle(xx,389,15,green if i!=2 else lblue)
 txt(xx,392,ch,9.4,False,ink,'c')
rule(X+51,389,X+96,389,teal,1.4)
for u,s in ((X+51,1),(X+96,-1)):
 for v in [-1,1]:rule(u,389,u+s*5,389+v*3,teal,1.4)
txt(X+74,428,'Shared permission',9.4,False,teal,'c')
txt(X+186,428,'Separate',9.4,False,blue,'c')
par(L,472,'Illustration. A changes under B, while C does not. Question marks indicate readings withheld from the learner. A complete pair would require both self-controls as well as baselines and cross-controls.',sz=9.5,lead=13,col=slate,maxlines=3)
head(533,'The four rules that reproduce the prediction')
for i,t in enumerate(['Every control changes its own operation.','If A changes B, then B changes A.','Linked operations have the same baseline permission.','If A is linked to B and C, then B and C are linked.']):
 txt(L,557+i*22,str(i+1),10,True,teal)
 txt(L+20,557+i*22,t,10)
par(L,653,'The learner searched 804 possible implications. Of the 282 that survived, four suffice to give the same verdict on all 4,096 possible three-operation tables. No set of three suffices in this language.',maxlines=3)
callout(696,70,'For specialists   /   The inference is conditional',
 'The learner received changes and baseline comparisons as possible facts. It inferred implications from witnessed cases. An unmeasured response can still break the rules. Complete recovery here is a prediction checked against a known simulator.')
done()

openpage(2,'Experimental design','Which readings are worth buying?',
 'The same budget gave very different results depending on how readings were distributed. Random order was a strong baseline for selecting the next control.')
head(164,'Recovering the whole set of four-operation patterns')
rows=[[str(132+22*j),score('off',j),score('on',j),score('random',j)] for j in range(5)]
table(181,['Readings','Guided, off','Red Plenty on','Random order'],rows,[width-330,106,112,112],3,rh=21.5)
par(L,331,'Each row counts samples with an exactly correct set. Every sample started with 132 readings across the same 22 settings. Each new round added one response per setting. Red Plenty used earlier outcomes to rank questions that could invalidate a proposed rule.',maxlines=3)
head(396,'A separate test at the earlier budget of 128')
par(L,417,'Spreading 128 readings across all 22 settings failed in all 100 draws. Measuring selected settings in more detail succeeded in 78. We then screened every setting with three readings and selected one example of each distinct response pattern.',maxlines=3)
table(472,['Allocation','Readings','Exact recovery'],[
 ['Screen then sample representatives','122',str(sum(r['error']==[0,0] for r in trials))+'/300'],
 ['Six more readings, guided off','128',tally('off')],
 ['Six more readings, Red Plenty on','128',tally('on')],
 ['Six more readings, random order','128',tally('random')],
 ['Shuffled control identities','122',str(sum(r['null']==[0,0] for r in trials))+'/300']],
 [width-193,83,110],0,rh=21)
par(L,621,'The screen is exploratory. It used three possible starting operations and 100 random selections each. The repeated masks describe sampling variability within this catalogue. They cannot establish performance in a different system.',sz=9.45,col=slate,lead=13.1,maxlines=3)
callout(684,76,'For specialists   /   Remove entire behaviours',
 'The learner succeeded for four of five omitted pair types. When every example with unequal baseline permissions was missing, it inferred that all baselines agree and missed 64 of 94 patterns. Five readings from a suitable withheld setting restored the predictions. Only six of twelve withheld settings could do this.')
done()

openpage(3,'Direct tests','A missing setting or a broken rule?',
 'Three-operation data cannot settle either question in full. The number of four-operation measurements depends on which kind of exception is being tested.')
head(160,'1   Can a disputed setting occur?')
par(L,182,'The 94 allowed patterns fall into 20 types after renaming the operations. Removing any one type leaves every three-operation catalogue unchanged. A direct test can establish that a type occurs if the system actually enters it.',maxlines=3)
table(230,['Worst-case readings','4','5','6','7'],[
 ['Number of types',*[str(sum(c['worst']==n for c in deletions)) for n in range(4,8)]]],[width-260,65,65,65,65],rh=22)
par(L,298,'For example, measure A at baseline and under B, C and D separately. If each of those controls changes A, all four operations are linked. Without a lower bound on the frequency of a setting, failure to observe it cannot establish that it is forbidden.',maxlines=3)
head(365,'2   Has any response broken the learned rules?')
par(L,387,'A single altered response can hide at any of 20 positions. Checking all 20 is necessary to certify a clean table. In hindsight, two to four readings suffice to show why a violation contradicts every allowed table.',maxlines=3)
table(435,['Change','Detected','Off','On','Random'],[
 ['None','0 of 94','20.00','20.00','20.00'],
 *[[title,str(anomaly[k]['outside'])+' of '+str(anomaly[k]['total']),*['%.2f'%anomaly[k][a]['mean'] for a in ['off','on','random']]] for k,title in [('1','One response'),('2','Two responses')]]],
 [width-320,126,60,60,74],1,rh=21)
par(L,542,'Costs are mean readings until a contradiction, or 20 for a clean table. Two changes sometimes produced a different allowed setting. The 144 such cases were indistinguishable from legal behaviour. Eight fresh arithmetic banks reproduced these structural results.',sz=9.5,lead=13.2,col=slate,maxlines=3)
callout(591,57,'Verdict   /   Red Plenty',
 'The prior sometimes helped choose training examples. It left the guaranteed costs unchanged and selected the same unexpected-response test as the unweighted planner.')
mini(L,671,'Research question')
par(L,689,'“OK, fix all three and rerun. Can urH-ASA and SC derive the sharing rules without assuming complete pair coverage and design the minimum experiments to detect four-operation exceptions? Test with and without Red Plenty and commit to SAN.”',sz=9.3,lead=12.5,col=slate,maxlines=3)
rule(L,723,R,723)
txt(L,739,'Jussi Taipale and OpenAI Codex',9.4,True,navy)
txt(L,754,'Earlier study of incomplete panels',9.1,False,teal,url=DATA.rsplit('/',1)[0]+'/incomplete')
txt(X,739,'SHA-256 prefix of the results manifest',9.4,True,navy)
txt(X,754,hashlib.sha256(Path('REPLAY.sha256').read_bytes()).hexdigest()[:32],9.1,False,slate)
done()
canvas.save()
