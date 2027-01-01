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
out='output/pdf/Seeing_a_hidden_change.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Seeing a hidden change")
canvas.setSubject("Paired measurements of shared permissions")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/3160867f55a0d32aeb3d4b79cccb723af5ce83bd/benchmarks/urhasa/grammar_one/paired'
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
results=load('check')
scores=load('scores')['summary']
guard=load('guard')['cases']
assert results['stable']['summary']['changed']['n']==144
assert results['reset']['summary']['clean']['n']==756

openpage(1,'Shared rules','How to see a hidden change',
 'Two altered responses can make one group of operations look exactly like another. A second measurement context exposed every such change in this synthetic experiment.')
rect(L,148,width,66,grey)
for i,(value,label,desc) in enumerate([('144 of 144','Hidden changes detected','with matched follow-up'),('0 of 94','False alarms','in unchanged settings'),('6','Most extra readings needed','after the original 20')]):
 x=L+i*width/3
 if i:rule(x,156,x,206)
 txt(x+12,170,value,17,True,teal)
 txt(x+12,188,label,9,True,navy)
 txt(x+12,201,desc,9,False,slate)
head(244,'A change that passes every ordinary check')
par(L,264,'Each operation may be allowed or blocked from combining two nested calculations. Two operations share a permission if their controls change both together. Changing both directions of a link can make an ordinary pair look independent, or make two independent operations look linked.',maxlines=3)
panel(L,334,'a','All four operations present')
panel(X,334,'b','One operation removed')
for i,x in enumerate([L,X]):
 for j,name in enumerate('ABCD' if not i else 'ABC'):
  u=x+24+60*j
  circle(u,384,16,green if j<2 else lblue)
  txt(u,387,name,9.5,False,ink,'c')
 if not i:
  rule(x+40,384,x+68,384,teal,1.5)
  for u,d in ((x+40,1),(x+68,-1)):
   for h in (-3,3):rule(u,384,u+d*4,384+h,teal,1.4)
 txt(x,431,('Control B changes A','Control B no longer changes A')[i],9.5)
par(L,462,'Illustration. With all four operations present, A and B appear linked. Removing D exposes their ordinary responses. The test works only if the effect depends on having all four operations present.',sz=9.5,lead=13.2,col=slate,maxlines=3)
head(523,'How the next measurement was chosen')
for j,(h,t) in enumerate([
 ('List alternatives','For the observed pattern, find every other valid pattern that differs in exactly two responses. Keep the unchanged explanation as well.'),
 ('Choose a test','Select an operation and control that separate the possibilities. Remove an uninvolved operation and measure the result in the smaller system.'),
 ('Stop on agreement','Repeat until every surviving explanation agrees on whether a change occurred. The average cost on changed cases was 1.67 extra readings.')]):
 y=548+j*45
 txt(L,y,str(j+1),9.8,True,teal)
 txt(L+16,y,h,9.8,True,navy)
 par(L+122,y,t,width-122,9.5,12.8,maxlines=3)
callout(691,70,'For specialists   /   What was supplied',
 'Semantic Composer and urH-ASA fitted separate numerical readers for four arithmetic systems and their 16 triples. The planner used the previously inferred set of 94 legal patterns. It knew the two-change hypothesis, but neither which responses changed nor the original grouping.')
done()

openpage(2,'Experiment design','What if the permissions reset?',
 'The groups can remain intact while their current permissions change. Allowing one shared reset before the follow-up changes which comparisons are informative.')
head(162,'The same grouping can produce different numbers')
par(L,183,'A reset can reverse the result of a calculation. The more reliable question is whether a control changes the result relative to its new baseline. The planner searched all permitted reset states when choosing each measurement.',maxlines=3)
def cost(name,metric):
 return '%.2f'%results[name]['summary']['all'][metric]
table(235,['Assumption in the test','Off','On','Random','Maximum'],[
 ['Original permissions retained',*[cost('stable',m) for m in ('off','on','random')],'6'],
 ['One reset before follow-up',*[cost('reset',m) for m in ('off','on','random')],'6']],
 [width-253,54,54,69,76],1,rh=24)
par(L,329,'Off and on use uniform weights and Red Plenty, respectively. Entries are mean extra readings across changed and unchanged cases. Maximum gives the exact worst case for the planned tests. Random order omits redundant questions.',sz=9.45,lead=13.1,col=slate,maxlines=3)
head(394,'The cost of making the wrong assumption')
for j,(label,val,tint) in enumerate([('Assume stable permissions',472/756,ochre),('Allow a shared reset',0,teal)]):
 y=431+j*31
 txt(L,y+3,label,9.6)
 rect(L+155,y-6,260*val,12,tint)
 txt(L+164+260*val,y+3,percent(val),9.6,False,tint)
rule(L+155,412,L+155,482,ink,.8)
rule(L+155,482,L+415,482,ink,.8)
for i in [0,50,100]:
 u=L+155+i*2.6
 rule(u,482,u,486,ink,.8)
 txt(u,498,str(i)+'%',9.6,False,ink,'c')
par(L,525,'False alarms among 756 unchanged reset cases. The original policy also missed 402 of 1,440 changed cases after reset. Allowing a shared reset recovered all of them.',sz=9.45,lead=13.1,col=slate,maxlines=2)
head(581,'What is still identifiable?')
par(L,602,'Without a limit of two altered responses, seven extra readings suffice to detect any change between legal patterns when permissions stay fixed. After a reset the same bound covers changes in grouping. A change to permissions alone can be indistinguishable from the reset itself.',maxlines=3)
callout(681,79,'For specialists   /   When no test can work',
 'If the new grouping persists in the smaller system, every follow-up supports the altered pattern. If all group permissions are independently reset to fair random values before every single reading, every answer is equally likely in every grouping. No adaptive order can recover the lost information.')
done()

openpage(3,'Missing evidence','Recovering the 64 missing predictions',
 'The original training settings always had equal baseline permissions. The learner inferred that this was universal, retaining only 30 of the 94 valid four-operation patterns.')
head(163,'Keep one comparison familiar as the context changes')
par(L,184,'In a new setting, measure all three baselines. Find two operations with a familiar baseline relationship and a third that differs. Test the two familiar operations in both directions. This can demonstrate a shared permission within a setting that breaks the apparent universal rule.',maxlines=3)
keys=[('Any five readings','random'),('Most rules challenged, off or on','off'),('Two-way test, uncertainty ranking','uncertain_on'),('Match the familiar pair','matched'),('All nine available readings','block')]
table(239,['Policy','First setting','After 12','Mean cost¹'],[[label,str(scores[k]['exact'][1])+'/100',str(scores[k]['exact'][-1])+'/100','%.2f'%scores[k]['mean_conditional']] for label,k in keys],[width-237,79,73,85],3,rh=21)
par(L,386,'¹ Mean readings to stable recovery among successful orders only. All 100 orders reused the same 12 settings. Red Plenty gave the prior zero weight on this task, so both rankings tied.',sz=9.45,lead=13.2,col=slate,maxlines=2)
head(445,'A correct answer can come from mismatched evidence')
par(L,466,'We deliberately took controls from the next setting in the queue. Repeating two baselines alongside the controls exposed every incompatible baseline pattern in the exhaustive check. Discarding evidence from earlier failed attempts also mattered.',maxlines=3)
table(516,['Mismatched control experiment','Stopped','Correct','Abstained'],[
 [title,str(guard[k]['stop']),str(guard[k]['correct']),str(100-guard[k]['stop'])] for title,k in [
 ('Original stopping rule','shuffled_none_0'),('Repeat checks alone','shuffled_two_0'),('Repeat checks and discard failed attempts','shuffled_two_1')]],
 [width-204,65,65,74],2,rh=21,fs=9.1)
par(L,621,'With intact settings, the checked procedure succeeded on all 100 orders and used 10.4 readings on average. The check establishes baseline compatibility within this model. It cannot prove that two records came from the same source.',sz=9.4,lead=13.1,maxlines=3)
mini(L,681,'Scope and provenance')
par(L,698,'The request “OK, go on” continued the study of four-operation exceptions. These experiments use deterministic synthetic arithmetic and repeated settings. No neural circuit was measured.',sz=9.35,lead=12.5,col=slate,maxlines=2)
rule(L,727,R,727)
txt(L,743,'Jussi Taipale and OpenAI Codex',9.3,True,navy)
txt(L,757,'Previous study of four-operation exceptions',9.1,False,teal,url=DATA.rsplit('/',1)[0]+'/exceptions')
txt(X,743,'SHA-256 prefix of the results manifest',9.3,True,navy)
txt(X,757,hashlib.sha256(Path('REPLAY.sha256').read_bytes()).hexdigest()[:32],9.1,False,slate)
done()
canvas.save()
