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
out='output/pdf/Learning_from_incomplete_panels.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Learning from incomplete panels")
canvas.setSubject("Grammar induction and one-shot identification")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/07b4f0c3fd39a15a7950cb441fbe7d6ac4ee2b63/benchmarks/urhasa/grammar_one/incomplete'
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
study=load('implications')['experiments']
d=load('derived')['off']['model']
outcomes=load('acquisition')
score=load('four_summary')
results=score['scores']
n=len(d['worlds'])
assert n==94 and all(row['design']['worst']==6 for row in study.values())
assert all(a['worst']==10 for a in outcomes['severe'].values())
def rates(mode,key='setup'):
 return [percent(results[mode][key][arm]['exact']) for arm in ('off','on')]

def bars(x,y,title,letter,rows,lim,ticks):
 panel(x,y,letter,title)
 xa=x+70
 step=(half-107)/lim
 for i,(label,value,fill) in enumerate(rows):
  z=y+28+i*27
  txt(xa-7,z+3,label,9.3,False,ink,'r')
  rect(xa,z-5,value*step,10,fill)
  txt(xa+value*step+6,z+3,str(value),9.3)
 base=y+28+27*(len(rows)-1)+16
 rule(xa,y+13,xa,base,ink,.8)
 rule(xa,base,xa+lim*step,base,ink,.8)
 for val in ticks:
  u=xa+val*step
  rule(u,base,u,base+4,ink,.8)
  txt(u,base+15,str(val),9.3,False,ink,'c')

openpage(1,'Composition rules','How much of the wiring must we measure?',
 'Three operations reveal a rule for which calculations change together. With a suitable starting sample, six more readings identified the rule in a synthetic system of four operations.')
rect(L,149,width,66,grey)
for i,(num,one,two) in enumerate([
 ('128 of 264','Initial measurements','across 22 three-site settings'),
 ('6 or 10','Further readings to guarantee','the rule or the full lookup'),
 ('752 of 752','Correct four-site groups','in eight fresh systems')]):
 x=L+i*width/3
 if i:rule(x,158,x,206)
 txt(x+12,172,num,16.7,True,teal)
 txt(x+12,189,one,8.9,True,navy)
 txt(x+12,202,two,8.9,False,slate)
head(246,'A common response reveals a shared permission')
par(L,267,'An operation can be allowed or blocked from combining two nested calculations. If activating control A changes operation B, and activating B changes C, does activating A also change C? The missing observation distinguishes a shared rule from two separate pairwise effects.',maxlines=3)
bars(L,338,'Possible four-site profiles','a',[('Pairs only',216,blue),('Full lookup',94,teal),('Short rules',94,teal)],216,[0,108,216])
bars(X,338,'Further readings needed','b',[('Full lookup',10,blue),('Short rules',6,teal),('New system',7,ochre)],10,[0,5,10])
par(L,478,'Each profile lists the responses of all four operations to five control conditions. Both methods kept exactly the same 94 profiles. The first two costs in b are alternative worst cases. The third is a separate cost to classify a new four-site system.',sz=9.4,lead=13,col=slate,maxlines=3)
head(543,'From arithmetic to a rule')
for i,(title,body) in enumerate([
 ('Read a calculation','Semantic Composer fitted the arithmetic. The urH-ASA writer reconstructed short calculations and supplied a test that reports a permission through one integer.'),
 ('Ask what is missing','For each candidate measurement, the planner considered both answers. It stopped when every remaining explanation predicted the same four-site profiles.'),
 ('Test the conclusion','We froze the lookup before testing new arithmetic. One control experiment per group later sufficed to read a fresh setting of those permissions.')]):
 y=566+i*39
 txt(L,y,str(i+1),10,True,teal)
 txt(L+16,y,title,9.6,True,navy)
 par(L+132,y,body,width-132,9.4,12.7,maxlines=3)
callout(690,69,'For specialists   /   What the minimum assumes',
 'One reading returns a deterministic scalar. The initial sample covers every pair behaviour. Transfer assumes that no exception first appears at four sites. The six-reading result uses a simpler class of rules chosen after the first analysis. It needs prospective testing.')
done()

openpage(2,'Experiment design','Why the shorter rule needs six readings',
 'The planner found six places where an unobserved answer could break a chain of shared effects. Any one of those exceptions would change what the learner predicts for four operations.')
head(166,'Which response patterns are possible?')
par(L,186,'Draw a link when one control changes the other operation. The observed pairs established that the effect is mutual. On three sites there are four possible numbers of links. Only the two-link chain failed the targeted tests.',maxlines=3)
for i,(caption,label) in enumerate([('No links','Allowed'),('One link','Allowed'),('Two links','Excluded'),('Three links','Allowed')]):
 mid=L+(i+.5)*width/4
 tint=ochre if i==2 else teal
 pts=[(mid-26,284),(mid,246),(mid+26,284)]
 for a,b in [(0,1),(1,2),(0,2)][:i]:
  rule(*pts[a],*pts[b],tint,1.6)
 for j,(u,v) in enumerate(pts):
  circle(u,v,10,white)
  canvas.setStrokeColor(color(tint));canvas.setLineWidth(1.3)
  canvas.circle(u,H-v,10,stroke=1,fill=0)
  txt(u,v+3,'ABC'[j],9.3,False,ink,'c')
 txt(mid,319,caption,11.3,True,ink,'c')
 txt(mid,335,label,9.3,False,tint,'c')
par(L,366,'The search tested 333 possible implications, each with at most two conditions. The 183 that survived allowed exactly the five ways of dividing three labelled operations into groups. Linking A to B and B to C therefore forces A to link to C.',maxlines=3)
head(426,'How missing data changed the cost')
def avg(group,arm):
 return '%.2f'%mean([r['acquisition'][arm]['count'] for r in outcomes[group].values()])
table(441,['Three-site evidence','Masks','Off, mean','On, mean','Worst case'],[
 ['128 readings, short rules','3','6.00','6.00','6'],
 ['128 readings, full lookup','3',avg('severe','off'),avg('severe','on'),'10'],
 ['12 scattered gaps','16',avg('scattered','off'),avg('scattered','on'),'9–12'],
 ['One setting missing','22',avg('schedule','off'),avg('schedule','on'),'12']],
 [width-282,52,74,74,82],0,rh=21)
par(L,565,'Off and on refer to Red Plenty, which ranks equally safe next questions using visible examples. The worst case is the guaranteed maximum for each mask. All masks reuse one catalogue. Counts exclude the starting sample.',sz=9.45,lead=13.1,col=slate,maxlines=3)
head(626,'Choosing the first 128 readings matters')
par(L,646,'We first measured 110 responses, then used 18 readings to cover distinct pair behaviours. Choosing those pairs at random left 41 of 48 samples inconsistent. Targeted follow-up recovered all 41 at a total extra cost of 10–18 readings. That repair cost has no optimality guarantee.',maxlines=3)
callout(703,61,'For specialists   /   Why five cannot suffice',
 'For each starting sample there were 64 ways to complete the six relevant binary answers. Exactly one supported the shorter rule. Changing any one of its six answers admitted 216 profiles instead of 94.')
done()

openpage(3,'Transfer and limits','Choosing the example mattered most',
 'Each trial gave one input and its numerical result. The task was to identify the complete unseen calculation. The 2,472 target functions came from eight new arithmetic systems.')
head(163,'One-shot identification of an unseen calculation')
table(179,['Available evidence','Random, off','Random, on','Chosen, off','Chosen, on'],[
 ['One answer alone',*rates('random','single'),*rates('active','single')],
 ['Group setup + answer',*rates('random'),*rates('active')],
 ['Also told it is new',*rates('random','novelty'),*rates('active','novelty')],
 ['Unique after setup']+[percent(results[m]['setup'][a]['unique']) for m in ('random','active') for a in ('off','on')]],
 [width-338,87,87,82,82],1,rh=22)
par(L,309,'An informative input was selected from 64 possibilities. With setup, this made the answer unique in 92.8% of trials. Other scores give fractional credit for tied guesses. Setup cost up to seven readings to find the groups, then one reading per group after a reset.',maxlines=3)
par(L,362,'Red Plenty reduced random-input accuracy in all eight systems by an average of 3.94 percentage points (paired two-sided p = 0.0078). Its penalty disappeared when the learner could exclude all previously seen functions. Permuting whole trajectories reduced accuracy to about 0.3%.',maxlines=3)
head(422,'Where transfer can fail')
par(L,442,'A system that forbids all four operations from sharing a single rule permits only 92 profiles. It gives exactly the same 22 three-operation profiles on every triple. No number of three-site measurements distinguishes it from the 94-profile system.',maxlines=3)
par(L,493,'Four readings can confirm an all-linked setting. Measure A at baseline and under controls B, C and D separately. If all three change A, all four are linked. No three readings suffice.',maxlines=2)
table(537,['Test','Verdict','Evidence'],[
 ['Group identity','Recovered','752 correct, 8.8% with shuffled trajectories'],
 ['Red Plenty','Mixed','Occasionally faster, worse at ranking answers'],
 ['Four-site exception','Unresolved','Two models agree on every triple']],
 [110,97,width-207],rh=21,fs=9.25,aligns='lll')
mini(L,647,'Research question')
par(L,664,'“OK, fix the sampler and rerun. Can urH-ASA and SC derive the sharing rules from incomplete three-operation data and design the minimum additional experiments to generalise to four? Test with and without Red Plenty and commit to SAN.”',sz=9.5,lead=13.2,col=slate,maxlines=3)
rule(L,706,R,706)
txt(L,724,'Jussi Taipale and OpenAI Codex',9.5,True,navy)
txt(L,739,'SAN · urH-ASA and Semantic Composer',9.1,False,slate)
txt(L,753,'Prior work and code on operation sharing',9.1,False,teal,url=DATA.rsplit('/',1)[0]+'/sharing')
txt(X,724,'Verified data · SHA-256 prefixes',9.5,True,navy)
for j,(key,label) in enumerate([('acquisition','Full lookup'),('implications','Short rules'),('four_summary','Transfer')]):
 txt(X,738+12*j,label,9.0,False,slate)
 txt(R,738+12*j,hashlib.sha256(Path('results/'+key+'.json').read_bytes()).hexdigest()[:20],9,False,slate,'r')
done()
canvas.save()
