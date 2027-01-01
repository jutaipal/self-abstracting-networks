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
out='output/pdf/One_experiment_for_two_branches.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("One experiment for two branches")
canvas.setSubject("Grammar induction and one-shot identification")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/a9aca1f0ec4f02c33b458801db3f0adb7363cbf2/benchmarks/urhasa/grammar_one/branch'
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
study=load('primary_scores')
assay=study['means']['assay']
repl=load('replica_scores')['means']
stress=load('stress_guard')['summary']
transfer=load('primary_transfer')['means']
again=load('replica_transfer')['means']
def rate(v):
 return str(round(v*32))+' / 32'
openpage(1,'Experiment design','Can two branches run together?',
 'A learner saw short calculations in which either branch could be used alone. It then chose one new calculation to test whether the two could run together.')
rect(L,148,width,69,grey)
for j,(v,t,b) in enumerate([(rate(assay['active']['correct']),'First test','Correct rule decisions'),
 (rate(repl['assay']['active']['correct']),'New arithmetic operations','Correct rule decisions'),
 (percent(study['means']['single']['ceiling']),'Unknown calculation','Best possible rule accuracy')]):
 x=L+width*j/3
 if j:rule(x,159,x,206)
 txt(x+12,173,v,17,True,teal)
 txt(x+12,191,t,8.8,True,navy)
 txt(x+12,205,b,8.65,False,slate)
head(249,'Choosing the calculation made the difference')
par(L,270,'The learner compared two rules that fit all previous examples. One allowed any combination of legal inputs. The other allowed only combinations of branch types seen together before. The learner looked for a calculation that would give different answers under the two rules.',maxlines=3)
for x,label,letter,stats in [(L,'First test','a',assay),(X,'Replication','b',repl['assay'])]:
 panel(x,337,letter,label)
 x0=x+89
 x1=x+half-20
 for j,(key,tag,c) in enumerate([('repeat','Repeat',ink),('random','Random',blue),
            ('same_tree','Choose tree',ochre),('active','Choose both',teal)]):
  v=stats[key]['correct']
  y=365+j*25
  txt(x,y+3,tag,9.5)
  xx=x0+v*(x1-x0)
  if j==0: rule(x0,351,x0,460,ink,.8)
  circle(xx,y,3.5,c)
  side=v<.48
  txt(xx+(7 if side else -7),y+3,percent(v),9.5,False,c,'l' if side else 'r')
 rule(x0,460,x1,460,ink,.8)
 for v in (0,.5,1):
  xx=x0+(x1-x0)*v
  rule(xx,460,xx,464,ink,.8)
  txt(xx,477,str(int(v*100))+'%',9.5,False,ink,'c')
par(L,504,'Points show decisive, correct rule identifications. “Choose tree” uses a random numerical input for the chosen calculation. “Choose both” also selects the input. An ambiguous answer receives no credit.',sz=9.5,col=slate,maxlines=2)
head(558,'A single answer has different meanings')
par(L,580,'Requesting a particular calculation lets the learner test a disagreement directly. If it can only choose the numbers going into an unknown calculation, the two rules often allow exactly the same function. Even knowing the full function would then leave the rule uncertain.',maxlines=4)
callout(682,81,'For specialists   /   paired controls',
 'Each cohort used eight independent banks of synthetic operations and two grammars per bank. Each grammar had two possible global rules, with identical short histories. Choosing both improved correct decisions by 86.12 percentage points over random requests in the primary test (paired P = 0.0078).')
done()

openpage(2,'Worked example','A veto is more informative than a success',
 'One failed combination can disprove the claim that every pair works. One successful combination says little about what happens at another operation.')
head(165,'What the learner asked')
par(L,186,'Semantic Composer learned four operations from numerical examples. The urH-ASA writer reconstructed 80 short programs. A new search compared how the earlier programs used the two inputs to each operation.',maxlines=3)
par(L,242,'In the first example the learner asked for C(D(y, x), B(x, y)) at (5, −5, 2). Only a single integer came back. The alternatives below were predictions made before the request.',maxlines=2)
table(283,['Reported value','Predicted answer','Conclusion at C'],[
 ['Full calculation','16,300','Joint use allowed'],
 ['Left branch alone','−120','Joint use blocked'],
 ['Right branch alone','140','Joint use blocked'],
 ['Zero fallback','0','Joint use blocked']],[187,133,width-320],0,23,9.8,'lrl')
head(438,'Why the first test made one mistake')
par(L,460,'Two operations gave the same result whenever their two inputs were equal. The learner chose one explanation of the old data and proposed a connection that was illegal under both rules. It mistook the rejected connection for a ban on using two branches together.',maxlines=4)
par(L,526,'For the follow-up, each old example could support a connection only if every shortest explanation used it. The revised test corrected the original mistake and kept all 32 correct replication decisions.',maxlines=3)
rect(L,583,width,58,grey)
txt(L+12,606,'Extra challenge with coincident answers',10,True,navy)
txt(L+12,625,'Correct decisions across 32 cases',9.4,False,slate)
txt(R-15,618,rate(stress['first']['correct'])+'   to   '+rate(stress['guard']['correct']),15,True,teal,'r')
callout(677,86,'For specialists   /   testing the assumption',
 'In 96 mixed environments one parent allowed simultaneous branches and another blocked them. Forcing a shared rule recovered zero complete languages. Allowing different permissions left exactly two possibilities after a single request. Two separated requests would identify both permissions in this model.')
done()
openpage(3,'One-shot learning','What Red Plenty changed',
 'After one shared experiment on the grammar, the learner received one numerical example for each new calculation. Red Plenty gave more weight to familiar combinations.')
head(164,'Recovery of unseen calculations')
def precise(x):
 return '%.2f%%'%(100*x)
rows=[]
for group,stats in [('First test',transfer),('Replication',again)]:
 for label,m in [('random','random'),('chosen','active')]:
  r=stats[m]
  rows.append([group+', '+label,precise(r['before']['off']['exact']),
               precise(r['after']['off']['exact']),precise(r['after']['on']['exact'])])
table(184,['Example','Assume free','Test rule','Test + Red Plenty'],rows,[156,100,96,width-352],-1,23,9.7,'lrrr')
par(L,323,'Scores include fractional credit for guesses among ties. With a chosen example in the first test, 97.1% of functions were uniquely identified. Testing the shared rule added only 0.06 percentage points to accuracy. Most calculations were available under both rules.',maxlines=4)
par(L,394,'Red Plenty hurt most on random examples. When the learner was told the target was new and removed familiar functions, both methods reached 78.4% at random and 98.9% on chosen inputs.',maxlines=3)
head(465,'If there is only one number in total')
par(L,486,'With no prior experiment on the grammar, a single answer from an unknown calculation uniquely identified both the rule and the function in 1.01% of primary cases. Including guesses raised joint accuracy to 19.39% without Red Plenty and 19.40% with it.',maxlines=4)
callout(550,84,'For specialists   /   what was supplied',
 'The learner had a tree model, at most three calls and a known set of responses when execution was blocked. The target grammar and the informative calculation were hidden. The one-shot table uses the revised test. It covers the primary and replication groups, with 8,656 and 8,688 function–regime pairs.')
mini(L,660,'Research question')
rect(L,675,width,52,grey)
par(L+10,692,Path('PROTOCOL.md').read_text().split('> ')[1].splitlines()[0],width-20,9.2,12.4,maxlines=3)
rule(L,739,R,739)
txt(L,753,'Question by Jussi Taipale',8.5,True)
txt(L,766,'Analysis and code by OpenAI Codex',8.5,False,slate)
txt(X-60,753,'Primary scores   /   SHA-256',8.5,True)
txt(X-60,766,hashlib.sha256(Path('results/primary_scores.json').read_bytes()).hexdigest(),8.1,False,slate,limit=half+60)
done()
canvas.save()
