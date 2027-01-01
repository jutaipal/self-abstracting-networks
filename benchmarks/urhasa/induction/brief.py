from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
panels=json.loads(Path('results/summary.json').read_text())['panels']
def pct(p,k):
 return f"{panels['2_'+p]['transformer'][k]*100:.2f}%"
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
out='output/pdf/Discovering_counting.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Can a learner discover how to count?")
canvas.setSubject("Absolute counting and unseen instruction reversals from anonymous strings")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/613b943f831a42b28da397f8d7db6ed1db026ab1/benchmarks/urhasa/induction'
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
openpage(1,'Primitive induction','Can a learner discover how to count?',
 'A learner given anonymous examples through six recovered a rule for carrying digits. It also reversed count requests after seeing reversal only on comparison questions.')
rect(L,150,width,67,grey)
for j,(value,a,b) in enumerate([('288 / 288','Learned rules','All four answers correct'),('0 / 288','Small transformer','All four answers correct'),('4,096','Largest count tested','Separate binary stress test')]):
 x=L+width*j/3
 if j:rule(x,160,x,207)
 txt(x+11,174,value,17,True,teal)
 txt(x+11,190,a,8.8,True,navy)
 txt(x+11,204,b,8.6,False,slate)
head(249,'The question behind the test')
par(L,269,'A system can tell which group is larger without knowing the size of either group. Here it had to name both sizes and then exchange the answers on request. The same rule had to work when each group contained seven to ten items, beyond all the numerical answers used for training.',maxlines=3)
panel(L,333,'a','A new list with 20 items')
panel(X,333,'b','Four answers must agree')
for j,(lab,n,c) in enumerate([('X',9,teal),('Y',7,blue),('Filler',4,ochre)]):
 y=362+30*j
 key(L+5,y,lab)
 for k in range(n):circle(L+45+k*17,y-3,4.8,c)
 txt(L+half-3,y,n,9.3,False,ink,'r')
for j,(q,v,c) in enumerate([('How many X?','9',teal),('How many Y?','7',blue),('Reverse the X request','7',blue),('Reverse the Y request','9',teal)]):
 y=359+22*j
 key(X+4,y,q)
 txt(R-6,y,v,9.3,False,c,'r')
 if j==1: rule(X,y+8,R,y+8)
par(L,454,'These readable labels show the scoring rule. The actual inputs were shuffled symbols. The answers were strings of anonymous digits, with their identities and reading direction hidden from the learner.',sz=9.5,col=slate,maxlines=2)
head(507,'What each method learned')
rows=[]
for p,lab in [('layout','0–6, new layout'),('new20','7–10, length 20'),('new36','7–10, length 36'),('far36','11–17, length 36')]:
 rows.append([lab,pct(p,'base_numeric'),pct(p,'reverse_numeric'),'100%','100%'])
table(521,['Counts','Neural direct','Neural reversed','Rules direct','Rules reversed'],rows,[113,88,102,83,width-386],1,22,9.5)
par(L,650,'Each column scores individual answers, including ties. The headline requires all four correct together on non-tied lists at length 20. The transformer struggled even on familiar counts.',sz=9.45,col=slate,maxlines=2)
callout(693,72,'For specialists   /   paired comparison',
 'Each of six seeds gave 48 of 48 complete answers for the learned rules and zero for the transformer. The two-sided exact paired randomisation gives P = 0.03125. Each seed changes the coding, layout and neural initialisation within one grammar. This test cannot establish a general limitation of transformers.')
done()

openpage(2,'Reading the learned program','How a carry rule emerged',
 'The search had no arithmetic functions to choose from. It looked for the smallest consistent tables that transform one string into another when a symbol is appended.')
head(162,'Three sources of evidence')
for j,(label,body) in enumerate([
 ('Which symbols matter?','The same list appeared with eight questions. Two answers varied in length. By comparing a list with a one-symbol extension, the learner could see how each answer string changed.'),
 ('What happens at the next digit?','The learner tried scanning in both directions. It inferred what symbol to write, what state to enter next and what to emit at the end. For a counted symbol, two states sufficed.'),
 ('Can a reversal be reused?','The urH-ASA writer matched a change of question to an observed exchange of list symbols. It applied the same edit to count questions for the first time at evaluation.')]):
 y=189+54*j
 txt(L,y,str(j+1),11.3,True,teal)
 txt(L+21,y,label,10.2,True)
 par(L+21,y+15,body,width-21,9.65,13.3,maxlines=2)
panel(L,365,'a','The recovered binary table')
panel(X,365,'b','A carry beyond training')
for j,row in enumerate([('State','Read','Write','Next'),('Active','0','1','Copy'),('Active','1','0','Active'),('Copy','0','0','Copy'),('Copy','1','1','Copy')]):
 y=391+j*20
 if not j:rule(L,y+7,L+half,y+7,ink,.8)
 for k,word in enumerate(row):
  txt(L+[3,73,123,179][k],y,word,9.3,False,teal if not j else ink)
for j,(lab,v) in enumerate([('Starting word for seven','111'),('Read from the right','1, 1, 1'),('Write each new digit','0, 0, 0'),('Still active at the end','Emit 1'),('Result for eight','1000')]):
 y=391+j*20
 key(X+2,y,lab)
 txt(R-3,y,v,9.3,False,teal if j==4 else ink,'r')
par(L,500,'The table uses decoded digit names. The learner saw neither these values nor the names of the states. The copy state appends nothing when the word ends.',sz=9.5,col=slate,maxlines=2)
head(557,'Why the rule can work at any width')
par(L,577,'A digit at its maximum wraps to zero and passes one unit to the next position. Any smaller digit increases once and ends the carry. An independent check verified every transition and terminal output. Each relevant item therefore increases the represented value by exactly one, regardless of word width.',maxlines=3)
par(L,630,'The largest binary probe contained 4,096 Xs and 4,095 Ys. All six fitted programs returned the exact words and reversed them correctly. This is an execution test at selected sizes. The width argument concerns the learned tables under the same notation and adequate memory.',maxlines=3)
callout(695,70,'For specialists   /   what was assumed',
 'The learner was given numerical answers, a complete crossing of questions and lists, short extension pairs, finite-state scans and a shared action on symbol roles. Comparisons alone leave every increasing relabelling of magnitude observationally equivalent. They cannot specify the name of an absolute number.')
done()

openpage(3,'Active testing','A perfect score hid eight wrong rules',
 'A second experiment changed the notation to three digits. Two deliberately chosen observations exposed what the original examples could not determine.')
head(162,'The missing digit transition')
par(L,182,'Training on zero to eight produced no complete ternary program. One transition was missing. Six candidate ways to fill it agreed on the word for nine and gave six different answers for ten. A search for the shortest separating question selected ten.',maxlines=3)
par(L,235,'Showing the change from nine to ten completed the counting rule in all six runs. An equal number of additional examples at seven and eight did not. The first choice was exploratory, after inspection of the missing transition.',maxlines=3)
head(294,'Which next comparison would teach the most?')
par(L,314,'All ten remaining comparison rules passed the panel at counts 11–17. The learner then searched pairs of lists for a question on which those rules disagreed. Both experiments below used 19 counted items and their exchanged copies.',maxlines=3)
table(363,['Additional comparison','Rules left','Correct out of 180','Abstentions'],[
 ['None','10','168','12'],['18 against 1','10','168','12'],['10 against 9','2','180','0']],[178,80,124,width-382],2,24)
par(L,479,'The fresh test used counts 18–26 and reversed comparisons. Results are per seed. Excluding 18, which the control had seen, the selected experiment still won by 144 correct answers to 140. The two remaining rules scan in opposite directions and implement the same comparison.',sz=9.5,col=slate,maxlines=3)
callout(534,70,'For specialists   /   limits of identification',
 'A grammar that ignores reversal on numerical requests would fit every training example. The shared-edit assumption selects a different extrapolation. The next test is whether sparse observations can identify this shared action without a complete set of matched requests.')
mini(L,628,'Methods and credit')
par(L,646,'SAN finite correspondence writer with a new string induction stage. Transformer architecture after Vaswani and colleagues (2017). Six seeds, 1,224 training examples each, 20 epochs and validation-selected checkpoints. All results concern generated strings.',sz=9.25,lead=12.4,col=slate,maxlines=3)
rect(L,685,width,42,grey)
par(L+10,701,Path('PROTOCOL.md').read_text().splitlines()[2][2:],width-20,8.75,12.5,maxlines=2)
rule(L,735,R,735)
txt(L,748,'Question by Jussi Taipale',8.45,True)
txt(L,761,'Analysis and code by OpenAI Codex',8.45,False,slate)
txt(X-60,748,'Score ledger   /   SHA-256',8.45,True)
txt(X-60,761,hashlib.sha256(Path('results/summary.json').read_bytes()).hexdigest(),8.15,False,slate,limit=half+60)
done()
canvas.save()
