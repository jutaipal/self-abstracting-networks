from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
pairs=json.loads(Path('results/pairs.json').read_text())['totals']
scores=json.loads(Path('results/summary.json').read_text())['mean']
def pct(n,d):
 return f'{100*n/d:.1f}%'.replace('100.0%', '100%')
def metric(p,k,m='both'):
 v=pairs[p][k]
 return pct(v[m],v['n'])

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
out='output/pdf/Quantity_and_operation.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Learning what to count and when to reverse it")
canvas.setSubject("Controlled tests of operator transfer in synthetic sequences")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/1cb5b47e61fb42b6f0becefb07a5f9308d8fef59/benchmarks/urhasa/quantity'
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
def dots(x,y,title,k,field):
 panel(x,y,k,title)
 x0=x+90
 x1=x+half-26
 for j,(method,lab,c) in enumerate([('standard','Transformer',blue),('no_position','No positions',ochre),('hybrid','Prefix applied',blue),('writer','Writer',teal)]):
  u=pairs['new20'][method]
  r=u[field]/u['n']
  cy=y+32+26*j
  key(x+4,cy+3,lab)
  xx=x0+(x1-x0)*r
  circle(xx,cy,3.7,c)
  txt(xx-7 if r>.8 else xx+7,cy+3,pct(u[field],u['n']),9.3,False,c,'r' if r>.8 else 'l')
 rule(x0-5,y+20,x0-5,y+128,ink,.8)
 rule(x0-5,y+128,x1,y+128,ink,.8)
 for r in [0,.5,1]:
  tx=x0+(x1-x0)*r
  rule(tx,y+128,tx,y+132,ink,.8)
  txt(tx,y+145,f'{int(100*r)}%',9.3,False,ink,'c')

openpage(1,'Learning a rule','Learning what to count and when to reverse it',
 'A symbolic search learned a comparison and a separate operation. A transformer trained on the same strings often lost a correct answer when asked to reverse the comparison.')
rect(L,150,width,68,grey)
for i,(val,t,b) in enumerate([('576 / 576','Learned sum and writer','Both directions correct'),('12 / 576','Standard transformer','Both directions correct'),('229 / 576','Transformer with learned flip','Both directions correct')]):
 x=L+i*width/3
 if i:rule(x,161,x,207)
 txt(x+11,175,val,17,True,teal)
 txt(x+11,192,t,8.65,True,navy)
 txt(x+11,205,b,8.55,False,slate)
head(248,'Two questions about the same list')
par(L,268,'Imagine a list with nine Xs, seven Ys and four distractors. “Which occurs less?” should give Y. “Reverse that question” should give X. The models saw arbitrary symbols in place of these words, and learned from examples with just one to six copies of each counted symbol.',maxlines=3)
dots(L,332,'Base question correct','a','base')
dots(X,332,'Both directions correct','b','both')
par(L,501,'Each panel uses the same 576 non-tied comparisons. Removing positions raised base accuracy to 82.6%, yet both transformers answered only 2.1% of pairs correctly. Applying a learned reversal to the original base prediction preserved every correct base answer by construction.',sz=9.5,col=slate,maxlines=3)
head(566,'Why count the two answers together?')
for i,(label,body) in enumerate([
 ('1','Keep the list fixed. A correct answer to one question can come from a preference for the more common symbol. Asking the opposite question tests whether the instruction changes the answer.'),
 ('2','Change the counts. Each counted symbol now occurs seven to ten times. The list still has 20 tokens, a familiar length. Neither of the two tested reversal combinations appeared in training.'),
 ('3','Change only the decision rule. The hybrid uses the same trained transformer for the base answer and applies an externally learned label swap. It still misses 347 pairs because the base answer was wrong.')]):
 y=589+36*i
 txt(L,y,label,11.3,True,teal)
 par(L+20,y,body,width-20,9.65,13.1,maxlines=2)
callout(692,71,'For specialists   /   uncertainty',
 'Six paired seeds gave 96, 96, 96, 96, 96 and 96 complete pairs for the writer versus 0, 0, 4, 1, 0 and 7 for the transformer. A two-sided exact seed sign test gives P = 0.03125. Lists and prompts are correlated. These six runs vary the coding, layout and initialisation within one grammar.')
done()

openpage(2,'Mechanism','What the examples determine',
 'The search knew a small family of possible reductions. It had to find the symbols to combine, their weights and the actions that transform the answer.')
head(162,'One solution in the specified search space')
for j,(title,body) in enumerate([
 ('Find the two roles','The learner tried all 510 ways to divide nine symbols into two nonempty groups. Only one orientation yielded a crossed table with an action on three answer states.'),
 ('Find the quantity','The search tried six reductions and 13 distinct weight assignments up to overall sign. A sum survived in every seed. Two symbols contributed opposite units. The third contributed zero.'),
 ('Translate the instruction','The existing urH-ASA writer matched changes in the instruction to observed edits of the list. An instruction reversal exchanged the two counted symbols and preserved ties.')]):
 y=189+53*j
 txt(L,y,str(j+1),11.3,True,teal)
 txt(L+21,y,title,10.15,True,ink)
 par(L+21,y+15,body,width-21,9.65,13.3,maxlines=2)
panel(L,361,'a','The quantity before the decision')
panel(X,361,'b','The effect of reversal')
for x,lines in [(L,[('Counted X','9 × (+1) = +9'),('Counted Y','7 × (−1) = −7'),('Distractor','4 × 0 = 0'),('Sum','+2')]),(X,[('Base answer','Y'),('Exchange X and Y','−2'),('Reverse answer','X'),('Reverse twice','Y')])]:
 for i,(lab,num) in enumerate(lines):
  y=388+22*i
  if i==3:rule(x,y-15,x+half,y-15,ink,.8)
  txt(x,y,lab,9.3,False,ink)
  txt(x+half-5,y,num,9.3,False,teal if i==3 else ink,'r')
par(L,481,'The example uses readable names and one choice of sign. In the opposite convention both the score and the label decoder change, leaving every answer the same.',sz=9.5,col=slate,maxlines=2)
head(536,'How far does the rule generalise?')
rows=[]
for key,title in [('familiar','Familiar range, 16–24'),('new20','7–10 copies, 20'),('new36','7–10 copies, 36'),('far36','11–17 copies, 36')]:
 rows.append([title,f"{pairs[key]['standard']['n']:,}",*(metric(key,m) for m in ('standard','no_position','hybrid','writer'))])
table(551,['Copies and list length','Pairs','Standard','No positions','Hybrid','Writer'],rows,[142,54,75,88,67,width-426],1,22,9.55)
par(L,679,'Both answers must be correct. The same signed sum with direct table composition scored 100% on every panel.',sz=9.25,col=slate,maxlines=2)
callout(699,69,'For specialists   /   identifiability',
 'An exchange negates the signed sum, so two exchanges cancel at every length. Only the sign affects the label. Saturating the score to −1, 0 or +1 gives the same answers. The task cannot establish absolute counting.')
done()

openpage(3,'Interpretation','Where the evidence stops',
 'The task rewards a reusable rule. The data alone also permit rules that agree on every training answer and change their behaviour on the withheld instructions.')
head(159,'Which explanation survived the controls?')
table(175,['Test','Verdict','Observation'],[
 ['Unseen counts','Clean win','Both factored methods passed all four panels.'],
 ['Writer advantage','Negative result','Direct composition matched the writer.'],
 ['Shuffled labels','Control passed','No exact reducer survived in six runs.'],
 ['Remove swap pairs','Boundary','The writer abstained. Direct tables still fitted.'],
 ['First-token world','Ambiguity','Three codings agreed on the first-token rule.'],
 ['More prefix contexts','Mixed result','Joint hits rose to 18. Base hits fell to 114.']],
 [119,100,width-219],1,23,9.35,'lll')
head(370,'Why the writer can abstain when the direct rule works')
par(L,390,'The writer demands an observed list edit that has the same effect as changing the instruction. Keeping both members of half the exchange pairs gave a unique writer in all six fits. At the same sample size, keeping one member of every pair removed that evidence. Direct composition still recovered a rule in all six fits.',maxlines=3)
callout(440,70,'For specialists   /   a counterexample',
 'Consider a rule that honours reversal only on the two combinations seen during training. Every training and validation label stays the same. On its new reversed questions the frozen writer now loses every non-tied pair. The generalisation rests on a shared-operation assumption.')
head(535,'The next discriminating test')
par(L,555,'Give each model a few examples chosen to distinguish the competing rules, then test another unseen grammar. Ask for magnitudes or differences as well as comparisons. Those labels could distinguish a counter from a three-state comparator. This study leaves large pretrained models and biological circuits untested.',maxlines=3)
mini(L,615,'Methods and credit')
par(L,633,'Transformer architecture after Vaswani and colleagues (2017). The SAN finite correspondence writer supplies the translation step. This pilot adds the factor search and tests the question raised by the earlier reasoning_helper comparison assay. Code, seeds, checkpoints and raw outputs are linked below.',sz=9.35,lead=12.6,col=slate,maxlines=3)
rect(L,675,width,46,grey)
par(L+10,692,Path('PROTOCOL.md').read_text().splitlines()[2][2:],width-20,9.45,13.4,maxlines=2)
rule(L,731,R,731)
txt(L,746,'Question by Jussi Taipale',8.65,True)
txt(L,760,'Analysis and code by OpenAI Codex',8.65,False,slate)
digest=hashlib.sha256(Path('results/pairs.json').read_bytes()).hexdigest()
txt(X-60,746,'Pair ledger   /   SHA-256',8.65,True)
txt(X-60,760,digest,8.15,False,slate,limit=half+60)
done()
canvas.save()
