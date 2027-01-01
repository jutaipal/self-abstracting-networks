from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
def load(name):
 return json.loads(Path('results/'+name+'.json').read_text())
training=load('summary')['masked']
transfer=load('transfer')['mean']
probe=load('probe')
one=load('one')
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
out='output/pdf/One_example_and_a_fixed_graph.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("When is one example enough?")
canvas.setSubject("One-shot transfer and training a fixed-size graph")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/a03023fa1f15f9c2e5176def123bdef5ef704450/benchmarks/urhasa/loop'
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
openpage(1,'Learning from one example','When is one example enough?',
 'One clean label can tell a learner whether to use a stored rule or reverse it. When the learner also has to select the rule, asking the right second question resolves the ambiguity.')
rect(L,148,width,69,grey)
for j,(v,t,b) in enumerate([
 (percent(transfer['0.0_1']['named_rp']['acc']),'One label, known rule','Only its sign is unknown'),
 (percent(transfer['0.0_1']['unknown_rp']['acc']),'One label, two rules','Rule and sign are unknown'),
 (percent(mean([p['second']['0.0']['active']['acc'] for p in probe])),'Two labels, two rules','Second question chosen')]):
 x=L+width*j/3
 if j:rule(x,159,x,206)
 txt(x+12,173,v,17,True,teal)
 txt(x+12,191,t,8.8,True,navy)
 txt(x+12,205,b,8.65,False,slate)
head(247,'A label can distinguish two possibilities')
par(L,267,'The graph stored two simple rules for combining pairs of inputs. A new task used one of the rules, possibly with its answer reversed. After one labelled example, each rule still had a version consistent with the answer. The next useful example was one where those versions disagreed.',maxlines=3)
panel(L,329,'a','What one label buys')
panel(X,329,'b','Choosing the next question')
for side,(x,data) in enumerate([(L,[('Known rule',1.,teal),('Two rules',transfer['0.0_1']['unknown_rp']['acc'],blue),('All 190 pairs',transfer['0.0_1']['cold']['acc'],ochre),('Shuffled rules',transfer['0.0_1']['shuffled_rp']['acc'],ochre)]),
 (X,[('Chosen, clean',1.,teal),('Random, clean',mean([p['second']['0.0']['random']['acc'] for p in probe]),blue),('Chosen, noisy',mean([p['second']['0.15']['active']['acc'] for p in probe]),teal),('Random, noisy',mean([p['second']['0.15']['random']['acc'] for p in probe]),blue)])]):
 x0=x+86
 x1=x+half-21
 for j,(label,value,c) in enumerate(data):
  y=360+j*24
  key(x+1,y+3,label)
  tx=x0+(x1-x0)*value
  circle(tx,y,3.4,c)
  txt(tx-7,y+3,percent(value),9.3,False,c,'r')
 rule(x0,346,x0,452,ink,.8)
 rule(x0,452,x1,452,ink,.8)
 for v in [0,.5,1]:
  xx=x0+v*(x1-x0)
  rule(xx,452,xx,456,ink,.8)
  txt(xx,469,str(int(v*100))+'%',9.3,False,ink,'c')
par(L,495,'Dots show accuracy on new inputs. Panel a uses a calibrated prior for the stored rules. Panel b compares two labelled examples on fresh tasks. Noisy examples have a 15% chance of a wrong label.',sz=9.5,col=slate,maxlines=2)
head(548,'What if the rule is hidden but its sign is known?')
par(L,569,'One random question identified the correct rule in 371 of 768 tasks. Choosing a case where the two stored rules disagreed identified it in all 768. The learner used only the candidate inputs and its predictions when choosing the question.',maxlines=3)
par(L,625,'A wrong label can reverse every answer. With the right rule supplied and a 15% chance of a corrupted label, accuracy fell from 100% to 84.2%. A single answer cannot establish its own reliability.',maxlines=3)
callout(691,72,'For specialists   /   task budget',
 'Eight source seeds each supplied 96 evaluation tasks with 32 clean queries. Red Plenty also used 48 separate calibration tasks per seed. One-shot refers to one labelled example on the new task. The stored rules, calibration data and the ability to ask questions all carry information.')
done()

openpage(2,'Revising a fixed graph','Training improved at the same graph size',
 'The graph kept 277 trainable parameters. Replacing two existing computations reduced error under a distribution shift, but longer ordinary training almost closed the gap.')
head(161,'Three steps between gradient updates')
for j,(title,prose) in enumerate([
 ('Find what the network missed','Semantic Composer examined the remaining errors on new examples. It proposed pairs of inputs whose interaction helped predict those errors.'),
 ('Compile an operation','The urH-ASA writer searched for an exact expression for the observed sign table. It could use multiplication and negation. An accepted expression reused existing trainable projections.'),
 ('Check the change and resume training','A fresh batch tested whether the improvement justified the edit. Failed edits were undone. Accepted projections continued to receive gradients.')]):
 y=188+j*53
 txt(L,y,str(j+1),11.3,True,teal)
 txt(L+20,y,title,10.1,True)
 par(L+20,y+15,prose,width-20,9.65,13.2,maxlines=2)
head(361,'How the controls changed the interpretation')
rows=[]
for k,n in [('ordinary','Ordinary, 80 updates'),('double_steps','Ordinary, 160 updates'),('oval','Full loop, 80 updates'),('hand_compiler','Direct product compiler'),('unfiltered','No noise filter'),('frozen_edits','Freeze edited projections')]:
 q=training[k]
 rows.append([n,*(f'{v:.3f}' for v in (q['iid']['rmse'],q['shift']['rmse'],q['shift']['rare'],q['shift']['q99']))])
table(378,['Training method','Familiar','Shifted','High noise','99th percentile'],rows,[156,71,75,80,width-382],2,22,9.45)
par(L,553,'The first three numeric columns show root mean squared error against the clean signal. The final column shows the 99th percentile of absolute error under shift. Lower is better.',sz=9.4,col=slate,maxlines=2)
par(L,603,'The full loop beat ordinary training at 80 updates on all eight seeds. Against 160 updates it won four of eight. Both methods recovered the four strongest interactions, and the same two rules could be extracted from ordinary training.',maxlines=3)
callout(685,78,'For specialists   /   what the comparison establishes',
 'Two-sided paired P = 0.0078 at 80 updates and P = 0.78 against 160. The spherical, ellipsoidal and unfiltered revisions tied, including on fresh seeds with independent replica estimates. Search adds training cost. Nominal 90% intervals covered just 36.4% of high-noise cases under shift for the full loop.')
done()

openpage(3,'Prior reliability','When should the learner trust a stored rule?',
 'Red Plenty calibrates how much to rely on earlier experience. Its contribution depended on whether the calibration tasks resembled the new ones.')
head(160,'Knowing which rule matters most')
rows=[]
for k in (1,2,4,8):
 d=transfer[f'0.0_{k}']
 rows.append([str(k),*[percent(d[n]['acc']) for n in ('named_rp','unknown','unknown_rp','cold')]])
table(177,['Examples','Known rule','Two rules','Two + Red Plenty','All 190 pairs'],rows,[81,87,89,119,width-376],0,23,9.45)
par(L,315,'The two-rule comparison isolates the contribution of calibration. With one label, averaging the rules directly gave 74.8% accuracy and the calibrated mixture gave 74.7%. Reuse explains most of the improvement over searching all pairs.',maxlines=3)
head(377,'When a reliable hint becomes irrelevant')
par(L,397,'When only half of the hints were valid in both calibration and evaluation, the mixer helped at eight labels. When calibration hints were always correct and evaluation hints were all irrelevant, the mixer continued to rely on them.',maxlines=3)
table(447,['Hint reliability','Hint alone','All pairs','Red Plenty'],[
 ['Half valid throughout','75.2%','79.7%','88.7%'],
 ['Always irrelevant','50.0%','79.2%','79.2%'],
 ['Always valid, then irrelevant','50.0%','79.2%','50.4%']],[190,94,99,width-383],0,23,9.35)
callout(553,70,'For specialists   /   decisive next test',
 'The next test should change rule availability without announcing the shift. Compare a disagreement query with rechecking the first label. Track failures on rare mechanisms and price the extra query, calibration tasks and computation before accepting a more complicated method.')
mini(L,646,'Question and methods')
par(L,662,'The experiment uses SAN’s finite writer, Semantic Composer numeric injector and Red Plenty mixer. It tests synthetic sign products. It makes no claim about large language models or biological learning.',sz=9.25,lead=12.5,col=slate,maxlines=2)
rect(L,690,width,36,grey)
par(L+10,705,Path('PROTOCOL.md').read_text().split('> ')[-1].splitlines()[0],width-20,9.35,12.1,maxlines=2)
rule(L,734,R,734)
txt(L,748,'Question by Jussi Taipale',8.5,True)
txt(L,761,'Analysis and code by OpenAI Codex',8.5,False,slate)
txt(X-60,748,'Transfer results   /   SHA-256',8.5,True)
txt(X-60,761,hashlib.sha256(Path('results/transfer.json').read_bytes()).hexdigest(),8.1,False,slate,limit=half+60)
done()
canvas.save()
