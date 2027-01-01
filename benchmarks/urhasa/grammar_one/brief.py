from pathlib import Path
import json,hashlib
Path('output/pdf').mkdir(parents=True,exist_ok=True)
def load(name):
 return json.loads(Path('results/'+name+'.json').read_text())
study=load('summary')
main=study['mean']
orig=load('follow_original')['mean']
fresh=load('follow_fresh')['mean']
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
out='output/pdf/Learning_the_rules_of_composition.pdf'
import os
os.environ['SOURCE_DATE_EPOCH']='1798761600'
canvas=Canvas(out,pagesize=A4, pageCompression=1)
canvas.setTitle("Learning the rules of composition")
canvas.setSubject("Grammar induction and one-shot identification")
canvas.setAuthor('OpenAI Codex | Research brief for Jussi Taipale')
canvas.setCreator('OpenAI Codex')
DATA='https://github.com/jutaipal/self-abstracting-networks/tree/946ba955fe01b4364f553458e5c0ad4faaca813d/benchmarks/urhasa/grammar_one'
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
openpage(1,'One-shot learning','Learning the rules of composition',
 'A learner saw only the inputs and outputs of short calculations. It recovered the exact rules for longer ones in 14 of 16 simulated worlds. One well-chosen example often identified the new calculation.')
rect(L,148,width,69,grey)
for j,(v,t,b) in enumerate([(percent(main['random']['off']['unique']),'Random example','One compatible function'),
                            (percent(main['active']['off']['unique']),'Chosen example','One compatible function'),
                            (percent(main['bit']['off']['unique']),'One yes/no answer','One compatible function')]):
 x=L+width*j/3
 if j:rule(x,159,x,206)
 txt(x+12,173,v,17,True,teal)
 txt(x+12,191,t,8.8,True,navy)
 txt(x+12,205,b,8.65,False,slate)
head(246,'One answer can leave several rules in play')
par(L,266,'The numbers above count only cases where a single function fit the answer within the learned grammar. Below, the learner can also guess among ties. A correct guess earns credit but leaves the explanation uncertain.',maxlines=3)
panel(L,327,'a','Random input')
panel(X,327,'b','Chosen input')
for x,mode in [(L,'random'),(X,'active')]:
 x0=x+88
 x1=x+half-20
 for j,(k,label,c) in enumerate([('oracle','True grammar',ink),('off','Learned',teal),('on','+ Red Plenty',ochre),('broad','Unrestricted',blue)]):
  val=main[mode][k]['exact']; y=356+j*26
  txt(x+1,y+3,label,9.45)
  tx=x0+(x1-x0)*val
  circle(tx,y,3.4,c)
  side=val<.38
  txt(tx+(7 if side else -7),y+3,percent(val),9.45,False,c,'l' if side else 'r')
 rule(x0,342,x0,454,ink,.8)
 rule(x0,454,x1,454,ink,.8)
 for v in (0,.5,1):
  xx=x0+(x1-x0)*v
  rule(xx,454,xx,458,ink,.8)
  txt(xx,471,str(int(v*100))+'%',9.45,False,ink,'c')
par(L,497,'Points show accuracy with fractional credit for guesses among tied functions. Methods shared each input and answer. In panel b, the learner chose one of 64 inputs before seeing its answer.',sz=9.5,col=slate,maxlines=2)
head(551,'What changed from the previous test')
par(L,573,'Previously we specified how operations could fit together. This time the learner inferred which operation could feed each argument of another. Paired worlds shared all four operations and their frequencies, yet imposed different connection rules.',maxlines=3)
par(L,633,'Swapping grammars between paired worlds reduced random-input recovery to 0.26%. The rules governing the connections mattered even when the component operations stayed the same.',maxlines=3)
callout(685,78,'For specialists   /   scope',
 'Eight pairs of synthetic worlds supplied 4,516 distinct unseen functions and 36,128 trials per condition. Worlds within a pair share operations. The learner had a tree representation, exact integer arithmetic and a three-call budget. No three-call example was used for fitting or calibration.')
done()

openpage(2,'Worked example','How two branches emerged',
 'A short calculation can show what fits on either side of an operation. The learner assumed that choices for the two sides could be combined independently.')
head(164,'What the learner observed')
par(L,186,'Each world supplied 80 earlier calculations using one or two calls. Semantic Composer learned the four source operations from separate numerical examples. The urH-ASA writer reconstructed programs for the earlier calculations without seeing their internal steps.',maxlines=3)
par(L,245,'A new procedure compared how many bits it took to describe these programs. The shortest description used the enclosing operation and argument position. In this example, it allowed D on the left of C and A on the right.',maxlines=3)
rect(L,298,width,57,grey)
txt(L+13,321,'One question',11,True,teal)
txt(L+13,341,'Input  (1, −2, 5)',10.1)
txt(M+5,321,'One answer',11,True,teal)
txt(M+5,341,'Output  −6',10.1)
head(393,'The surviving calculation')
table(410,['Part','Computation','Value'],[
 ['Left branch','D(z, y) = z − 8y + zy','11'],
 ['Right branch','A(y, x) = −4y − 8x − yx','2'],
 ['Join','C(11, 2) = −4 × 11 + 8 × 2 + 11 × 2','−6']],[112,280,width-392],2,25,10,'llr')
par(L,539,'Only the final answer was revealed. The learner inferred both intermediate values. It stored C(D(z, y), A(y, x)) as a callable rule and returned 10 on the new input (1, 2, 3).',maxlines=3)
head(600,'What the short history cannot establish')
par(L,621,'A second grammar could allow a computation on either side but forbid using both sides at once. It would generate exactly the same short history. The two grammars first disagree at three calls.',maxlines=3)
callout(677,86,'For specialists   /   identification limit',
 'Lean verifies the conditional recovery result and the indistinguishable alternative. Of the primary test functions, 464 required a fork under the true grammar. With a chosen input the inferred grammar recovered 91.4% of those including guesses. A rule forbidding simultaneous branches would exclude every one of them.')
done()

openpage(3,'The cost of familiarity','When Red Plenty favoured the wrong rule',
 'Red Plenty used the frequencies of earlier connections to rank the surviving programs. Short familiar calculations often fit the single answer even though every target was new.')
head(158,'Recovery from one random example')
rows=[]
for name,x,k in [('First study',orig,'first'),('Exclude familiar functions',orig,'unseen'),
                 ('Fresh worlds',fresh,'first'),('Exclude familiar functions',fresh,'unseen')]:
 rows.append([name,*[percent(x['random'][k][arm]['exact']) for arm in ('off','on')]])
table(177,['Comparison','Without Red Plenty','With Red Plenty'],rows,[219,139,width-358],-1,23,9.8,'lrr')
par(L,317,'Excluding previously seen functions removed the disadvantage in both studies. This diagnostic uses extra knowledge that the task is new. If familiar calculations can recur, the exclusion can also remove correct answers.',maxlines=3)
head(389,'How much of the grammar was recovered?')
par(L,411,'The first fit recovered exactly the legal three-call programs in 14 of 16 worlds. In the other two it learned extra connections because different program trees produced the same numerical result.',maxlines=3)
par(L,469,'Revisiting those alternative programs and keeping shorter descriptions raised exact recovery to 15 of 16. On 16 fresh worlds with larger source coefficients, the first fit already recovered all 16.',maxlines=3)
callout(524,86,'For specialists   /   primary comparison',
 'In the original study Red Plenty reduced random-input recovery by 3.89 percentage points. Seven of eight pairs of worlds showed a loss. The two-sided paired randomisation test gave P = 0.0234. All other comparisons are descriptive. The two studies use different coefficient ranges.')
mini(L,640,'Methods and question')
par(L,658,'The linked analysis includes full scores, the prior experiment, all fitting assumptions, the Lean proof, a note on the excluded control and reproduction commands.',sz=9.4,lead=12.6,col=slate,maxlines=2)
rect(L,689,width,43,grey)
par(L+10,705,Path('PROTOCOL.md').read_text().split('> ')[1].splitlines()[0],width-20,9.2,12.4,maxlines=3)
rule(L,739,R,739)
txt(L,753,'Question by Jussi Taipale',8.5,True)
txt(L,766,'Analysis and code by OpenAI Codex',8.5,False,slate)
txt(X-60,753,'Primary results   /   SHA-256',8.5,True)
txt(X-60,766,hashlib.sha256(Path('results/summary.json').read_bytes()).hexdigest(),8.1,False,slate,limit=half+60)
done()
canvas.save()
