"""Reproducible cognitive neuroscience brief from frozen predictions and byte counts."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from reportlab.lib.colors import HexColor as colour
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from . import data,codec,reader,protected,stress,score

base = data.HERE
root = base/'results'
revision = "4d0cf538fffe5fc2fbe564aec64bade3ee32cd54"
url = 'https://github.com/jutaipal/self-abstracting-networks/tree/'+revision+'/benchmarks/'
groups = ['trained','exchanged','fresh']
original = [data.fetch(root/(g+'_score.json.gz')) for g in groups]
study = [data.fetch(root/(g+'_stress.json.gz')) for g in groups]
timing = json.loads((base/'packets/timings.json').read_text())
digest = hashlib.sha256((base/'packets/checks.json').read_bytes()).hexdigest()
flat = [v for group in study for v in group['views'].values()]
N = sum(r['n'] for r in flat)
R = sum(r['rows']['combined15']['calls'] for r in flat)
A = sum(r['prices']['fp32']['total'] for r in original)
B = sum(r['prices']['combined15']['total'] for r in study)
assert N==34272 and R==2277 and A==967342 and B==684197
assert all(r['rows']['combined15']['changed']==0 for r in flat)
public = len(sys.argv)>1
out = sys.argv[1] if public else str(base/'When_to_look_again.pdf')
c = Canvas(out,pagesize=(612,792),invariant=1)
c.setTitle('When should a network look again?')
c.setAuthor('J. Taipale and Codex / Self-Abstracting Networks')
ink,teal,blue,ochre,ice,pale = '#222222','#00746F','#50698A','#A26119','#EFF6F8','#CDDAE0'


def line(x,y,u,v,col=ink,weight=.8):
    c.setStrokeColor(colour(col))
    c.setLineWidth(weight)
    c.line(x,792-y,u,792-v)


def box(x,y,w,h,col):
    c.setFillColor(colour(col))
    c.rect(x,792-y-h,w,h,stroke=0,fill=1)


def txt(x,y,t,col=ink,bold=False,size=10,align='left',link=''):
    font = 'Helvetica-Bold' if bold else 'Helvetica'
    w = c.stringWidth(t,font,size)
    x -= w*dict(left=0,mid=.5,right=1)[align]
    c.setFont(font,size)
    c.setFillColor(colour(col))
    c.drawString(x,792-y,t)
    if link:
        line(x,y+2,x+w,y+2,col,.4)
        c.linkURL(link,(x,792-y-3,x+w,792-y+size),relative=0,thickness=0)


def para(y,s,x=54,w=504,col=ink):
    for row in simpleSplit(s,'Helvetica',10,w):
        txt(x,y,row,col)
        y += 14


def head(n,topic,title,deck):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(title,str(n))
    txt(54,46,'SAN    /    COGNITIVE NEUROSCIENCE     •     '+topic,teal,True,9)
    txt(558,46,'2 JANUARY 2027',teal,True,9,'right')
    line(54,59,558,59,teal)
    txt(54,92,title,ink,True,20)
    para(115,deck,col=blue)
    line(54,742,558,742,pale)
    txt(54,759,'Self-Abstracting Networks     /     J. Taipale and Codex',blue,False,9)
    txt(558,759,str(n)+'    /    3',blue,True,9,'right')


def sub(y,t):
    txt(54,y,t,ink,True,12)


def note(y,heading,s):
    box(54,y,504,724-y,ice)
    box(54,y,3,724-y,teal)
    txt(67,y+18,heading,teal,True)
    para(y+36,s,67,478)


def table(y,rows,cols,highlight=-1):
    for i,row in enumerate(rows):
        if i==highlight:
            box(54,y-15,504,23,ice)
        for j,(x,s) in enumerate(zip(cols,row,strict=True)):
            txt(x,y,s,teal if i==0 else ink,i in (0,highlight),10,'right' if j else 'left')
        line(54,y+8,558,y+8,pale,.6)
        y+=23


def pixel(x,y,arr):
    box(x-25,y-25,50,50,'#F4F7FA')
    for (i,j),v in np.ndenumerate(arr.reshape(8,8)):
        if v:
            box(x-24+6*j,y-24+6*i,6.01,6.01,'#'+('%02x'%int(244-210*v/16))*3)


head(1,'VISION','When should a network look again?',
     'A coarse calculation was usually enough to recognise a handwritten digit. When two answers were close, '
     'the classifier could recover finer details of its connections and recalculate just that case.')
box(54,151,504,60,ice)
for j,(num,msg) in enumerate([(f'{N:,}','decisions compared'),(f'{R/N:.1%}','received a second pass'),
                             (f'{1-B/A:.1%}','less storage than float32')]):
    x=54+168*j
    if j:
        line(x,161,x,201,pale)
    txt(x+12,177,num,teal,True,17)
    txt(x+12,196,msg)
sub(244,'a    A second pass can restore a correct answer or a mistake')
for x,t in zip((90,169,245,329,420,515),('Image','Label','First pass','Score gap','Look again?','Final choice')):
    txt(x,272,t,ink,True,10,'mid')
d,_ = data.data('trained')
views,y,_,_ = stress.stimuli(d)
nets = score.references(root,'trained')[2]
packet = (base/'packets/trained.bin').read_bytes()
for i,(key,index,row) in enumerate([('ordinary',0,0),('noise',5,189),('left',0,138)]):
    cy = 309+61*i
    a=views[key][row:row+1]
    pixel(90,cy,a[0])
    logits = reader.forward(codec.trim(nets[index],7),a)[0][0]
    fine,mask,_=protected.run(packet,a)
    final=int(fine[index,0].argmax())
    gap=np.diff(np.sort(logits.astype(float))[-2:])[0]
    txt(169,cy+5,str(y[row]),ink,True,15,'mid')
    txt(245,cy+5,str(logits.argmax()),ink,True,15,'mid')
    txt(329,cy+4,f'{gap:.3f}',ink,False,10,'mid')
    txt(420,cy+4,'Yes' if mask[index,0] else 'No',blue,True,10,'mid')
    txt(515,cy+5,str(final),teal if final==y[row] else ochre,True,15,'mid')
para(480,'The second pass rescued a noisy six. For a shifted five it restored the original network’s mistaken zero. '
     'The score gap measures how far the first choice leads its nearest rival. A smaller gap signals a closer call.')
sub(542,'b    What did the second pass preserve?')
para(565,'Across 24 trained classifiers, the coarse calculation alone changed 31 decisions. The second pass restored all '
     '31. The final decisions matched the original networks on all 34,272 comparisons. Confidence still changed, '
     'even when the same digit won.')
note(644,'WHAT THE COUNT MEANS',
     'Each of three groups used 357 digit images, eight networks and four related views per image. The views '
     'were the original, two sideways shifts and added pixel noise. These repeated judgements share images. '
     'The study concerns artificial classifiers. It does not establish a mechanism in the brain.')
c.showPage()

head(2,'MECHANISM','What did the network learn?',
     'We first asked whether the responses to the centre and surround could predict when to inspect the whole. '
     'We then tested a different strategy using a rough reading of the whole image.')
sub(169,'a    Combining two partial responses')
para(192,'urH-ASA tried short formulas made from the ten predicted scores. In one group it chose the gap between '
     'the highest and second-highest scores. In the other it multiplied the gap by the highest score. We set the '
     'cutoff on separate examples before evaluating either group.')
table(253,[('Image and group','Initial changes','Rechecked','Changes left'),
           ('Original, A','125','1,532','0'),('Original, B','109','740','0'),
           ('Shifted right, A','597','2,516','1'),('Shifted right, B','415','1,574','17')],
      [56,323,437,552])
para(379,'Each row covers 2,856 decisions. The rules found every change on the original digits, but sideways '
     'movement exposed errors. Generating the two partial responses from pixels also required the original network.')
sub(445,'b    Reading progressively finer details of the same connections')
para(468,'In a follow-up we measured how much a pair of scores could move relative to one another when more '
     'precise weights were restored. We used the largest movement seen during calibration as an extra reason '
     'to look again. The model received no correct digit labels for this step.')
txt(54,522,'Decisions sent for a second pass',teal,True)
for j,(key,label) in enumerate([('ordinary','Original'),('noise','Added noise'),('left','Left shift'),('right','Right shift')]):
    cases = sum(g['views'][key]['rows']['combined15']['calls'] for g in study)
    top=537+22*j
    txt(55,top+9,label)
    w=cases*.274
    box(152,top,w,10,teal if j<2 else blue)
    txt(160+w,top+9,f'{cases:,} of 8,568')
note(644,'WHAT THE EXTRA RULE CONTRIBUTED',
     'The calibration check alone restored the same decisions with 13 fewer second passes. The learned formulas '
     'added no benefit here. A smaller fallback changed two decisions. '
     'Even the larger fallback missed one decision in the shuffled-label control.')
c.showPage()

head(3,'STORAGE','Where did the savings come from?',
     'Both passes share the leading bits of each weight. The archive also includes every extra bit needed '
     'for a second pass, even when no image asks for it.')
sub(171,'a    Storage for eight classifiers in each group')
rows=[('Method','A, bytes','B, bytes','C, bytes')]
for label,key in [('Direct compressed float32','fp32'),('Two parts with full fallback','parts_23_learned'),
                  ('Coarse with full fallback','p7_23_learned'),('Coarse with compact fallback','combined15'),
                  ('Direct at fallback precision','direct15')]:
    row=[label]
    for a,b in zip(original,study):
        prices={**a['prices'],**b['prices']}
        row.append(f"{prices[key]['total']:,}" if key in prices else '—')
    rows.append(row)
table(201,rows,[56,347,449,554],4)
para(347,'Groups A and B reused earlier classifiers. Group C used fresh training seeds and a different block of test '
     'digits. The two-part rule was tested only in A and B. The compact version stored 15 fraction bits per weight, '
     'using seven on its first pass. The full version stored all 23.')
sub(423,'b    Less storage did not mean faster decisions')
para(446,'The compact route saved 29.3% across the three groups against compressed float32. Storing the compact '
     'weights directly saved slightly more and also preserved every tested choice. The saving came from using '
     'fewer digits for each connection.')
para(510,'In group A, reading the compact archive and scoring a batch took 38.4 milliseconds compared with 21.3 '
     'for compressed float32. Every network saw at least one close decision, so every batch eventually needed '
     'all the detail. Both versions ran on a CPU.')
para(570,'Mean log loss and its 99th percentile fell in each trained group and view. Individual confidence estimates '
     'could worsen. Eleven of 96 network and view combinations had a small increase in average log loss.')
if public:
    para(628,'The observed maximum is a calibration estimate. A future image could change the score ordering by '
         'more than that estimate. Exact numerical reconstruction would need additional information.',col=blue)
else:
    para(628,'“OK, can urH-ASA now learn the boundaries from the data itself and reconstruct the graph only where '
         'needed? Test whether this beats direct float32 coding at full MDL, including the fallback, without losing predictive power.”',col=blue)
line(54,669,558,669,pale)
txt(54,686,'Replay and results',teal,True,10,'left',url+'boundary_replay')
txt(157,686,'Earlier part study',teal,True,10,'left',url+'part_residuals')
txt(54,704,'SAN    /    '+revision[:8]+'    /    GPT-6',blue,False,9)
txt(54,718,'Python 3.12    /    CPU',blue,False,9)
txt(302,686,'Native comparisons    /    SHA-256',ink,True)
txt(302,704,digest[:32],ink,False,9)
txt(302,718,digest[32:],ink,False,9)
c.showPage()
c.save()
