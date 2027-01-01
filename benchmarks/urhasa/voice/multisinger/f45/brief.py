"""Render the three-page study brief from the frozen F45 files with ReportLab."""
import json
from hashlib import sha256
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.lib.pagesizes import A4

p=Path(__file__).resolve().parent
data=lambda name:json.loads((p/(name+'.json')).read_text())
d,g,o,controls=map(data,['predictions','grading','observer','controls'])
names=['Matteo','Yin']
ink='#222222'; teal='#08776F'; slate='#4B6286'; ochre='#A35F14'
W,H=A4
c=Canvas(str(p/'F45_voice.pdf'),pagesize=A4,invariant=1)
c.setTitle('Can a vowel score hear a missing consonant?')
c.setAuthor('Codex | SAN research')
L=52; R=W-L; D=R-L

def label(x,y,s,size=11,bold=False,color=ink,right=False):
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x,H-y,s)
def line(x1,y1,x2,y2,col=ink,w=1):
    c.setLineWidth(w); c.setStrokeColor(HexColor(col)); c.line(x1,H-y1,x2,H-y2)
def fill(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def para(y,s,width=D,x=L,sz=11,bold=False):
    for t in simpleSplit(s,'Helvetica-Bold' if bold else 'Helvetica',sz,width):
        label(x,y,t,sz,bold);y+=15
    return y
def start(n,title,deck,kpis):
    label(L,50,'SAN    /    RESEARCH BRIEF                                         1 JANUARY 2027',10,True,teal)
    label(R,50,f'F45      {n} / 3',10,True,teal,True)
    line(L,62,R,62,teal,1.2)
    label(L,94,title,20,True)
    para(119,deck)
    fill(L,164,D,63,'#F3F5F5')
    for i,(v,s) in enumerate(kpis):
        x=L+11+i*D/3
        label(x,192,v,17,True,teal);label(x,213,s,10)
def finish():
    line(L,770,R,770,teal)
    label(L,787,'Jussi Taipale',10,True); label(L,802,'Question and research direction',10)
    label(271,787,'Codex    /    Methods, code and analysis',10,True)
    label(271,802,'Predictions SHA-256    '+g['predictions_sha256'][:24]+'...',10)
    c.showPage()

start(1,'Can a vowel score hear a missing consonant?',
      'A vowel test gave the same answer after half of each sound was muted. A separate search found a short region of unusual change in both reference singers, with no phoneme labels or timing cues supplied to the search.',
      [(str(o['hits'])+' / 240','Vowels correct before'),(str(o['hits'])+' / 240','Vowels correct after'),('0 / 240','Vowel labels changed')])
label(L,260,'a   Where did the signal change?',13,True)
para(281,'Median spectral change relative to the whole recording, in dB')
for j,b in enumerate(names):
    x=L+29+j*249; y=441
    vals=[v for k,i,v in d[b]['models']['fit']['scores'] if k==8]
    label(x,310,b,13,True,teal)
    for i,val in enumerate(vals):
        h=val*14
        fill(x+i*24+4,y-h,16,h,teal if i==0 else slate)
    line(x,y,x,y-112);line(x,y,x+192,y)
    for tick in [0,4,8]:label(x-7,y-14*tick+4,str(tick),11,right=True)
    for i in [0,3,7]:label(x+9+24*i,y+17,str(i+1))
    label(x+35,y+38,'Eighth of recording')
label(L,518,'b   Two ways a decision can miss a change',13,True)
para(542,'Muting the first 30% changed all 240 waveforms. In 95 edits, all 70 coordinates of the old summary remained identical. In the other 145, the coordinates changed but the vowel decision stayed the same.')
para(603,'The old evaluator used a median over 48–83% of the sound and compared vowels within the supplied consonant category. That is a valid vowel task. The evaluator could never establish that the named consonant was audible.')
fill(L,661,D,77,'#EFF4F7')
label(L+12,683,'Why this matters',12,True,slate)
para(704,'A richer measurement can still discard the needed evidence. Test the response to an edit at each stage before relying on a final score.',D-25,L+12)
finish()

start(2,'The beginning emerged from the recordings',
      'The algorithm looked at every half, quarter and eighth of each sound. The first eighth stood out in both singers, and the last eighth stood out when time was reversed.',
      [('14','Windows examined'),('35 per singer','Segmented units'),('999','Random shifts per test')])
label(L,258,'A search without consonant names',13,True)
para(280,'Each input was an anonymous sequence of 64 spectral measurements, each with 70 bands. At each scale the algorithm compared a local median with the median for the full sound. A repeated difference prompted a check. Both phase-randomised controls abstained.')
para(350,'Each singer supplied 35 segmented sound units, including five isolated vowels. Units from a common recording stayed together, giving 7 source groups for Matteo and 35 for Yin. The same source grouping was used when shifting time.',sz=10)
label(L,421,'A cutoff learned from one singer can fail on another',13,True)
for i,row in enumerate([('Fit on','Test on','Shift p','Bare vowels flagged','Intact flagged'),
        ('Matteo','Yin','.009','5 / 5','0 / 30'),('Yin','Matteo','.001','5 / 5','11 / 30')]):
    for x,txt in zip([L,L+74,L+151,L+223,L+386],row):
        label(x,454+30*i,txt,11,i==0,teal if i==0 else ink)
line(L,465,R,465,teal)
para(550,'The shift test asks if the strongest aligned change exceeds chance after searching all 14 windows. It assumes circular shifts are exchangeable. Trimming and aligned recording boundaries could also produce a strong effect.')
label(L,620,'Calibration on simulated data',13,True)
n=sum(r['null']['flag'] for r in controls)
hits=sum(r['planted']['flag'] and r['planted']['bins']==8 and r['planted']['index']==r['target'] for r in controls)
para(644,f'On a separate stress test the search located a strong pulse in {hits} of 128 simulated panels. It flagged {n} of 128 panels of pure noise. That result applies to these simulations. The observed cross-singer false alarms are the more relevant limit on use.')
para(716,'The reference threshold is halfway between the largest score and the median of the other windows at the winning scale. It was frozen before grading.',sz=10)
finish()

start(3,'The detector can flag a weak opening',
      'Both rules flagged every clip marked as having no consonant. Both also flagged the one correctly heard syllable, so a flag cannot identify the intended sound.',
      [('3 / 3','Explicit absences flagged'),('11 / 12','Cut edits vetoed'),('1 / 12','Cut edits withheld')])
label(L,258,'What the replay established',13,True)
para(282,'A vowel-only listener accepted nine of twelve deliberately shortened edits. The new guard rejected eleven and withheld approval for the remaining one because its starting state was already weak. No cut edit survived.')
para(345,'On a separate set of twelve Martin renders, Matteo’s rule flagged ten of eleven incorrect or absent consonants and Yin’s rule flagged all eleven. An always-flag rule matches Yin on that panel. These twelve sounds reuse two vowel carriers.')
label(L,420,'What remains open',13,True)
para(444,'The two singers agreed more closely on consonant identity in the selected region than elsewhere. The difference ranked 46th among 720 label permutations (p = .064). The evidence does not establish shared consonant identity.')
para(505,'This was a retrospective test with a single model listener. The algorithm received no labels during discovery. The experimenter knew about earlier failures. A prospective study needs more singers and independent human listeners.')
label(L,580,'Research request',13,True)
para(604,'“OK, can you extend F45 in reasoning_helper, formalise it in Lean4 and add the executable check to H-ASA and urH-ASA? Test whether it catches the missing consonants without being told what to look for. Commit.”',sz=10)
para(663,'“OK, but is this not just GIGO by another name? or information loss?”',sz=10)
line(L,686,R,686,slate)
para(705,'Sources    SAN voice audit UR-S02, parent ca736311. Plan 8015f3bf, locked F45 results 81838441, grading 6a6d5969. Task sufficiency proofs ace3d40b. The method uses the existing SAN spectral front end and a maximum-statistic randomisation test.',sz=10)
finish()
c.save()
