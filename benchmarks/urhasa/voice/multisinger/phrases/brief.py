"""Build the three-page report from the frozen evidence. Run as a standalone script."""
from hashlib import sha256
from pathlib import Path
import json
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4

P=Path(__file__).resolve().parent
read=lambda name:json.loads((P/(name+'.json')).read_text())
s=read('summary')
h=read('held_summary')
digest=sha256((P/'held_summary.json').read_bytes()).hexdigest()
c=Canvas(str(P/'New_singing.pdf'),pagesize=A4,invariant=1)
c.setTitle('Can the model sing a line it has never heard?')
c.setAuthor('Codex | SAN research')
W,H=A4
L,R=52,W-52
ink,teal,ochre,slate='#222222','#076F67','#995511','#415D88'
def label(x,y,text,b=False,color=ink,right=False,size=11):
    c.setFillColor(HexColor(color))
    c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    (c.drawRightString if right else c.drawString)(x,H-y,str(text))

def rule(x,y,x1,y1,col=ink,w=.85):
    c.setLineWidth(w)
    c.setStrokeColor(HexColor(col))
    c.line(x,H-y,x1,H-y1)

def para(y,s,x=L,width=R-L):
    for line in simpleSplit(s,'Helvetica',11,width):
        label(x,y,line)
        y+=15
    return y

def start(n,title,deck,kpis):
    label(L,48,'SAN    /    NEW SINGING     +     1 JANUARY 2027',True,teal)
    label(R,48,f'{n}   /   3',True,teal,True)
    rule(L,60,R,60,teal,1.1)
    label(L,94,title,True,size=20)
    para(119,deck)
    for i,(a,b) in enumerate(kpis):
        x=L+i*(R-L)/3
        label(x,192,a,True,teal,size=20)
        label(x,211,b)
    rule(L,229,R,229,teal)

def chart(x,title,rows,limit,labels=62):
    label(x,263,title,True)
    left=x+labels
    right=x+192
    span=right-left
    step=128/len(rows)
    rule(left,285,left,421)
    rule(left,421,right,421)
    for value in (0,limit//2,limit):
        xpos=left+span*value/limit
        rule(xpos,421,xpos,425)
        label(xpos-3*(len(str(value))),440,value)
    for i,(name,n,col) in enumerate(rows):
        y=288+(i+.5)*step
        label(left-8,y+3,name,right=True)
        c.setFillColor(HexColor(col))
        c.rect(left,H-y-4.5,span*n/limit,9,fill=1,stroke=0)
        label(left+span*n/limit+5,y+3,n,True,col)

def item(y,header,content):
    label(L,y,header,True,teal)
    return para(y+20,content)

def end(n,note):
    y=para(718,note)
    if y>780:
        raise ValueError('footer overflow')
    rule(L,785,R,785,teal)
    label(L,806,'Codex    /    urHASA   6a440ab7',True,teal)
    label(R,806,'held_summary.json    SHA-256    '+digest[:16],False,ink,True)
    c.showPage()


start(1,'Can the model sing a line it has never heard?',
      'Five Japanese lines were generated from syllables and new melodies in one continuous pass. The words were often clear. I could still hear a steady buzz, rigid phrasing and abrupt changes between notes.',
      [('5','new lines'),('3 / 5','passed the pooled checks'),('0 / 5','sounded fully human')])
def baseline(k):
    return [(name,s['scores'][key]['notes'] if k=='notes' else s['scores'][key]['reader']['both'],col)
            for name,key,col in [('Vowels','vowel',ochre),('Groups','group',slate),('Labels','label',ink),('Context','context',teal)]]
chart(L,'a   Notes within tolerance, of 29',baseline('notes'),30)
chart(310,'b   Syllables recognised, of 29',baseline('cv'),30)
item(482,'What changed since the previous test',
     'The singer received a score and syllable sequence. There was no recording of the target line. A model predicted the entire trajectory and WORLD generated the waveform. Every note could follow the melody while a consonant disappeared.')
item(580,'The words depended on the transcript',
     'Acoustic groups alone blurred several consonants. Using the training names and neighbouring vowels made more syllables distinguishable to a reader trained on the same banks. A simpler labelled model came within one syllable of the context model.')
end(1,'The first three lines informed development. Two further lines were frozen for a second test. One model listener knew all five texts. The charts describe the pooled training reader and individual candidate models before rollback.')
start(2,'The words transferred less reliably than pitch',
      'Each fold trained on two voicebanks. A separate reader learned only from the excluded bank, then tried to transcribe the same five generated lines. It also made mistakes on real exercises.',
      [('84 / 87','note centres on target'),('28 / 87','syllables read correctly'),('1 / 15','passed the initial checks')])
chart(L,'a   Notes by excluded bank, of 29',[(n,r['pitches'],teal) for n,r in h.items()],30)
chart(310,'b   Held reader, correct of 29',[(n,r['on_generated']['both'],slate) for n,r in h.items()],30)
item(482,'Why I would keep the failed cases',
     'I recognised all five familiar lines across the three folds. Independent acoustic readers recognised far fewer syllables. On genuine recordings their combined score was 268 of 544. Unreliable readers and foreknowledge of the words both limit what the results establish.')
item(580,'How to interpret a holdout',
     'A held voice provided no samples to its generator. The question was whether the learned relationships transferred. We did not train the system to imitate a new singer or obtain that person singing the new line.')
end(2,'A hit requires the median of a voiced note interior to fall within 50 cents of target with at least 65% voiced coverage. A diagnostic version is included after a failed gate and counted as a failure. The 15 renders share five scores.')
start(3,'What the extra checks caught',
      'The pitch-only rule kept a vowel-only rendition of four lines. F45 also tested the syllable, the short onset window and its change from the preceding syllable. This ruled out every vowel-only rendition.',
      [('80','continuous exercises'),('4','sung scales'),('28','extra test recordings')])
def losses(name):
    m=s['banks'][name]['means']
    return [(label_,round(m[key]['local_db'],1),col) for key,label_,col in
            [('wrong','Wrong',ochre),('label','Labels',ink),('context','Context',teal)]]
chart(L,'a   Onset error, Xihelv (dB)',losses('Xi'),24)
chart(310,'b   Onset error, Milk (dB)',losses('Milk'),24)
item(482,'The simpler method remains competitive',
     'These two additional voicebanks never entered the generator. Deliberately replacing the consonant increased onset error on both. The difference between the labelled baseline and the contextual model was small. Lower values indicate closer predicted spectra.')
item(580,'What remains missing',
     'Scales supplied moving pitch. Repeated consonant exercises supplied syllable transitions. Neither demonstrated how a singer shapes new words across changing pitches. We need connected performances that carry both, plus listeners who do not know the words.')
end(3,'“Test on unseen singers, listen yourself and commit.” User direction, 1 January 2027. Development and full credits in PLAN.md and EXTERNAL.md. External voices are Xihelv by Kohane and Milk by Xepheris. No bank recordings are included.')
c.save()
